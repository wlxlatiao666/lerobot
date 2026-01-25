#!/usr/bin/env python3
"""
Async Inference EnvClient V2
Supports parallel inference with multiple clients, works with PolicyServer V2
"""

import logging
import pickle
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from queue import Queue

import grpc
import gymnasium as gym
import numpy as np
import torch

from lerobot.async_inference.configs import get_aggregate_function
from lerobot.async_inference.helpers import (
    FPSTracker,
    RemotePolicyConfig,
    TimedAction,
    TimedObservation,
)
from lerobot.transport import services_pb2, services_pb2_grpc
from lerobot.transport.utils import send_bytes_in_chunks


def setup_client_logger(client_id: str) -> logging.Logger:
    """Create logger with [CLIENT-{id}] prefix"""
    logger = logging.getLogger(f"env_client_v2_{client_id}")
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        import os
        log_session_dir = os.environ.get("LOG_SESSION_DIR")
        if log_session_dir:
            log_dir = Path(log_session_dir)
        else:
            log_session = os.environ.get("LOG_SESSION", time.strftime('%Y%m%d_%H%M%S'))
            base_log_dir = Path(__file__).parent / "log"
            log_dir = base_log_dir / f"log_{log_session}"
        log_dir.mkdir(parents=True, exist_ok=True)

        log_file = log_dir / f"client_{client_id}.log"

        # File handler
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        file_formatter = logging.Formatter(
            f'%(asctime)s [CLIENT-{client_id}] %(message)s',
            datefmt='%H:%M:%S'
        )
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

        # Stream handler (controlled by environment variable)
        show_logs = os.environ.get("DISABLE_CLIENT_LOGS", "false").lower() != "true"
        if show_logs:
            stream_handler = logging.StreamHandler()
            stream_handler.setLevel(logging.INFO)
            stream_formatter = logging.Formatter(
                f'%(asctime)s [CLIENT-{client_id}] %(message)s',
                datefmt='%H:%M:%S'
            )
            stream_handler.setFormatter(stream_formatter)
            logger.addHandler(stream_handler)

        logger.propagate = False

    return logger


@dataclass
class EnvClientConfigV2:
    """Environment Client Configuration V2"""
    server_address: str
    policy_type: str
    pretrained_name_or_path: str
    client_id: str = ""  # Unique client ID, auto-generated if empty
    device: str = "cuda"
    task: str = ""
    actions_per_chunk: int = 50
    chunk_size_threshold: float = 0.01
    aggregate_fn_name: str = "weighted_average"
    environment_dt: float = 0.01


class EnvClientV2:
    """Multi-client supported EnvClient"""

    def __init__(self, config: EnvClientConfigV2, env: gym.vector.VectorEnv, shutdown_event: threading.Event = None):
        self.config = config
        self.env = env
        self.shutdown_event = shutdown_event  # External stop signal

        # Generate or use specified client_id
        self.client_id = config.client_id or f"client_{uuid.uuid4().hex[:8]}"
        self.logger = setup_client_logger(self.client_id)

        # gRPC connection
        self.channel = None
        self.stub = None

        # Action queue
        self.action_queue = Queue()
        self.action_queue_lock = threading.Lock()
        self.action_queue_size = []

        # Aggregation function
        self.aggregate_fn = get_aggregate_function(config.aggregate_fn_name)

        # State tracking
        self.running = False
        self.latest_action = -1
        self.latest_action_lock = threading.Lock()
        self.must_go = threading.Event()
        self.observation_requested = False
        self.observation_request_time = 0.0
        self.episode_start_time = 0.0  # Episode start time for filtering old actions

        # Performance tracking
        self.fps_tracker = FPSTracker(target_fps=1.0 / config.environment_dt)

        # Thread management
        self.receiver_thread = None
        self.receiver_started = False

        # Env preprocessor and postprocessor (lazy initialization)
        self.env_preprocessor = None
        self.env_postprocessor = None

    def _get_metadata(self):
        """Get gRPC metadata"""
        return [("client_id", self.client_id)]

    def connect(self) -> bool:
        """Connect to PolicyServer"""
        try:
            self.logger.info(f"Connecting to PolicyServer: {self.config.server_address}")
            self.channel = grpc.insecure_channel(self.config.server_address)
            self.stub = services_pb2_grpc.AsyncInferenceStub(self.channel)

            # Handshake (with client_id)
            self.stub.Ready(services_pb2.Empty(), metadata=self._get_metadata())

            # Send policy configuration
            lerobot_features = {}
            policy_config = RemotePolicyConfig(
                policy_type=self.config.policy_type,
                pretrained_name_or_path=self.config.pretrained_name_or_path,
                device=self.config.device,
                lerobot_features=lerobot_features,
                actions_per_chunk=self.config.actions_per_chunk,
            )

            policy_config_bytes = pickle.dumps(policy_config)
            policy_setup = services_pb2.PolicySetup(data=policy_config_bytes)

            self.logger.info(f"Initializing PolicyServer, sending policy configuration...")
            self.stub.SendPolicyInstructions(policy_setup, metadata=self._get_metadata())
            self.logger.info(f"PolicyServer initialized successfully")
            return True

        except Exception as e:
            self.logger.error(f"Connection failed: {e}")
            return False

    def start(self) -> bool:
        """Start client"""
        if not self.connect():
            return False

        # Initialize env preprocessor and postprocessor
        from lerobot.envs.factory import make_env_pre_post_processors
        from lerobot.envs.configs import LiberoEnv
        from lerobot.configs.policies import PreTrainedConfig

        # Create env config
        env_cfg = LiberoEnv(task=self.config.task)

        # Create simple policy config object (only for type checking)
        class SimpleConfig:
            pass
        policy_cfg = SimpleConfig()

        self.env_preprocessor, self.env_postprocessor = make_env_pre_post_processors(
            env_cfg=env_cfg, policy_cfg=policy_cfg
        )
        self.logger.info(f"Environment preprocessor and postprocessor initialized")

        self.running = True
        self.must_go.set()

        # Start action receiver thread
        if not self.receiver_started:
            self.receiver_thread = threading.Thread(
                target=self.receive_actions, daemon=True
            )
            self.receiver_thread.start()
            self.receiver_started = True
            time.sleep(0.5)
            self.logger.info(f"Action receiver thread started")

        self.logger.info(f"EnvClient started successfully")
        return True

    def _should_stop(self) -> bool:
        """Check if should stop"""
        if not self.running:
            return True
        if self.shutdown_event and self.shutdown_event.is_set():
            return True
        return False

    def stop(self):
        """Stop client"""
        self.running = False
        if self.channel:
            try:
                self.channel.close()
            except:
                pass
        self.logger.info(f"Client stopped")

    def receive_actions(self):
        """Receive actions (background thread)"""
        self.logger.info(f"Action receiver thread started running")

        while not self._should_stop():
            try:
                # Get actions (with client_id, set timeout to avoid blocking)
                actions_chunk = self.stub.GetActions(
                    services_pb2.Empty(),
                    metadata=self._get_metadata()
                )

                if len(actions_chunk.data) == 0:
                    continue

                receive_time = time.time()
                timed_actions = pickle.loads(actions_chunk.data)

                if len(timed_actions) > 0:
                    # Client filter: discard actions before episode start
                    episode_start = self.episode_start_time
                    valid_actions = [
                        a for a in timed_actions
                        if a.get_timestamp() >= episode_start
                    ]

                    if len(valid_actions) < len(timed_actions):
                        self.logger.info(
                            f"Filtered old actions: {len(timed_actions)} -> {len(valid_actions)} "
                            f"(episode_start={episode_start:.2f})"
                        )

                    if len(valid_actions) == 0:
                        continue

                    first_step = valid_actions[0].get_timestep()
                    last_step = valid_actions[-1].get_timestep()
                    latency = (receive_time - valid_actions[0].get_timestamp()) * 1000

                    self.logger.info(
                        f"Received actions #{first_step}-{last_step} | "
                        f"Latency: {latency:.2f}ms | Count: {len(valid_actions)}"
                    )

                    # Aggregate actions to queue
                    before_size = self.action_queue.qsize()
                    self._aggregate_action_queues(valid_actions, self.aggregate_fn)
                    after_size = self.action_queue.qsize()
                    self.logger.debug(f"Queue: {before_size} -> {after_size}")

                    self.must_go.set()
                    self.observation_requested = False

            except grpc.RpcError as e:
                if self.running:
                    self.logger.error(f"Error receiving actions: {e}")
                time.sleep(0.01)

            except Exception as e:
                self.logger.error(f"Exception in action receiving: {e}")
                time.sleep(0.01)

    def _aggregate_action_queues(self, incoming_actions: list[TimedAction], aggregate_fn):
        """Aggregate action queues"""
        with self.action_queue_lock:
            internal_queue = list(self.action_queue.queue)

        # Build current queue dictionary (timestep -> action)
        current_action_queue = {
            action.get_timestep(): action for action in internal_queue
        }

        with self.latest_action_lock:
            latest_action = self.latest_action

        # Process newly received actions
        for new_action in incoming_actions:
            timestep = new_action.get_timestep()

            # Skip executed actions
            if timestep <= latest_action:
                continue

            # Aggregate if action exists
            if timestep in current_action_queue:
                old_action = current_action_queue[timestep]
                aggregated_action = TimedAction(
                    timestamp=new_action.get_timestamp(),
                    timestep=timestep,
                    action=aggregate_fn(
                        old_action.get_action(),
                        new_action.get_action(),
                    ),
                )
                current_action_queue[timestep] = aggregated_action
            else:
                # Add new action directly
                current_action_queue[timestep] = new_action

        # Rebuild queue (sorted by timestep)
        future_action_queue = Queue()
        for timestep in sorted(current_action_queue.keys()):
            if timestep > latest_action:
                future_action_queue.put(current_action_queue[timestep])

        with self.action_queue_lock:
            self.action_queue = future_action_queue

    def send_observation(self, obs: TimedObservation) -> bool:
        """Send observation"""
        if not self.running:
            return False

        try:
            observation_bytes = pickle.dumps(obs)
            observation_iterator = send_bytes_in_chunks(
                observation_bytes,
                services_pb2.Observation,
                log_prefix=f"Observation",
                silent=True,
            )
            _ = self.stub.SendObservations(
                observation_iterator,
                metadata=self._get_metadata()
            )
            self.logger.debug(f"Sent observation #{obs.get_timestep()}")
            return True

        except grpc.RpcError as e:
            self.logger.error(f"Failed to send observation: {e}")
            return False

    def _ready_to_send_observation(self) -> bool:
        """Check if need to send new observation"""
        if self.observation_requested:
            # Short timeout to make client send observations more actively
            if time.time() - self.observation_request_time > 0.1:
                self.logger.warning(f"Observation request timeout, resetting")
                self.observation_requested = False
            else:
                return False

        with self.action_queue_lock:
            queue_size = self.action_queue.qsize()

        threshold = self.config.chunk_size_threshold * self.config.actions_per_chunk

        # Special case: always ready to send when threshold=0 (queue empty)
        if threshold == 0:
            return queue_size == 0

        return queue_size < threshold

    def get_action(self) -> torch.Tensor | None:
        """Get action from queue"""
        with self.action_queue_lock:
            if self.action_queue.empty():
                return None

            self.action_queue_size.append(self.action_queue.qsize())
            timed_action = self.action_queue.get_nowait()

            with self.latest_action_lock:
                self.latest_action = timed_action.get_timestep()

            return timed_action.get_action()

    def _preprocess_observation(self, observation: dict, timestep: int) -> TimedObservation:
        """Preprocess observation"""
        from lerobot.envs.utils import preprocess_observation, add_envs_task

        # Basic preprocessing (numpy -> tensor)
        processed_obs = preprocess_observation(observation)

        # Add task information
        processed_obs = add_envs_task(self.env, processed_obs)

        # Apply env-specific preprocessing (e.g. LiberoProcessorStep)
        if self.env_preprocessor is not None:
            processed_obs = self.env_preprocessor(processed_obs)

        # Create TimedObservation
        with self.action_queue_lock:
            queue_empty = self.action_queue.empty()
            must_go = queue_empty or (self.must_go.is_set() and queue_empty)

        timed_obs = TimedObservation(
            timestamp=time.time(),
            observation=processed_obs,
            timestep=timestep,
            must_go=must_go,
        )

        if must_go:
            self.must_go.clear()

        return timed_obs

    def rollout(
        self,
        seeds: list[int] | None = None,
        return_observations: bool = False,
        collect_frames: bool = False
    ) -> dict:
        """Execute a complete rollout"""
        # Episode isolation: record start time for filtering old actions
        self.episode_start_time = time.time()
        self.logger.info(f"Episode started, episode_start_time={self.episode_start_time:.2f}")

        # Notify server to reset predicted_timesteps for this client
        # Necessary because timestep starts from 0 for each episode
        try:
            self.stub.Ready(services_pb2.Empty(), metadata=self._get_metadata())
            self.logger.info(f"Server-side predicted_timesteps reset")
        except Exception as e:
            self.logger.warning(f"Failed to reset server state: {e}")

        # Wait briefly for old GetActions calls to timeout
        time.sleep(0.5)

        # Reset client state
        with self.latest_action_lock:
            self.latest_action = -1
        with self.action_queue_lock:
            self.action_queue = Queue()
        self.must_go.set()
        self.observation_requested = False

        self.logger.info(f"Episode state reset")

        # Data collection
        all_observations = []
        all_actions = []
        all_rewards = []
        all_successes = []
        all_dones = []
        all_frames = []

        # Reset environment
        observation, info = self.env.reset(seed=seeds)
        done = np.array([False] * self.env.num_envs)
        max_steps = self.env.call("_max_episode_steps")[0]

        self.logger.info(f"Starting rollout, max steps: {max_steps}")

        if collect_frames:
            all_frames.append(self.env.call("render")[0])

        # Send initial observation
        initial_obs = self._preprocess_observation(observation, timestep=0)
        self.send_observation(initial_obs)
        self.logger.info(f"Initial observation sent")

        # Wait for first batch of actions
        wait_count = 0
        while self.action_queue.qsize() == 0 and wait_count < 100 and not self._should_stop():
            time.sleep(0.1)
            wait_count += 1

        if self._should_stop():
            self.logger.info(f"Stop signal received, exiting rollout")
            return {
                "action": torch.empty(0),
                "reward": torch.empty(0),
                "success": torch.empty(0),
                "done": torch.empty(0),
            }

        if self.action_queue.qsize() == 0:
            self.logger.error(f"Wait timeout: no actions received")
            return {
                "action": torch.empty(0),
                "reward": torch.empty(0),
                "success": torch.empty(0),
                "done": torch.empty(0),
            }

        self.logger.info(f"Initial actions received, queue size: {self.action_queue.qsize()}")

        step = 0
        while not np.all(done) and step < max_steps and not self._should_stop():
            control_loop_start = time.perf_counter()

            # Get action
            action_tensor = self.get_action()

            if action_tensor is None:
                if self._ready_to_send_observation():
                    timed_obs = self._preprocess_observation(observation, step)
                    self.send_observation(timed_obs)
                    self.observation_requested = True
                    self.observation_request_time = time.time()
                self.logger.warning(f"Step {step}: queue empty, waiting...")
                time.sleep(0.01)
                continue

            # Apply env-specific postprocessing
            if self.env_postprocessor is not None:
                from lerobot.utils.constants import ACTION
                action_transition = {ACTION: action_tensor.unsqueeze(0)}
                action_transition = self.env_postprocessor(action_transition)
                action_tensor = action_transition[ACTION].squeeze(0)

            # Execute action
            action_numpy = action_tensor.unsqueeze(0).cpu().numpy()
            observation, reward, terminated, truncated, info = self.env.step(action_numpy)

            # Collect data
            if return_observations:
                all_observations.append(observation)
            if collect_frames:
                all_frames.append(self.env.call("render")[0])
            all_actions.append(action_tensor)
            all_rewards.append(torch.from_numpy(reward))

            if "final_info" in info:
                successes = info["final_info"]["is_success"].tolist()
            else:
                successes = [False] * self.env.num_envs

            all_successes.append(torch.tensor(successes))

            done = np.logical_or(done, np.logical_or(terminated, truncated))
            all_dones.append(torch.from_numpy(done))

            step += 1

            # Check if need to send new observation
            if self._ready_to_send_observation():
                timed_obs = self._preprocess_observation(observation, step)
                self.logger.info(f"Sending observation #{step}, queue={self.action_queue.qsize()}")
                self.send_observation(timed_obs)
                self.observation_requested = True
                self.observation_request_time = time.time()

            self.fps_tracker.calculate_fps_metrics(time.time())

            # Control frequency
            elapsed = time.perf_counter() - control_loop_start
            time.sleep(max(0, self.config.environment_dt - elapsed))

        # Return results
        result = {
            "action": torch.stack(all_actions) if all_actions else torch.empty(0),
            "reward": torch.stack(all_rewards) if all_rewards else torch.empty(0),
            "success": torch.stack(all_successes) if all_successes else torch.empty(0),
            "done": torch.stack(all_dones) if all_dones else torch.empty(0),
        }

        if return_observations:
            result["observation"] = all_observations

        if collect_frames:
            result["frames"] = np.array(all_frames) if all_frames else np.empty(0)

        self.logger.info(f"Rollout completed, steps: {step}")
        return result