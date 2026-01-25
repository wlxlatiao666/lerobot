#!/usr/bin/env python3
"""
Async Inference PolicyServer V2
Supports parallel inference with multiple clients, similar to SGLang's continuous batching architecture
"""

import logging
import pickle
import threading
import time
import uuid
from concurrent import futures
from dataclasses import asdict
from pprint import pformat
from queue import Empty, Queue
from typing import Any

import draccus
import grpc
import torch

from lerobot.async_inference.configs import PolicyServerConfig
from lerobot.async_inference.constants import SUPPORTED_POLICIES
from lerobot.async_inference.helpers import (
    FPSTracker,
    RemotePolicyConfig,
    TimedAction,
    TimedObservation,
    raw_observation_to_observation,
)
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.processor import PolicyAction, PolicyProcessorPipeline
from lerobot.transport import services_pb2, services_pb2_grpc
from lerobot.transport.utils import receive_bytes_in_chunks


def setup_server_logger(name: str = "SERVER") -> logging.Logger:
    """Create logger with [SERVER] prefix"""
    logger = logging.getLogger(f"policy_server_v2_{name}")
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        # Create log directory
        from pathlib import Path
        import os

        # Read log directory from environment variable, use default if not exists
        log_session_dir = os.environ.get("LOG_SESSION_DIR")
        if log_session_dir:
            log_dir = Path(log_session_dir)
        else:
            log_session = os.environ.get("LOG_SESSION", time.strftime('%Y%m%d_%H%M%S'))
            base_log_dir = Path(__file__).parent / "log"
            log_dir = base_log_dir / f"log_{log_session}"
        log_dir.mkdir(parents=True, exist_ok=True)

        log_file = log_dir / "policy_server_v2.log"

        # File handler
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        file_formatter = logging.Formatter(
            f'%(asctime)s [SERVER] %(message)s',
            datefmt='%H:%M:%S'
        )
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

        # Stream handler (controlled by environment variable)
        show_logs = os.environ.get("DISABLE_SERVER_LOGS", "false").lower() != "true"
        if show_logs:
            stream_handler = logging.StreamHandler()
            stream_handler.setLevel(logging.INFO)
            stream_formatter = logging.Formatter(
                f'%(asctime)s [SERVER] %(message)s',
                datefmt='%H:%M:%S'
            )
            stream_handler.setFormatter(stream_formatter)
            logger.addHandler(stream_handler)

        logger.propagate = False

    return logger


class InferenceRequest:
    """Inference Request"""
    def __init__(self, client_id: str, observation: TimedObservation):
        self.client_id = client_id
        self.observation = observation
        # Use observation timestamp instead of request creation time
        # This correctly determines if request is before episode reset
        self.timestamp = observation.get_timestamp()


class PolicyServerV2(services_pb2_grpc.AsyncInferenceServicer):
    """Multi-client supported PolicyServer"""

    def __init__(self, config: PolicyServerConfig):
        self.config = config
        self.shutdown_event = threading.Event()
        self.logger = setup_server_logger()

        # Global request queue
        self.request_queue = Queue()

        # Per-client response queues {client_id: Queue}
        self.response_queues = {}
        self.response_queues_lock = threading.Lock()

        # Per-client states {client_id: dict}
        self.client_states = {}
        self.client_states_lock = threading.Lock()

        # Inference thread
        self.inference_thread = None
        self.inference_running = False

        # FPS tracking
        self.fps_tracker = FPSTracker(target_fps=config.fps)

        # Policy related (lazy initialization)
        self.device = None
        self.policy_type = None
        self.lerobot_features = None
        self.actions_per_chunk = None
        self.policy = None
        self.preprocessor = None
        self.postprocessor = None
        self.policy_load_lock = threading.Lock()  # Model loading lock

        # Configuration
        self.max_batch_size = 50  # Max batch size (increase if sufficient GPU memory)
        self.batch_timeout = 0.01  # Batch collection timeout (seconds)

    @property
    def running(self):
        return not self.shutdown_event.is_set()

    @property
    def policy_image_features(self):
        return self.policy.config.image_features

    def _get_or_create_response_queue(self, client_id: str) -> Queue:
        """Get or create response queue for client"""
        with self.response_queues_lock:
            if client_id not in self.response_queues:
                self.response_queues[client_id] = Queue()
                self.logger.info(f"Created response queue for client: {client_id}")
            return self.response_queues[client_id]

    def _get_or_create_client_state(self, client_id: str) -> dict:
        """Get or create state for client"""
        with self.client_states_lock:
            if client_id not in self.client_states:
                self.client_states[client_id] = {
                    "predicted_timesteps": set(),
                    "last_processed_obs": None,
                    "reset_timestamp": 0.0,  # Reset timestamp
                }
                self.logger.info(f"Created state for client: {client_id}")
            return self.client_states[client_id]

    def _reset_client_state(self, client_id: str):
        """Reset client state"""
        with self.client_states_lock:
            if client_id in self.client_states:
                self.client_states[client_id] = {
                    "predicted_timesteps": set(),
                    "last_processed_obs": None,
                    "reset_timestamp": time.time(),  # Record reset time
                }
                self.logger.info(f"Reset state for client: {client_id}, reset_timestamp={self.client_states[client_id]['reset_timestamp']:.2f}")

    def _start_inference_loop(self):
        """Start inference loop"""
        if self.inference_thread is None or not self.inference_thread.is_alive():
            self.inference_running = True
            self.inference_thread = threading.Thread(
                target=self._inference_loop, daemon=True
            )
            self.inference_thread.start()
            self.logger.info("Inference loop started")

    def _inference_loop(self):
        """Background persistent inference loop"""
        self.logger.info("Inference loop started running")

        while self.inference_running and self.running:
            try:
                # Collect batch requests
                batch = self._collect_batch()

                if not batch:
                    continue

                # Process batch inference
                self._process_batch(batch)

            except Exception as e:
                self.logger.error(f"Inference loop exception: {e}")
                import traceback
                self.logger.error(traceback.format_exc())
                time.sleep(0.01)

        self.logger.info("Inference loop stopped")

    def _collect_batch(self) -> list[InferenceRequest]:
        """Collect batch requests (dynamic batching)"""
        batch = []
        deadline = time.time() + self.batch_timeout

        while len(batch) < self.max_batch_size:
            try:
                remaining = max(0, deadline - time.time())
                request = self.request_queue.get(timeout=remaining)
                batch.append(request)
            except Empty:
                break

        return batch

    def _process_batch(self, batch: list[InferenceRequest]):
        """Process batch requests (actual batch inference)"""
        if not batch:
            return

        start_time = time.perf_counter()
        self.logger.info(f"Processing batch requests: {len(batch)} requests")

        # Filter valid requests
        valid_requests = []
        for request in batch:
            client_id = request.client_id
            observation_t = request.observation
            client_state = self._get_or_create_client_state(client_id)

            # Check if request is before reset (old request, should discard)
            reset_timestamp = client_state.get("reset_timestamp", 0)
            if request.timestamp < reset_timestamp:
                self.logger.info(f"[C:{client_id}] Discarded old request obs#{observation_t.get_timestep()} (before reset)")
                continue

            # Check if need to skip (avoid duplicate inference for same timestep)
            if observation_t.get_timestep() in client_state["predicted_timesteps"]:
                self.logger.info(f"[C:{client_id}] Skipped observation #{observation_t.get_timestep()} - already predicted")
                continue

            # Record predicted timestep
            client_state["predicted_timesteps"].add(observation_t.get_timestep())
            valid_requests.append(request)

        if not valid_requests:
            self.logger.info("No valid requests in batch")
            return

        # Batch inference
        try:
            action_chunks = self._predict_action_chunks_batch(valid_requests)

            # Verify result count matches request count
            if len(action_chunks) != len(valid_requests):
                self.logger.error(
                    f"Action chunks count ({len(action_chunks)}) mismatch with requests count ({len(valid_requests)})!"
                )
                raise ValueError(f"Action chunks count mismatch")

            # Distribute results to each client
            for idx, (request, action_chunk) in enumerate(zip(valid_requests, action_chunks)):
                client_id = request.client_id
                observation_t = request.observation

                # Update client state
                client_state = self._get_or_create_client_state(client_id)
                client_state["last_processed_obs"] = observation_t

                # Put result into response queue
                response_queue = self._get_or_create_response_queue(client_id)
                response_queue.put(action_chunk)

                self.logger.info(
                    f"[C:{client_id}] Observation #{observation_t.get_timestep()} inference completed | "
                    f"Actions count: {len(action_chunk)} | Batch index: {idx}/{len(valid_requests)}"
                )

        except Exception as e:
            self.logger.error(f"Batch inference failed: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
            # Rollback: remove recorded predicted_timesteps to allow reprocessing
            for request in valid_requests:
                client_id = request.client_id
                observation_t = request.observation
                client_state = self._get_or_create_client_state(client_id)
                client_state["predicted_timesteps"].discard(observation_t.get_timestep())
            self.logger.info(f"Rolled back predicted_timesteps for {len(valid_requests)} requests")

        elapsed = time.perf_counter() - start_time
        self.logger.info(f"Batch processing completed: {len(valid_requests)} requests, elapsed {elapsed*1000:.2f}ms")

    def _predict_action_chunks_batch(self, requests: list[InferenceRequest]) -> list[list[TimedAction]]:
        """Batch predict action chunks (actual batch inference)"""
        if not requests:
            return []

        # Prepare batch observations
        batch_observations = []
        for request in requests:
            observation_t = request.observation
            observation = raw_observation_to_observation(
                observation_t.get_observation(),
                self.lerobot_features,
                self.policy_image_features,
            )
            batch_observations.append(observation)

        # Merge observations into a batch
        batched_obs = self._stack_observations(batch_observations)

        # Preprocess
        batched_obs = self.preprocessor(batched_obs)

        # Batch inference
        with torch.inference_mode():
            chunk = self.policy.predict_action_chunk(batched_obs)

        if chunk.ndim != 3:
            chunk = chunk.unsqueeze(0)
        chunk = chunk[:, :self.actions_per_chunk, :]

        # Postprocess actions for each sample
        batch_size, chunk_size, action_dim = chunk.shape

        # Verify batch size matches request count
        if batch_size != len(requests):
            self.logger.error(
                f"Batch inference output batch_size ({batch_size}) mismatch with requests count ({len(requests)})!"
            )
            raise ValueError(f"Batch size mismatch: output {batch_size} vs input {len(requests)}")

        all_action_chunks = []

        for batch_idx in range(batch_size):
            processed_actions = []
            for i in range(chunk_size):
                single_action = chunk[batch_idx:batch_idx+1, i, :]
                processed_action = self.postprocessor(single_action)
                processed_actions.append(processed_action)

            action_tensor = torch.stack(processed_actions, dim=1).squeeze(0)

            # Convert to TimedAction list
            request = requests[batch_idx]
            observation_t = request.observation
            timed_actions = self._time_action_chunk(
                observation_t.get_timestamp(),
                list(action_tensor),
                observation_t.get_timestep()
            )
            all_action_chunks.append(timed_actions)

            # Add debug log to confirm client mapping
            self.logger.debug(
                f"Batch inference [{batch_idx}]: client={request.client_id}, "
                f"timestep={observation_t.get_timestep()}, actions={len(timed_actions)}"
            )

        return all_action_chunks

    def _stack_observations(self, observations: list[dict]) -> dict:
        """Stack multiple observations into a batch"""
        if not observations:
            return {}

        batch_size = len(observations)
        # Get all keys
        keys = observations[0].keys()
        batched = {}

        for key in keys:
            values = [obs[key] for obs in observations]

            # Handle tensor type
            if isinstance(values[0], torch.Tensor):
                # If tensor already has batch dimension (first dim is 1), squeeze then stack
                if values[0].ndim > 0 and values[0].shape[0] == 1:
                    # Squeeze batch dimension and stack
                    squeezed_values = [v.squeeze(0) for v in values]
                    batched[key] = torch.stack(squeezed_values, dim=0)
                else:
                    # Stack directly
                    batched[key] = torch.stack(values, dim=0)
            elif isinstance(values[0], str):
                # For string type (e.g. task description)
                # Special handling for 'task' field: must copy for each sample to generate correct batch size
                if key == "task":
                    # Keep as list, one copy per sample
                    batched[key] = values
                elif all(v == values[0] for v in values):
                    # Other string fields: keep single value if all same
                    batched[key] = values[0]
                else:
                    # Different values, keep as list
                    batched[key] = values
            elif isinstance(values[0], list):
                # For list type (e.g. task)
                # Special handling for 'task' field: flatten and concatenate all task strings
                if key == "task":
                    # values is in form [["task1"], ["task2"], ...]
                    # Need to flatten to ["task1", "task2", ...] for correct tokenizer processing
                    flattened_tasks = []
                    for task_list in values:
                        if isinstance(task_list, list):
                            flattened_tasks.extend(task_list)
                        else:
                            flattened_tasks.append(task_list)
                    batched[key] = flattened_tasks
                    self.logger.debug(f"Flattened task field: {len(values)} observations -> {len(flattened_tasks)} task strings")
                elif all(v == values[0] for v in values):
                    # Other list fields: keep single value if all same
                    batched[key] = values[0]
                else:
                    # Different values, keep as list
                    batched[key] = values
            elif values[0] is None:
                # For None type (e.g. action), keep first value
                batched[key] = values[0]
            elif isinstance(values[0], (int, float, bool)):
                # For numeric/boolean type, keep as list or take first value
                if all(v == values[0] for v in values):
                    batched[key] = values[0]
                else:
                    batched[key] = values
            elif isinstance(values[0], dict):
                # For dict type (e.g. info), keep as list
                batched[key] = values
            else:
                # For other types, keep as list and record warning
                self.logger.warning(f"Unknown type for key: {key}, type: {type(values[0])}, keeping as list")
                batched[key] = values

        return batched

    def _process_single_request(self, request: InferenceRequest):
        """Process single request"""
        client_id = request.client_id
        observation_t = request.observation

        # Get client state
        client_state = self._get_or_create_client_state(client_id)

        # Check if request is before reset (old request, should discard)
        reset_timestamp = client_state.get("reset_timestamp", 0)
        if request.timestamp < reset_timestamp:
            self.logger.info(f"[C:{client_id}] Discarded old request obs#{observation_t.get_timestep()} (before reset)")
            return

        # Check if need to skip (avoid duplicate inference for same timestep)
        if observation_t.get_timestep() in client_state["predicted_timesteps"]:
            self.logger.info(f"[C:{client_id}] Skipped observation #{observation_t.get_timestep()} - already predicted")
            return

        # Record predicted timestep
        client_state["predicted_timesteps"].add(observation_t.get_timestep())

        # Inference
        start_time = time.perf_counter()
        action_chunk = self._predict_action_chunk(observation_t)
        inference_time = time.perf_counter() - start_time

        self.logger.info(
            f"[C:{client_id}] Observation #{observation_t.get_timestep()} inference completed | "
            f"Elapsed: {inference_time*1000:.2f}ms | Actions count: {len(action_chunk)}"
        )

        # Update client state
        client_state["last_processed_obs"] = observation_t

        # Put result into response queue
        response_queue = self._get_or_create_response_queue(client_id)
        response_queue.put(action_chunk)

    def _predict_action_chunk(self, observation_t: TimedObservation) -> list[TimedAction]:
        """Predict action chunk"""
        # Prepare observation
        observation = raw_observation_to_observation(
            observation_t.get_observation(),
            self.lerobot_features,
            self.policy_image_features,
        )

        # Preprocess
        observation = self.preprocessor(observation)

        # Inference
        chunk = self.policy.predict_action_chunk(observation)
        if chunk.ndim != 3:
            chunk = chunk.unsqueeze(0)
        chunk = chunk[:, :self.actions_per_chunk, :]

        # Postprocess
        _, chunk_size, _ = chunk.shape
        processed_actions = []
        for i in range(chunk_size):
            single_action = chunk[:, i, :]
            processed_action = self.postprocessor(single_action)
            processed_actions.append(processed_action)

        action_tensor = torch.stack(processed_actions, dim=1).squeeze(0)

        # Convert to TimedAction list
        return self._time_action_chunk(
            observation_t.get_timestamp(),
            list(action_tensor),
            observation_t.get_timestep()
        )

    def _time_action_chunk(self, t_0: float, action_chunk: list[torch.Tensor], i_0: int) -> list[TimedAction]:
        """Convert action chunk to TimedAction list"""
        return [
            TimedAction(
                timestamp=t_0 + i * self.config.environment_dt,
                timestep=i_0 + i,
                action=action
            )
            for i, action in enumerate(action_chunk)
        ]

    # ==================== gRPC Interfaces ====================

    def Ready(self, request, context):
        """Client connection ready"""
        # Get client_id from metadata
        metadata = dict(context.invocation_metadata())
        client_id = metadata.get("client_id", "default")

        self.logger.info(f"Client {client_id} connection ready")

        # Reset client state (clear predicted_timesteps)
        self._reset_client_state(client_id)
        self._get_or_create_response_queue(client_id)

        return services_pb2.Empty()

    def SendPolicyInstructions(self, request, context):
        """Receive policy configuration"""
        metadata = dict(context.invocation_metadata())
        client_id = metadata.get("client_id", "default")

        if not self.running:
            self.logger.warning("Server not running, ignoring policy configuration")
            return services_pb2.Empty()

        policy_specs = pickle.loads(request.data)

        if not isinstance(policy_specs, RemotePolicyConfig):
            raise TypeError(f"Invalid policy config type: {type(policy_specs)}")

        if policy_specs.policy_type not in SUPPORTED_POLICIES:
            raise ValueError(f"Unsupported policy type: {policy_specs.policy_type}")

        self.logger.info(
            f"[C:{client_id}] Received policy configuration | "
            f"Type: {policy_specs.policy_type} | "
            f"Path: {policy_specs.pretrained_name_or_path} | "
            f"Actions per chunk: {policy_specs.actions_per_chunk}"
        )

        # Use lock to protect model loading, avoid race condition
        with self.policy_load_lock:
            # Load policy only on first time
            if self.policy is None:
                self.logger.info(f"[C:{client_id}] Starting model loading...")
                self.device = policy_specs.device
                self.policy_type = policy_specs.policy_type
                self.lerobot_features = policy_specs.lerobot_features
                self.actions_per_chunk = policy_specs.actions_per_chunk

                policy_class = get_policy_class(self.policy_type)

                start = time.perf_counter()
                self.policy = policy_class.from_pretrained(policy_specs.pretrained_name_or_path)
                self.policy.to(self.device)

                device_override = {"device": self.device}
                self.preprocessor, self.postprocessor = make_pre_post_processors(
                    self.policy.config,
                    pretrained_path=policy_specs.pretrained_name_or_path,
                    preprocessor_overrides={
                        "device_processor": device_override,
                        "rename_observations_processor": {"rename_map": policy_specs.rename_map},
                    },
                    postprocessor_overrides={"device_processor": device_override},
                )

                end = time.perf_counter()
                self.logger.info(f"Policy loaded successfully, elapsed: {end - start:.2f}s")

                # Start inference loop
                self._start_inference_loop()
            else:
                self.logger.info(f"[C:{client_id}] Policy already loaded, skipping")

        return services_pb2.Empty()

    def SendObservations(self, request_iterator, context):
        """Receive observations"""
        metadata = dict(context.invocation_metadata())
        client_id = metadata.get("client_id", "default")

        receive_time = time.time()
        received_bytes = receive_bytes_in_chunks(
            request_iterator, None, self.shutdown_event, self.logger
        )
        timed_observation = pickle.loads(received_bytes)

        self.logger.debug(
            f"[C:{client_id}] Received observation #{timed_observation.get_timestep()} | "
            f"must_go: {timed_observation.must_go}"
        )

        # Create request and put into queue
        request = InferenceRequest(client_id, timed_observation)
        self.request_queue.put(request)

        return services_pb2.Empty()

    def GetActions(self, request, context):
        """Get actions"""
        metadata = dict(context.invocation_metadata())
        client_id = metadata.get("client_id", "default")

        response_queue = self._get_or_create_response_queue(client_id)

        try:
            action_chunk = response_queue.get(timeout=self.config.obs_queue_timeout)
            actions_bytes = pickle.dumps(action_chunk)
            return services_pb2.Actions(data=actions_bytes)
        except Empty:
            return services_pb2.Actions(data=b"")

    def stop(self):
        """Stop server"""
        self.inference_running = False
        self.shutdown_event.set()
        self.logger.info("Server stopping...")


def serve(cfg: PolicyServerConfig):
    """Start PolicyServer V2"""
    logging.info(pformat(asdict(cfg)))

    policy_server = PolicyServerV2(cfg)

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    services_pb2_grpc.add_AsyncInferenceServicer_to_server(policy_server, server)
    server.add_insecure_port(f"{cfg.host}:{cfg.port}")

    policy_server.logger.info(f"PolicyServer V2 started at {cfg.host}:{cfg.port}")
    server.start()

    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        policy_server.stop()

    policy_server.logger.info("Server terminated")


def main():
    """Main function"""
    import os
    import sys
    from pathlib import Path

    # Environment variable configuration
    current_dir = Path(__file__).parent
    hf_home = os.getenv("HF_HOME") or str(current_dir / "hf_cache" / "hub")

    env_defaults = {
        "HF_HOME": hf_home,
        "HF_HUB_CACHE": hf_home,
        "TRANSFORMERS_CACHE": hf_home,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1"
    }
    os.environ.update({
        k: os.getenv(k) or v for k, v in env_defaults.items()
    })
    
     # Add lerobot to path
    lerobot_src = str(current_dir / "lerobot" / "src")
    if lerobot_src not in sys.path:
        sys.path.insert(0, lerobot_src)

    print("=" * 60)
    print("Starting Async Inference PolicyServer V2")
    print("Supports parallel inference with multiple clients")
    print("=" * 60)

    config = PolicyServerConfig(
        host="127.0.0.1",
        port=8080,
        fps=30,
        obs_queue_timeout=10,  # Increase timeout to support more concurrent clients
    )

    serve(config)


if __name__ == "__main__":
    main()