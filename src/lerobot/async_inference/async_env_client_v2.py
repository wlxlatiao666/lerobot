#!/usr/bin/env python3
"""
异步推理 EnvClient V2
支持多客户端并行推理，与 PolicyServer V2 配合使用

特点：
1. 每个客户端有唯一 ID
2. 独立维护动作队列
3. 异步发送观测和接收动作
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
    """创建带有 [CLIENT-{id}] 前缀的日志器"""
    logger = logging.getLogger(f"env_client_v2_{client_id}")
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        # 创建日志目录
        import os
        log_session = os.environ.get("LOG_SESSION", time.strftime('%Y%m%d_%H%M%S'))
        base_log_dir = Path(__file__).parent / "log"
        log_dir = base_log_dir / f"log_{log_session}"
        log_dir.mkdir(parents=True, exist_ok=True)

        log_file = log_dir / f"client_{client_id}.log"

        # 文件处理器
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        file_formatter = logging.Formatter(
            f'%(asctime)s [CLIENT-{client_id}] %(message)s',
            datefmt='%H:%M:%S'
        )
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

        # 终端处理器（保留，方便实时查看）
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
    """环境客户端配置 V2"""
    server_address: str
    policy_type: str
    pretrained_name_or_path: str
    client_id: str = ""  # 客户端唯一 ID，为空则自动生成
    device: str = "cuda"
    task: str = ""
    actions_per_chunk: int = 50
    chunk_size_threshold: float = 0.01
    aggregate_fn_name: str = "weighted_average"
    environment_dt: float = 0.01


class EnvClientV2:
    """
    支持多客户端的 EnvClient

    特点：
    1. 每个客户端有唯一 ID
    2. 通过 gRPC metadata 传递 client_id
    3. 独立维护动作队列
    """

    def __init__(self, config: EnvClientConfigV2, env: gym.vector.VectorEnv, shutdown_event: threading.Event = None):
        self.config = config
        self.env = env
        self.shutdown_event = shutdown_event  # 外部停止信号

        # 生成或使用指定的 client_id
        self.client_id = config.client_id or f"client_{uuid.uuid4().hex[:8]}"
        self.logger = setup_client_logger(self.client_id)

        # gRPC 连接
        self.channel = None
        self.stub = None

        # 动作队列
        self.action_queue = Queue()
        self.action_queue_lock = threading.Lock()
        self.action_queue_size = []

        # 聚合函数
        self.aggregate_fn = get_aggregate_function(config.aggregate_fn_name)

        # 状态追踪
        self.running = False
        self.latest_action = -1
        self.latest_action_lock = threading.Lock()
        self.must_go = threading.Event()
        self.observation_requested = False
        self.observation_request_time = 0.0
        self.episode_start_time = 0.0  # Episode 开始时间，用于过滤旧动作

        # 性能追踪
        self.fps_tracker = FPSTracker(target_fps=1.0 / config.environment_dt)

        # 线程管理
        self.receiver_thread = None
        self.receiver_started = False

    def _get_metadata(self):
        """获取 gRPC metadata"""
        return [("client_id", self.client_id)]

    def connect(self) -> bool:
        """连接到 PolicyServer"""
        try:
            self.logger.info(f"连接到 PolicyServer: {self.config.server_address}")
            self.channel = grpc.insecure_channel(self.config.server_address)
            self.stub = services_pb2_grpc.AsyncInferenceStub(self.channel)

            # 握手（带 client_id）
            self.stub.Ready(services_pb2.Empty(), metadata=self._get_metadata())

            # 发送策略配置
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

            self.logger.info(f"初始化PolicyServer,发送策略配置...")
            self.stub.SendPolicyInstructions(policy_setup, metadata=self._get_metadata())
            self.logger.info(f"PolicyServer 初始化成功")
            return True

        except Exception as e:
            self.logger.error(f"连接失败: {e}")
            return False

    def start(self) -> bool:
        """启动客户端"""
        if not self.connect():
            return False

        self.running = True
        self.must_go.set()

        # 启动动作接收线程
        if not self.receiver_started:
            self.receiver_thread = threading.Thread(
                target=self.receive_actions, daemon=True
            )
            self.receiver_thread.start()
            self.receiver_started = True
            time.sleep(0.5)
            self.logger.info(f"动作接收线程已启动")

        self.logger.info(f"EnvClient 启动完成")
        return True

    def _should_stop(self) -> bool:
        """检查是否应该停止"""
        if not self.running:
            return True
        if self.shutdown_event and self.shutdown_event.is_set():
            return True
        return False

    def stop(self):
        """停止客户端"""
        self.running = False
        if self.channel:
            try:
                self.channel.close()
            except:
                pass
        self.logger.info(f"客户端已停止")

    def receive_actions(self):
        """接收动作（后台线程）"""
        self.logger.info(f"动作接收线程开始运行")

        while not self._should_stop():
            try:
                # 获取动作（带 client_id）
                actions_chunk = self.stub.GetActions(
                    services_pb2.Empty(),
                    metadata=self._get_metadata()
                )

                if len(actions_chunk.data) == 0:
                    continue

                receive_time = time.time()
                timed_actions = pickle.loads(actions_chunk.data)

                if len(timed_actions) > 0:
                    # 客户端过滤：丢弃 Episode 开始之前的动作
                    episode_start = self.episode_start_time
                    valid_actions = [
                        a for a in timed_actions
                        if a.get_timestamp() >= episode_start
                    ]

                    if len(valid_actions) < len(timed_actions):
                        self.logger.info(
                            f"过滤旧动作: {len(timed_actions)} -> {len(valid_actions)} "
                            f"(episode_start={episode_start:.2f})"
                        )

                    if len(valid_actions) == 0:
                        continue

                    first_step = valid_actions[0].get_timestep()
                    last_step = valid_actions[-1].get_timestep()
                    latency = (receive_time - valid_actions[0].get_timestamp()) * 1000

                    self.logger.info(
                        f"收到动作 #{first_step}-{last_step} | "
                        f"延迟: {latency:.2f}ms | 数量: {len(valid_actions)}"
                    )

                    # 聚合动作到队列
                    before_size = self.action_queue.qsize()
                    self._aggregate_action_queues(valid_actions, self.aggregate_fn)
                    after_size = self.action_queue.qsize()
                    self.logger.debug(f"队列: {before_size} -> {after_size}")

                    self.must_go.set()
                    self.observation_requested = False

            except grpc.RpcError as e:
                if self.running:
                    self.logger.error(f"接收动作错误: {e}")
                time.sleep(0.01)

            except Exception as e:
                self.logger.error(f"动作接收异常: {e}")
                time.sleep(0.01)

    def _aggregate_action_queues(self, incoming_actions: list[TimedAction], aggregate_fn):
        """聚合动作队列"""
        future_action_queue = Queue()

        with self.action_queue_lock:
            internal_queue = list(self.action_queue.queue)

        current_action_queue = {
            action.get_timestep(): action.get_action() for action in internal_queue
        }

        for new_action in incoming_actions:
            with self.latest_action_lock:
                latest_action = self.latest_action

            if new_action.get_timestep() <= latest_action:
                continue

            elif new_action.get_timestep() not in current_action_queue:
                future_action_queue.put(new_action)

            else:
                future_action_queue.put(
                    TimedAction(
                        timestamp=new_action.get_timestamp(),
                        timestep=new_action.get_timestep(),
                        action=aggregate_fn(
                            current_action_queue[new_action.get_timestep()],
                            new_action.get_action(),
                        ),
                    )
                )

        with self.action_queue_lock:
            self.action_queue = future_action_queue

    def send_observation(self, obs: TimedObservation) -> bool:
        """发送观测"""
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
            self.logger.debug(f"发送观测 #{obs.get_timestep()}")
            return True

        except grpc.RpcError as e:
            self.logger.error(f"发送观测失败: {e}")
            return False

    def _ready_to_send_observation(self) -> bool:
        """检查是否需要发送新观测"""
        if self.observation_requested:
            if time.time() - self.observation_request_time > 0.1:
                self.logger.warning(f"观测请求超时，重置")
                self.observation_requested = False
            else:
                return False

        with self.action_queue_lock:
            queue_size = self.action_queue.qsize()

        threshold = self.config.chunk_size_threshold * self.config.actions_per_chunk
        return queue_size < threshold

    def get_action(self) -> torch.Tensor | None:
        """从队列获取动作"""
        with self.action_queue_lock:
            if self.action_queue.empty():
                return None

            self.action_queue_size.append(self.action_queue.qsize())
            timed_action = self.action_queue.get_nowait()

            with self.latest_action_lock:
                self.latest_action = timed_action.get_timestep()

            return timed_action.get_action()

    def _preprocess_observation(self, observation: dict, timestep: int) -> TimedObservation:
        """预处理观测"""
        from lerobot.envs.utils import preprocess_observation, add_envs_task
        from lerobot.processor.env_processor import LiberoProcessorStep

        # 基础预处理
        processed_obs = preprocess_observation(observation)

        # 翻转图像（LiberoProcessorStep）
        for key in list(processed_obs.keys()):
            if key.startswith("observation.images."):
                img = processed_obs[key]
                img = torch.flip(img, dims=[2, 3])
                processed_obs[key] = img

        # 提取 state
        if "observation.robot_state" in processed_obs:
            robot_state = processed_obs["observation.robot_state"]
            state_components = []

            try:
                if "eef" in robot_state and "pos" in robot_state["eef"]:
                    state_components.append(robot_state["eef"]["pos"].float())

                if "eef" in robot_state and "quat" in robot_state["eef"]:
                    processor = LiberoProcessorStep()
                    eef_quat = robot_state["eef"]["quat"].float()
                    eef_axisangle = processor._quat2axisangle(eef_quat)
                    state_components.append(eef_axisangle)

                if "gripper" in robot_state and "qpos" in robot_state["gripper"]:
                    state_components.append(robot_state["gripper"]["qpos"].float())

                if state_components:
                    state = torch.cat(state_components, dim=-1)
                    processed_obs["observation.state"] = state

            except Exception as e:
                self.logger.error(f"提取 state 失败: {e}")

        # 添加任务信息
        processed_obs = add_envs_task(self.env, processed_obs)

        # 创建 TimedObservation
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
        """执行一次完整的 rollout"""
        # Episode 隔离：记录开始时间，用于过滤旧动作
        self.episode_start_time = time.time()
        self.logger.info(f"Episode 开始，episode_start_time={self.episode_start_time:.2f}")

        # 通知服务器重置该客户端的 predicted_timesteps
        # 这是必要的，因为每个 Episode 的 timestep 都从 0 开始
        try:
            self.stub.Ready(services_pb2.Empty(), metadata=self._get_metadata())
            self.logger.info(f"服务器端 predicted_timesteps 已重置")
        except Exception as e:
            self.logger.warning(f"重置服务器状态失败: {e}")

        # 等待一小段时间让旧的 GetActions 调用超时
        time.sleep(0.5)

        # 重置客户端状态
        with self.latest_action_lock:
            self.latest_action = -1
        with self.action_queue_lock:
            self.action_queue = Queue()
        self.must_go.set()
        self.observation_requested = False

        self.logger.info(f"Episode 状态已重置")

        # 数据收集
        all_observations = []
        all_actions = []
        all_rewards = []
        all_successes = []
        all_dones = []
        all_frames = []

        # 重置环境
        observation, info = self.env.reset(seed=seeds)
        done = np.array([False] * self.env.num_envs)
        max_steps = self.env.call("_max_episode_steps")[0]

        self.logger.info(f"开始 rollout，最大步数: {max_steps}")

        if collect_frames:
            all_frames.append(self.env.call("render")[0])

        # 发送初始观测
        initial_obs = self._preprocess_observation(observation, timestep=0)
        self.send_observation(initial_obs)
        self.logger.info(f"已发送初始观测")

        # 等待第一批动作
        wait_count = 0
        while self.action_queue.qsize() == 0 and wait_count < 100 and not self._should_stop():
            time.sleep(0.1)
            wait_count += 1

        if self._should_stop():
            self.logger.info(f"收到停止信号，退出 rollout")
            return {
                "action": torch.empty(0),
                "reward": torch.empty(0),
                "success": torch.empty(0),
                "done": torch.empty(0),
            }

        if self.action_queue.qsize() == 0:
            self.logger.error(f"等待超时：未收到动作")
            return {
                "action": torch.empty(0),
                "reward": torch.empty(0),
                "success": torch.empty(0),
                "done": torch.empty(0),
            }

        self.logger.info(f"收到初始动作，队列大小: {self.action_queue.qsize()}")

        step = 0
        while not np.all(done) and step < max_steps and not self._should_stop():
            control_loop_start = time.perf_counter()

            # 获取动作
            action_tensor = self.get_action()

            if action_tensor is None:
                if self._ready_to_send_observation():
                    timed_obs = self._preprocess_observation(observation, step)
                    self.send_observation(timed_obs)
                    self.observation_requested = True
                    self.observation_request_time = time.time()
                self.logger.warning(f"步骤 {step}: 队列空，等待...")
                time.sleep(0.01)
                continue

            # 执行动作
            action_numpy = action_tensor.unsqueeze(0).cpu().numpy()
            observation, reward, terminated, truncated, info = self.env.step(action_numpy)

            # 收集数据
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

            # 检查是否需要发送新观测
            if self._ready_to_send_observation():
                timed_obs = self._preprocess_observation(observation, step)
                self.logger.info(f"发送观测 #{step}, 队列={self.action_queue.qsize()}")
                self.send_observation(timed_obs)
                self.observation_requested = True
                self.observation_request_time = time.time()

            self.fps_tracker.calculate_fps_metrics(time.time())

            # 控制频率
            elapsed = time.perf_counter() - control_loop_start
            time.sleep(max(0, self.config.environment_dt - elapsed))

        # 返回结果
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

        self.logger.info(f"Rollout 完成，步数: {step}")
        return result


def main():
    """示例用法"""
    print("EnvClient V2 已准备就绪")
    print("请使用 async_eval_v2.py 脚本进行评测")


if __name__ == "__main__":
    main()
