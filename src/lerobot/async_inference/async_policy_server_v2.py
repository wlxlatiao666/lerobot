#!/usr/bin/env python3
"""
异步推理 PolicyServer V2
支持多客户端并行推理，类似 SGLang 的 continuous batching 架构

特点：
1. 后台常驻推理循环
2. 动态 batching（有多少推理多少）
3. 每个客户端独立的响应队列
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
    """创建带有 [SERVER] 前缀的日志器"""
    logger = logging.getLogger(f"policy_server_v2_{name}")
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        # 创建日志目录
        from pathlib import Path
        import os

        # 从环境变量读取日志目录，如果不存在则使用默认值
        log_session = os.environ.get("LOG_SESSION", time.strftime('%Y%m%d_%H%M%S'))
        base_log_dir = Path(__file__).parent / "log"
        log_dir = base_log_dir / f"log_{log_session}"
        log_dir.mkdir(parents=True, exist_ok=True)

        log_file = log_dir / "policy_server_v2.log"

        # 文件处理器
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        file_formatter = logging.Formatter(
            f'%(asctime)s [SERVER] %(message)s',
            datefmt='%H:%M:%S'
        )
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

        # 终端处理器（保留，方便实时查看）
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
    """推理请求"""
    def __init__(self, client_id: str, observation: TimedObservation):
        self.client_id = client_id
        self.observation = observation
        # 使用观测的时间戳，而不是请求创建时间
        # 这样可以正确判断请求是否在 Episode 重置之前
        self.timestamp = observation.get_timestamp()


class PolicyServerV2(services_pb2_grpc.AsyncInferenceServicer):
    """
    支持多客户端的 PolicyServer

    架构：
    - request_queue: 全局请求队列
    - response_queues: 每个客户端独立的响应队列
    - inference_loop: 后台常驻推理线程
    """

    def __init__(self, config: PolicyServerConfig):
        self.config = config
        self.shutdown_event = threading.Event()
        self.logger = setup_server_logger()

        # 全局请求队列
        self.request_queue = Queue()

        # 每个客户端的响应队列 {client_id: Queue}
        self.response_queues = {}
        self.response_queues_lock = threading.Lock()

        # 每个客户端的状态 {client_id: dict}
        self.client_states = {}
        self.client_states_lock = threading.Lock()

        # 推理线程
        self.inference_thread = None
        self.inference_running = False

        # FPS 追踪
        self.fps_tracker = FPSTracker(target_fps=config.fps)

        # 策略相关（延迟初始化）
        self.device = None
        self.policy_type = None
        self.lerobot_features = None
        self.actions_per_chunk = None
        self.policy = None
        self.preprocessor = None
        self.postprocessor = None
        self.policy_load_lock = threading.Lock()  # 模型加载锁

        # 配置
        self.max_batch_size = 10  # 最大批量大小
        self.batch_timeout = 0.01  # 批量收集超时（秒）

    @property
    def running(self):
        return not self.shutdown_event.is_set()

    @property
    def policy_image_features(self):
        return self.policy.config.image_features

    def _get_or_create_response_queue(self, client_id: str) -> Queue:
        """获取或创建客户端的响应队列"""
        with self.response_queues_lock:
            if client_id not in self.response_queues:
                self.response_queues[client_id] = Queue()
                self.logger.info(f"创建客户端响应队列: {client_id}")
            return self.response_queues[client_id]

    def _get_or_create_client_state(self, client_id: str) -> dict:
        """获取或创建客户端状态"""
        with self.client_states_lock:
            if client_id not in self.client_states:
                self.client_states[client_id] = {
                    "predicted_timesteps": set(),
                    "last_processed_obs": None,
                    "reset_timestamp": 0.0,  # 重置时间戳
                }
                self.logger.info(f"创建客户端状态: {client_id}")
            return self.client_states[client_id]

    def _reset_client_state(self, client_id: str):
        """重置客户端状态"""
        with self.client_states_lock:
            if client_id in self.client_states:
                self.client_states[client_id] = {
                    "predicted_timesteps": set(),
                    "last_processed_obs": None,
                    "reset_timestamp": time.time(),  # 记录重置时间
                }
                self.logger.info(f"重置客户端状态: {client_id}, reset_timestamp={self.client_states[client_id]['reset_timestamp']:.2f}")

    def _start_inference_loop(self):
        """启动推理循环"""
        if self.inference_thread is None or not self.inference_thread.is_alive():
            self.inference_running = True
            self.inference_thread = threading.Thread(
                target=self._inference_loop, daemon=True
            )
            self.inference_thread.start()
            self.logger.info("推理循环已启动")

    def _inference_loop(self):
        """后台常驻推理循环"""
        self.logger.info("推理循环开始运行")

        while self.inference_running and self.running:
            try:
                # 收集批量请求
                batch = self._collect_batch()

                if not batch:
                    continue

                # 批量推理
                self._process_batch(batch)

            except Exception as e:
                self.logger.error(f"推理循环异常: {e}")
                import traceback
                self.logger.error(traceback.format_exc())
                time.sleep(0.01)

        self.logger.info("推理循环已停止")

    def _collect_batch(self) -> list[InferenceRequest]:
        """收集批量请求（动态 batching）"""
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
        """处理批量请求"""
        if not batch:
            return

        start_time = time.perf_counter()
        self.logger.info(f"处理批量请求: {len(batch)} 个")

        # 分别处理每个请求（暂时不做真正的批量推理，保持简单）
        for request in batch:
            try:
                self._process_single_request(request)
            except Exception as e:
                self.logger.error(f"处理请求失败 [{request.client_id}]: {e}")

        elapsed = time.perf_counter() - start_time
        self.logger.info(f"批量处理完成: {len(batch)} 个请求, 耗时 {elapsed*1000:.2f}ms")

    def _process_single_request(self, request: InferenceRequest):
        """处理单个请求"""
        client_id = request.client_id
        observation_t = request.observation

        # 获取客户端状态
        client_state = self._get_or_create_client_state(client_id)

        # 检查请求是否在重置之前（旧请求，应该丢弃）
        reset_timestamp = client_state.get("reset_timestamp", 0)
        if request.timestamp < reset_timestamp:
            self.logger.info(f"[C:{client_id}] 丢弃旧请求 obs#{observation_t.get_timestep()} (在 reset 之前)")
            return

        # 检查是否需要跳过（避免重复推理同一个 timestep）
        if observation_t.get_timestep() in client_state["predicted_timesteps"]:
            self.logger.info(f"[C:{client_id}] 跳过观测 #{observation_t.get_timestep()} - 已预测")
            return

        # 记录已预测的 timestep
        client_state["predicted_timesteps"].add(observation_t.get_timestep())

        # 推理
        start_time = time.perf_counter()
        action_chunk = self._predict_action_chunk(observation_t)
        inference_time = time.perf_counter() - start_time

        self.logger.info(
            f"[C:{client_id}] 观测 #{observation_t.get_timestep()} 推理完成 | "
            f"耗时: {inference_time*1000:.2f}ms | 动作数: {len(action_chunk)}"
        )

        # 更新客户端状态
        client_state["last_processed_obs"] = observation_t

        # 将结果放入响应队列
        response_queue = self._get_or_create_response_queue(client_id)
        response_queue.put(action_chunk)

    def _predict_action_chunk(self, observation_t: TimedObservation) -> list[TimedAction]:
        """预测动作块"""
        # 准备观测
        observation = raw_observation_to_observation(
            observation_t.get_observation(),
            self.lerobot_features,
            self.policy_image_features,
        )

        # 预处理
        observation = self.preprocessor(observation)

        # 推理
        chunk = self.policy.predict_action_chunk(observation)
        if chunk.ndim != 3:
            chunk = chunk.unsqueeze(0)
        chunk = chunk[:, :self.actions_per_chunk, :]

        # 后处理
        _, chunk_size, _ = chunk.shape
        processed_actions = []
        for i in range(chunk_size):
            single_action = chunk[:, i, :]
            processed_action = self.postprocessor(single_action)
            processed_actions.append(processed_action)

        action_tensor = torch.stack(processed_actions, dim=1).squeeze(0)

        # 转换为 TimedAction 列表
        return self._time_action_chunk(
            observation_t.get_timestamp(),
            list(action_tensor),
            observation_t.get_timestep()
        )

    def _time_action_chunk(self, t_0: float, action_chunk: list[torch.Tensor], i_0: int) -> list[TimedAction]:
        """将动作块转换为 TimedAction 列表"""
        return [
            TimedAction(
                timestamp=t_0 + i * self.config.environment_dt,
                timestep=i_0 + i,
                action=action
            )
            for i, action in enumerate(action_chunk)
        ]

    # ==================== gRPC 接口 ====================

    def Ready(self, request, context):
        """客户端连接就绪"""
        # 从 metadata 获取 client_id
        metadata = dict(context.invocation_metadata())
        client_id = metadata.get("client_id", "default")

        self.logger.info(f"客户端 {client_id} 连接就绪")

        # 重置客户端状态（清空 predicted_timesteps）
        self._reset_client_state(client_id)
        self._get_or_create_response_queue(client_id)

        return services_pb2.Empty()

    def SendPolicyInstructions(self, request, context):
        """接收策略配置"""
        metadata = dict(context.invocation_metadata())
        client_id = metadata.get("client_id", "default")

        if not self.running:
            self.logger.warning("服务器未运行，忽略策略配置")
            return services_pb2.Empty()

        policy_specs = pickle.loads(request.data)

        if not isinstance(policy_specs, RemotePolicyConfig):
            raise TypeError(f"策略配置类型错误: {type(policy_specs)}")

        if policy_specs.policy_type not in SUPPORTED_POLICIES:
            raise ValueError(f"不支持的策略类型: {policy_specs.policy_type}")

        self.logger.info(
            f"[C:{client_id}] 接收策略配置 | "
            f"类型: {policy_specs.policy_type} | "
            f"路径: {policy_specs.pretrained_name_or_path} | "
            f"动作数: {policy_specs.actions_per_chunk}"
        )

        # 使用锁保护模型加载，避免竞态条件
        with self.policy_load_lock:
            # 只在首次加载策略
            if self.policy is None:
                self.logger.info(f"[C:{client_id}] 开始加载模型...")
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
                self.logger.info(f"策略加载完成，耗时: {end - start:.2f}s")

                # 启动推理循环
                self._start_inference_loop()
            else:
                self.logger.info(f"[C:{client_id}] 策略已加载，跳过")

        return services_pb2.Empty()

    def SendObservations(self, request_iterator, context):
        """接收观测"""
        metadata = dict(context.invocation_metadata())
        client_id = metadata.get("client_id", "default")

        receive_time = time.time()
        received_bytes = receive_bytes_in_chunks(
            request_iterator, None, self.shutdown_event, self.logger
        )
        timed_observation = pickle.loads(received_bytes)

        self.logger.debug(
            f"[C:{client_id}] 收到观测 #{timed_observation.get_timestep()} | "
            f"must_go: {timed_observation.must_go}"
        )

        # 创建请求并放入队列
        request = InferenceRequest(client_id, timed_observation)
        self.request_queue.put(request)

        return services_pb2.Empty()

    def GetActions(self, request, context):
        """获取动作"""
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
        """停止服务器"""
        self.inference_running = False
        self.shutdown_event.set()
        self.logger.info("服务器停止中...")


def serve(cfg: PolicyServerConfig):
    """启动 PolicyServer V2"""
    logging.info(pformat(asdict(cfg)))

    policy_server = PolicyServerV2(cfg)

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    services_pb2_grpc.add_AsyncInferenceServicer_to_server(policy_server, server)
    server.add_insecure_port(f"{cfg.host}:{cfg.port}")

    policy_server.logger.info(f"PolicyServer V2 启动于 {cfg.host}:{cfg.port}")
    server.start()

    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        policy_server.stop()

    policy_server.logger.info("服务器已终止")


def main():
    """主函数"""
    import os
    import sys
    from pathlib import Path

    # 环境变量配置
    workspace = Path(__file__).parent
    hf_home = workspace / "hf_cache" / "hub"

    os.environ["HF_HOME"] = str(hf_home)
    os.environ["HF_HUB_CACHE"] = str(hf_home)
    os.environ["TRANSFORMERS_CACHE"] = str(hf_home)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    # 添加 lerobot 到路径
    code_dir = workspace / "lerobot"
    sys.path.insert(0, str(code_dir / "src"))

    print("=" * 60)
    print("启动异步推理 PolicyServer V2")
    print("支持多客户端并行推理")
    print("=" * 60)

    config = PolicyServerConfig(
        host="127.0.0.1",
        port=8080,
        fps=30,
        obs_queue_timeout=10,  # 增加超时时间，支持更多并发客户端
    )

    serve(config)


if __name__ == "__main__":
    main()
