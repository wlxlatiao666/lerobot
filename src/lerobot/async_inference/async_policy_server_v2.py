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
        log_session_dir = os.environ.get("LOG_SESSION_DIR")
        if log_session_dir:
            log_dir = Path(log_session_dir)
        else:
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

        # 终端处理器（根据环境变量控制是否显示）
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
        self.max_batch_size = 50  # 最大批量大小（显存充足时可增加）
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
        """处理批量请求（真正的批量推理）"""
        if not batch:
            return

        start_time = time.perf_counter()
        self.logger.info(f"处理批量请求: {len(batch)} 个")

        # 过滤有效请求
        valid_requests = []
        for request in batch:
            client_id = request.client_id
            observation_t = request.observation
            client_state = self._get_or_create_client_state(client_id)

            # 检查请求是否在重置之前（旧请求，应该丢弃）
            reset_timestamp = client_state.get("reset_timestamp", 0)
            if request.timestamp < reset_timestamp:
                self.logger.info(f"[C:{client_id}] 丢弃旧请求 obs#{observation_t.get_timestep()} (在 reset 之前)")
                continue

            # 检查是否需要跳过（避免重复推理同一个 timestep）
            if observation_t.get_timestep() in client_state["predicted_timesteps"]:
                self.logger.info(f"[C:{client_id}] 跳过观测 #{observation_t.get_timestep()} - 已预测")
                continue

            # 记录已预测的 timestep
            client_state["predicted_timesteps"].add(observation_t.get_timestep())
            valid_requests.append(request)

        if not valid_requests:
            self.logger.info("批量请求中没有有效请求")
            return

        # 批量推理
        try:
            action_chunks = self._predict_action_chunks_batch(valid_requests)

            # 验证返回的结果数量与请求数量一致
            if len(action_chunks) != len(valid_requests):
                self.logger.error(
                    f"返回的动作数量 ({len(action_chunks)}) 与请求数量 ({len(valid_requests)}) 不一致！"
                )
                raise ValueError(f"Action chunks count mismatch")

            # 分发结果到各个客户端
            for idx, (request, action_chunk) in enumerate(zip(valid_requests, action_chunks)):
                client_id = request.client_id
                observation_t = request.observation

                # 更新客户端状态
                client_state = self._get_or_create_client_state(client_id)
                client_state["last_processed_obs"] = observation_t

                # 将结果放入响应队列
                response_queue = self._get_or_create_response_queue(client_id)
                response_queue.put(action_chunk)

                self.logger.info(
                    f"[C:{client_id}] 观测 #{observation_t.get_timestep()} 推理完成 | "
                    f"动作数: {len(action_chunk)} | 批量索引: {idx}/{len(valid_requests)}"
                )

        except Exception as e:
            self.logger.error(f"批量推理失败: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
            # 回滚：移除已记录的 predicted_timesteps，允许重新处理
            for request in valid_requests:
                client_id = request.client_id
                observation_t = request.observation
                client_state = self._get_or_create_client_state(client_id)
                client_state["predicted_timesteps"].discard(observation_t.get_timestep())
            self.logger.info(f"已回滚 {len(valid_requests)} 个请求的 predicted_timesteps")

        elapsed = time.perf_counter() - start_time
        self.logger.info(f"批量处理完成: {len(valid_requests)} 个请求, 耗时 {elapsed*1000:.2f}ms")

    def _predict_action_chunks_batch(self, requests: list[InferenceRequest]) -> list[list[TimedAction]]:
        """批量预测动作块（真正的批量推理）"""
        if not requests:
            return []

        # 准备批量观测
        batch_observations = []
        for request in requests:
            observation_t = request.observation
            observation = raw_observation_to_observation(
                observation_t.get_observation(),
                self.lerobot_features,
                self.policy_image_features,
            )
            batch_observations.append(observation)

        # 合并观测成一个 batch
        batched_obs = self._stack_observations(batch_observations)

        # 预处理
        batched_obs = self.preprocessor(batched_obs)

        # 批量推理
        with torch.inference_mode():
            chunk = self.policy.predict_action_chunk(batched_obs)

        if chunk.ndim != 3:
            chunk = chunk.unsqueeze(0)
        chunk = chunk[:, :self.actions_per_chunk, :]

        # 后处理每个样本的动作
        batch_size, chunk_size, action_dim = chunk.shape

        # 验证 batch size 与请求数量一致
        if batch_size != len(requests):
            self.logger.error(
                f"批量推理输出 batch_size ({batch_size}) 与请求数量 ({len(requests)}) 不一致！"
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

            # 转换为 TimedAction 列表
            request = requests[batch_idx]
            observation_t = request.observation
            timed_actions = self._time_action_chunk(
                observation_t.get_timestamp(),
                list(action_tensor),
                observation_t.get_timestep()
            )
            all_action_chunks.append(timed_actions)

            # 添加调试日志，确认客户端对应关系
            self.logger.debug(
                f"批量推理 [{batch_idx}]: client={request.client_id}, "
                f"timestep={observation_t.get_timestep()}, actions={len(timed_actions)}"
            )

        return all_action_chunks

    def _stack_observations(self, observations: list[dict]) -> dict:
        """将多个观测堆叠成一个 batch"""
        if not observations:
            return {}

        batch_size = len(observations)
        # 获取所有的 keys
        keys = observations[0].keys()
        batched = {}

        for key in keys:
            values = [obs[key] for obs in observations]

            # 处理 tensor 类型
            if isinstance(values[0], torch.Tensor):
                # 如果 tensor 已经有 batch 维度（第一维是 1），先 squeeze 再 stack
                if values[0].ndim > 0 and values[0].shape[0] == 1:
                    # Squeeze batch dimension and stack
                    squeezed_values = [v.squeeze(0) for v in values]
                    batched[key] = torch.stack(squeezed_values, dim=0)
                else:
                    # 直接 stack
                    batched[key] = torch.stack(values, dim=0)
            elif isinstance(values[0], str):
                # 对于字符串类型（如任务描述）
                # 特殊处理 'task' 字段：必须为每个样本复制，以便 tokenizer 生成正确的 batch size
                if key == "task":
                    # 保持列表形式，每个样本一个副本
                    batched[key] = values
                elif all(v == values[0] for v in values):
                    # 其他字符串字段：所有值相同时保留单个值
                    batched[key] = values[0]
                else:
                    # 值不同，保持列表形式
                    batched[key] = values
            elif isinstance(values[0], list):
                # 对于列表类型（如 task）
                # 特殊处理 'task' 字段：展平并连接所有任务字符串
                if key == "task":
                    # values 是 [["task1"], ["task2"], ...] 的形式
                    # 需要展平为 ["task1", "task2", ...] 以便 tokenizer 正确处理
                    flattened_tasks = []
                    for task_list in values:
                        if isinstance(task_list, list):
                            flattened_tasks.extend(task_list)
                        else:
                            flattened_tasks.append(task_list)
                    batched[key] = flattened_tasks
                    self.logger.debug(f"展平 task 字段: {len(values)} 个观测 -> {len(flattened_tasks)} 个任务字符串")
                elif all(v == values[0] for v in values):
                    # 其他列表字段：所有值相同时保留单个值
                    batched[key] = values[0]
                else:
                    # 值不同，保持列表形式
                    batched[key] = values
            elif values[0] is None:
                # 对于 None 类型（如 action），保留第一个值
                batched[key] = values[0]
            elif isinstance(values[0], (int, float, bool)):
                # 对于数值/布尔类型，保持列表形式或取第一个值
                if all(v == values[0] for v in values):
                    batched[key] = values[0]
                else:
                    batched[key] = values
            elif isinstance(values[0], dict):
                # 对于字典类型（如 info），保持列表形式
                batched[key] = values
            else:
                # 对于其他类型，保持列表形式并记录警告
                self.logger.warning(f"未知类型的键: {key}, 类型: {type(values[0])}, 保持列表形式")
                batched[key] = values

        return batched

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
    
     # 添加 lerobot 到路径
    lerobot_src = str(current_dir / "lerobot" / "src")
    if lerobot_src not in sys.path:
        sys.path.insert(0, lerobot_src)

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