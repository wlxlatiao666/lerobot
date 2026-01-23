#!/usr/bin/env python3
"""
异步推理评测脚本 V2
支持多环境并行推理

特点：
1. 多个 EnvClient 并行运行
2. 共享同一个 PolicyServer
3. 每个环境独立执行 episodes
4. 动态任务分配
5. 支持命令行参数配置

用法：
python async_eval_v2.py --n_episodes=10 --n_clients=2 --device=cuda
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from queue import Queue

import numpy as np
import torch

from lerobot.envs.factory import make_env, make_env_config
from lerobot.utils.io_utils import write_video

import subprocess
import sys
import importlib.util

def check_and_install_dependencies():
    # 定义依赖项：(包名, 导入名, 版本要求)
    dependencies = [
        ("grpcio==1.73.1", "grpc"),
        ("protobuf>=6.31.1,<6.32.0", "google.protobuf"),
        ("matplotlib>=3.10.3", "matplotlib")
    ]

    for pkg_spec, import_name in dependencies:
        # 检查模块是否已安装
        spec = importlib.util.find_spec(import_name)
        if spec is None:
            print(f"检测到缺少依赖: {import_name}，正在尝试安装 {pkg_spec}...")
            try:
                # 执行 pip install
                subprocess.check_call([sys.executable, "-m", "pip", "install", pkg_spec])
                print(f"✅ {pkg_spec} 安装成功。")
            except subprocess.CalledProcessError as e:
                print(f"❌ 安装 {pkg_spec} 失败。请手动检查网络或权限。")
                # 如果是关键依赖安装失败，可以选择退出程序
                # sys.exit(1)
        else:
            # 如果模块已存在，脚本会继续（此处不校验具体版本，因为 importlib 校验版本较复杂，
            # 建议由 pip 的冲突解决机制在安装时统一处理）
            pass

# 全局停止事件
_shutdown_event = threading.Event()


def signal_handler(signum, frame):
    """信号处理器"""
    print("\n收到中断信号 (Ctrl+C)，正在停止所有客户端...")
    _shutdown_event.set()


def find_model_path(hf_home: str) -> str:
    """定位模型快照路径"""
    snapshots_dir = Path(hf_home) / "models--HuggingFaceVLA--smolvla_libero" / "snapshots"

    if not snapshots_dir.exists():
        raise FileNotFoundError(f"模型目录不存在: {snapshots_dir}")

    snapshot_dirs = [d for d in snapshots_dir.iterdir() if d.is_dir()]
    if not snapshot_dirs:
        raise FileNotFoundError(f"未找到模型快照: {snapshots_dir}")

    model_path = snapshot_dirs[0]
    print(f"模型路径: {model_path}")
    return str(model_path)


def start_policy_server_v2(host: str = "127.0.0.1", port: int = 8080):
    """启动 PolicyServer V2"""
    server_script = Path(__file__).parent / "async_policy_server_v2.py"

    print("=" * 60)
    print("启动 PolicyServer V2...")
    print(f"地址: {host}:{port}")
    print("=" * 60)

    # PolicyServer 现在使用自己的日志系统，不需要重定向 stdout
    server_process = subprocess.Popen(
        [sys.executable, str(server_script)],
    )

    print("等待服务器启动...")
    time.sleep(3)

    if server_process.poll() is not None:
        print("服务器启动失败")
        return None

    print("PolicyServer V2 已启动")
    print("日志位置: log/policy_server_v2_*.log 和 log/client_*.log")
    return server_process


def run_client_episodes(
    client,
    client_id: str,
    episode_queue: Queue,
    results_queue: Queue,
    output_dir: Path,
    render_fps: int,
):
    """运行已初始化客户端的 episodes"""
    video_threads = []

    while not _shutdown_event.is_set():
        try:
            episode_idx = episode_queue.get_nowait()
        except:
            break

        print(f"[{client_id}] 开始 Episode {episode_idx}")

        try:
            result = client.rollout(
                seeds=[episode_idx],
                return_observations=False,
                collect_frames=True,
            )
        except Exception as e:
            if _shutdown_event.is_set():
                print(f"[{client_id}] 收到停止信号，退出")
                break
            print(f"[{client_id}] Episode {episode_idx} 失败: {e}")
            continue

        # 检查是否被中断
        if _shutdown_event.is_set():
            break

        # 计算结果
        success = False
        sum_reward = 0.0
        max_reward = 0.0

        if len(result["success"]) > 0:
            success = result["success"].any(dim=0).float().mean().item() > 0

        if len(result["reward"]) > 0:
            sum_reward = result["reward"].sum().item()
            max_reward = result["reward"].max().item()

        episode_info = {
            "episode_ix": episode_idx,
            "client_id": client_id,
            "sum_reward": float(sum_reward),
            "max_reward": float(max_reward),
            "success": bool(success),
            "seed": episode_idx,
        }

        results_queue.put(episode_info)
        print(f"[{client_id}] Episode {episode_idx} 完成, 成功: {success}")

        # 保存视频
        if "frames" in result and len(result["frames"]) > 0:
            videos_dir = output_dir / "videos"
            videos_dir.mkdir(parents=True, exist_ok=True)
            video_path = videos_dir / f"eval_episode_{episode_idx}_{client_id}.mp4"

            frames = result["frames"]
            thread = threading.Thread(
                target=write_video,
                args=(str(video_path), frames, render_fps),
            )
            thread.start()
            video_threads.append(thread)

    # 等待视频保存完成
    for thread in video_threads:
        thread.join()

    client.stop()
    print(f"[{client_id}] 客户端已停止")


def run_single_client(
    client_id: str,
    env,
    model_path: str,
    server_address: str,
    episode_queue: Queue,
    results_queue: Queue,
    output_dir: Path,
    render_fps: int,
    device: str = "cuda",
):
    """运行单个客户端"""
    from .async_env_client_v2 import EnvClientV2, EnvClientConfigV2

    config = EnvClientConfigV2(
        server_address=server_address,
        policy_type="smolvla",
        pretrained_name_or_path=model_path,
        client_id=client_id,
        device=device,
        task="libero_goal",
        actions_per_chunk=50,
        chunk_size_threshold=0.2,
        aggregate_fn_name="weighted_average",
        environment_dt=0.01,
    )

    client = EnvClientV2(config, env, shutdown_event=_shutdown_event)

    if not client.start():
        print(f"[{client_id}] 无法启动 EnvClient")
        return

    video_threads = []

    while not _shutdown_event.is_set():
        try:
            episode_idx = episode_queue.get_nowait()
        except:
            break

        print(f"[{client_id}] 开始 Episode {episode_idx}")

        try:
            result = client.rollout(
                seeds=[episode_idx],
                return_observations=False,
                collect_frames=True,
            )
        except Exception as e:
            if _shutdown_event.is_set():
                print(f"[{client_id}] 收到停止信号，退出")
                break
            print(f"[{client_id}] Episode {episode_idx} 失败: {e}")
            continue

        # 检查是否被中断
        if _shutdown_event.is_set():
            break

        # 计算结果
        success = False
        sum_reward = 0.0
        max_reward = 0.0

        if len(result["success"]) > 0:
            success = result["success"].any(dim=0).float().mean().item() > 0

        if len(result["reward"]) > 0:
            sum_reward = result["reward"].sum().item()
            max_reward = result["reward"].max().item()

        episode_info = {
            "episode_ix": episode_idx,
            "client_id": client_id,
            "sum_reward": float(sum_reward),
            "max_reward": float(max_reward),
            "success": bool(success),
            "seed": episode_idx,
        }

        results_queue.put(episode_info)
        print(f"[{client_id}] Episode {episode_idx} 完成, 成功: {success}")

        # 保存视频
        if "frames" in result and len(result["frames"]) > 0:
            videos_dir = output_dir / "videos"
            videos_dir.mkdir(parents=True, exist_ok=True)
            video_path = videos_dir / f"eval_episode_{episode_idx}_{client_id}.mp4"

            frames = result["frames"]
            thread = threading.Thread(
                target=write_video,
                args=(str(video_path), frames, render_fps),
            )
            thread.start()
            video_threads.append(thread)

    # 等待视频保存完成
    for thread in video_threads:
        thread.join()

    client.stop()
    print(f"[{client_id}] 客户端已停止")


def run_async_eval_v2(
    model_path: str,
    server_address: str = "127.0.0.1:8080",
    n_episodes: int = 10,
    n_clients: int = 2,
    device: str = "cuda",
    task: str = "libero_goal",
    chunk_size_threshold: float = 0.5
):
    """
    运行多客户端异步推理评测

    Args:
        model_path: 模型路径
        server_address: PolicyServer 地址
        n_episodes: 评测 episode 数量
        n_clients: 并行客户端数量
        device: 设备
        task: 任务名称
    """
    print("=" * 60)
    print("开始多客户端异步推理评测")
    print(f"客户端数量: {n_clients}")
    print(f"Episode 数量: {n_episodes}")
    print(f"任务: {task}")
    print("=" * 60)

    # 创建环境（每个客户端一个）
    print("创建 libero 环境...")
    env_cfg = make_env_config("libero", task=task)

    envs = []
    for i in range(n_clients):
        if _shutdown_event.is_set():
            break
        env_dict = make_env(env_cfg, n_envs=1)
        task_envs = list(env_dict.values())[0]
        env = list(task_envs.values())[0]
        envs.append(env)
        print(f"环境 {i} 创建完成")

    if _shutdown_event.is_set():
        print("收到停止信号，退出")
        for env in envs:
            env.close()
        return

    # 获取渲染帧率
    render_fps = envs[0].unwrapped.metadata.get("render_fps", 30)
    print(f"视频帧率: {render_fps} fps")

    # 创建输出目录    
    workspace = Path(os.getenv("WORKSPACE") or Path(__file__).parent)
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    output_dir = workspace / "outputs" / "eval" / f"async_v2_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建任务队列
    episode_queue = Queue()
    for i in range(n_episodes):
        episode_queue.put(i)

    # 创建结果队列
    results_queue = Queue()

    # 先初始化 client_0 以触发策略加载
    print(f"\n初始化 client_0 并加载策略...")
    from .async_env_client_v2 import EnvClientV2, EnvClientConfigV2

    config_0 = EnvClientConfigV2(
        server_address=server_address,
        policy_type="smolvla",
        pretrained_name_or_path=model_path,
        client_id="client_0",
        device=device,
        task=task,
        actions_per_chunk=50,
        chunk_size_threshold=chunk_size_threshold,
        aggregate_fn_name="weighted_average",
        environment_dt=0.01,
    )

    client_0 = EnvClientV2(config_0, envs[0], shutdown_event=_shutdown_event)
    if not client_0.start():
        print("[client_0] 无法启动 EnvClient")
        _shutdown_event.set()
        for env in envs:
            env.close()
        return

    print("client_0 已启动，策略已加载")
    print(f"\n启动其余 {n_clients - 1} 个客户端...")

    # 与 lerobot_eval 对齐：从策略加载完成后开始计时
    # 不包括服务器启动、环境创建、策略加载等准备时间
    start_time = time.time()

    # 启动其余客户端
    with ThreadPoolExecutor(max_workers=n_clients) as executor:
        futures = []

        # client_0 已经启动，直接运行其任务
        future_0 = executor.submit(
            run_client_episodes,
            client_0,
            "client_0",
            episode_queue,
            results_queue,
            output_dir,
            render_fps,
        )
        futures.append(future_0)

        # 启动其余客户端
        for i in range(1, n_clients):
            if _shutdown_event.is_set():
                break
            client_id = f"client_{i}"
            future = executor.submit(
                run_single_client,
                client_id,
                envs[i],
                model_path,
                server_address,
                episode_queue,
                results_queue,
                output_dir,
                render_fps,
                device,
            )
            futures.append(future)

        # 等待所有客户端完成
        for future in as_completed(futures):
            if _shutdown_event.is_set():
                break
            try:
                future.result()
            except Exception as e:
                print(f"客户端异常: {e}")
                import traceback
                traceback.print_exc()

    total_time = time.time() - start_time

    # 收集结果
    per_episode_info = []
    while not results_queue.empty():
        per_episode_info.append(results_queue.get())

    # 按 episode_ix 排序
    per_episode_info.sort(key=lambda x: x["episode_ix"])

    # 汇总结果
    print("\n" + "=" * 60)
    print("评测结果汇总")
    print("=" * 60)

    successes = [info["success"] for info in per_episode_info]
    sum_rewards = [info["sum_reward"] for info in per_episode_info]
    max_rewards = [info["max_reward"] for info in per_episode_info]

    avg_success_rate = np.mean(successes) if successes else 0.0
    avg_sum_reward = np.mean(sum_rewards) if sum_rewards else 0.0
    avg_max_reward = np.mean(max_rewards) if max_rewards else 0.0

    print(f"总 Episodes: {len(per_episode_info)}")
    print(f"成功 Episodes: {sum(successes)}")
    print(f"平均成功率: {avg_success_rate:.2%}")
    print(f"平均累计奖励: {avg_sum_reward:.2f}")
    print(f"平均最大奖励: {avg_max_reward:.2f}")
    print(f"总耗时 (eval_s): {total_time:.2f}s")
    print(f"平均每 Episode (eval_ep_s): {total_time / max(len(per_episode_info), 1):.2f}s")

    # 保存结果（与 lerobot_eval 格式对齐）
    results_json = {
        "per_episode": per_episode_info,
        "aggregated": {
            "avg_sum_reward": float(avg_sum_reward),
            "avg_max_reward": float(avg_max_reward),
            "pc_success": float(avg_success_rate * 100),
            "eval_s": float(total_time),  # 与 lerobot_eval 对齐
            "eval_ep_s": float(total_time / max(len(per_episode_info), 1)),  # 与 lerobot_eval 对齐
            "n_clients": n_clients,
            "n_episodes": len(per_episode_info),
        }
    }

    result_file = output_dir / "results.json"
    with open(result_file, "w") as f:
        json.dump(results_json, f, indent=2)

    print(f"结果已保存: {result_file}")

    # 关闭环境
    for env in envs:
        env.close()

    print("\n评测完成！")


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="异步推理评测脚本 V2",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # 评测参数
    parser.add_argument(
        "--n_episodes", type=int, default=10,
        help="评测 episode 数量"
    )
    parser.add_argument(
        "--n_clients", type=int, default=2,
        help="并行客户端数量"
    )

    # 策略参数
    parser.add_argument(
        "--policy.path", dest="policy_path", type=str, default=None,
        help="模型路径（如不指定则自动查找）"
    )
    parser.add_argument(
        "--policy.device", dest="device", type=str, default="cuda",
        help="设备 (cuda/cpu)"
    )
    parser.add_argument(
        "--chunk_size_threshold", type=float, default=0.5,
        help="设备 (cuda/cpu)"
    )
    
    # 环境参数
    parser.add_argument(
        "--env.task", dest="task", type=str, default="libero_goal",
        help="任务名称"
    )

    # 服务器参数
    parser.add_argument(
        "--server.host", dest="server_host", type=str, default="127.0.0.1",
        help="PolicyServer 主机地址"
    )
    parser.add_argument(
        "--server.port", dest="server_port", type=int, default=8080,
        help="PolicyServer 端口"
    )

    return parser.parse_args()


def main():
    """主函数"""
    check_and_install_dependencies()
    # 注册信号处理器
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # 解析参数
    args = parse_args()

    # 设置环境变量
    # 环境变量配置
    current_dir = Path(__file__).parent
    hf_home = os.getenv("HF_HOME") or str(current_dir / "hf_cache" / "hub")
    
    # 环境变量配置-default
    env_defaults = {
        "HF_HOME": hf_home,
        "HF_HUB_CACHE": hf_home,
        "TRANSFORMERS_CACHE": hf_home,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "MUJOCO_GL": "egl",
        "PYOPENGL_PLATFORM": "egl",
        "CUDA_VISIBLE_DEVICES": "0"
    }
    os.environ.update({
        k: os.getenv(k) or v for k, v in env_defaults.items()
    })

    # 获取模型路径
    if args.policy_path:
        model_path = args.policy_path
    else:
        model_path = find_model_path(str(hf_home))

    server_address = f"{args.server_host}:{args.server_port}"

    # 启动 PolicyServer V2
    server_process = start_policy_server_v2(args.server_host, args.server_port)
    if server_process is None:
        print("无法启动 PolicyServer，退出")
        return

    try:
        run_async_eval_v2(
            model_path=model_path,
            server_address=server_address,
            n_episodes=args.n_episodes,
            n_clients=args.n_clients,
            device=args.device,
            task=args.task,
            chunk_size_threshold=args.chunk_size_threshold,
        )

    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，正在清理...")
        _shutdown_event.set()

    except Exception as e:
        print(f"\n评测失败: {e}")
        import traceback
        traceback.print_exc()

    finally:
        # 确保停止事件被设置
        _shutdown_event.set()

        if server_process:
            print("\n关闭 PolicyServer...")
            server_process.terminate()
            try:
                server_process.wait(timeout=5)
                print("PolicyServer 已关闭")
            except subprocess.TimeoutExpired:
                print("PolicyServer 未响应，强制终止...")
                server_process.kill()
                server_process.wait()
                print("PolicyServer 已强制终止")


if __name__ == "__main__":
    main()
