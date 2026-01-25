#!/usr/bin/env python3
"""
异步推理评测脚本 V3 - 多任务版本

特点：
1. 支持多任务评估（如 libero_goal 的 10 个子任务）
2. 任务顺序执行，避免 MuJoCo 环境冲突
3. 每个任务内多个 EnvClient 并行运行 episodes
4. 共享同一个 PolicyServer
5. 输出格式与 lerobot_eval 对齐

用法：
python async_eval_v3.py --n_episodes=10 --n_clients=4 --device=cuda
"""

import argparse
import json
import os

# 抑制 gRPC fork 警告
os.environ.setdefault("GRPC_ENABLE_FORK_SUPPORT", "0")

import signal
import subprocess
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from queue import Queue
from tqdm import trange

import numpy as np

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
        else:
            pass

# 全局停止事件
_shutdown_event = threading.Event()


def signal_handler(signum, frame):
    """信号处理器"""
    _ = signum, frame  # noqa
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
    # 使用模块方式运行，确保相对导入正确工作
    # 同时传递当前环境变量，确保 PYTHONPATH 正确继承
    module_name = "lerobot.async_inference.async_policy_server_v2"

    print("=" * 60)
    print("启动 PolicyServer V2...")
    print(f"地址: {host}:{port}")
    print("=" * 60)

    server_process = subprocess.Popen(
        [sys.executable, "-m", module_name],
        env=os.environ.copy(),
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
    task_group: str,
    task_id: int,
    verbose: bool = False,
):
    """运行已初始化客户端的 episodes"""
    video_threads = []

    while not _shutdown_event.is_set():
        try:
            episode_idx = episode_queue.get_nowait()
        except:
            break

        if verbose:
            print(f"[{client_id}] 开始 Episode {episode_idx}")

        try:
            result = client.rollout(
                seeds=[episode_idx],
                return_observations=False,
                collect_frames=True,
            )
        except Exception as e:
            if _shutdown_event.is_set():
                if verbose:
                    print(f"[{client_id}] 收到停止信号，退出")
                break
            if verbose:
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
        if verbose:
            print(f"[{client_id}] Episode {episode_idx} 完成, 成功: {success}")

        # 保存视频,按任务区分文件名
        if "frames" in result and len(result["frames"]) > 0:
            video_path = output_dir / f"{task_group}_{task_id}" / f"eval_episode_{episode_idx}.mp4"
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


def run_single_task(
    task_group: str,
    task_id: int,
    env_cfg,
    model_path: str,
    server_address: str,
    n_episodes: int,
    n_clients: int,
    output_dir: Path,
    render_fps: int,
    device: str = "cuda",
    chunk_size_threshold: float = 0.2,
    verbose: bool = False,
):
    """
    运行单个任务的评估

    Args:
        task_group: 任务组名称 (如 "libero_goal")
        task_id: 任务ID (如 0-9)
        env_cfg: 环境配置对象
        model_path: 模型路径
        server_address: PolicyServer 地址
        n_episodes: 每个 task 的 episode 数量
        n_clients: 并行客户端数量
        output_dir: 输出目录
        render_fps: 视频帧率
        device: 设备
        chunk_size_threshold: 动作队列阈值

    Returns:
        TaskMetrics: 包含 sum_rewards, max_rewards, successes, video_paths
    """
    from .async_env_client_v2 import EnvClientV2, EnvClientConfigV2

    # 为每个客户端创建独立的环境（避免并发冲突）
    envs = []
    if verbose:
        print(f"为 {n_clients} 个客户端创建独立环境...")
    for i in range(n_clients):
        if _shutdown_event.is_set():
            break
        # 为当前 task_id 创建环境
        env_dict = make_env(env_cfg, n_envs=1)
        task_envs = list(env_dict.values())[0]
        env = list(task_envs.values())[0]
        envs.append(env)
        if verbose:
            print(f"  环境 {i} 创建完成")

    task_output_dir = output_dir / f"{task_group}_{task_id}"
    task_output_dir.mkdir(parents=True, exist_ok=True)

    # 创建任务队列
    episode_queue = Queue()
    for i in range(n_episodes):
        episode_queue.put(i)

    # 创建结果队列
    results_queue = Queue()

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"任务: {task_group}_{task_id}")
        print(f"{'=' * 60}")
        print(f"Episodes: {n_episodes}")
        print(f"Clients: {n_clients}")
        print(f"[Step 1] 初始化 client_0 并加载策略...")

    config_0 = EnvClientConfigV2(
        server_address=server_address,
        policy_type="smolvla",
        pretrained_name_or_path=model_path,
        client_id=f"{task_group}_{task_id}_client_0",
        device=device,
        task=task_group,
        actions_per_chunk=50,
        chunk_size_threshold=chunk_size_threshold,
        aggregate_fn_name="weighted_average",
        environment_dt=0.01,
    )

    client_0 = EnvClientV2(config_0, envs[0], shutdown_event=_shutdown_event)

    if not client_0.start():
        print(f"[{task_group}_{task_id}_client_0] 无法启动 EnvClient")
        # 关闭所有环境
        for e in envs:
            e.close()
        return {"sum_rewards": [], "max_rewards": [], "successes": [], "video_paths": []}

    print("✅ client_0 已启动，策略已加载")

    # Step 2: 串行初始化其余客户端
    if verbose:
        print(f"\n[Step 2] 串行初始化其余 {n_clients - 1} 个客户端...")

    clients = [client_0]
    for i in range(1, n_clients):
        if _shutdown_event.is_set():
            break
        client_id = f"{task_group}_{task_id}_client_{i}"
        if verbose:
            print(f"  初始化 {client_id}...")

        config = EnvClientConfigV2(
            server_address=server_address,
            policy_type="smolvla",
            pretrained_name_or_path=model_path,
            client_id=client_id,
            device=device,
            task=task_group,
            actions_per_chunk=50,
            chunk_size_threshold=chunk_size_threshold,
            aggregate_fn_name="weighted_average",
            environment_dt=0.01,
        )

        client = EnvClientV2(config, envs[i], shutdown_event=_shutdown_event)

        if not client.start():
            if verbose:
                print(f"  ❌ [{client_id}] 无法启动 EnvClient")
            continue

        clients.append(client)
        if verbose:
            print(f"  ✅ {client_id} 已启动")

    if verbose:
        print(f"\n✅ 所有 {len(clients)} 个客户端已初始化完成")

    # Step 3: 并行运行 episodes
    if verbose:
        print(f"\n[Step 3] 并行运行 episodes...")

    with ThreadPoolExecutor(max_workers=n_clients) as executor:
        futures = []

        for client in clients:
            future = executor.submit(
                run_client_episodes,
                client,
                client.client_id,
                episode_queue,
                results_queue,
                output_dir,
                render_fps,
                task_group,
                task_id,
                verbose,
            )
            futures.append(future)

        for future in as_completed(futures):
            if _shutdown_event.is_set():
                break
            try:
                future.result()
            except Exception as e:
                print(f"客户端异常: {e}")
                import traceback
                traceback.print_exc()

    # 收集结果
    sum_rewards = []
    max_rewards = []
    successes = []
    video_paths = []

    while not results_queue.empty():
        info = results_queue.get()
        sum_rewards.append(info["sum_reward"])
        max_rewards.append(info["max_reward"])
        successes.append(info["success"])

        video_file = output_dir / f"{task_group}_{task_id}" / f"eval_episode_{info['episode_ix']}.mp4"
        if video_file.exists():
            video_paths.append(str(video_file))

    # 关闭所有环境
    for e in envs:
        e.close()

    return {
        "sum_rewards": sum_rewards,
        "max_rewards": max_rewards,
        "successes": successes,
        "video_paths": video_paths,
    }


def run_async_eval_v3(
    model_path: str,
    server_address: str = "127.0.0.1:8080",
    n_episodes: int = 10,
    n_clients: int = 4,
    device: str = "cuda",
    task: str = "libero_goal",
    chunk_size_threshold: float = 0.2,
    verbose: bool = False,
):
    """
    运行多任务异步推理评测

    Args:
        model_path: 模型路径
        server_address: PolicyServer 地址
        n_episodes: 每个任务的 episode 数量
        n_clients: 并行客户端数量
        device: 设备
        task: 任务名称
        chunk_size_threshold: 动作队列阈值
    """
    print("=" * 60)
    print("多任务异步推理评测 V3")
    print(f"任务组: {task}")
    print(f"每个任务 Episodes: {n_episodes}")
    print(f"并行客户端数量: {n_clients}")
    print("=" * 60)

    # 创建环境配置
    print("\n创建环境配置...")
    env_cfg = make_env_config("libero", task=task)

    # 创建一个示例环境获取任务列表和帧率
    all_envs = make_env(env_cfg, n_envs=1)
    task_group = list(all_envs.keys())[0]  # 如 "libero_goal"
    task_ids = sorted(list(all_envs[task_group].keys()))
    n_tasks = len(task_ids)

    print(f"发现 {n_tasks} 个任务: {task_ids}")
    print(f"每个任务 {n_episodes} 个 episodes = 共 {n_tasks * n_episodes} 个 episodes")

    # 获取渲染帧率
    render_fps = all_envs[task_group][task_ids[0]].unwrapped.metadata.get("render_fps", 30)
    print(f"视频帧率: {render_fps} fps")

    # 关闭示例环境（不再需要）
    for task_id in task_ids:
        all_envs[task_group][task_id].close()

    # 创建输出目录
    workspace = Path(os.getenv("WORKSPACE") or Path(__file__).parent.parent.parent)
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    output_dir = workspace / "outputs" / "eval" / f"async_v3_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 任务结果累积器
    overall: dict[str, list] = defaultdict(list)
    group_acc: dict[int, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    per_task_infos = []

    # 累积统计信息用于显示 accuracy
    total_successes = 0
    total_episodes = 0

    # 从策略加载完成后开始计时
    start_time = time.time()

    # 顺序执行每个任务（避免 MuJoCo 环境冲突），使用 tqdm 显示进度
    print(f"\n{'=' * 60}")
    print(f"任务: {task}")
    print(f"{'=' * 60}")
    task_progbar = trange(n_tasks, desc="总任务进度", unit="task", disable=verbose)
    for i, task_id in enumerate(task_ids):
        if _shutdown_event.is_set():
            task_progbar.close()
            print("\n收到停止信号，停止评估")
            break

        # 明确的 task 切换说明
        print(f"\n{'=' * 40}")
        print(f"开始任务: {task_group}_{task_id}")
        print(f"{'=' * 40}")
   
        task_progbar.set_description(f"总任务进度")
        task_progbar.set_postfix_str(f"task: {task_group}_{task_id}")
        task_progbar.set_postfix_str(f"task: {task_group}_{task_id}")
  
        try:
            # 运行当前任务（内部会为每个客户端创建独立环境）
            task_metrics = run_single_task(
                task_group=task_group,
                task_id=task_id,
                env_cfg=env_cfg,  # 传入配置，内部创建独立环境
                model_path=model_path,
                server_address=server_address,
                n_episodes=n_episodes,
                n_clients=n_clients,
                output_dir=output_dir,
                render_fps=render_fps,
                device=device,
                chunk_size_threshold=chunk_size_threshold,
                verbose=verbose,  # 控制是否显示详细日志
            )

            # 累积结果
            overall["sum_rewards"].extend(task_metrics["sum_rewards"])
            overall["max_rewards"].extend(task_metrics["max_rewards"])
            overall["successes"].extend(task_metrics["successes"])
            overall["video_paths"].extend(task_metrics["video_paths"])

            group_acc[task_id]["sum_rewards"] = task_metrics["sum_rewards"]
            group_acc[task_id]["max_rewards"] = task_metrics["max_rewards"]
            group_acc[task_id]["successes"] = task_metrics["successes"]
            group_acc[task_id]["video_paths"] = task_metrics["video_paths"]

            # 保存单任务信息
            per_task_infos.append({
                "task_group": task_group,
                "task_id": task_id,
                "metrics": task_metrics,
            })

            # 打印当前任务结果（只在 verbose 模式下显示）
            if verbose and task_metrics["successes"]:
                success_rate = sum(task_metrics["successes"]) / len(task_metrics["successes"]) * 100
                avg_sum = np.mean(task_metrics["sum_rewards"])
                avg_max = np.mean(task_metrics["max_rewards"])
                print(f"\n任务 {task_group}_{task_id} 结果:")
                print(f"  成功率: {success_rate:.1f}%")
                print(f"  平均累计奖励: {avg_sum:.2f}")
                print(f"  平均最大奖励: {avg_max:.2f}")

        except Exception as e:
            print(f"\n任务 {task_group}_{task_id} 执行失败: {e}")
            import traceback
            traceback.print_exc()
            continue

        # 更新总任务进度条
        if task_metrics["successes"]:
            total_successes += sum(task_metrics["successes"])
            total_episodes += len(task_metrics["successes"])

        if total_episodes > 0:
            accuracy = total_successes / total_episodes * 100
            task_progbar.set_postfix_str(f"task: {task_group}_{task_id} | accuracy: {accuracy:.1f}%")
        
        task_progbar.update(1)

    total_time = time.time() - start_time

    # 计算汇总结果
    print("\n" + "=" * 60)
    print("整体评测结果汇总")
    print("=" * 60)

    def _agg_from_list(xs):
        if not xs:
            return float("nan")
        arr = np.array(xs, dtype=float)
        return float(np.nanmean(arr))

    # 计算每个任务的聚合指标
    groups_aggregated = {}
    for task_id, metrics in group_acc.items():
        if metrics["successes"]:
            groups_aggregated[task_id] = {
                "avg_sum_reward": _agg_from_list(metrics["sum_rewards"]),
                "avg_max_reward": _agg_from_list(metrics["max_rewards"]),
                "pc_success": _agg_from_list(metrics["successes"]) * 100,
                "n_episodes": len(metrics["successes"]),
                "video_paths": metrics["video_paths"],
            }

    # 计算整体聚合指标
    overall_agg = {
        "avg_sum_reward": _agg_from_list(overall["sum_rewards"]),
        "avg_max_reward": _agg_from_list(overall["max_rewards"]),
        "pc_success": _agg_from_list(overall["successes"]) * 100 if overall["successes"] else float("nan"),
        "n_episodes": len(overall["sum_rewards"]),
        "eval_s": total_time,
        "eval_ep_s": total_time / max(1, len(overall["sum_rewards"])),
        "video_paths": overall["video_paths"],
    }

    if verbose:
        print(f"总 Episodes: {overall_agg['n_episodes']}")
        print(f"平均成功率: {overall_agg['pc_success']:.1f}%")
        print(f"平均累计奖励: {overall_agg['avg_sum_reward']:.2f}")
        print(f"平均最大奖励: {overall_agg['avg_max_reward']:.2f}")
        print(f"总耗时: {overall_agg['eval_s']:.2f}s")
        print(f"平均每 Episode: {overall_agg['eval_ep_s']:.2f}s")

        # 打印每个任务的结果
        print(f"\n{'=' * 60}")
        print("各任务详细结果")
        print(f"{'=' * 60}")
        print(f"{'Task':<20} {'Episodes':<10} {'Success %':<12} {'Avg Reward':<12}")
        print(f"{'-' * 60}")
        for task_id in sorted(group_acc.keys()):
            metrics = group_acc[task_id]
            if metrics["successes"]:
                success_rate = sum(metrics["successes"]) / len(metrics["successes"]) * 100
                avg_reward = np.mean(metrics["sum_rewards"])
                print(f"{task_group}_{task_id:<12} {len(metrics['successes']):<10} {success_rate:<12.1f} {avg_reward:<12.2f}")

    # 保存结果（与 lerobot_eval 格式对齐）
    results_json = {
        "per_task": per_task_infos,
        "per_group": {task_group: groups_aggregated},
        "overall": overall_agg,
    }

    result_file = output_dir / "results.json"
    with open(result_file, "w") as f:
        json.dump(results_json, f, indent=2)

    print(f"\n结果已保存: {result_file}")

    print("\n评测完成！")


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="异步推理评测脚本 V3 - 多任务版本",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # 评测参数
    parser.add_argument(
        "--n_episodes", type=int, default=10,
        help="每个任务的评测 episode 数量"
    )
    parser.add_argument(
        "--n_clients", type=int, default=4,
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
        "--chunk_size_threshold", type=float, default=0.2,
        help="动作队列阈值"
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
    parser.add_argument(
        "--verbose", action="store_true", default=False,
        help="是否显示 [CLIENT][SERVER] 详细日志（默认只显示进度）"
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
    current_dir = Path(__file__).parent.parent.parent
    hf_home = os.getenv("HF_HOME") or str(current_dir / "hf_cache" / "hub")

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

    # 设置日志显示控制（默认关闭详细日志）
    if not args.verbose:
        os.environ["DISABLE_CLIENT_LOGS"] = "true"
        os.environ["DISABLE_SERVER_LOGS"] = "true"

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
        run_async_eval_v3(
            model_path=model_path,
            server_address=server_address,
            n_episodes=args.n_episodes,
            n_clients=args.n_clients,
            device=args.device,
            task=args.task,
            chunk_size_threshold=args.chunk_size_threshold,
            verbose=args.verbose,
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
