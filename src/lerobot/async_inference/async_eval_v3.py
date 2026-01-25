#!/usr/bin/env python3
"""
Async Inference Evaluation Script V3 - Multi-Task Version

Features:
1. Support multi-task evaluation (e.g., 10 subtasks of libero_goal)
2. Sequential task execution to avoid MuJoCo environment conflicts
3. Multiple EnvClients run episodes in parallel within each task
4. Shared PolicyServer instance
5. Output format aligned with lerobot_eval

Usage:
python async_eval_v3.py --n_episodes=10 --n_clients=4 --device=cuda
"""

import argparse
import json
import os

# Suppress gRPC fork warning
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
    dependencies = [
        ("grpcio==1.73.1", "grpc"),
        ("protobuf>=6.31.1,<6.32.0", "google.protobuf"),
        ("matplotlib>=3.10.3", "matplotlib")
    ]

    for pkg_spec, import_name in dependencies:
        spec = importlib.util.find_spec(import_name)
        if spec is None:
            print(f"Missing dependency detected: {import_name}, attempting to install {pkg_spec}...")
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install", pkg_spec])
                print(f"✅ {pkg_spec} installed successfully.")
            except subprocess.CalledProcessError as e:
                print(f"❌ Failed to install {pkg_spec}. Please check network or permissions manually.")
        else:
            pass

# Global shutdown event
_shutdown_event = threading.Event()

def signal_handler(signum, frame):
    """Signal handler"""
    _ = signum, frame  # noqa
    print("\nReceived interrupt signal (Ctrl+C), stopping all clients...")
    _shutdown_event.set()

def find_model_path(hf_home: str) -> str:
    """Locate model snapshot path"""
    snapshots_dir = Path(hf_home) / "models--HuggingFaceVLA--smolvla_libero" / "snapshots"

    if not snapshots_dir.exists():
        raise FileNotFoundError(f"Model directory does not exist: {snapshots_dir}")

    snapshot_dirs = [d for d in snapshots_dir.iterdir() if d.is_dir()]
    if not snapshot_dirs:
        raise FileNotFoundError(f"No model snapshots found: {snapshots_dir}")

    model_path = snapshot_dirs[0]
    print(f"Model path: {model_path}")
    return str(model_path)

def start_policy_server_v2(host: str = "127.0.0.1", port: int = 8080):
    """Start PolicyServer V2"""
    module_name = "lerobot.async_inference.async_policy_server_v2"

    print("=" * 60)
    print("Starting PolicyServer V2...")
    print(f"Address: {host}:{port}")
    print("=" * 60)

    server_process = subprocess.Popen(
        [sys.executable, "-m", module_name],
        env=os.environ.copy(),
    )

    print("Waiting for server to start...")
    time.sleep(3)

    if server_process.poll() is not None:
        print("Server startup failed")
        return None

    print("PolicyServer V2 started successfully")
    print("Log locations: log/policy_server_v2_*.log and log/client_*.log")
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
    """Run episodes for initialized client"""
    video_threads = []

    while not _shutdown_event.is_set():
        try:
            episode_idx = episode_queue.get_nowait()
        except:
            break

        if verbose:
            print(f"[{client_id}] Starting Episode {episode_idx}")

        try:
            result = client.rollout(
                seeds=[episode_idx],
                return_observations=False,
                collect_frames=True,
            )
        except Exception as e:
            if _shutdown_event.is_set():
                if verbose:
                    print(f"[{client_id}] Received stop signal, exiting")
                break
            if verbose:
                print(f"[{client_id}] Episode {episode_idx} failed: {e}")
            continue

        if _shutdown_event.is_set():
            break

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
            print(f"[{client_id}] Episode {episode_idx} completed, success: {success}")

        if "frames" in result and len(result["frames"]) > 0:
            video_path = output_dir / f"{task_group}_{task_id}" / f"eval_episode_{episode_idx}.mp4"
            frames = result["frames"]
            thread = threading.Thread(
                target=write_video,
                args=(str(video_path), frames, render_fps),
            )
            thread.start()
            video_threads.append(thread)

    for thread in video_threads:
        thread.join()

    client.stop()
    print(f"[{client_id}] Client stopped")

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
    Run evaluation for single task
    
    Args:
        task_group: Task group name (e.g., "libero_goal")
        task_id: Task ID (e.g., 0-9)
        env_cfg: Environment config object
        model_path: Model path
        server_address: PolicyServer address
        n_episodes: Number of episodes per task
        n_clients: Number of parallel clients
        output_dir: Output directory
        render_fps: Video FPS
        device: Device type
        chunk_size_threshold: Action queue threshold
        verbose: Verbose logging flag
        
    Returns:
        TaskMetrics: Contains sum_rewards, max_rewards, successes, video_paths
    """
    from .async_env_client_v2 import EnvClientV2, EnvClientConfigV2

    envs = []
    if verbose:
        print(f"Creating independent environments for {n_clients} clients...")
    for i in range(n_clients):
        if _shutdown_event.is_set():
            break
        env_dict = make_env(env_cfg, n_envs=1)
        task_envs = list(env_dict.values())[0]
        env = list(task_envs.values())[0]
        envs.append(env)
        if verbose:
            print(f"  Environment {i} created")

    task_output_dir = output_dir / f"{task_group}_{task_id}"
    task_output_dir.mkdir(parents=True, exist_ok=True)

    episode_queue = Queue()
    for i in range(n_episodes):
        episode_queue.put(i)

    results_queue = Queue()

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"Task: {task_group}_{task_id}")
        print(f"{'=' * 60}")
        print(f"Episodes: {n_episodes}")
        print(f"Clients: {n_clients}")
        print(f"[Step 1] Initializing client_0 and loading policy...")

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
        print(f"[{task_group}_{task_id}_client_0] Failed to start EnvClient")
        for e in envs:
            e.close()
        return {"sum_rewards": [], "max_rewards": [], "successes": [], "video_paths": []}

    print("✅ client_0 started, policy loaded successfully")

    if verbose:
        print(f"\n[Step 2] Initializing remaining {n_clients - 1} clients sequentially...")

    clients = [client_0]
    for i in range(1, n_clients):
        if _shutdown_event.is_set():
            break
        client_id = f"{task_group}_{task_id}_client_{i}"
        if verbose:
            print(f"  Initializing {client_id}...")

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
                print(f"  ❌ [{client_id}] Failed to start EnvClient")
            continue

        clients.append(client)
        if verbose:
            print(f"  ✅ {client_id} started")

    if verbose:
        print(f"\n✅ All {len(clients)} clients initialized successfully")

    if verbose:
        print(f"\n[Step 3] Running episodes in parallel...")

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
                print(f"Client exception: {e}")
                import traceback
                traceback.print_exc()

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
    Run multi-task async inference evaluation
    
    Args:
        model_path: Model path
        server_address: PolicyServer address
        n_episodes: Number of episodes per task
        n_clients: Number of parallel clients
        device: Device type
        task: Task name
        chunk_size_threshold: Action queue threshold
        verbose: Verbose logging flag
    """
    print("=" * 60)
    print("Multi-Task Async Inference Evaluation V3")
    print(f"Task group: {task}")
    print(f"Episodes per task: {n_episodes}")
    print(f"Number of parallel clients: {n_clients}")
    print("=" * 60)

    print("\nCreating environment configuration...")
    env_cfg = make_env_config("libero", task=task)

    all_envs = make_env(env_cfg, n_envs=1)
    task_group = list(all_envs.keys())[0]
    task_ids = sorted(list(all_envs[task_group].keys()))
    n_tasks = len(task_ids)

    print(f"Found {n_tasks} tasks: {task_ids}")
    print(f"{n_episodes} episodes per task = total {n_tasks * n_episodes} episodes")

    render_fps = all_envs[task_group][task_ids[0]].unwrapped.metadata.get("render_fps", 30)
    print(f"Video FPS: {render_fps} fps")

    for task_id in task_ids:
        all_envs[task_group][task_id].close()

    workspace = Path(os.getenv("WORKSPACE") or Path(__file__).parent.parent.parent)
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    output_dir = workspace / "outputs" / "eval" / f"async_v3_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    overall: dict[str, list] = defaultdict(list)
    group_acc: dict[int, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    per_task_infos = []

    total_successes = 0
    total_episodes = 0

    start_time = time.time()

    print(f"\n{'=' * 60}")
    print(f"Task: {task}")
    print(f"{'=' * 60}")
    task_progbar = trange(n_tasks, desc="Total task progress", unit="task", disable=verbose)
    for i, task_id in enumerate(task_ids):
        if _shutdown_event.is_set():
            task_progbar.close()
            print("\nReceived stop signal, stopping evaluation")
            break

        print(f"\n{'=' * 40}")
        print(f"Starting task: {task_group}_{task_id}")
        print(f"{'=' * 40}")
   
        task_progbar.set_description(f"Total task progress")
        task_progbar.set_postfix_str(f"task: {task_group}_{task_id}")
        task_progbar.set_postfix_str(f"task: {task_group}_{task_id}")
  
        try:
            task_metrics = run_single_task(
                task_group=task_group,
                task_id=task_id,
                env_cfg=env_cfg,
                model_path=model_path,
                server_address=server_address,
                n_episodes=n_episodes,
                n_clients=n_clients,
                output_dir=output_dir,
                render_fps=render_fps,
                device=device,
                chunk_size_threshold=chunk_size_threshold,
                verbose=verbose,
            )

            overall["sum_rewards"].extend(task_metrics["sum_rewards"])
            overall["max_rewards"].extend(task_metrics["max_rewards"])
            overall["successes"].extend(task_metrics["successes"])
            overall["video_paths"].extend(task_metrics["video_paths"])

            group_acc[task_id]["sum_rewards"] = task_metrics["sum_rewards"]
            group_acc[task_id]["max_rewards"] = task_metrics["max_rewards"]
            group_acc[task_id]["successes"] = task_metrics["successes"]
            group_acc[task_id]["video_paths"] = task_metrics["video_paths"]

            per_task_infos.append({
                "task_group": task_group,
                "task_id": task_id,
                "metrics": task_metrics,
            })

            if verbose and task_metrics["successes"]:
                success_rate = sum(task_metrics["successes"]) / len(task_metrics["successes"]) * 100
                avg_sum = np.mean(task_metrics["sum_rewards"])
                avg_max = np.mean(task_metrics["max_rewards"])
                print(f"\nTask {task_group}_{task_id} results:")
                print(f"  Success rate: {success_rate:.1f}%")
                print(f"  Average total reward: {avg_sum:.2f}")
                print(f"  Average max reward: {avg_max:.2f}")

        except Exception as e:
            print(f"\nTask {task_group}_{task_id} execution failed: {e}")
            import traceback
            traceback.print_exc()
            continue

        if task_metrics["successes"]:
            total_successes += sum(task_metrics["successes"])
            total_episodes += len(task_metrics["successes"])

        if total_episodes > 0:
            accuracy = total_successes / total_episodes * 100
            task_progbar.set_postfix_str(f"task: {task_group}_{task_id} | accuracy: {accuracy:.1f}%")
        
        task_progbar.update(1)

    total_time = time.time() - start_time

    print("\n" + "=" * 60)
    print("Overall Evaluation Results Summary")
    print("=" * 60)

    def _agg_from_list(xs):
        if not xs:
            return float("nan")
        arr = np.array(xs, dtype=float)
        return float(np.nanmean(arr))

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
        print(f"Total Episodes: {overall_agg['n_episodes']}")
        print(f"Average success rate: {overall_agg['pc_success']:.1f}%")
        print(f"Average total reward: {overall_agg['avg_sum_reward']:.2f}")
        print(f"Average max reward: {overall_agg['avg_max_reward']:.2f}")
        print(f"Total time: {overall_agg['eval_s']:.2f}s")
        print(f"Average per Episode: {overall_agg['eval_ep_s']:.2f}s")

        print(f"\n{'=' * 60}")
        print("Detailed Results by Task")
        print(f"{'=' * 60}")
        print(f"{'Task':<20} {'Episodes':<10} {'Success %':<12} {'Avg Reward':<12}")
        print(f"{'-' * 60}")
        for task_id in sorted(group_acc.keys()):
            metrics = group_acc[task_id]
            if metrics["successes"]:
                success_rate = sum(metrics["successes"]) / len(metrics["successes"]) * 100
                avg_reward = np.mean(metrics["sum_rewards"])
                print(f"{task_group}_{task_id:<12} {len(metrics['successes']):<10} {success_rate:<12.1f} {avg_reward:<12.2f}")

    results_json = {
        "per_task": per_task_infos,
        "per_group": {task_group: groups_aggregated},
        "overall": overall_agg,
    }

    result_file = output_dir / "results.json"
    with open(result_file, "w") as f:
        json.dump(results_json, f, indent=2)

    print(f"\nResults saved to: {result_file}")
    print("\nEvaluation completed!")

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Async Inference Evaluation Script V3 - Multi-Task Version",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "--n_episodes", type=int, default=10,
        help="Number of evaluation episodes per task"
    )
    parser.add_argument(
        "--n_clients", type=int, default=4,
        help="Number of parallel clients"
    )

    parser.add_argument(
        "--policy.path", dest="policy_path", type=str, default=None,
        help="Model path (auto-discovered if not specified)"
    )
    parser.add_argument(
        "--policy.device", dest="device", type=str, default="cuda",
        help="Device (cuda/cpu)"
    )
    parser.add_argument(
        "--chunk_size_threshold", type=float, default=0.2,
        help="Action queue threshold"
    )

    parser.add_argument(
        "--env.task", dest="task", type=str, default="libero_goal",
        help="Task name"
    )

    parser.add_argument(
        "--server.host", dest="server_host", type=str, default="127.0.0.1",
        help="PolicyServer host address"
    )
    parser.add_argument(
        "--server.port", dest="server_port", type=int, default=8080,
        help="PolicyServer port"
    )
    parser.add_argument(
        "--verbose", action="store_true", default=False,
        help="Show detailed [CLIENT][SERVER] logs (only progress shown by default)"
    )

    return parser.parse_args()

def main():
    """Main function"""
    check_and_install_dependencies()
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    args = parse_args()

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

    if not args.verbose:
        os.environ["DISABLE_CLIENT_LOGS"] = "true"
        os.environ["DISABLE_SERVER_LOGS"] = "true"

    if args.policy_path:
        model_path = args.policy_path
    else:
        model_path = find_model_path(str(hf_home))

    server_address = f"{args.server_host}:{args.server_port}"

    server_process = start_policy_server_v2(args.server_host, args.server_port)
    if server_process is None:
        print("Failed to start PolicyServer, exiting")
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
        print("\nReceived Ctrl+C, cleaning up...")
        _shutdown_event.set()

    except Exception as e:
        print(f"\nEvaluation failed: {e}")
        import traceback
        traceback.print_exc()

    finally:
        _shutdown_event.set()

        if server_process:
            print("\nShutting down PolicyServer...")
            server_process.terminate()
            try:
                server_process.wait(timeout=5)
                print("PolicyServer stopped successfully")
            except subprocess.TimeoutExpired:
                print("PolicyServer unresponsive, force terminating...")
                server_process.kill()
                server_process.wait()
                print("PolicyServer force terminated")

if __name__ == "__main__":
    main()