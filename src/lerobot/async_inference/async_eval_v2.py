#!/usr/bin/env python3
"""
Asynchronous Inference Evaluation Script V2
Supports parallel inference across multiple environments

Features:
1. Multiple EnvClients run in parallel
2. Share a single PolicyServer
3. Each environment executes episodes independently
4. Dynamic task allocation
5. Configurable via command-line arguments

Usage:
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
    """Signal handler for interrupts"""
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
    server_script = Path(__file__).parent / "async_policy_server_v2.py"

    print("=" * 60)
    print("Starting PolicyServer V2...")
    print(f"Address: {host}:{port}")
    print("=" * 60)

    server_process = subprocess.Popen(
        [sys.executable, str(server_script)],
    )

    print("Waiting for server to start...")
    time.sleep(3)

    if server_process.poll() is not None:
        print("Failed to start server")
        return None

    print("PolicyServer V2 started successfully")
    print("Log location: log/policy_server_v2_*.log and log/client_*.log")
    return server_process

def run_client_episodes(
    client,
    client_id: str,
    episode_queue: Queue,
    results_queue: Queue,
    output_dir: Path,
    render_fps: int,
):
    """Run episodes for initialized client"""
    video_threads = []

    while not _shutdown_event.is_set():
        try:
            episode_idx = episode_queue.get_nowait()
        except:
            break

        print(f"[{client_id}] Starting Episode {episode_idx}")

        try:
            result = client.rollout(
                seeds=[episode_idx],
                return_observations=False,
                collect_frames=True,
            )
        except Exception as e:
            if _shutdown_event.is_set():
                print(f"[{client_id}] Received stop signal, exiting")
                break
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
        print(f"[{client_id}] Episode {episode_idx} completed, success: {success}")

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

    for thread in video_threads:
        thread.join()

    client.stop()
    print(f"[{client_id}] Client stopped")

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
    """Run single client"""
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
        print(f"[{client_id}] Failed to start EnvClient")
        return

    video_threads = []

    while not _shutdown_event.is_set():
        try:
            episode_idx = episode_queue.get_nowait()
        except:
            break

        print(f"[{client_id}] Starting Episode {episode_idx}")

        try:
            result = client.rollout(
                seeds=[episode_idx],
                return_observations=False,
                collect_frames=True,
            )
        except Exception as e:
            if _shutdown_event.is_set():
                print(f"[{client_id}] Received stop signal, exiting")
                break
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
        print(f"[{client_id}] Episode {episode_idx} completed, success: {success}")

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

    for thread in video_threads:
        thread.join()

    client.stop()
    print(f"[{client_id}] Client stopped")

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
    Run multi-client asynchronous inference evaluation

    Args:
        model_path: Path to model
        server_address: PolicyServer address
        n_episodes: Number of evaluation episodes
        n_clients: Number of parallel clients
        device: Device (cuda/cpu)
        task: Task name
    """
    print("=" * 60)
    print("Starting multi-client asynchronous inference evaluation")
    print(f"Number of clients: {n_clients}")
    print(f"Number of episodes: {n_episodes}")
    print(f"Task: {task}")
    print("=" * 60)

    # Create environments (one per client)
    print("Creating libero environments...")
    env_cfg = make_env_config("libero", task=task)

    envs = []
    for i in range(n_clients):
        if _shutdown_event.is_set():
            break
        env_dict = make_env(env_cfg, n_envs=1)
        task_envs = list(env_dict.values())[0]
        env = list(task_envs.values())[0]
        envs.append(env)
        print(f"Environment {i} created successfully")

    if _shutdown_event.is_set():
        print("Received stop signal, exiting")
        for env in envs:
            env.close()
        return

    # Get render FPS
    render_fps = envs[0].unwrapped.metadata.get("render_fps", 30)
    print(f"Video FPS: {render_fps} fps")

    # Create output directory    
    workspace = Path(os.getenv("WORKSPACE") or Path(__file__).parent)
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    output_dir = workspace / "outputs" / "eval" / f"async_v2_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create task queue
    episode_queue = Queue()
    for i in range(n_episodes):
        episode_queue.put(i)

    # Create results queue
    results_queue = Queue()

    # Initialize client_0 first to trigger policy loading
    print(f"\nInitializing client_0 and loading policy...")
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
        print("[client_0] Failed to start EnvClient")
        _shutdown_event.set()
        for env in envs:
            env.close()
        return

    print("client_0 started successfully, policy loaded")
    print(f"\nStarting remaining {n_clients - 1} clients...")

    # Align with lerobot_eval: start timing after policy loading is complete
    # Excludes preparation time (server startup, env creation, policy loading)
    start_time = time.time()

    # Start remaining clients
    with ThreadPoolExecutor(max_workers=n_clients) as executor:
        futures = []

        # client_0 is already started, run its tasks directly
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

        # Start remaining clients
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

        # Wait for all clients to complete
        for future in as_completed(futures):
            if _shutdown_event.is_set():
                break
            try:
                future.result()
            except Exception as e:
                print(f"Client exception: {e}")
                import traceback
                traceback.print_exc()

    total_time = time.time() - start_time

    # Collect results
    per_episode_info = []
    while not results_queue.empty():
        per_episode_info.append(results_queue.get())

    # Sort by episode_ix
    per_episode_info.sort(key=lambda x: x["episode_ix"])

    # Aggregate results
    print("\n" + "=" * 60)
    print("Evaluation Results Summary")
    print("=" * 60)

    successes = [info["success"] for info in per_episode_info]
    sum_rewards = [info["sum_reward"] for info in per_episode_info]
    max_rewards = [info["max_reward"] for info in per_episode_info]

    avg_success_rate = np.mean(successes) if successes else 0.0
    avg_sum_reward = np.mean(sum_rewards) if sum_rewards else 0.0
    avg_max_reward = np.mean(max_rewards) if max_rewards else 0.0

    print(f"Total Episodes: {len(per_episode_info)}")
    print(f"Successful Episodes: {sum(successes)}")
    print(f"Average Success Rate: {avg_success_rate:.2%}")
    print(f"Average Total Reward: {avg_sum_reward:.2f}")
    print(f"Average Max Reward: {avg_max_reward:.2f}")
    print(f"Total Time (eval_s): {total_time:.2f}s")
    print(f"Average Time per Episode (eval_ep_s): {total_time / max(len(per_episode_info), 1):.2f}s")

    # Save results (aligned with lerobot_eval format)
    results_json = {
        "per_episode": per_episode_info,
        "aggregated": {
            "avg_sum_reward": float(avg_sum_reward),
            "avg_max_reward": float(avg_max_reward),
            "pc_success": float(avg_success_rate * 100),
            "eval_s": float(total_time),
            "eval_ep_s": float(total_time / max(len(per_episode_info), 1)),
            "n_clients": n_clients,
            "n_episodes": len(per_episode_info),
        }
    }

    result_file = output_dir / "results.json"
    with open(result_file, "w") as f:
        json.dump(results_json, f, indent=2)

    print(f"Results saved to: {result_file}")

    # Close environments
    for env in envs:
        env.close()

    print("\nEvaluation completed!")

def parse_args():
    """Parse command-line arguments"""
    parser = argparse.ArgumentParser(
        description="Asynchronous Inference Evaluation Script V2",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Evaluation parameters
    parser.add_argument(
        "--n_episodes", type=int, default=10,
        help="Number of evaluation episodes"
    )
    parser.add_argument(
        "--n_clients", type=int, default=2,
        help="Number of parallel clients"
    )

    # Policy parameters
    parser.add_argument(
        "--policy.path", dest="policy_path", type=str, default=None,
        help="Model path (auto-discovered if not specified)"
    )
    parser.add_argument(
        "--policy.device", dest="device", type=str, default="cuda",
        help="Device (cuda/cpu)"
    )
    parser.add_argument(
        "--chunk_size_threshold", type=float, default=0.5,
        help="Chunk size threshold"
    )
    
    # Environment parameters
    parser.add_argument(
        "--env.task", dest="task", type=str, default="libero_goal",
        help="Task name"
    )

    # Server parameters
    parser.add_argument(
        "--server.host", dest="server_host", type=str, default="127.0.0.1",
        help="PolicyServer host address"
    )
    parser.add_argument(
        "--server.port", dest="server_port", type=int, default=8080,
        help="PolicyServer port"
    )

    return parser.parse_args()

def main():
    """Main function"""
    check_and_install_dependencies()
    # Register signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Parse arguments
    args = parse_args()

    # Set environment variables
    current_dir = Path(__file__).parent
    hf_home = os.getenv("HF_HOME") or str(current_dir / "hf_cache" / "hub")
    
    # Default environment variables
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

    # Get model path
    if args.policy_path:
        model_path = args.policy_path
    else:
        model_path = find_model_path(str(hf_home))

    server_address = f"{args.server_host}:{args.server_port}"

    # Start PolicyServer V2
    server_process = start_policy_server_v2(args.server_host, args.server_port)
    if server_process is None:
        print("Failed to start PolicyServer, exiting")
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
        print("\nReceived Ctrl+C, cleaning up...")
        _shutdown_event.set()

    except Exception as e:
        print(f"\nEvaluation failed: {e}")
        import traceback
        traceback.print_exc()

    finally:
        # Ensure shutdown event is set
        _shutdown_event.set()

        if server_process:
            print("\nShutting down PolicyServer...")
            server_process.terminate()
            try:
                server_process.wait(timeout=5)
                print("PolicyServer shut down successfully")
            except subprocess.TimeoutExpired:
                print("PolicyServer unresponsive, force terminating...")
                server_process.kill()
                server_process.wait()
                print("PolicyServer force terminated")

if __name__ == "__main__":
    main()