#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Evaluate a policy on an environment by running rollouts and computing metrics on multiple GPUs.

This script wraps `lerobot.scripts.lerobot_eval` to enable distributed evaluation without
complex dependencies like accelerate, specifically for models that don't support standard
distributed inference engines (e.g. custom VLM architectures).

Usage is identical to `lerobot-eval`, but it will automatically detect available GPUs
and split the `eval.n_episodes` among them.
"""

import copy
import json
import logging
import multiprocessing
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from termcolor import colored

from lerobot.configs import parser
from lerobot.configs.eval import EvalPipelineConfig
from lerobot.scripts.lerobot_eval import eval_main


def merge_results(base_dir: Path, json_paths: list[Path]):
    """Merge eval_info.json files from multiple GPU runs."""
    merged_info = {
        "per_task": [],
        "per_group": {},
        "overall": {},
    }

    # Temporary storage for merging tasks
    merged_tasks = {}
    
    # We will re-aggregate overall stats from scratch
    overall_sum_rewards = []
    overall_max_rewards = []
    overall_successes = []
    overall_video_paths = []
    
    total_time = 0.0

    for json_path in json_paths:
        if not json_path.exists():
            logging.warning(f"Missing result file: {json_path}")
            continue

        with open(json_path, "r") as f:
            info = json.load(f)

        # 1. Merge per_task
        if "per_task" in info:
            for task_item in info["per_task"]:
                key = (task_item["task_group"], task_item["task_id"])
                
                if key not in merged_tasks:
                    merged_tasks[key] = {
                        "task_group": task_item["task_group"],
                        "task_id": task_item["task_id"],
                        "metrics": {
                            "sum_rewards": [],
                            "max_rewards": [],
                            "successes": [],
                            "video_paths": []
                        }
                    }
                
                # Append metrics
                m = task_item["metrics"]
                t = merged_tasks[key]["metrics"]
                t["sum_rewards"].extend(m.get("sum_rewards", []))
                t["max_rewards"].extend(m.get("max_rewards", []))
                t["successes"].extend(m.get("successes", []))
                t["video_paths"].extend(m.get("video_paths", []))

                # Collect for overall aggregation
                overall_sum_rewards.extend(m.get("sum_rewards", []))
                overall_max_rewards.extend(m.get("max_rewards", []))
                overall_successes.extend(m.get("successes", []))
                overall_video_paths.extend(m.get("video_paths", []))

        # 2. Track max total time (approximate wall clock)
        # Check "overall" or "aggregated" key for time
        if "overall" in info:
            total_time = max(total_time, info["overall"].get("eval_s", 0.0))
        elif "aggregated" in info:
            total_time = max(total_time, info["aggregated"].get("eval_s", 0.0))

    # Convert merged_tasks back to list
    merged_info["per_task"] = list(merged_tasks.values())
    
    # Re-calculate per_group stats
    per_group_stats = {}
    for task_item in merged_info["per_task"]:
        group = task_item["task_group"]
        if group not in per_group_stats:
            per_group_stats[group] = {
                "sum_rewards": [],
                "max_rewards": [],
                "successes": [],
                "video_paths": []
            }
        
        m = task_item["metrics"]
        per_group_stats[group]["sum_rewards"].extend(m["sum_rewards"])
        per_group_stats[group]["max_rewards"].extend(m["max_rewards"])
        per_group_stats[group]["successes"].extend(m["successes"])
        per_group_stats[group]["video_paths"].extend(m["video_paths"])
        
    for group, stats in per_group_stats.items():
        n = len(stats["sum_rewards"])
        merged_info["per_group"][group] = {
            "avg_sum_reward": float(np.mean(stats["sum_rewards"])) if n > 0 else 0.0,
            "avg_max_reward": float(np.mean(stats["max_rewards"])) if n > 0 else 0.0,
            "pc_success": float(np.mean(stats["successes"]) * 100) if n > 0 else 0.0,
            "n_episodes": n,
            "video_paths": stats["video_paths"]
        }

    # Re-calculate overall stats
    n_total = len(overall_sum_rewards)
    if n_total > 0:
        merged_info["overall"] = {
            "avg_sum_reward": float(np.mean(overall_sum_rewards)),
            "avg_max_reward": float(np.mean(overall_max_rewards)),
            "pc_success": float(np.mean(overall_successes) * 100),
            "n_episodes": n_total,
            "eval_s": total_time,
            "eval_ep_s": total_time / n_total,
            "video_paths": overall_video_paths
        }
        
        # Also provide "aggregated" for backward compatibility if needed, but eval_info.json uses overall
        merged_info["aggregated"] = merged_info["overall"]

    # Save merged info
    with open(base_dir / "eval_info.json", "w") as f:
        json.dump(merged_info, f, indent=2)
    
    logging.info(f"Merged evaluation results saved to {base_dir / 'eval_info.json'}")
    if "overall" in merged_info:
        print(f"Overall Success Rate: {merged_info['overall']['pc_success']:.1f}%")


def run_shard(cfg: EvalPipelineConfig):
    """Entry point for each process."""
    # Re-configure logging for subprocess
    logging.getLogger().setLevel(logging.INFO)
    
    try:
        # Call the original eval_main
        # Note: eval_main is decorated with parser.wrap(), but since we pass a config object,
        # draccus should handle it or we might need to bypass it if it insists on parsing CLI.
        # Draccus wrapped functions usually inspect the first arg. If it matches the config type, it uses it.
        eval_main(cfg)
    except Exception as e:
        logging.error(f"Process failed: {e}")
        # We rely on non-zero exit code if this raises
        raise e


@parser.wrap()
def dist_eval_main(cfg: EvalPipelineConfig):
    n_gpus = torch.cuda.device_count()
    
    if n_gpus <= 1:
        logging.info("Detected 1 or 0 GPUs. Running standard evaluation.")
        eval_main(cfg)
        return

    logging.info(colored(f"🚀 Detected {n_gpus} GPUs. Starting Distributed Evaluation...", "green", attrs=["bold"]))
    
    total_episodes = cfg.eval.n_episodes
    if total_episodes < n_gpus:
        logging.warning("Fewer episodes than GPUs. Some GPUs will be idle.")

    episodes_per_gpu = total_episodes // n_gpus
    remainder = total_episodes % n_gpus

    output_dir_base = Path(cfg.output_dir)
    output_dir_base.mkdir(parents=True, exist_ok=True)

    processes = []
    configs = []
    json_paths = []

    # Use "spawn" context for CUDA compatibility
    ctx = multiprocessing.get_context("spawn")

    for i in range(n_gpus):
        n_ep = episodes_per_gpu + (1 if i < remainder else 0)
        if n_ep == 0:
            continue

        # Create shard config
        shard_cfg = copy.deepcopy(cfg)
        shard_cfg.eval.n_episodes = n_ep
        shard_cfg.policy.device = f"cuda:{i}"
        shard_cfg.output_dir = str(output_dir_base / f"gpu_{i}")
        
        # Ensure videos are saved to shard directory
        # eval_main handles video saving based on output_dir
        
        configs.append(shard_cfg)
        json_paths.append(Path(shard_cfg.output_dir) / "eval_info.json")

        p = ctx.Process(target=run_shard, args=(shard_cfg,))
        p.start()
        processes.append(p)
        logging.info(f"Started process for GPU {i} (Episodes: {n_ep})")

    failed = False
    for p in processes:
        p.join()
        if p.exitcode != 0:
            logging.error(f"Process {p.pid} failed with exit code {p.exitcode}")
            failed = True
    
    if failed:
        logging.error("One or more evaluation processes failed.")
        sys.exit(1)

    logging.info("All processes finished. Merging results...")
    merge_results(output_dir_base, json_paths)


if __name__ == "__main__":
    dist_eval_main()
