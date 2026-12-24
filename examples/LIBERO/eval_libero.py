"""LIBERO and LIBERO-Plus simulation evaluator for World Tokens."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import pathlib
import random
from typing import List, Union

import imageio
import numpy as np
import tqdm
import tyro
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

os.environ["TOKENIZERS_PARALLELISM"] = "false"

try:
    import torch
    from torch.backends import cudnn
except Exception:  # pragma: no cover - PyTorch is optional inside the simulator env
    torch = None  # type: ignore[assignment]
    cudnn = None  # type: ignore[assignment]

from examples.LIBERO.model2libero_interface import M1Inference
from starVLA.model.tools import resolve_checkpoint_layout

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256

SUITE_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_90": 400,
    "libero_10": 520,
    "libero_mix": 520,
}


def set_global_seed(seed: int) -> None:
    """Deterministic global seeding for reproducible rollouts (CPU/simulator side)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)


def _binarize_gripper_open(open_val: Union[np.ndarray, float]) -> np.ndarray:
    arr = np.asarray(open_val, dtype=np.float32).reshape(-1)
    bin_val = 1.0 - 2.0 * (float(arr[0]) > 0.5)
    return np.asarray([bin_val], dtype=np.float32)


def _short_name(text: str, max_len: int = 80) -> str:
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()[:8]
    clean = text.replace(" ", "_").replace("/", "_")[:max_len]
    return f"{clean}_{digest}"


def _get_libero_env(task, resolution: int):
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(
        bddl_file_name=str(task_bddl_file),
        camera_heights=resolution,
        camera_widths=resolution,
    )
    env.seed(0)
    return env, task_description


@dataclasses.dataclass
class Args:
    pretrained_path: str = ""
    host: str = "127.0.0.1"
    port: int = 10093

    # LIBERO / LIBERO-Plus benchmark settings
    task_suite_name: str = "libero_10"
    category_value: str = "Camera Viewpoints"  # Used when task_suite_name == "libero_mix" (LIBERO-Plus)
    num_trials_per_task: int = 50
    num_steps_wait: int = 10
    seed: int = 7
    server_seed: int = 42

    # Optional multi-GPU task sharding (episode seeds remain invariant to sharding)
    task_ids: str = ""       # Explicit comma-separated task IDs, e.g. "0,1,2"
    num_shards: int = 1      # Total shards when splitting across workers
    shard_id: int = 0        # 0-indexed shard ID in [0, num_shards)

    # Output settings
    video_out_path: str = "results/libero_eval"
    save_videos: bool = True


class EvalConfigError(ValueError):
    """Invalid evaluation input; retrying the same command cannot fix it."""


def _resolve_task_ids(args: Args, num_tasks: int) -> List[int]:
    if args.num_trials_per_task < 1:
        raise EvalConfigError("num_trials_per_task must be positive.")
    if not 0 <= args.shard_id < args.num_shards:
        raise EvalConfigError(f"Invalid shard_id={args.shard_id} for num_shards={args.num_shards}.")
    if args.task_ids.strip():
        ids = [int(t) for t in args.task_ids.split(",") if t.strip()]
    else:
        ids = list(range(args.shard_id, num_tasks, args.num_shards))
    if not ids:
        raise EvalConfigError(
            f"No tasks for {args.task_suite_name} category={args.category_value!r}, "
            f"shard={args.shard_id}/{args.num_shards}. Check the category and shard count."
        )
    if len(set(ids)) != len(ids):
        raise EvalConfigError("Duplicate task IDs.")

    for tid in ids:
        if not (0 <= tid < num_tasks):
            raise EvalConfigError(f"Task ID {tid} out of range [0, {num_tasks}).")
    return ids


def _check_run_meta(out_dir: pathlib.Path, args: Args, task_ids: List[int]) -> None:
    # The launchers switch between a flat directory and shard_N subdirectories.
    if args.num_shards == 1:
        conflict = next(out_dir.glob("shard_*/progress.jsonl"), None)
    elif out_dir.name == f"shard_{args.shard_id}":
        conflict = out_dir.parent / "progress.jsonl"
    else:
        conflict = None
    if conflict and conflict.is_file():
        raise EvalConfigError(f"Incompatible shard layout at {conflict}; use a fresh output directory.")

    weights, _, config, stats = resolve_checkpoint_layout(args.pretrained_path)
    # Identify replaced weights without reading a multi-GB file or recording local paths.
    digest = hashlib.sha256()
    for path in (weights, config, stats):
        stat = path.stat()
        digest.update(f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
    meta = {
        "checkpoint_id": digest.hexdigest(),
        "task_suite_name": args.task_suite_name,
        "category_value": args.category_value if args.task_suite_name == "libero_mix" else None,
        "seed": args.seed,
        "server_seed": args.server_seed,
        "num_trials_per_task": args.num_trials_per_task,
        "num_steps_wait": args.num_steps_wait,
        "num_shards": args.num_shards,
        "shard_id": args.shard_id,
        "task_ids": task_ids,
    }
    meta_path = out_dir / "run_meta.json"
    if (out_dir / "progress.jsonl").exists():
        if not meta_path.is_file() or json.loads(meta_path.read_text(encoding="utf-8")) != meta:
            raise EvalConfigError(f"Missing or incompatible run_meta.json in {out_dir}; use a fresh output directory.")
    else:
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def eval_libero(args: Args) -> None:
    if not args.pretrained_path:
        raise EvalConfigError("`--args.pretrained-path` is required.")
    if args.task_suite_name not in SUITE_MAX_STEPS:
        raise EvalConfigError(f"Unknown task suite `{args.task_suite_name}`. Supported: {list(SUITE_MAX_STEPS)}")

    logging.info("Arguments: %s", json.dumps(dataclasses.asdict(args), indent=2))
    set_global_seed(args.seed)

    benchmark_dict = benchmark.get_benchmark_dict()
    if args.task_suite_name == "libero_mix":
        task_suite = benchmark_dict[args.task_suite_name](category_value=args.category_value)
    else:
        task_suite = benchmark_dict[args.task_suite_name]()

    num_tasks_in_suite = task_suite.n_tasks
    task_id_list = _resolve_task_ids(args, num_tasks_in_suite)
    max_steps = SUITE_MAX_STEPS[args.task_suite_name]

    out_dir = pathlib.Path(args.video_out_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    _check_run_meta(out_dir, args, task_id_list)

    logging.info(
        "Evaluating suite=%s%s | tasks=%d/%d | trials_per_task=%d | seed=%d",
        args.task_suite_name,
        f" ({args.category_value})" if args.task_suite_name == "libero_mix" else "",
        len(task_id_list),
        num_tasks_in_suite,
        args.num_trials_per_task,
        args.seed,
    )

    total_episodes, total_successes = 0, 0
    per_task_records = []
    progress_path = out_dir / "progress.jsonl"
    completed_task_ids = set()
    if progress_path.is_file():
        for line in progress_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if not isinstance(rec, dict) or any(type(rec.get(k)) is not int for k in ("task_id", "episodes", "successes")):
                raise EvalConfigError(f"Invalid task record in {progress_path}")
            tid = rec["task_id"]
            if tid not in task_id_list or tid in completed_task_ids:
                raise EvalConfigError(f"Unexpected or duplicate task {tid} in {progress_path}")
            if rec["episodes"] != args.num_trials_per_task or not 0 <= rec["successes"] <= rec["episodes"]:
                raise EvalConfigError(f"Inconsistent episode counts for task {tid} in {progress_path}")
            completed_task_ids.add(tid)
            per_task_records.append(rec)
            total_successes += rec["successes"]
            total_episodes += rec["episodes"]
        if completed_task_ids:
            logging.info("Resuming from %s: %d/%d tasks already completed.", progress_path, len(completed_task_ids), len(task_id_list))

    remaining_task_ids = [tid for tid in task_id_list if tid not in completed_task_ids]

    model = M1Inference(
        policy_ckpt_path=args.pretrained_path,
        host=args.host,
        port=args.port,
        image_size=[224, 224],
    )

    try:
        for task_id in tqdm.tqdm(remaining_task_ids, desc="Tasks"):
            task = task_suite.get_task(task_id)
            initial_states = task_suite.get_task_init_states(task_id)
            env, task_description = _get_libero_env(task, LIBERO_ENV_RESOLUTION)

            task_episodes, task_successes = 0, 0
            try:
                for episode_idx in range(args.num_trials_per_task):
                    logging.info("Task %d: %s (episode %d)", task_id, task_description, episode_idx + 1)
                    model.reset(task_description=task_description)

                    episode_seed = args.seed + task_id * args.num_trials_per_task + episode_idx
                    env.seed(episode_seed)
                    env.reset()
                    obs = env.set_init_state(initial_states[episode_idx])

                    t = 0
                    step = 0
                    done = False
                    replay_images = []
                    wrist_replay_images = []

                    while t < max_steps + args.num_steps_wait:
                        if t < args.num_steps_wait:
                            obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
                            t += 1
                            continue

                        # Rotate 180 degrees to match LIBERO training preprocessing.
                        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                        wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                        if args.save_videos:
                            replay_images.append(img)
                            wrist_replay_images.append(wrist_img)

                        response = model.step(
                            images=[img, wrist_img],
                            task_description=str(task_description),
                            step=step,
                            episode_seed=episode_seed,
                        )
                        raw_action = response["raw_action"]
                        world_vector = np.asarray(raw_action["world_vector"], dtype=np.float32).reshape(-1)
                        rotation_delta = np.asarray(raw_action["rotation_delta"], dtype=np.float32).reshape(-1)
                        gripper = _binarize_gripper_open(raw_action["open_gripper"])

                        if not (world_vector.size == 3 and rotation_delta.size == 3 and gripper.size == 1):
                            raise ValueError(
                                f"Invalid action shapes: world_vector={world_vector.shape}, "
                                f"rotation_delta={rotation_delta.shape}, gripper={gripper.shape}"
                            )
                        delta_action = np.concatenate([world_vector, rotation_delta, gripper], axis=0)

                        obs, _, done, _ = env.step(delta_action.tolist())
                        if done:
                            task_successes += 1
                            total_successes += 1
                            break
                        t += 1
                        step += 1

                    task_episodes += 1
                    total_episodes += 1
                    suffix = "success" if done else "failure"

                    if args.save_videos and replay_images:
                        task_segment = _short_name(str(task_description))
                        stem = f"rollout_task{task_id:04d}_{task_segment}_episode{episode_idx}_{suffix}"
                        imageio.mimwrite(out_dir / f"{stem}.mp4", replay_images, fps=10)
                        if wrist_replay_images:
                            imageio.mimwrite(out_dir / f"{stem}_wrist.mp4", wrist_replay_images, fps=10)

                    logging.info("Success: %s", done)
                    logging.info("# episodes completed so far: %d", total_episodes)
                    logging.info("# successes: %d (%.1f%%)", total_successes, total_successes / total_episodes * 100.0)

                record = {
                    "task_id": task_id,
                    "instruction": str(task_description),
                    "successes": task_successes,
                    "episodes": task_episodes,
                    "success_rate": float(task_successes) / float(task_episodes) if task_episodes else 0.0,
                }
                per_task_records.append(record)
                with open(progress_path, "a", encoding="utf-8") as pf:
                    pf.write(json.dumps(record) + "\n")
                logging.info("Current task success rate: %.4f", float(task_successes) / float(task_episodes))
                logging.info("Current total success rate: %.4f", float(total_successes) / float(total_episodes))
            finally:
                try:
                    env.close()
                except Exception:
                    pass
    finally:
        model.close()

    final_sr = float(total_successes) / float(total_episodes) if total_episodes else 0.0
    logging.info("Total success rate: %.4f", final_sr)
    logging.info("Total episodes: %d", total_episodes)

    summary = {
        "task_suite_name": args.task_suite_name,
        "category_value": args.category_value if args.task_suite_name == "libero_mix" else None,
        "seed": args.seed,
        "num_trials_per_task": args.num_trials_per_task,
        "num_shards": args.num_shards,
        "shard_id": args.shard_id,
        "total_successes": total_successes,
        "total_episodes": total_episodes,
        "success_rate": final_sr,
        "tasks": per_task_records,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
    try:
        tyro.cli(eval_libero)
    except (EvalConfigError, json.JSONDecodeError) as exc:
        logging.error("%s", exc)
        raise SystemExit(2)
