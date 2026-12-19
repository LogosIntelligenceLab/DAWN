import dataclasses
import json
import logging
import math
import os
import pathlib
import time
from pathlib import Path

import imageio
import numpy as np
import tqdm
import tyro
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
os.environ["TOKENIZERS_PARALLELISM"] = "false"
try:
    from model2libero_interface import ModelClient
except ModuleNotFoundError as exc:
    if exc.name != "model2libero_interface":
        raise
    from examples.LIBERO.eval_files.model2libero_interface import ModelClient


LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256  # resolution used to render training data
DEFAULT_PLUS_SUITES = ("libero_goal", "libero_spatial", "libero_object", "libero_10")
MAX_STEPS_BY_SUITE = {
    "libero_spatial": 220,  # longest training demo has 193 steps
    "libero_object": 280,  # longest training demo has 254 steps
    "libero_goal": 300,  # longest training demo has 270 steps
    "libero_10": 520,  # longest training demo has 505 steps
    "libero_90": 400,  # longest training demo has 373 steps
}


@dataclasses.dataclass(frozen=True)
class EvalTask:
    suite_name: str
    task_id: int


@dataclasses.dataclass(frozen=True)
class SuiteContext:
    suite_name: str
    task_suite: object
    max_steps: int
    id2category: dict[int, tuple[str, str]]


def _binarize_gripper_open(open_val: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(open_val, dtype=np.float32).reshape(-1)
    v = float(arr[0])
    bin_val = 1.0 - 2.0 * (v > 0.5)
    return np.asarray([bin_val], dtype=np.float32)


@dataclasses.dataclass
class Args:
    host: str = "127.0.0.1"
    port: int = 10093
    resize_size: tuple[int, int] = (224, 224)

    #################################################################################################################
    # LIBERO environment-specific parameters
    #################################################################################################################
    task_suite_name: str = "libero_goal"  # Task suite. Options: libero_spatial, libero_object, libero_goal, libero_10, libero_90
    task_suite_names: str = ""  # Comma-separated suites. Overrides task_suite_name. Use "all" for the default LIBERO-plus suites.
    task_ids: str = ""  # Optional 0-based ids/ranges for a single suite, e.g. "0,2,5-9".
    task_shard_id: int = 0  # Current worker id for task sharding.
    num_task_shards: int = 1  # Total number of workers used for task sharding.
    num_steps_wait: int = 10  # Number of steps to wait for objects to stabilize i n sim
    num_trials_per_task: int = 50  # Number of rollouts per task

    #################################################################################################################
    # Utils
    #################################################################################################################
    video_out_path: str = "experiments/libero/logs"  # Path to save videos
    log_path: str = "experiments/libero/logs"

    seed: int = 7  # Random Seed (for reproducibility)

    pretrained_path: str = ""

    post_process_action: bool = True

    job_name: str = "test"

    worker_id: int = 0
    result_file: str = ""  # Optional explicit JSON result path.


def eval_libero(args: Args) -> None:
    logging.info(f"Arguments: {json.dumps(dataclasses.asdict(args), indent=4)}")

    # Set random seed
    np.random.seed(args.seed)

    suite_names = _resolve_suite_names(args)
    _validate_sharding(args.task_shard_id, args.num_task_shards)
    suite_contexts = _load_suite_contexts(suite_names)
    eval_tasks = _build_eval_tasks(suite_contexts, args.task_ids)
    assigned_tasks = _shard_tasks(eval_tasks, args.task_shard_id, args.num_task_shards)

    logging.info(f"Task suites: {suite_names}")
    logging.info(
        "Worker %s/%s received %s of %s tasks.",
        args.task_shard_id,
        args.num_task_shards,
        len(assigned_tasks),
        len(eval_tasks),
    )

    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.log_path).mkdir(parents=True, exist_ok=True)
    if not assigned_tasks:
        logging.warning("No tasks assigned to this worker. Writing an empty result file.")
        _write_results(args, suite_names, {})
        return

    client_model = ModelClient(
        policy_ckpt_path=args.pretrained_path, # to get unnormalization stats
        host=args.host,
        port=args.port,
        image_size=args.resize_size,
    )

    # Start evaluation
    disturb_res: dict[str, dict[str, int]] = {}
    total_episodes, total_successes = 0, 0
    multi_suite = len(suite_names) > 1
    for eval_task in tqdm.tqdm(assigned_tasks, desc=f"worker {args.worker_id} tasks"):
        context = suite_contexts[eval_task.suite_name]
        task_id = eval_task.task_id
        max_steps = context.max_steps
        category, item_name = context.id2category.get(
            task_id + 1,
            ("unknown", f"task_{task_id + 1}"),
        )
        _ensure_category(disturb_res, category)

        # Get task
        task = context.task_suite.get_task(task_id)

        # Get default LIBERO initial states
        initial_states = context.task_suite.get_task_init_states(task_id)

        # Initialize LIBERO environment and task description
        env, task_description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)

        # Start episodes
        task_episodes, task_successes = 0, 0
        try:
            for episode_idx in tqdm.tqdm(
                range(args.num_trials_per_task),
                desc=f"{eval_task.suite_name}:{task_id}",
                leave=False,
            ):

                logging.info(f"\nSuite: {eval_task.suite_name} | Task: {task_description}")

                # Reset environment
                client_model.reset(task_description=task_description)  # Reset the client connection
                env.reset()

                # Set initial states
                obs = env.set_init_state(initial_states[episode_idx])

                # Setup
                t = 0
                replay_images = []
                done = False

                logging.info(f"Starting episode {task_episodes + 1}...")
                step = 0
                while t < max_steps + args.num_steps_wait:

                    # IMPORTANT: Do nothing for the first few timesteps because the simulator drops objects
                    # and we need to wait for them to fall.
                    if t < args.num_steps_wait:
                        obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
                        t += 1
                        continue

                    # IMPORTANT: rotate 180 degrees to match train preprocessing
                    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    wrist_img = np.ascontiguousarray(
                        obs["robot0_eye_in_hand_image"][::-1, ::-1]
                    )

                    # Save preprocessed image for replay video
                    replay_images.append(img)

                    state = np.concatenate(
                        (
                            obs["robot0_eef_pos"],
                            _quat2axisangle(obs["robot0_eef_quat"]),
                            obs["robot0_gripper_qpos"],
                        )
                    )

                    observation = { #
                        "observation.primary": np.expand_dims(
                            img, axis=0
                        ),  # (H, W, C), dtype=unit8, range(0-255)
                        "observation.wrist_image": np.expand_dims(
                            wrist_img, axis=0
                        ),  # (H, W, C)
                        "observation.state": np.expand_dims(state, axis=0),
                        "instruction": [str(task_description)],
                    }

                    # align key with model API
                    example_dict = {
                        "image": [
                            observation["observation.primary"][0],
                            observation["observation.wrist_image"][0],
                        ],
                        "lang": observation["instruction"][0],
                    }

                    start_time = time.time()
                    response = client_model.step(example=example_dict, step=step)
                    end_time = time.time()
                    logging.debug(f"Model step time: {end_time - start_time:.3f}s")

                    raw_action = response["raw_action"]

                    world_vector_delta = np.asarray(raw_action.get("world_vector"), dtype=np.float32).reshape(-1)
                    rotation_delta = np.asarray(raw_action.get("rotation_delta"), dtype=np.float32).reshape(-1)
                    open_gripper = np.asarray(raw_action.get("open_gripper"), dtype=np.float32).reshape(-1)
                    gripper = _binarize_gripper_open(open_gripper)

                    if not (world_vector_delta.size == 3 and rotation_delta.size == 3 and open_gripper.size == 1):
                        logging.warning(f"Unexpected action sizes: "
                                        f"wv={world_vector_delta.shape}, rot={rotation_delta.shape}, grip={gripper.shape}. "
                                        f"Falling back to LIBERO_DUMMY_ACTION.")
                        raise ValueError(
                            f"Invalid action sizes: world_vector={world_vector_delta.shape}, "
                            f"rotation_delta={rotation_delta.shape}, gripper={gripper.shape}"
                        )
                    else:
                        delta_action = np.concatenate([world_vector_delta, rotation_delta, gripper], axis=0)

                    # see ../robosuite/controllers/controller_factory.py
                    obs, reward, done, info = env.step(delta_action.tolist())
                    if done:
                        break
                    t += 1
                    step += 1

                task_episodes += 1
                total_episodes += 1
                disturb_res[category]["total_count"] += 1
                if done:
                    task_successes += 1
                    total_successes += 1
                    disturb_res[category]["success_count"] += 1

                # Save a replay video of the episode
                suffix = "success" if done else "failure"
                video_dir = _video_dir(args.video_out_path, eval_task.suite_name, multi_suite)
                video_dir.mkdir(parents=True, exist_ok=True)
                video_stem = f"rollout_{item_name}_episode{episode_idx}_{suffix}"
                if multi_suite:
                    video_stem = f"{eval_task.suite_name}_{video_stem}"
                if replay_images:
                    imageio.mimwrite(
                        video_dir / f"{video_stem}.mp4",
                        [np.asarray(x) for x in replay_images],
                        fps=25,
                    )

                logging.info(f"Success: {done}")
                logging.info(f"# episodes completed so far: {total_episodes}")
                logging.info(
                    f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)"
                )
        finally:
            if hasattr(env, "close"):
                env.close()

        # Log final results
        logging.info(
            f"Current task success rate: {_safe_rate(task_successes, task_episodes)}"
        )
        logging.info(
            f"Current total success rate: {_safe_rate(total_successes, total_episodes)}"
        )

    _write_results(args, suite_names, disturb_res)
    if total_episodes:
        logging.info(
            f"Total success rate: {_safe_rate(total_successes, total_episodes)}"
        )
    logging.info(f"Total episodes: {total_episodes}")


def _resolve_suite_names(args: Args) -> list[str]:
    raw_suite_names = args.task_suite_names.strip() or args.task_suite_name.strip()
    if raw_suite_names.lower() == "all":
        return list(DEFAULT_PLUS_SUITES)

    suite_names = [
        name.strip()
        for name in raw_suite_names.replace(";", ",").replace(" ", ",").split(",")
        if name.strip()
    ]
    if not suite_names:
        raise ValueError("No LIBERO task suites were provided.")

    unknown = [name for name in suite_names if name not in MAX_STEPS_BY_SUITE]
    if unknown:
        raise ValueError(f"Unknown task suite(s): {unknown}. Supported suites: {sorted(MAX_STEPS_BY_SUITE)}")
    return suite_names


def _validate_sharding(task_shard_id: int, num_task_shards: int) -> None:
    if num_task_shards < 1:
        raise ValueError(f"num_task_shards must be >= 1, got {num_task_shards}.")
    if task_shard_id < 0 or task_shard_id >= num_task_shards:
        raise ValueError(
            f"task_shard_id must be in [0, {num_task_shards}), got {task_shard_id}."
        )


def _load_suite_contexts(suite_names: list[str]) -> dict[str, SuiteContext]:
    benchmark_dict = benchmark.get_benchmark_dict()
    contexts = {}
    for suite_name in suite_names:
        task_suite = benchmark_dict[suite_name]()
        contexts[suite_name] = SuiteContext(
            suite_name=suite_name,
            task_suite=task_suite,
            max_steps=MAX_STEPS_BY_SUITE[suite_name],
            id2category=_load_task_mapping(suite_name),
        )
    return contexts


def _load_task_mapping(suite_name: str) -> dict[int, tuple[str, str]]:
    mapping_path = Path(benchmark.__file__).with_name("task_classification.json")
    with mapping_path.open() as f:
        task_mapping = json.load(f)[suite_name]

    id2category = {}
    for item in task_mapping:
        id2category[int(item["id"])] = (item["category"], item["name"])
    return id2category


def _build_eval_tasks(
    suite_contexts: dict[str, SuiteContext],
    task_ids: str,
) -> list[EvalTask]:
    if task_ids and len(suite_contexts) != 1:
        raise ValueError("--args.task-ids is only supported when evaluating one suite.")

    eval_tasks = []
    for suite_name, context in suite_contexts.items():
        selected_ids = _parse_task_ids(task_ids, context.task_suite.n_tasks)
        eval_tasks.extend(EvalTask(suite_name=suite_name, task_id=task_id) for task_id in selected_ids)
    return eval_tasks


def _parse_task_ids(task_ids: str, num_tasks: int) -> list[int]:
    if not task_ids or task_ids.lower() == "all":
        return list(range(num_tasks))

    selected_ids = []
    seen_ids = set()
    for raw_part in task_ids.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if "-" in part:
            start_text, end_text = part.split("-", 1)
            start_id, end_id = int(start_text), int(end_text)
            if end_id < start_id:
                raise ValueError(f"Invalid descending task id range: {part}")
            ids = range(start_id, end_id + 1)
        else:
            ids = [int(part)]
        for task_id in ids:
            if task_id < 0 or task_id >= num_tasks:
                raise ValueError(f"Task id {task_id} is outside valid range [0, {num_tasks}).")
            if task_id not in seen_ids:
                selected_ids.append(task_id)
                seen_ids.add(task_id)
    return selected_ids


def _shard_tasks(eval_tasks: list[EvalTask], task_shard_id: int, num_task_shards: int) -> list[EvalTask]:
    return [
        task
        for global_idx, task in enumerate(eval_tasks)
        if global_idx % num_task_shards == task_shard_id
    ]


def _ensure_category(results: dict[str, dict[str, int]], category: str) -> None:
    results.setdefault(category, {"total_count": 0, "success_count": 0})


def _safe_rate(success_count: int, total_count: int) -> float:
    return float(success_count) / float(total_count) if total_count else 0.0


def _video_dir(video_out_path: str, suite_name: str, multi_suite: bool) -> Path:
    base_path = Path(video_out_path)
    if multi_suite:
        return base_path / suite_name
    return base_path


def _write_results(args: Args, suite_names: list[str], results: dict[str, dict[str, int]]) -> None:
    result_path = _resolve_result_path(args, suite_names)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with result_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logging.info(f"Wrote result file: {result_path}")


def _resolve_result_path(args: Args, suite_names: list[str]) -> Path:
    if args.result_file:
        return Path(args.result_file)

    if len(suite_names) == 1:
        result_stem = suite_names[0]
    else:
        result_stem = "multi_" + "_".join(suite_names)

    if args.num_task_shards == 1:
        result_name = f"{result_stem}.json"
    else:
        result_name = f"{result_stem}.worker_{args.task_shard_id:03d}.json"
    return Path(args.log_path) / result_name


def _get_libero_env(task, resolution, seed):
    """Initializes and returns the LIBERO environment, along with the task description."""
    task_description = task.language
    task_bddl_file = (
        pathlib.Path(get_libero_path("bddl_files"))
        / task.problem_folder
        / task.bddl_file
    )
    env_args = {
        "bddl_file_name": str(task_bddl_file),
        "camera_heights": resolution,
        "camera_widths": resolution,
    }
    env = OffScreenRenderEnv(**env_args)
    env.seed(
        seed
    )  # IMPORTANT: seed seems to affect object positions even when using fixed initial state
    return env, task_description


def _quat2axisangle(quat):
    """
    Copied from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


if __name__ == "__main__":
    tyro.cli(eval_libero)
