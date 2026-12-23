"""Success-rate curve of an SFT run: every checkpoint, and the run's initial state (step 0), evaluated in the FORGE environment on the same fixed episodes.

    python -m scripts.eval_sft --run runs/sft/peg_insert/peg_insert_pi05_lora_teleop --n-episodes 50
    python -m scripts.eval_sft --run <run> --dry-run                      # what would be evaluated and what is already done: no GPU, no model, no server
    python -m scripts.eval_sft --run <run> --steps 0 1000 4000            # only these checkpoints (0 = the run's initial state)
    python -m scripts.eval_sft --run <run> --plot-only --title "Teleop demos"      # rebuild curve.json / .png / .pdf from the results on disk: no GPU, no server

Run it through jobs/job_eval_sft.sh (an env server is started for each checkpoint: Isaac Sim on the same GPU as the policy).

What is evaluated. `--run` is a run folder of scripts/sft.py (runs/sft/peg_insert/<name>, or a probe under runs/sft/probing/): its config.json gives the model YAML with its
overrides and normalisation statistics, and checkpoints/<step>/ the trained parameters. Step 0 is the run's own initial state: the same model, the same LoRA initialisation
(openpi's, drawn from the seed of the run's `sft` block in config.json), nothing trained: the point the curve starts from (`--no-initial` leaves it out). The normalisation statistics are the run's too: the file its model YAML names, which
the SFT copied into every checkpoint (checkpoints/<step>/assets/); the two are compared byte for byte before anything starts, and a difference is refused (check_norm_stats).

The episodes. One env server per checkpoint holds `--envs-per-server` K environments (default 100) that play their episodes TOGETHER: episode i is environment i % K of batch i // K, and
batch b starts with FORGE's real reset seeded `--seed` + b. With at most K episodes (the normal case) a checkpoint is ONE batch from a fresh server: every checkpoint starts from the very same K
states, and no start depends on what an earlier episode did. `--seed` (default 42) also generates the `--n-episodes` episode seeds ONCE (the way expo-ft does: episode_seeds.json, kept in the
output folder), which seed the policy's sampling noise: the noise of pi0.5 for the k-th chunk of episode i depends on (its seed, k) only. A chunk is executed `--replan` steps (default: half the
model's chunk, as expo-ft's 8 of 16) and the episode lasts at most `max_steps_per_episode` of the task YAML. K is part of the protocol (it fixes the start states): it cannot change in a folder. The model is called with the K rows, split in equal calls of at most `--model-batch` rows when K is
larger (memory; the time is linear in the rows, so the split is free); that too is part of the protocol.
More than K episodes means more batches in the same server: those start after other episodes and carry the small history dependence of docs/envs/isaaclab_env.md N1 (keep K >= --n-episodes).

Comparable evaluation (docs/eval/sft_eval.md). pi0-FAST decodes greedily; pi0.5's noise is per episode; the model is always called with K rows (one shape, rows of finished episodes repeated);
XLA's GPU kernels are set deterministic (XLA_FLAGS --xla_gpu_deterministic_ops=true, added here); each checkpoint gets a FRESH env server. The physics is bit-reproducible from a fresh server,
the cameras are not (two servers render images that differ by about 0.5 / 255 on average, from the first frame): the evaluation is comparable, not bit-reproducible: same starts, same
episode seeds, a standard error. Every episode records `start_sha` (identical for the same episode on any fresh server) and `traj_sha`, every checkpoint an `eval_sha`.

Resume. Re-run the SAME command. Each finished episode is a line of <output-dir>/results/<step>.jsonl, written the moment it ends: a checkpoint that was cut is continued with a fresh server
(the same K start states) in which only the missing episodes play, and its result and the curve are recomputed from the file as if nothing had happened. `single_attempt` in a result says
whether it took one attempt. Another --seed / --replan / --envs-per-server / task YAML / model than the folder's is refused. `--n-episodes` may grow (up to K without leaving the first batch):
the first seeds do not change, only the missing episodes are run. `--force` sets aside (`.prev1`, ...) the results of the checkpoints it evaluates and starts them over.

Parallel. `--workers N` (default 1: on one L40S two or three workers gave the same throughput as one, docs/eval/sft_eval.md section 6) evaluates N checkpoints at the same time: one thread per checkpoint, each with its own env server (a subprocess, own port and process group) and its own
policy (they share the compiled model and the base weights, so N workers cost N env servers plus one model in GPU memory). SIGTERM / SIGINT stop it cleanly: the episodes in progress are dropped,
every server is killed, the finished episodes are kept.
SEVERAL PROCESSES (jobs) on the same output folder are fine when they evaluate DIFFERENT checkpoints: the lock is per checkpoint (locks/<step>.lock), not per folder, so
`--steps 200` and `--steps 400` can run at the same time in two jobs, on two GPUs. The same checkpoint twice is refused. What the processes share is written under short locks
(eval_protocol.json with its attempts, the curve); results/<step>.jsonl, the server logs, the videos and the trajectories are one file (folder) per checkpoint. Keep one kind of GPU for the folder.

Trajectories. `--save-trajectories` writes, for every episode, the step-by-step readings and actions to <output-dir>/trajectories/<step>/ep_<episode>.npz, before the episode's line of
results/<step>.jsonl (which names the file in `trajectory`): joint_position (T+1, 7), gripper_position (T+1, 1), peg_socket_offset (T+1, 3), ft_force (T+1, 3), and, when the server sends them,
gripper_effort (T+1,) and tactile (T+1, 2, 7, 4); actions (T, 8), plan_index (T,) (the chunk each action came from); episode, seed, batch, env, success, steps. Row t of a reading is the one the
policy saw BEFORE action t, the last row is the state after the last action: rows 0..T-1 line up with `actions` the way the demonstration files do (docs/demos/demos.md), under the same names. No
image. It changes no episode and no result (not part of the protocol): the same folder can be evaluated with and without it, but an episode played without it has no file.

Whiteboard task (a task YAML with a `whiteboard:` block, configs/task/whiteboard_wipe.yaml). The share of the writing erased when each episode ends is recorded in its line of results/<step>.jsonl as `erased_fraction`
(0 to 1; `success` is that share reaching the task's `success_erased_fraction`), and results/<step>.json gets its mean, standard error and median (`erased_fraction_mean`, `_se`, `_median`) and the share of each
episode; the table printed at the end has a column for the mean. `--save-boards` draws the board of the first --board-episodes episodes of each checkpoint (the writing at the start and at the end, side by side)
in <output-dir>/boards/<step>/ep_<episode>_seed<seed>.png, and names the file in `board`. Nothing changes for the other tasks, and neither option is part of the protocol.

Altered taxels (docs/studies/touch_experiments.md). `--touch-perturb NAME --touch-stats assets/touch_stats/<task>/<set>.json` gives the policy taxels altered the way a worn or different
sensor would read them (src/touch/perturb.py: noise_0.1, noise_0.3, gain_10, gain_30, dead_10, dead_25, finger_off; clean = none), per episode: the dead pads and the gains of an episode are fixed for
the whole episode and are a function of the episode's seed and `--touch-perturb-seed` alone, so every model is evaluated against the same sensor failures on the same episodes. The condition, the statistics
file (its sha256) and the seed are in the protocol: ONE condition per --output-dir (e.g. <run>/eval_500_dead_25). The trajectories, the videos and the progress are what the environment sent, not what
the policy was given. A model that does not read the taxels as they are (no taxels, `input: zeros` or `constant`) is refused: its evaluation would be the unaltered one again.

Output (--output-dir, default <run>/eval): eval_protocol.json (what the results were made with, and one entry per attempt), episode_seeds.json, results/<step>.jsonl and .json,
locks/ (the locks above), eval.lock (held shared by every evaluation, see acquire_step_locks), logs/server_<step>.log, videos/<step>/ with --save-videos, trajectories/<step>/ with
--save-trajectories, boards/<step>/ with --save-boards (whiteboard); curve.json / curve.png / curve.pdf in --curve-dir (default: the output folder).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import yaml

from scripts.sft import enable_compilation_cache, parse_assignments
from src.eval import episodes as E
from src.eval.curve import write_curve
from src.eval.sweep import Job, Sweep, gpu_name, kill_all_servers, make_server_factory
from src.models.interface import ROOT, norm_stats_source
from src.models.settings import parse_model_settings
from src.touch import feature_stats as feature_stats_mod
from src.touch import perturb as perturb_mod
from src.touch import stats as touch_stats_mod

RECIPE = "batched-v1"                        # K environments per server, one reset per checkpoint, pi0.5 noise per (episode, chunk), model batch of K, fresh server per checkpoint
DEFAULT_ENVS_PER_SERVER = 100
# Most rows of one model call (`OpenPIPolicy.max_rows`): a larger batch is split in equal calls. Measured on an L40S with the policy limited to half the card (12 Nov. 2026, scripts/probe_batch_cost.py):
# pi0.5 fits 64 rows (14.2 GiB) and not 100; pi0-FAST fits 16 rows (13.3 GiB) and not 20 (prefill logits).
DEFAULT_MODEL_BATCH = {"pi05": 64, "pi0": 64, "pi0_fast": 16}
DEFAULT_TASK = "configs/task/peg_insert_forge.yaml"         # the task of every run that does not record one (all the PegInsert runs made before the `task` key of the SFT experiments)
XLA_DETERMINISTIC = "--xla_gpu_deterministic_ops=true"
FORBIDDEN_ENV_SET = ("num_envs", "server_port")                     # num_envs: --envs-per-server
NORM_STATS_FILE = "norm_stats.json"
LOCKS_DIR = "locks"                                                  # <output-dir>/locks/<step>.lock, protocol.lock, curve.lock


# -- the run and its checkpoints -------------------------------------------------------------------------------------------------------
def run_roots(kind: str, root: Optional[Path] = None) -> List[Path]:
    """The folders that hold runs of a kind ("sft" or "rl"): runs/<kind>/<task>/ for every task that has some (peg_insert, gear_mesh, nut_thread, ...), the probes (probing) last."""
    folders = [p for p in ((root or ROOT) / "runs" / kind).glob("*") if p.is_dir()]
    return sorted(folders, key=lambda p: (p.name == "probing", p.name))


def resolve_task_config(requested: Optional[str], *recorded: Optional[str]) -> Path:
    """The env server YAML: the one asked for (--task-config), else the first that a run recorded (the SFT run's `task`, the RL run's `task_config`), else DEFAULT_TASK.
    Absolute, or relative to the repository; it has to exist."""
    chosen = requested or next((r for r in recorded if r), None) or DEFAULT_TASK
    path = Path(chosen) if Path(chosen).is_absolute() else ROOT / chosen
    if not path.is_file():
        raise SystemExit(f"no task YAML {path}")
    return path


def find_run_dir(name_or_path: str) -> Path:
    """A run given as a path (absolute, or relative to where the command runs or to the repository) or as its folder name under runs/sft/<task>/ (peg_insert, gear_mesh, nut_thread, probing, ...)."""
    for candidate in (Path(name_or_path), ROOT / name_or_path, *(folder / name_or_path for folder in run_roots("sft", ROOT))):
        if (candidate / "config.json").exists():
            return candidate.resolve()
    raise SystemExit(f"no SFT run {name_or_path!r} (looked for config.json at that path and under runs/sft/*/)")


def run_seed(config: dict) -> int:
    """The `seed` the run was trained with (the `sft` block of its config.json): it fixes the LoRA initialisation, which is the run's step 0. A run without one (an adopted expo-ft
    checkpoint holds every weight, its seed does not matter) gets 0."""
    block = config.get("sft") or {}
    return int(block.get("seed", 0))


def discover_checkpoints(run_dir: Path) -> Dict[int, Path]:
    """step -> folder, for the numeric folders of <run>/checkpoints that are complete (meta.json is written last)."""
    found: Dict[int, Path] = {}
    folder = run_dir / "checkpoints"
    if folder.is_dir():
        for entry in folder.iterdir():
            if entry.is_dir() and entry.name.isdigit() and (entry / "meta.json").exists():
                found[int(entry.name)] = entry
    return dict(sorted(found.items()))


def select_jobs(found: Dict[int, Path], steps: Optional[List[int]], no_initial: bool) -> List[Job]:
    """The checkpoints to evaluate, by step. Without --steps: the initial state (step 0) and every checkpoint found. With --steps: exactly those (an unknown one is an error)."""
    if steps:
        wanted = sorted(set(steps))
        missing = [s for s in wanted if s != 0 and s not in found]
        if missing:
            raise SystemExit(f"--steps {missing} not found among the checkpoints: {sorted(found)}")
    else:
        wanted = ([] if no_initial else [0]) + list(found)
    return [Job(label=str(s), step=s, checkpoint=None if s == 0 else found[s]) for s in wanted]


# -- protocol ---------------------------------------------------------------------------------------------------------------------------
def task_settings(task_config: Path, env_set: List[str], envs_per_server: int = 1) -> dict:
    """The task YAML with the `--env-set KEY=VALUE` overrides applied, as the server will read it (`envs_per_server` environments)."""
    task = yaml.safe_load(Path(task_config).read_text()) or {}
    for key, value in parse_assignments(env_set).items():
        if key in FORBIDDEN_ENV_SET:
            raise SystemExit(f"--env-set {key}: set by this script (--envs-per-server, a free port)")
        task[key] = value
    task["num_envs"] = int(envs_per_server)
    task.pop("server_port", None)
    return task


def resolve_model_batch(requested: Optional[int], model_cfg: dict) -> int:
    """`--model-batch`, or the default of the model's family."""
    value = DEFAULT_MODEL_BATCH.get(model_cfg.get("family"), 64) if requested is None else int(requested)
    if value < 1:
        raise SystemExit("--model-batch must be at least 1")
    return value


def build_protocol(args, run_dir: Path, model_cfg: dict, task: dict) -> dict:
    horizon = int(model_cfg["action_horizon"])
    replan = int(args.replan) if args.replan else max(1, horizon // 2)
    if not 1 <= replan <= horizon:
        raise SystemExit(f"--replan {replan}: between 1 and the model's chunk length ({horizon})")
    stats = norm_stats_path(model_cfg)
    return {"recipe": RECIPE, "master_seed": int(args.seed), "replan": replan, "max_steps": int(task["max_steps_per_episode"]), "num_envs": int(args.envs_per_server),
            "model_batch": resolve_model_batch(args.model_batch, model_cfg), "model_cfg": model_cfg, "norm_stats_sha": file_sha(stats) if stats else None, "task": task, "run": str(run_dir)}


def file_sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def touch_setup(args, model_cfg: dict):
    """(entries of the protocol, the TactilePerturber or None) for what the evaluation does with touch (docs/studies/touch_experiments.md):
      * a model with `input: constant` reads its constant from a touch statistics file: its sha256 is in the protocol (`touch_stats_sha`), the file must be there;
      * a model with `features: extracted` scales its features with the statistics file of its demonstrations: its sha256 is in the protocol (`touch_features_sha`), the file must be there;
      * `--touch-perturb NAME` (a preset of src/touch/perturb.py) alters the taxels the policy is given, per episode, with the standard deviations of `--touch-stats`: the condition, the file
        and the seed are in the protocol (`touch_perturb`), so a folder holds one condition and never a mix. Refused for a model that does not read the taxels as they are (it would
        be a wasted evaluation of an unchanged policy). Without them nothing is added: the protocols of earlier evaluations stay valid."""
    settings = parse_model_settings(model_cfg)
    extra: dict = {}
    constants = {}
    for name, spec in settings.touch_specs.items():
        if spec.input == "constant":
            path = touch_stats_mod.resolve(spec.touch_stats)
            if not path.is_file():
                raise SystemExit(f"touch statistics not found: {path} ({name}.touch_stats of the run's model YAML)")
            constants[name] = file_sha(path)
    if constants:
        extra["touch_stats_sha"] = constants
    features = {}
    for name, spec in settings.touch_specs.items():
        if spec.extracted and spec.input in ("real", "shuffled"):
            path = feature_stats_mod.resolve(spec.feature_stats)
            if not path.is_file():
                raise SystemExit(f"feature statistics not found: {path} ({name}.feature_stats of the run's model YAML)")
            features[name] = file_sha(path)
    if features:
        extra["touch_features_sha"] = features
    perturber = None
    if args.touch_perturb:
        spec = settings.action_head.touch
        if not (spec.use_tactile and spec.input in ("real", "shuffled")):
            raise SystemExit("--touch-perturb alters the taxels the policy reads, and this model does not read them as they are (no taxels, or `input: zeros` / `constant`): the evaluation would "
                             "be the unaltered policy again")
        if not args.touch_stats:
            raise SystemExit("--touch-perturb needs --touch-stats, the touch statistics file of the demonstrations (python -m scripts.demos.compute_touch_stats)")
        try:
            condition = perturb_mod.preset(args.touch_perturb)
            path = touch_stats_mod.resolve(args.touch_stats)
            perturber = perturb_mod.TactilePerturber.from_stats(condition, path, args.touch_perturb_seed)
        except (ValueError, FileNotFoundError) as e:
            raise SystemExit(str(e))
        extra["touch_perturb"] = {"name": args.touch_perturb, "condition": dataclasses.asdict(condition), "stats": str(path), "stats_sha": file_sha(path),
                                  "seed": int(args.touch_perturb_seed)}
    elif args.touch_stats:
        raise SystemExit("--touch-stats is for --touch-perturb")
    return extra, perturber


def norm_stats_path(model_cfg: dict) -> Optional[Path]:
    """The normalisation statistics file the run's model YAML (as the run saved it) names; None without the block (the base checkpoint's own, DROID's). The policy of this
    evaluation reads exactly this file (src/models/loading.py), the same way the SFT did."""
    source = norm_stats_source(model_cfg)
    if source is None:
        return None
    folder, asset_id = source
    path = folder / asset_id / NORM_STATS_FILE
    if not path.is_file():
        raise SystemExit(f"the run's model YAML names normalisation statistics that are not there: {path}")
    return path


def check_norm_stats(model_cfg: dict, jobs: List[Job]) -> dict:
    """Refuse to evaluate with other normalisation statistics than the ones the run trained with. The SFT copies the file it used into every checkpoint
    (checkpoints/<step>/assets/<asset id>/norm_stats.json); the evaluation reads the file the YAML names, so the two are compared byte for byte, for every checkpoint to be evaluated
    (step 0 is built from the same YAML, nothing to compare). Without a `norm_stats` block both sides use the base checkpoint's own statistics."""
    path = norm_stats_path(model_cfg)
    if path is None:
        return {"source": None, "sha256": None, "verified": []}
    sha = file_sha(path)
    _, asset_id = norm_stats_source(model_cfg)
    problems, verified = [], []
    for job in jobs:
        if job.checkpoint is None:
            continue
        copy = Path(job.checkpoint) / "assets" / asset_id / NORM_STATS_FILE
        if not copy.is_file():
            problems.append(f"step {job.step}: no copy of the statistics in the checkpoint ({copy})")
        elif file_sha(copy) != sha:
            problems.append(f"step {job.step}: the checkpoint's copy ({copy}) is not the file the YAML names")
        else:
            verified.append(job.step)
    if problems:
        raise SystemExit(f"the normalisation statistics of the evaluation ({path}, sha256 {sha[:12]}) are not the ones the run was trained with:\n  " + "\n  ".join(problems)
                         + "\nThe statistics saved in a checkpoint are the ones it was trained with: put them back in the folder the YAML names, or evaluate with the YAML the run used.")
    return {"source": str(path), "sha256": sha, "verified": verified}


def with_deterministic_xla(flags: str) -> str:
    """`flags` (the XLA_FLAGS of the environment) with XLA's deterministic GPU ops added once."""
    return flags if XLA_DETERMINISTIC in flags.split() else (flags + " " + XLA_DETERMINISTIC).strip()


def git_commit() -> Optional[str]:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=20).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def acquire_run_lock(output_dir: Path):
    """One evaluation at a time per output folder (two would append to the same files). Returns the open file (keep it open); a filesystem without locks only warns."""
    import fcntl
    output_dir.mkdir(parents=True, exist_ok=True)
    handle = open(output_dir / "eval.lock", "w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"another evaluation is running on {output_dir} (eval.lock is held): wait for it, or use another --output-dir")
    except OSError as e:
        print(f"WARNING: could not lock {output_dir / 'eval.lock'} ({e!r}): do not start two evaluations on the same folder", flush=True)
    return handle


def acquire_step_locks(output_dir: Path, labels: List[str]) -> list:
    """One evaluation at a time per CHECKPOINT of an output folder (two would append to the same results/<label>.jsonl), not per folder: several jobs may evaluate different
    checkpoints of the same run at the same time. Returns the open files (keep them open until the process ends); a filesystem without locks only warns.
      locks/<label>.lock   exclusive, one per checkpoint to evaluate; one that is held is refused with the list of the checkpoints that are busy;
      eval.lock            SHARED: every evaluation of this kind holds it, so that a process that locks the whole folder (acquire_run_lock: eval_rl.py, the probes, an older
                           version of this script) and one of these exclude each other instead of mixing their files."""
    import fcntl
    output_dir.mkdir(parents=True, exist_ok=True)
    handles, busy, warned = [], [], False

    def release() -> None:
        for h in handles:
            h.close()

    whole = open(output_dir / "eval.lock", "w")
    try:
        fcntl.flock(whole, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        whole.close()
        raise SystemExit(f"another evaluation holds the whole folder {output_dir} (eval.lock is held exclusively: an older version of this script, or eval_rl): wait for it, or use another --output-dir")
    except OSError as e:
        warned = True
        print(f"WARNING: could not lock {output_dir / 'eval.lock'} ({e!r}): do not start two evaluations of the same checkpoint", flush=True)
    handles.append(whole)
    (output_dir / LOCKS_DIR).mkdir(parents=True, exist_ok=True)
    for label in labels:
        handle = open(output_dir / LOCKS_DIR / f"{label}.lock", "w")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            busy.append(label)
            handle.close()
            continue
        except OSError as e:
            if not warned:
                warned = True
                print(f"WARNING: could not lock {output_dir / LOCKS_DIR} ({e!r}): do not start two evaluations of the same checkpoint", flush=True)
        handles.append(handle)
    if busy:
        release()
        raise SystemExit(f"another evaluation is running on step(s) {', '.join(busy)} of {output_dir} (locks/<step>.lock is held): wait for it, or evaluate other --steps")
    return handles


@contextmanager
def folder_lock(output_dir: Path, name: str) -> Iterator[None]:
    """A short critical section shared by every evaluation of an output folder (locks/<name>.lock, WAITING for the others): what they all write together, i.e. eval_protocol.json
    (read, check, add an attempt, write back) and the curve (read the results, draw, write). A filesystem without locks only runs without."""
    import fcntl
    (Path(output_dir) / LOCKS_DIR).mkdir(parents=True, exist_ok=True)
    handle = open(Path(output_dir) / LOCKS_DIR / f"{name}.lock", "w")
    try:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX)
        except OSError:
            pass
        yield
    finally:
        handle.close()


def write_curve_locked(results_dir: Path, curve_dir: Path, output_dir: Path, title: Optional[str], name: str) -> list:
    """write_curve under the folder's curve lock: the results are read INSIDE it, so the last curve written has every result that was complete before it."""
    with folder_lock(output_dir, "curve"):
        return write_curve(results_dir, curve_dir, title, name=name)


def set_aside(path: Path) -> Optional[Path]:
    """Rename `path` to <name>.prev<k> (the first k that is free): nothing is ever overwritten or deleted. None when `path` does not exist."""
    if not path.exists():
        return None
    k = 1
    while path.with_name(f"{path.name}.prev{k}").exists():
        k += 1
    target = path.with_name(f"{path.name}.prev{k}")
    path.rename(target)
    return target


# -- report ------------------------------------------------------------------------------------------------------------------------------
def progress_of(output_dir: Path, jobs: List[Job], seeds: List[int]) -> Dict[str, int]:
    return {j.label: sum(1 for i in E.EpisodeLog(output_dir / "results" / f"{j.label}.jsonl").load() if i < len(seeds)) for j in jobs}


def print_table(results_dir: Path) -> None:
    from src.eval.curve import load_entries
    entries = load_entries(results_dir)
    if not entries:
        return
    wb = any("erased_fraction_mean" in e for e in entries)                  # whiteboard: one more column, the mean share of the writing erased when the episodes ended
    print(f"\n{'step':>6} {'success':>9} {'SE':>6} {'Wilson 95 %':>16} {'episodes':>9} {'invalid starts':>15}" + (f" {'erased (mean)':>14}" if wb else "") + "  attempts  eval_sha")
    for e in entries:
        lo, hi = e["wilson95"]
        invalid = f"{e['n_invalid_starts']}/{e['n_start_checked']}" if e.get("n_start_checked") else "-"          # GearMesh: starts where the gear is held too high; "-": not checked
        erased = f" {100 * e['erased_fraction_mean']:>13.1f}%" if "erased_fraction_mean" in e else (f" {'-':>14}" if wb else "")
        print(f"{e['step']:>6} {100 * e['success_rate']:>8.1f}% {100 * e['success_se']:>5.1f}% {f'[{100 * lo:.0f}, {100 * hi:.0f}]':>16} {e['n_episodes']:>9} {invalid:>15}{erased}  "
              f"{'1' if e['single_attempt'] else 'several':>8}  {e['eval_sha']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, metavar="RUN", help="an SFT run: its path, or its folder name under runs/sft/<task>/ (peg_insert, gear_mesh, nut_thread) or runs/sft/probing/")
    ap.add_argument("--n-episodes", type=int, default=50, help="episodes per checkpoint (default 50, expo-ft's); may grow between runs")
    ap.add_argument("--seed", type=int, default=E.DEFAULT_SEED, help="master seed of the fixed episode list (default 42)")
    ap.add_argument("--steps", type=int, nargs="+", metavar="STEP", help="only these checkpoints (0 = the run's initial state); default: 0 and every checkpoint of the run")
    ap.add_argument("--no-initial", action="store_true", help="leave the initial state (step 0) out of the default list")
    ap.add_argument("--output-dir", metavar="DIR", help="where the evaluation data goes (default: <run>/eval)")
    ap.add_argument("--curve-dir", metavar="DIR", help="where curve.json / curve.png / curve.pdf go (default: the output folder)")
    ap.add_argument("--envs-per-server", type=int, default=DEFAULT_ENVS_PER_SERVER, metavar="K",
                    help=f"environments in each server, playing together (default {DEFAULT_ENVS_PER_SERVER}); at least --n-episodes keeps a checkpoint in ONE batch. Fixed by the folder's protocol")
    ap.add_argument("--model-batch", type=int, metavar="M", help=f"most rows of one model call (default by family: {DEFAULT_MODEL_BATCH}); a batch of K rows is split in equal calls of at most M rows "
                    "(the model's time is linear in the rows, so it costs nothing; it is the model's memory that limits M). Part of the protocol: it changes the shapes the model is compiled for")
    ap.add_argument("--workers", type=int, default=1, help="checkpoints evaluated at the same time (default 1): one thread, one env server and one policy each")
    ap.add_argument("--replan", type=int, help="steps executed per chunk before the model is called again (default: half the model's chunk)")
    ap.add_argument("--task-config", default=None, help=f"env server YAML (default: the task the SFT run recorded in its config.json, {DEFAULT_TASK} when it recorded none)")
    ap.add_argument("--env-set", action="append", default=[], metavar="KEY=VALUE", help="override a key of the task YAML for the servers (not num_envs / server_port)")
    ap.add_argument("--save-videos", action="store_true", help="videos of the first --video-episodes episodes of each checkpoint in <output-dir>/videos/<step>/")
    ap.add_argument("--video-episodes", type=int, default=5, help="how many episodes of a checkpoint are filmed with --save-videos (default 5)")
    ap.add_argument("--video-dir", metavar="DIR", help="parent folder of the videos (implies --save-videos)")
    ap.add_argument("--save-boards", action="store_true", help="whiteboard task: a picture of the board (the writing at the start and at the end) of the first --board-episodes episodes of each checkpoint in <output-dir>/boards/<step>/")
    ap.add_argument("--board-episodes", type=int, default=5, help="how many episodes of a checkpoint get a picture of the board with --save-boards (default 5)")
    ap.add_argument("--save-trajectories", action="store_true", help="the step-by-step readings and actions of every episode in <output-dir>/trajectories/<step>/ep_<episode>.npz (no image; see the module's docstring)")
    ap.add_argument("--title", help="title of the plot (small font, wrapped); default: 'Eval success rate vs. checkpoint — <run name>'")
    ap.add_argument("--plot-only", action="store_true", help="only rebuild curve.json / .png / .pdf from the results on disk")
    ap.add_argument("--force", action="store_true", help="set aside the results of the selected checkpoints (.prev1, ...) and evaluate them from scratch")
    ap.add_argument("--dry-run", action="store_true", help="print what would be evaluated and what is already done; load nothing")
    ap.add_argument("--ready-timeout", type=float, default=1800.0, help="seconds an env server may take to start (default 1800)")
    ap.add_argument("--touch-perturb", metavar="NAME", help=f"alter the taxels the policy is given, per episode (src/touch/perturb.py): one of {list(perturb_mod.PRESETS)}. Needs --touch-stats and a model that reads "
                                                            "the taxels; use ONE --output-dir per condition (it is in the protocol)")
    ap.add_argument("--touch-stats", metavar="FILE", help="touch statistics file (assets/touch_stats/<task>/<set>.json) whose standard deviations scale the noise of --touch-perturb")
    ap.add_argument("--touch-perturb-seed", type=int, default=0, help="seed of the alterations (default 0): the same seed gives every model the same sensor failures on the same episode")
    args = ap.parse_args(argv)

    run_dir = find_run_dir(args.run)
    run_config = json.loads((run_dir / "config.json").read_text())
    model_cfg = run_config["model_cfg"]
    output_dir = Path(args.output_dir).resolve() if args.output_dir else run_dir / "eval"
    curve_dir = Path(args.curve_dir).resolve() if args.curve_dir else output_dir
    results_dir = output_dir / "results"
    title = args.title

    if args.plot_only:
        entries = write_curve_locked(results_dir, curve_dir, output_dir, title, run_dir.name)
        if not entries:
            raise SystemExit(f"no complete result in {results_dir}")
        print_table(results_dir)
        print(f"curve: {curve_dir / 'curve.png'}, {curve_dir / 'curve.pdf'}, {curve_dir / 'curve.json'}")
        return 0

    found = discover_checkpoints(run_dir)
    jobs = select_jobs(found, args.steps, args.no_initial)
    if not jobs:
        raise SystemExit(f"{run_dir} has no checkpoint yet (checkpoints/<step>/meta.json)")
    task_config = resolve_task_config(args.task_config, run_config.get("task"))
    if args.envs_per_server < 1:
        raise SystemExit("--envs-per-server must be at least 1")
    task = task_settings(task_config, args.env_set, args.envs_per_server)
    protocol = build_protocol(args, run_dir, model_cfg, task)
    touch_extra, perturber = touch_setup(args, model_cfg)
    protocol.update(touch_extra)
    norm = check_norm_stats(model_cfg, jobs)
    protocol_path = output_dir / E.PROTOCOL_FILE
    saved = json.loads(protocol_path.read_text()) if protocol_path.exists() else None
    try:
        if saved is not None:
            E.check_protocol(saved, protocol)
        seeds = E.make_seeds(args.seed, args.n_episodes) if args.dry_run else E.load_or_create_seeds(output_dir, args.seed, args.n_episodes)
    except ValueError as e:
        raise SystemExit(str(e))

    done = progress_of(output_dir, jobs, seeds)
    print(f"run {run_dir}\nmodel {model_cfg['name']} ({model_cfg['family']}), chunk {model_cfg['action_horizon']}, replan {protocol['replan']}, episodes of at most {protocol['max_steps']} steps, at most {protocol['model_batch']} rows per model call")
    print(f"{len(seeds)} episodes per checkpoint, master seed {args.seed}, {args.envs_per_server} environments per server, {args.workers} worker(s); data in {output_dir}, curve in {curve_dir}")
    if len(seeds) > args.envs_per_server:
        print(f"WARNING: {len(seeds)} episodes in servers of {args.envs_per_server} environments: batches after the first start after other episodes (small history dependence, "
              f"docs/envs/isaaclab_env.md N1); --envs-per-server {len(seeds)} or more keeps one batch (set it from the first run on: it is fixed by the protocol)")
    if norm["source"] is None:
        print("normalisation statistics: the base checkpoint's own (the model YAML has no norm_stats block), as in the SFT")
    else:
        print(f"normalisation statistics: {norm['source']} (sha256 {norm['sha256'][:12]}), identical to the copy saved in {len(norm['verified'])} checkpoint(s) to evaluate, "
              f"as in the SFT")
    if perturber is not None:
        print(f"touch perturbation: {args.touch_perturb} = {perturber.describe()}")
    if "touch_stats_sha" in touch_extra:
        print(f"touch: constant input from {sorted(touch_extra['touch_stats_sha'])} (statistics file sha256 in the protocol)")
    if "touch_features_sha" in touch_extra:
        print(f"touch: extracted features scaled with the statistics file of {sorted(touch_extra['touch_features_sha'])} (sha256 in the protocol)")
    for j in jobs:
        where = "initial state of the run" if j.checkpoint is None else str(j.checkpoint.relative_to(run_dir))
        print(f"  step {j.step:>6}: {done[j.label]:>4}/{len(seeds)} episodes done   ({where})")
    if args.dry_run:
        return 0

    locks = acquire_step_locks(output_dir, [j.label for j in jobs])          # noqa: F841  (held until the process ends)
    if args.force:
        for j in jobs:
            for name in (f"{j.label}.jsonl", f"{j.label}.json"):
                moved = set_aside(results_dir / name)
                if moved:
                    print(f"--force: {name} set aside as {moved.name}")
            moved = set_aside(output_dir / E.TRAJECTORY_DIR / j.label)
            if moved:
                print(f"--force: {E.TRAJECTORY_DIR}/{j.label} set aside as {moved.name}")
    os.environ["XLA_FLAGS"] = with_deterministic_xla(os.environ.get("XLA_FLAGS", ""))                # before JAX is imported (load_model below)
    gpu = gpu_name()
    with folder_lock(output_dir, "protocol"):                                # the other jobs of this folder read and write the same two files: one at a time, and read again here
        saved = json.loads(protocol_path.read_text()) if protocol_path.exists() else None
        try:
            if saved is not None:
                E.check_protocol(saved, protocol)
            E.load_or_create_seeds(output_dir, args.seed, args.n_episodes)
        except ValueError as e:
            raise SystemExit(str(e))
        attempts = list((saved or {}).get("attempts", []))
        attempt = len(attempts) + 1
        attempts.append({"attempt": attempt, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "host": socket.gethostname(), "gpu": gpu, "xla_flags": os.environ["XLA_FLAGS"],
                         "git": git_commit(), "slurm_job": os.environ.get("SLURM_JOB_ID"), "labels": [j.label for j in jobs], "workers": args.workers, "n_episodes": len(seeds)})
        E.atomic_write_json(protocol_path, {**protocol, "attempts": attempts})
    previous_gpus = sorted({a["gpu"] for a in attempts[:-1]} - {gpu})
    if previous_gpus:
        print(f"WARNING: earlier attempts of this folder ran on {previous_gpus}, this one on {gpu}: the bits of the physics may differ between GPU models (N4); keep one curve on one kind of GPU")

    stop = threading.Event()

    def on_signal(signum, _frame):
        if stop.is_set():                                                    # a second signal: no more patience
            kill_all_servers(2.0)
            os._exit(130)
        print(f"\nsignal {signum}: stopping (episodes in progress are dropped, the servers are killed, what is finished is kept) ...", flush=True)
        stop.set()

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    enable_compilation_cache()
    from src.algos import sft as sft_mod
    from src.models import load_model
    print(f"loading the model ({model_cfg['name']}), XLA_FLAGS={os.environ['XLA_FLAGS']}", flush=True)
    base = load_model(model_cfg, seed=run_seed(run_config))                  # the LoRA initialisation of the run's own seed: its step 0
    initial = base.state                                                     # the run's initial state: the policy as loaded
    base.max_rows = protocol["model_batch"]                                   # forks (one per worker) inherit it

    def prepare(policy, job: Job) -> None:
        policy.set_state(initial)                                            # the weights of no other checkpoint leak in
        if job.checkpoint is not None:
            meta = sft_mod.load_checkpoint(policy, job.checkpoint)
            if int(meta.get("step", job.step)) != job.step:
                raise ValueError(f"{job.checkpoint} says it is step {meta.get('step')}")

    def on_complete(job: Job, summary: dict) -> None:
        try:
            write_curve_locked(results_dir, curve_dir, output_dir, title, run_dir.name)
        except Exception as e:  # noqa: BLE001  a plotting problem must not stop the evaluation
            print(f"[{job.label}] the curve could not be drawn: {e!r} (python -m scripts.eval_sft --run ... --plot-only redoes it)", flush=True)

    def say(msg: str) -> None:
        print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)

    video_dir = Path(args.video_dir).resolve() if args.video_dir else (output_dir / "videos" if args.save_videos else None)
    sweep = Sweep(output_dir=output_dir, jobs=jobs, seeds=seeds, replan=protocol["replan"], max_steps=protocol["max_steps"], workers=args.workers,
                  policy_factory=lambda: base.fork(0), prepare=prepare,
                  server_factory=make_server_factory(task_config, args.env_set, output_dir / "logs", num_envs=args.envs_per_server),
                  attempt=attempt, gpu=gpu, stop=stop, on_complete=on_complete, video_dir=video_dir, ready_timeout_s=args.ready_timeout, say=say,
                  master_seed=args.seed, envs_per_server=args.envs_per_server, video_episodes=args.video_episodes,
                  trajectory_dir=output_dir / E.TRAJECTORY_DIR if args.save_trajectories else None, touch_perturber=perturber,
                  whiteboard="whiteboard" in task, board_dir=output_dir / "boards" if args.save_boards else None, board_episodes=args.board_episodes)
    result = sweep.run()
    try:
        write_curve_locked(results_dir, curve_dir, output_dir, title, run_dir.name)
    except Exception as e:  # noqa: BLE001
        print(f"the curve could not be drawn: {e!r}", flush=True)
    print_table(results_dir)
    print(f"\ncomplete: {result.complete}; incomplete: {result.incomplete}; failed: {result.failed}")
    if result.failed:
        return 1
    if result.stopped and result.incomplete:
        print("stopped before the end: run the same command again, only the missing episodes are evaluated")
        return 0
    print(f"curve: {curve_dir / 'curve.png'}, {curve_dir / 'curve.pdf'}, {curve_dir / 'curve.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
