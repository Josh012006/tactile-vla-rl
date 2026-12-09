"""The touch experiments (docs/studies/touch_experiments.md): the configs, the paths and the commands, from ONE description. CPU, standard library only.

    python -m scripts.study.touch_experiments --list                         # the 48 configs (16 per task: E1 x 2 models x 3 demonstration types, E2 to E6 x 2 models x teleop; 144 runs with the 3 seeds)
    python -m scripts.study.touch_experiments --write                        # (re)write configs/experiment/sft/<task>/touch/*.yaml
    python -m scripts.study.touch_experiments --check                        # fail if a file differs from what this script writes (the tests run it)
    python -m scripts.study.touch_experiments --commands stats               # the touch statistics to compute (E4, E5 and the altered evaluations need the teleop ones)
    python -m scripts.study.touch_experiments --commands train --task peg_insert --seeds 42 43 44 [--experiment E4 E5] [--time 12:00:00]
    python -m scripts.study.touch_experiments --commands eval --task peg_insert --seeds 42 [--time 06:00:00] [--steps 3600 3800 4000]

The design (the table is in the study document):
    E1 taxels_force  real taxels + measured force         teleop, scripted, noisy      compared with the no-touch SFT of the same type
    E2 taxels        real taxels                            teleop                       compared with the no-touch SFT of teleop, and with E1 teleop
    E3 force         measured force (wrist force + grip)    teleop                       compared with the no-touch SFT of teleop, and with E1 teleop
    E4 constant      a constant instead of the taxels       teleop                       compared with E2 teleop
    E5 robust        real taxels, altered during training   teleop                       compared with E2 teleop (and under altered evaluation)
    E6 shuffled      the taxels of another row of the batch teleop                       compared with E2 teleop
Per task: 2 models x 3 seeds x (3 + 1 + 1 + 1 + 1 + 1) = 48 runs (E1 on the three demonstration types, E2 to E6 on teleop only); this script writes the seed-42 config of each (the other seeds are `--set seed=43` on the command line: `name_for_seed`
changes the `_seed<N>` suffix of the run name).

The normalisation statistics of a touch run are those of its own demonstrations, the same as the no-touch SFT of the same model and demonstration type: `assets/norm_stats/<task>/<model>_<set>`
(`norm_stats.dir` / `norm_stats.asset_id`, copied from the baseline YAML). The touch statistics (`assets/touch_stats/<task>/<set>.json`, `scripts/demos/compute_touch_stats.py`) are needed by the
runs that use them only (E4's constant, E5's alterations) and by the evaluations with altered taxels: those of the TELEOP demonstrations, every model of the study having been trained on them there.
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]

SEED = 42                          # the seed written in the configs; the other seeds are given on the command line
SEEDS = (42, 43, 44)
NUM_DEMOS = 50
SFT_TIME = "12:00:00"              # an upper limit, not a measure: 4001 steps took about 10 h on an L40S without touch (jobs/job_sft_lora.sh); touch runs are not measured yet. The job writes its resume snapshot before it
EVAL_TIME = "06:00:00"             # a limit for ONE job: the same command again continues where it stopped (docs/eval/sft_eval.md)
EVAL_EPISODES = 500
EVAL_SEED = 42
PERTURB_SEED = 0                   # the seed of the altered evaluations (the same for every model: the same sensor failures on the same episodes)
PERTURBED_STEPS = (3600, 3800, 4000)       # the checkpoints of the altered evaluations (the end of the window of the primary outcome, docs/studies/q1_demo_properties.md section 5)
CONDITIONS = ("clean", "noise_0.1", "noise_0.3", "gain_10", "gain_30", "dead_10", "dead_25", "finger_off")        # src/touch/perturb.py PRESETS: clean is the nominal evaluation
PERTURBED_EXPERIMENTS = ("E1", "E2", "E5")                                                                          # the models evaluated under altered taxels (teleop only)

# What E5 draws during the training, per (episode, epoch): src/touch/perturb.py `RandomPerturbation` (the ranges contain the levels of the altered evaluations)
ROBUST = {"max_noise": 0.3, "max_gain": 0.3, "max_dead": 0.25, "p_finger_off": 0.1, "p_clean": 0.2, "p_each": 0.5}


@dataclasses.dataclass(frozen=True)
class Task:
    key: str                       # peg_insert: the folder names of configs, assets and runs
    title: str                     # PegInsert
    env_yaml: str
    demos_stem: str                # demos/isaaclab/<stem>_<set>

    def demos_dir(self, demos: str) -> str:
        return f"demos/isaaclab/{self.demos_stem}_{demos}"


@dataclasses.dataclass(frozen=True)
class Model:
    key: str                       # pi05, pi0_fast: the model YAML (configs/model/<key>.yaml) and the file names
    title: str
    chunk: int                     # the length of the action chunk the norm statistics are computed over


@dataclasses.dataclass(frozen=True)
class DemoSet:
    key: str
    title: str


@dataclasses.dataclass(frozen=True)
class Experiment:
    id: str                        # E1
    code: str                      # taxels_force: the name in files and runs
    title: str
    taxels: bool                   # the taxels are given to the model
    force: bool                    # the measured force (wrist force + grip effort) is given to the model
    demos: Tuple[str, ...]         # the demonstration sets it is run on
    input: str = "real"            # real | constant | shuffled (src/touch/features.py)
    perturbed: bool = False        # the taxels are altered during the training (`touch_perturb`)
    blurb: str = ""                # what the run does, for the header of the config
    compared: str = ""             # what it is compared with


TASKS: Dict[str, Task] = {t.key: t for t in (
    Task("peg_insert", "PegInsert", "configs/task/peg_insert_forge.yaml", "ForgePegInsert_Robotiq"),
    Task("nut_thread", "NutThread", "configs/task/nut_thread_forge.yaml", "ForgeNutThread_Robotiq"),
    Task("gear_mesh", "GearMesh", "configs/task/gear_mesh_forge.yaml", "ForgeGearMesh_Robotiq"),
)}
MODELS: Dict[str, Model] = {m.key: m for m in (Model("pi05", "pi0.5", 16), Model("pi0_fast", "pi0-FAST", 10))}
DEMO_SETS: Dict[str, DemoSet] = {d.key: d for d in (
    DemoSet("teleop", "teleoperated"),
    DemoSet("scripted", "clean scripted"),
    DemoSet("noisy", "noisy scripted (35 percent of the demonstrations with noise injection, clean labels)"),
)}
ALL_DEMOS = tuple(DEMO_SETS)
TELEOP = ("teleop",)

EXPERIMENTS: Dict[str, Experiment] = {e.id: e for e in (
    Experiment("E1", "taxels_force", "full use of touch", True, True, ALL_DEMOS,
               blurb="the 56 taxels AND the measured force (wrist force sensor, 3 values, and gripper effort, 1 value) are given to the action head",
               compared="the no-touch SFT of the same model and demonstration type (the total benefit of touch), and E2 / E3 (which signal brings it)"),
    Experiment("E2", "taxels", "taxels only", True, False, TELEOP,
               blurb="only the 56 taxels are given to the action head, no force signal",
               compared="the no-touch SFT of the same model on teleop, and E1 teleop (what the force adds to the taxels)"),
    Experiment("E3", "force", "forces only", False, True, TELEOP,
               blurb="only the measured force (wrist force sensor + gripper effort, 4 values) is given to the action head, no taxel",
               compared="the no-touch SFT of the same model on teleop, and E1 teleop (what the taxels add to the force)"),
    Experiment("E4", "constant", "constant instead of the taxels", True, False, TELEOP, input="constant",
               blurb="the action head has the same touch module as E2 but is given, at every step, a CONSTANT: the mean of each taxel over the demonstrations (after the map sign(x) * log1p(|x|)). "
                     "The signal is there but carries no information; the model and its parameters are E2's",
               compared="E2 teleop (information, with the capacity of the module held fixed)"),
    Experiment("E5", "robust", "taxels, altered during the training", True, False, TELEOP, perturbed=True,
               blurb="as E2, but the taxels are altered during the TRAINING: per episode and epoch a condition is drawn (noise, a gain that differs from pad to pad, dead pads, one finger off, "
                     "or none), the same for every step of the episode. The evaluation is the unaltered one and the altered ones of the study",
               compared="E2 teleop (what the alterations cost when the sensor is right, and what they bring when it is wrong)"),
    Experiment("E6", "shuffled", "taxels of another row", True, False, TELEOP, input="shuffled",
               blurb="as E2, but in the training batch every row is given the taxels of ANOTHER row (the batch is rolled by one): real values with the right statistics and no link to the "
                     "observation and the action. At the evaluation the policy is given its real taxels",
               compared="E2 teleop (the link between the signal and the demonstration, against its statistics alone)"),
)}


# ---- paths ------------------------------------------------------------------------------------------------------------------------------------------------------------------------

def cells(tasks=None, experiments=None, models=None) -> Iterator[Tuple[str, str, str, str]]:
    """(task, model, demonstration set, experiment id) of every run, in a fixed order."""
    for t in (tasks or TASKS):
        for e in (experiments or EXPERIMENTS):
            for d in EXPERIMENTS[e].demos:
                for m in (models or MODELS):
                    yield t, m, d, e


def run_name(task: str, model: str, demos: str, exp: str, seed: int = SEED) -> str:
    return f"{task}_{model}_lora_{demos}_{EXPERIMENTS[exp].code}_seed{seed}"


def config_path(task: str, model: str, demos: str, exp: str) -> str:
    """Repository-relative path of the config. A `touch/` subfolder of the task's: the no-touch configs of configs/experiment/sft/<task>/ stay as they were."""
    return f"configs/experiment/sft/{task}/touch/{model}_lora_{demos}_{EXPERIMENTS[exp].code}.yaml"


def baseline_config_path(task: str, model: str, demos: str) -> str:
    """The no-touch SFT of the same model, task and demonstration type (the reference of E1 to E3)."""
    return f"configs/experiment/sft/{task}/{model}_lora_{demos}.yaml"


def baseline_run_name(task: str, model: str, demos: str, seed: int = SEED) -> str:
    return f"{task}_{model}_lora_{demos}_seed{seed}"


def run_dir(task: str, name: str) -> str:
    return f"runs/sft/{task}/{name}"


def norm_stats_dir(task: str) -> str:
    return f"assets/norm_stats/{task}"


def norm_stats_asset(model: str, demos: str) -> str:
    return f"{model}_{demos}"


def touch_stats_path(task: str, demos: str) -> str:
    return f"assets/touch_stats/{task}/{demos}.json"


def uses_touch_stats(exp: str) -> bool:
    e = EXPERIMENTS[exp]
    return e.input == "constant" or e.perturbed


# ---- the config text -------------------------------------------------------------------------------------------------------------------------------------------------------------

def sft_command(task: str, model: str, demos: str, exp: str, seed: int = SEED, time: str = SFT_TIME) -> str:
    cmd = f"sbatch --time={time} jobs/job_sft_lora.sh --experiment {config_path(task, model, demos, exp)}"
    return cmd + (f" --set seed={seed}" if seed != SEED else "")


def resume_command(task: str, model: str, demos: str, exp: str, seed: int = SEED, time: str = SFT_TIME) -> str:
    return f"sbatch --time={time} jobs/job_sft_lora.sh --resume {run_dir(task, run_name(task, model, demos, exp, seed))}"


def eval_command(task: str, model: str, demos: str, exp: str, condition: str = "clean", seed: int = SEED, time: str = EVAL_TIME,
                 steps: Optional[Tuple[int, ...]] = None, trajectories: bool = True) -> str:
    """The evaluation of a run: 500 episodes per checkpoint, master seed 42, in `<run>/eval_500_traj` (the nominal one, with the step-by-step record as the stage 1 of the demonstration study) or
    `<run>/eval_500_<condition>` (one folder per altered condition: it is in the protocol). Every checkpoint unless `steps` is given."""
    run = run_dir(task, run_name(task, model, demos, exp, seed))
    out = f"{run}/eval_500_traj" if condition == "clean" else f"{run}/eval_500_{condition}"
    parts = [f"sbatch --time={time} jobs/job_eval_sft.sh --run {run} --n-episodes {EVAL_EPISODES} --seed {EVAL_SEED} --output-dir {out}"]
    if steps:
        parts.append("--steps " + " ".join(str(s) for s in steps))
    if condition == "clean":
        if trajectories:
            parts.append("--save-trajectories")
    else:
        parts.append(f"--touch-perturb {condition} --touch-stats {touch_stats_path(task, demos)} --touch-perturb-seed {PERTURB_SEED}")
    return " ".join(parts)


def stats_command(task: str, demos: str) -> str:
    t = TASKS[task]
    return (f"python -m scripts.demos.compute_touch_stats --demos-dir {t.demos_dir(demos)} --output {touch_stats_path(task, demos)} --max-episodes {NUM_DEMOS}")


def render(task: str, model: str, demos: str, exp: str) -> str:
    """The text of the config of one run (seed 42)."""
    t, m, d, e = TASKS[task], MODELS[model], DEMO_SETS[demos], EXPERIMENTS[exp]
    name = run_name(task, model, demos, exp)
    base = baseline_config_path(task, model, demos)
    asset = norm_stats_asset(model, demos)
    stats = touch_stats_path(task, demos)
    horizon = f"{m.chunk}-step"
    given = ", ".join(x for x, on in (("the taxels", e.taxels), ("the measured force", e.force)) if on)

    lines = [
        f"# {exp} ({e.title}): SFT of {m.title} with LoRA on the FORGE {t.title} {d.title} demonstrations (the first {NUM_DEMOS} episodes of the folder), WITH TOUCH.",
        f"# What this run does: {e.blurb}.",
        f"# Compared with: {e.compared}. The experiment is described in docs/studies/touch_experiments.md.",
        f"# Everything but touch is the no-touch SFT {base}: same demonstrations, same normalisation statistics, same recipe (configs/algo/sft.yaml), same seed. Touch enters the action head only",
        f"# ({'tokens in front of the action expert' if model == 'pi05' else 'tokens between the prompt and `Action:`'}, docs/touch/touch.md); the model is configs/model/{model}.yaml, loaded with `load: weight_loader` (the touch encoder is new).",
        f"# Normalisation statistics: those of THIS run's demonstrations over {horizon} chunks ({norm_stats_dir(task)}/{asset}), the file the no-touch run uses: a touch run does not change the",
        "# normalisation of the actions (docs/algos/sft.md, section 2b). The checkpoints carry them; an evaluation or an RL run that loads one must use the same `norm_stats` block (model_set below).",
    ]
    if uses_touch_stats(exp):
        what = ("the constant each taxel is given (its mean over the demonstrations)" if e.input == "constant"
                else "the standard deviation of each taxel that scales the noise of the alterations")
        lines += [f"# Needs {stats}: {what}. Write it first (no GPU, no model):",
                  f"#   {stats_command(task, demos)}"]
    if d.key != "teleop" and task == "gear_mesh":
        lines.append(f"# GearMesh {demos} demonstrations and their normalisation statistics ({norm_stats_dir(task)}/{asset}) are NOT PRODUCED YET: the paths are final, the files come with the demonstrations (docs/demos/demos.md).")
    lines += [
        "# NOT MEASURED YET with touch: the time of a run (without touch: 4001 steps, about 10 h on an L40S).",
        "#",
        f"#   sbatch --time={SFT_TIME} jobs/job_sft_lora.sh --experiment {config_path(task, model, demos, exp)}                   [--set seed=43 | --set seed=44 for the other seeds]",
        f"#   continue it:  sbatch --time={SFT_TIME} jobs/job_sft_lora.sh --resume {run_dir(task, name)}",
        f"#   evaluate it:  {eval_command(task, model, demos, exp)}",
        f"# Output: {run_dir(task, name)}/",
        f"name: {name}",
        f'description: "{m.title} LoRA SFT, {t.title}, {d.title.split(" (")[0]} demonstrations, {e.title}, normalisation statistics of its own demonstrations{" (10 steps)" if model == "pi0_fast" else ""}"',
        f"model: {model}",
        "full: false",
        f"task: {t.env_yaml}         # recorded in the run's config.json: the evaluation and the RL use this env YAML; also checks the prompt of the demonstrations against it",
        "demos:",
        f"  - {t.demos_dir(demos)}",
        "set:",
        f"  output_root: runs/sft/{task}",
        f"  num_demos: {NUM_DEMOS}                    # the first {NUM_DEMOS} episodes of the folder, as the no-touch run (the normalisation statistics are computed on the same {NUM_DEMOS}), written here so that the file says it",
        f"  seed: {SEED}                         # the SFT seed, really used by the training: LoRA initialisation, order of the rows, noise; the other seeds are `--set seed=43` / `--set seed=44`",
    ]
    if e.perturbed:
        lines += [
            "  touch_perturb:                   # the taxels are altered during the training (src/touch/perturb.py, `RandomPerturbation`; docs/algos/sft.md): a condition per (episode, epoch)",
            f"    stats: {stats}      # the standard deviation of each taxel over the demonstrations: the noise is a multiple of it",
            f"    max_noise: {ROBUST['max_noise']}                # noise: a level drawn in [0, 0.3], in standard deviations of each taxel",
            f"    max_gain: {ROBUST['max_gain']}                 # gain: each taxel reads between (1 - g) and (1 + g) times its value, g drawn in [0, 0.3], fixed for the episode",
            f"    max_dead: {ROBUST['max_dead']}                # dead pads: a fraction drawn in [0, 0.25] of the active taxels (std > 0) reads 0 for the whole episode",
            f"    p_finger_off: {ROBUST['p_finger_off']}               # of the episodes that are altered: one finger (28 taxels) reads 0 for the whole episode",
            f"    p_clean: {ROBUST['p_clean']}                    # probability that an episode is left as it is in an epoch",
            f"    p_each: {ROBUST['p_each']}                     # otherwise each of noise, gain, dead pads is on with this probability (at least one is)",
        ]
    lines += [f"model_set:                       # touch: {given}; written for both components so that the file says what each one gets"]
    lines += ["  vlm.use_tactile: false", "  vlm.use_force: false"]
    lines += [f"  action_head.use_tactile: {str(e.taxels).lower()}", f"  action_head.use_force: {str(e.force).lower()}"]
    if e.force:
        lines.append("  action_head.force_mode: measured               # the wrist force sensor and the gripper effort, not the proxy of the encoders")
    if e.input != "real":
        lines.append(f"  action_head.input: {e.input}")
    if e.input == "constant":
        lines.append(f"  action_head.touch_stats: {stats}      # the constant is the mean of each channel over the demonstrations (after the map), from this file")
    lines += [
        f"  norm_stats.dir: {norm_stats_dir(task)}            # <dir>/<asset_id>/norm_stats.json",
        f"  norm_stats.asset_id: {asset}",
    ]
    return "\n".join(lines) + "\n"


# ---- files and commands ----------------------------------------------------------------------------------------------------------------------------------------------------------

def expected_files(tasks=None) -> Dict[str, str]:
    return {config_path(t, m, d, e): render(t, m, d, e) for t, m, d, e in cells(tasks)}


def write_all(tasks=None) -> List[str]:
    written = []
    for rel, text in expected_files(tasks).items():
        path = ROOT / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_text() != text:
            path.write_text(text)
            written.append(rel)
    return written


def check_all(tasks=None) -> List[str]:
    """The files that are missing or differ from what this script writes."""
    bad = []
    for rel, text in expected_files(tasks).items():
        path = ROOT / rel
        if not path.is_file() or path.read_text() != text:
            bad.append(rel)
    return bad


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="the runs: config, run name, baseline, files it needs")
    ap.add_argument("--write", action="store_true", help="write configs/experiment/sft/<task>/touch/*.yaml")
    ap.add_argument("--check", action="store_true", help="exit 1 if a config is missing or differs from what this script writes")
    ap.add_argument("--commands", choices=("stats", "train", "eval"), help="print the commands (nothing is run)")
    ap.add_argument("--task", choices=list(TASKS), nargs="+", help="tasks (default: all)")
    ap.add_argument("--experiment", choices=list(EXPERIMENTS), nargs="+", help="experiments (default: all)")
    ap.add_argument("--model", choices=list(MODELS), nargs="+", help="models (default: both)")
    ap.add_argument("--demos", choices=list(DEMO_SETS), nargs="+", help="demonstration sets (default: all those of the experiment)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[SEED], help="seeds of the commands (default 42)")
    ap.add_argument("--time", help=f"--time of the sbatch commands (default {SFT_TIME} for train, {EVAL_TIME} for eval)")
    ap.add_argument("--steps", type=int, nargs="+", help="checkpoints of the eval commands (default: every checkpoint for the nominal evaluation, "
                                                          f"{list(PERTURBED_STEPS)} for the altered ones)")
    ap.add_argument("--conditions", choices=list(CONDITIONS), nargs="+", help="conditions of the eval commands (default: all, `clean` being the nominal evaluation)")
    args = ap.parse_args(argv)

    tasks = args.task or list(TASKS)
    selected = [c for c in cells(tasks, args.experiment, args.model) if not args.demos or c[2] in args.demos]
    if args.write:
        written = write_all(tasks)
        print(f"{len(written)} configs written, {len(expected_files(tasks)) - len(written)} already as they should be")
    if args.check:
        bad = check_all(tasks)
        for rel in bad:
            print(f"differs or missing: {rel}")
        if bad:
            return 1
        print(f"{len(expected_files(tasks))} configs as the script writes them")
    if args.list:
        for t, m, d, e in selected:
            needs = [f"{norm_stats_dir(t)}/{norm_stats_asset(m, d)}/norm_stats.json"] + ([touch_stats_path(t, d)] if uses_touch_stats(e) else [])
            print(f"{e}  {config_path(t, m, d, e)}  run {run_name(t, m, d, e)}  vs {baseline_run_name(t, m, d)}  needs {', '.join(needs)}")
        print(f"{len(selected)} runs (seed 42; x{len(SEEDS)} seeds = {len(selected) * len(SEEDS)})")
    if args.commands == "stats":
        for t in tasks:
            print(stats_command(t, "teleop"))
    elif args.commands == "train":
        for seed in args.seeds:
            for t, m, d, e in selected:
                print(sft_command(t, m, d, e, seed, args.time or SFT_TIME))
    elif args.commands == "eval":
        conditions = args.conditions or list(CONDITIONS)
        for seed in args.seeds:
            for t, m, d, e in selected:
                for c in conditions:
                    if c != "clean" and not (e in PERTURBED_EXPERIMENTS and d == "teleop"):
                        continue                         # altered evaluations: the teleop-trained models that read the real taxels (E1, E2, E5)
                    steps = tuple(args.steps) if args.steps else (None if c == "clean" else PERTURBED_STEPS)
                    print(eval_command(t, m, d, e, c, seed, args.time or EVAL_TIME, steps))
    return 0


if __name__ == "__main__":
    sys.exit(main())
