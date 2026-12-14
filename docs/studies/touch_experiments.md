# Touch experiments: what the models get from tactile and force input

> Does a VLA fine-tuned on FORGE demonstrations use touch, which signal brings what, and does it stay good when the sensor is not exactly the one it learned on?

This is the design of stage 2 of `docs/studies/q1_demo_properties.md` (section 8: the same demonstrations, seeds, start states and evaluation, with and without touch). The expectations by failure class of that section
stay where they are; this document fixes the runs, the controls, the evaluation and how each result is read. Implementation: `docs/touch/touch.md` (the signals, the switches, section 6b for the constant and the alterations),
`docs/algos/sft.md` (section 3b), `docs/eval/sft_eval.md` (section 7b). Everything below was fixed before any touch run was made; what is an expectation is written as one.

## 1. The runs

Six touch configurations, per task. "Taxels" are the 56 taxel values (2 fingers × 7 × 4); "forces" are the measured wrist force (3 values) and the gripper effort (1 value). Everything else is the no-touch SFT of the same
model and demonstration type: same 50 demonstrations, same normalisation statistics, same recipe, same seeds. Touch enters the action head only, as tokens (`docs/touch/touch.md` section 4).

**The gripper effort carries no information in these demonstrations.** In the teleop sets of the three tasks (`python -m scripts.demos.compute_touch_stats`, 50 episodes each) it has a raw standard
deviation of 0: it is the same value at every step of every episode (1.946 after the log map, about 6 in raw units). So, in practice, "forces" means the **wrist force alone (3 channels)**: E3 and the force part of E1 are
the wrist force, and the gripper effort is a constant input that the model can only ignore. It stays in the vector (so that the token layout is the same for all runs and the code is ready if a later set records a gripper effort that
moves), but no result of this study should be read as an effect of the gripper effort.

| # | Run | Taxels | Forces | Demos | Runs per task | Compared to |
|---|---|---|---|---|---|---|
| E1 | Full usage (`taxels_force`) | real | measured | teleop, scripted, noisy | 3 types × 2 models × 3 seeds = 18 | no-touch SFT of the same type |
| E2 | Taxels only (`taxels`) | real | no | teleop only | 6 | no-touch SFT of teleop, E1 teleop |
| E3 | Forces only (`force`) | no | measured (wrist force; the grip effort is constant, see below) | teleop only | 6 | no-touch SFT of teleop, E1 teleop |
| E4 | Constant (`constant`) | constant value (per-channel demonstration mean, after the log map) | no | teleop only | 1 × 2 × 3 = 6 | E2 teleop |
| E5 | Robust (`robust`) | real, trained with per-episode coherent alterations | no | teleop only | 6 | E2 teleop |
| E6 | Shuffled (`shuffled`) | taken from another row of the batch | no | teleop only | 6 | E2 teleop |

18 + 6 + 6 + 6 + 6 + 6 = **48 runs per task**, 144 for the three tasks (2 models: pi0.5 with 16-step chunks, pi0-FAST with 10-step chunks; seeds 42, 43, 44; LoRA). 4001 steps took about 10 h on an L40S without touch
(`jobs/job_sft_lora.sh`); the time of a touch run is not measured.

Why these demonstrations.
- **E1 on the three types.** It says how much touch helps in general and, above all, whether it helps more or less where the demonstrations depend less on the signal (scripted, noisy) than where they depend on it (teleop: a
  human reacts to what the hand feels).
- **E2 to E6 on teleop only.** The ablations (which signal: E2, E3) and the controls (E4, E5, E6) are run where the demonstrations use the contact signal, so that a missing benefit is not a missing signal. Teleop is the base where the demonstrations are rich enough and use the contact signal, and where the no-touch model already performs (PegInsert: 54.4 % and 50.3 %, section 5.1 of the first study). The
  comparison with E2 teleop is then clean and free of other effects. E4 and E6 touch the taxels only, and E2 is the taxels-only run, so each one is compared with E2 and not with E1.

What each control is.
- **E4, constant.** The module, its tokens and its parameters are E2's. The model is given, at every step of the training and of the evaluation, the same vector: the mean of each taxel over the 50 demonstrations, in the space the
  model reads. A signal that is there and in the range of the real ones, and tells nothing about the episode. A vector of zeros is not used: zeros read as "all pads silent", which is a state the alterations of E5 produce on purpose and
  would confound the two.
- **E5, robust.** E2 whose taxels are altered during the training, so that the model learns to rely on what survives (section 3). The evaluation is the unaltered one and the altered ones.
- **E6, shuffled.** E2 whose training rows are given the taxels of another row of the batch (rolled by one): real values with the real statistics, and no link to the observation or to the action. When the policy acts it is given the
  real taxels.

## 2. The tasks

All three: the FORGE environment with a Robotiq 2F-85 with taxels, 15 Hz, the object in the hand at reset (`docs/envs/isaaclab_env.md`). Evaluation episodes: 500, master seed 42, the same start states for
every run (outcomes are paired by start state).

| | PegInsert | NutThread | GearMesh |
|---|---|---|---|
| Instruction | "Insert the peg into the socket." | "Screw the nut onto the bolt." | "Mesh the gear with the other gears." |
| Episode | 150 steps | 450 steps | 300 steps |
| Success | peg in the socket (xy < 2.5 mm, below the height threshold) | nut centred on the bolt and down by about a thread pitch, **and** the hand's FORGE yaw below 0 | the gear sits down on its shaft (meshing with the others is not tested separately) |
| Configs | `configs/experiment/sft/peg_insert/touch/` | `.../nut_thread/touch/` | `.../gear_mesh/touch/` |
| Runs | `runs/sft/peg_insert/` | `runs/sft/nut_thread/` | `runs/sft/gear_mesh/` |
| Normalisation statistics | `assets/norm_stats/peg_insert/<model>_<set>/` (6, all there) | `assets/norm_stats/nut_thread/<model>_<set>/` (6, all there) | `assets/norm_stats/gear_mesh/<model>_<set>/`: teleop there; scripted and noisy **to produce** with their demonstrations |
| Touch statistics | `assets/touch_stats/peg_insert/teleop.json` (to compute) | `assets/touch_stats/nut_thread/teleop.json` (to compute) | `assets/touch_stats/gear_mesh/teleop.json` (to compute) |

What the signals are expected to tell, per task. These are expectations to be confirmed or refuted, not results.
- **PegInsert.** The peg is held; what happens after the first contact with the rim is what the taxels and the forces show: the peg pressing on the rim (a contact stall), sliding along it, jammed with an xy error. The expected benefit is
  on the failure classes of section 8 of the first study: fewer contact stalls and misaligned engagements, none on a failure that never reaches the rim (the approach is visual). The no-touch baseline has room above it (teleop about 50 %), and
  the first study measured the between-run standard deviation here (2.59 points).
- **NutThread.** The nut must be turned onto the thread, not only pushed: the signal that tells an engaged thread from a nut sitting on top of it is a contact signal, and the episode is three times longer than PegInsert's, with the contact
  concentrated late. The expected benefit is on the engagement of the thread and on knowing that the rotation is doing something; whether the pads feel the rotation of a nut held in them is not established, and a task where touch only
  matters in the last part of a long episode may show a smaller effect. No no-touch result exists yet for this task.
- **GearMesh.** The gear is lowered onto its shaft: the contact with the shaft top and the load while it sits down are what the touch shows. The starts where the gear is held too high are recorded, not corrected (`start_valid` in the
  evaluation results; `docs/eval/sft_eval.md` section 7): the success rate is read on all the starts, and on the valid starts as a check. The scripted and noisy demonstrations of this task, and their statistics, are not produced yet; the paths
  are final. No no-touch result exists yet for this task either.

## 3. The alterations of the taxels

What small differences between a sensor and the one the model learned on look like. Made on the **raw** readings (before the log map), on the **taxels only** (the forces are not touched), and **coherent inside an episode**: a pad that is
dead at the first step is dead at the last one, a gain does not drift, the noise level is fixed (its values are new at every step, as noise is).

| Condition | What the policy reads |
|---|---|
| `clean` | the unaltered sensor |
| `noise_0.1`, `noise_0.3` | each taxel plus gaussian noise of 0.1 or 0.3 times the standard deviation of that taxel over the demonstrations |
| `gain_10`, `gain_30` | each taxel times its own gain, drawn once per episode in [0.9, 1.1] or [0.7, 1.3] |
| `dead_10`, `dead_25` | 10 % or 25 % of the **active** taxels (standard deviation > 0 over the demonstrations) read 0 for the whole episode: 2 or 4 of the 16 in PegInsert and GearMesh, 6 or 14 of the 56 in NutThread |
| `finger_off` | the 28 taxels of one finger (chosen per episode) read 0 for the whole episode: half of the signal in every task (8 of the 16 active taxels in PegInsert and GearMesh, 28 of 56 in NutThread) |

**Only 16 taxels read something in PegInsert and GearMesh.** In the teleop demonstrations 40 of the 56 taxels never move (raw standard deviation 0, value 0): the 16 active ones are the columns 1 and 2 of the rows 0 to 3 of each finger in
PegInsert, and the rows 0 and 1 of each finger in GearMesh (8 per finger); all 56 are active in NutThread. A dead pad is therefore drawn among the active taxels, so that a level means the same fraction of what the sensor
really gives in the three tasks and the number of dead pads does not vary from one episode to the other (drawn among the 56, `dead_25` would have killed 4 ± 1.5 of the 16 active taxels of PegInsert). The noise, proportional to
the standard deviation of each taxel, only reaches the active ones for the same reason.

The levels are nested for one episode (the pads dead at `dead_10` are among those of `dead_25`; `gain_30` is three times the deviation of `gain_10`, `noise_0.3` three times the noise of `noise_0.1`), so a curve of success against level
compares the same sensor getting worse. They are a function of the episode's seed and of the perturbation seed (0): every model is evaluated against the same sensor failures on the same episodes.

- **In the evaluation** (E1, E2, E5 trained on teleop; 7 altered conditions, plus `clean` which is the nominal evaluation). E3 reads no taxel and E4 reads a constant: they are flat references. E6 is given its real taxels when it acts, but it
  was trained to ignore them; it is not altered.
- **In the training of E5** (`touch_perturb` of the SFT config): a condition per (episode, epoch). With probability 0.2 the episode is left as it is; with probability 0.1 of the rest one finger is off; otherwise each of noise, gain and
  dead pads is switched on with probability 0.5 (at least one is), at a level drawn uniformly in [0, 0.3] standard deviations, [0, 0.3], [0, 0.25]. The same for all the steps of the episode in that epoch, another in the next.

## 4. Evaluation and what is counted

- **Nominal**: every run of the table, 500 episodes per checkpoint, master seed 42, all checkpoints (0 and every 200 steps up to 4000), with the step-by-step record, in `<run>/eval_500_traj`, as the first study.
  Primary outcome of a run: the mean success rate over the checkpoints 2000 to 4000 (11 checkpoints). The whole curve (the 21 checkpoints, 500 episodes each) is kept for every run: it is what says whether touch makes the learning
  faster (section 5). The standard error of one point of a curve is at most 2.2 points (500 episodes, success rate 50 %), before the variation between runs.
- **Altered**: E1, E2 and E5 on teleop (2 models × 3 seeds each), 7 conditions, one output folder per condition (`<run>/eval_500_<condition>`; the condition is in the protocol), checkpoints 3600, 3800 and 4000, 500 episodes
  each. That is 3 × 2 × 3 × 7 = **126 evaluations per task** of 3 checkpoints. This window is a decision the commands take as an option (`--steps`); the primary outcome of the nominal evaluation uses 2000 to 4000. Time with touch is not
  measured. For scale only, the times of one 500-episode checkpoint without touch, per task and model (measured on the first study's evaluations, two of them estimated after the pi0-FAST decoding fix),
  are in `docs/eval/sft_eval.md` section 6.7: pi0.5 about 25 min (PegInsert), 51 (GearMesh), 85 (NutThread); pi0-FAST about 100 min (GearMesh, measured), 55 to 60 (PegInsert) and 175 to 180 (NutThread), these two estimated.
- **Unit and uncertainty.** The unit of analysis is the run; a cell is 3 runs. The first study measured a between-run standard deviation of 2.59 points on PegInsert without touch, and the smallest difference detected with 80 % power at the
  5 % level: 7.9 points with 3 runs against 3 (one model), 4.6 points with 6 against 6 (two models pooled). The same applies here as long as the standard deviation with touch is similar; it is re-estimated from the data. A difference
  smaller than that is reported as undetected, not as absent. Per-episode analyses use the paired outcomes (same start states, same episode seeds).
- **Confirmatory and exploratory.** The comparisons of the "Compared to" column, per task, are the planned ones; the Holm correction applies within each view as in section 5 of the first study. Everything else (by-condition curves,
  per-model, per-failure-class, between tasks) is exploratory and labelled so.

## 5. How the results are read

Notation: NT = the no-touch SFT of the same model, task and demonstration type; every difference is a success rate in points, computed on the primary outcome per run, per model and pooled over the two models.

**Does touch help, and which signal (E1, E2, E3 against NT; the signal ablations E2 and E3 on teleop).**
- `E1 − NT`: the total benefit of the touch signals (on the three types). The ablations are read on teleop: `E1 − NT`, `E2 − NT`, `E3 − NT` on teleop. `E2 − NT` and `E3 − NT`: the benefit of the taxels alone and of the forces alone. `E1 − E2` is what the forces add to the taxels, `E1 − E3` what the taxels add to the forces; whether
  the two single benefits add up to the joint one (`E1 − NT` against `(E2 − NT) + (E3 − NT)`) says whether the signals are redundant (less) or complementary (about equal).
- A benefit of E3 and none of E2 would say that the information is in the wrist force (the gripper effort is constant) and the taxels bring nothing the model uses, and the reverse.
- No benefit does not say that touch is useless. It can be that vision already carries the information, that the demonstrations do not act on the signal, that the module (one token from a two-layer network, the same for every run) is too
  small, or that the training length and learning rate, chosen on PegInsert without touch, do not suit a new task. The comparisons below separate some of these.
- **Interaction with the demonstration type.** `E1 − NT` on teleop, scripted and noisy. Two readings are possible and the data choose between them, so neither is assumed: if the benefit is larger on scripted or noisy, touch compensates for
  demonstrations that carry less of the contact information; if it is smaller there, the labels of those demonstrations do not depend on the signal and there is nothing for the model to learn to use. A ceiling limits the first reading: where
  the no-touch teleop SFT is already high, there is little to gain, and a small benefit on teleop is then not evidence against touch. The type × touch interaction is read with the model as a factor, as in the first study.

**Does touch make the learning faster (the curves of E1, E2, E3 against NT).** The same evaluations, read along the steps instead of averaged over 2000 to 4000: the success rate at each checkpoint, the first step at which a run
reaches a level (for example half of the NT final success rate, a level fixed from the NT curves of the same task before looking at the touch ones), and the area under the curve. A touch run that is above NT at 600 or 1000 steps and equal at 4000
learns the behaviours sooner without a better end; one that is equal early and above late learns something NT does not. The checkpoints 0 to 1800 are not in the primary outcome, so these readings are exploratory and labelled so.

**Is it the information or the capacity (E4 against E2).** The same module, the same tokens and parameters; only the content differs.
- `E2 − E4 > 0`: the model uses what the taxels say. `E2 ≈ E4`: whatever E2 gains over NT comes from the extra tokens and parameters (or from a regularisation they bring), not from the information.
- `E4 − NT` is the effect of the module alone; it is also the uninformative reference of the curves of section 5 (the level a model should not fall below if a degraded signal is to be better than none).

**Does it use the link to the demonstration, or only the statistics (E6 against E2).** E6's taxels have the real marginal distribution and no relation to the step.
- `E2 − E6 > 0`: the link between the signal and the observation or the action is what the model uses. `E2 ≈ E6`: the model gets what it gets from the distribution of the values alone. If E6 is below NT, the real taxels given at
  the evaluation harm a model that learned them as noise; E6 and E4 should then differ.
- Two controls, two questions: E4 removes the information and keeps the signal's range; E6 keeps the range and the distribution and removes only the link. A model that reads E4's constant as "nothing" and E6's rows as noise is
  expected to be as good as NT; one that is better than NT with either has gained from the module, not from the taxels.

**Robustness (E1, E2, E5, altered evaluation).** For each kind of alteration, success against level (clean, then the two levels, `finger_off` alone), per model and pooled.
- The references: NT (no touch, the floor of a model that ignores touch), E4 (the signal without information) and E3 (forces alone, unaffected). A model whose curve goes **below E4 or NT** is harmed by a corrupted signal more than it
  profits from the clean one: that level of alteration is worse than no touch.
- `E5 − E2` under alteration: the robustness gained by training on altered taxels. `E2 − E5` on the clean evaluation: the price of it. Both are needed: a model that is robust at the cost of the nominal gain is a trade, not an improvement.
- `E1 − E2` under alteration: whether the forces, which are not altered, act as a backup channel when the taxels degrade. If E1 loses less than E2, they do.
- Which kind hurts most (noise, gain, dead pads, a finger off) is exploratory. The loss at `finger_off` against `dead_25` says whether it is the amount of signal lost or its structure that matters.
- The results use the evaluations of the 500 episodes (paired by episode with the nominal evaluation of the same run): a change in a run's success between `clean` and a condition is a paired difference.

**Mechanism.** With the step-by-step record (`--save-trajectories`): whether touch moves the rollouts toward the demonstrations on peak force, force spikes and steps to first contact, and which failure classes of the first study it removes
(contact stall, misaligned engagement), compared across the demonstration types. This is the check that a success gain comes from the contact phase and not from elsewhere.

**Between tasks.** Whether the picture is the same on PegInsert, NutThread and GearMesh. With three tasks, differences between them are described, not tested.

## 6. Limits

- The alterations are on the sensor side (the numbers the policy reads). They do not change the contact itself (another pad material, another friction, a different object), and a drift inside an episode is not imitated: that is why the pads
  are coherent over an episode, and also what is left out. A model robust to these alterations is not shown to be robust to a real sensor change.
- The levels of the altered evaluation are inside the range E5 was trained on (up to 0.3, 0.3, 0.25 and a finger off). E5 is not tested outside it, so what is measured is robustness within its training range.
- The perturbation seed is one (0). The 500 episodes cover many failure patterns, but one draw of them; a second seed is a reason to repeat the most informative conditions, not part of the design.
- E2 to E6 are teleop only: nothing is said about which signal (taxels or force) matters, or how the controls behave, on scripted and noisy demonstrations; E1 is the only experiment on the three types.
- One operator for the teleoperated demonstrations; the three seeds of a configuration train on the same 50 demonstrations (the first study's limits apply). One touch module (placement, one token, a two-layer encoder of 256 units): nothing is
  tuned, and a null result is a result for this module.
- The training length and learning rate are those of the no-touch SFT, chosen on PegInsert; for NutThread and GearMesh they are not measured.
- The constant is the mean of the first 50 teleop demonstrations of the task; E4's value depends on that set.
- The nominal evaluation of GearMesh includes the starts that are invalid in the task's own terms (recorded, not corrected).
- A null difference below the detection limits of section 4 is reported as undetected.

## 7. Files, paths and commands

Everything is written by `python -m scripts.study.touch_experiments` (the source of truth: `--write` rewrites the files, `--check` fails if one differs, which `tests/test_touch_experiments.py` runs); `--commands stats|train|eval`
prints the commands. Nothing it prints is run by it.

| What | Where |
|---|---|
| a config | `configs/experiment/sft/<task>/touch/<model>_lora_<demos>_<code>.yaml`, `<code>` ∈ `taxels_force`, `taxels`, `force`, `constant`, `robust`, `shuffled` (16 per task: 6 + 10) |
| a CNN-encoder config (E1 on teleop, scripted, noisy and E2 on teleop; `encoder: cnn`, nothing else changed) | `configs/experiment/sft/<task>/touch_cnn/<model>_lora_<demos>_cnn_<code>.yaml`, `<code>` ∈ `taxels_force`, `taxels` (8 per task, 24 in all; not written by the script: docs/touch/touch.md section 5). E3 has no taxels, so no CNN version |
| the no-touch run it is compared with | `configs/experiment/sft/<task>/<model>_lora_<demos>.yaml` (same demonstrations, normalisation statistics, task YAML, output root, seed) |
| a run | `runs/sft/<task>/<task>_<model>_lora_<demos>_<code>_seed<N>/` |
| nominal evaluation | `<run>/eval_500_traj/` |
| altered evaluation | `<run>/eval_500_<condition>/` (one condition per folder) |
| normalisation statistics | `assets/norm_stats/<task>/<model>_<demos>/norm_stats.json`: the file of the no-touch run of the same model and type, never another |
| touch statistics | `assets/touch_stats/<task>/<demos>.json`: the `teleop` ones are needed by E4, E5 and the altered evaluations; none exists yet |

Order of work.
1. Touch statistics, once per task, no GPU (they read the touch arrays of the `.npz` files; check first that the demonstrations hold `tactile`, `ft_force` and `gripper_effort`):
   `python -m scripts.demos.compute_touch_stats --demos-dir demos/isaaclab/Forge<Task>_Robotiq_teleop --output assets/touch_stats/<task>/teleop.json --max-episodes 50`.
2. Dry run of one config per experiment on the login node (reads the demonstrations, checks the normalisation and touch statistics files, loads no model):
   `python -m scripts.sft --experiment configs/experiment/sft/<task>/touch/<file>.yaml --dry-run`.
3. Training, one job per run, with an explicit time limit (a limit, not a measure; the same command with `--resume` continues a stopped run):
   `sbatch --time=12:00:00 jobs/job_sft_lora.sh --experiment configs/experiment/sft/<task>/touch/<file>.yaml [--set seed=43]`.
4. Nominal evaluation, then the altered ones (the same command again continues an evaluation that stopped):
   `sbatch --time=06:00:00 jobs/job_eval_sft.sh --run <run> --n-episodes 500 --seed 42 --output-dir <run>/eval_500_traj --save-trajectories` (21 checkpoints of a pi0-FAST run do not fit in 6 h on GearMesh (about 35 h) or NutThread (about 62 h, estimated), nor do those of pi0.5 on NutThread (about 30 h): use `scripts/watch_eval.sh` with one job per checkpoint and the `--time` of `docs/eval/sft_eval.md` section 6.7, or send the same command again)
   `sbatch --time=06:00:00 jobs/job_eval_sft.sh --run <run> --n-episodes 500 --seed 42 --output-dir <run>/eval_500_dead_25 --steps 3600 3800 4000 --touch-perturb dead_25 --touch-stats assets/touch_stats/<task>/teleop.json --touch-perturb-seed 0`

5. Disk. A run with 21 checkpoints takes about 37 GiB (measured, pi0.5 LoRA on PegInsert and NutThread; pi0-FAST up to 36 GiB), and the three tasks have 198 runs (54 without touch and 144 with): the scratch quota cannot hold them all. The curves need the
   EVALUATION of every checkpoint (`results/<step>.json`, `trajectories/<step>/`), not its weights once it is evaluated. `python -m scripts.study.prune_checkpoints` deletes `checkpoints/<step>/params` only when the nominal evaluation of that
   step is complete (500 episodes), the altered ones too for E1, E2 and E5 on teleop at 3600, 3800 and 4000, and no evaluation holds the checkpoint; `--keep` and `--keep-seed` say which steps stay (the starting points of a later RL are
   picked on the curve, so some steps are kept), `--drop-snapshot` removes the resume snapshot of a finished run. It lists by default and deletes with `--apply`. A pruned checkpoint keeps `meta.json`, `assets/` and a `PRUNED` note; an
   evaluation asked for it again fails for lack of weights. Run the training in waves that fit the free space.

To do before the GearMesh runs of the scripted and noisy sets: collect the demonstrations, compute `assets/norm_stats/gear_mesh/{pi05,pi0_fast}_{scripted,noisy}` (`docs/algos/sft.md` section 2b).

## 8. Status (7 December 2026)

| Item | State |
|---|---|
| Touch in both models, the six switches, the controls `zeros`, `shuffled` | implemented, tested on CPU |
| `constant` control, touch statistics, alterations of the taxels (training and evaluation) | implemented, tested on CPU; no run made |
| 48 configs, 16 per task (`scripts/study/touch_experiments.py`) | written, loaded and checked by `tests/test_touch_experiments.py` |
| 24 configs with the CNN encoder (E1 x 3 demonstration types, E2 teleop; 72 runs with 3 seeds) | written, loaded and checked by `tests/test_touch_cnn_configs.py`; no run made |
| Normalisation statistics | PegInsert and NutThread: 6 each; GearMesh: teleop only |
| Touch statistics (`assets/touch_stats`) | none computed yet |
| GearMesh scripted and noisy demonstrations | not collected |
| No-touch SFT results | PegInsert only (first study, section 5.1) |
| Touch runs, evaluations, analysis | none made |
