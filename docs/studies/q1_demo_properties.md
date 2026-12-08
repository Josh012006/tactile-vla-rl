# Study question 1: demonstration properties and imitation learning

> How do task-specific properties of demonstrations influence the effectiveness of imitation learning?

`docs/studies/` holds one document per study question: the question, the design, the measurements, the analysis plan and the status. Implementation notes stay in `docs/algos/`, `docs/eval/` and `docs/demos/demos.md`; this folder records *why* an experiment is run and *how* its result is read.

## 1. Scope

| | |
|---|---|
| Tasks | Isaac Lab FORGE `PegInsert`, `GearMesh`, `NutThread` (`docs/envs/isaaclab_env.md`) |
| Models | pi0.5 (flow matching, chunk 16), pi0-FAST (autoregressive, chunk 10), LoRA SFT |
| Demonstration types | `scripted` (waypoints), `noisy` (scripted with action noise injected in a fraction of the demonstrations, clean labels), `teleop` (human teleoperation) |
| Stage 1 | SFT without tactile input: this document, sections 2 to 7 |
| Stage 2 | the same experiment with tactile and force input: section 8 |

What is estimated. The effect of the demonstration type (a bundle of properties) on the success rate, per task and per model; then an account of that effect in terms of measured properties of the demonstrations and of the policy's own rollouts. Attribution of an effect to a *single* property is claimed only if the intervention of section 6.3 is run.

## 2. Design

| Factor | Levels | Notes |
|---|---|---|
| Task | 3 | horizons 150 (PegInsert), 300 (GearMesh), 450 (NutThread) steps at 15 Hz |
| Demonstration type | 3 | 50 demonstrations each, successes only, same start-state seeds for the three types |
| Model | 2 | pi0.5, pi0-FAST |
| Training seed | 3 | 42, 43, 44 (initialisation, data order, noise; the demonstrations are the same) |

54 SFT runs without tactile (18 per task). One recipe per model, identical for every task and demonstration type (`docs/algos/sft.md`); the normalisation statistics are those of the run's own demonstrations.

Evaluation (`docs/eval/sft_eval.md`): protocol `batched-v1`, 500 episodes per checkpoint, K = 100 environments per server, master seed 42: **every run and checkpoint is evaluated on the same 500 episode seeds and the same sequence of resets**. With `reset_rebuild: 2` (server setting of GearMesh, NutThread and of every later PegInsert run: the PhysX scene is created again before every reset pass) the start state of an episode is an exact function of (master seed, K, environment, round), so outcomes are paired by start state. The PegInsert evaluations of stage 1 predate this setting (section 11). Every checkpoint is evaluated (step 0 and every 200 steps of 4000). Evaluations used for the rollout analysis are run with `--save-trajectories` (section 10).

## 3. Step 1: failure modes of each task

Goal: a classification of failed episodes that is the same in structure for every task, reproducible by rule, and fixed before any property is related to success.

**Template.** Phases are read from the task-frame offset of the held object to its target (`extra/peg_socket_offset`: xy distance, height), the contact force and the elapsed time. A failed episode is assigned to the first class that applies:

| Class | Definition (thresholds fixed in step 3 below) |
|---|---|
| no engagement | the held object never reaches the engagement height (the rim of the hole, the shaft, the first thread) |
| misaligned engagement | the engagement height is reached with xy error above the tolerance and the error never returns within it |
| contact stall | xy error within tolerance, height above the success height, force above the contact threshold during most of the final window |
| free stall | same position as above with force below the contact threshold and low joint speed in the final window (hesitation until timeout) |
| unstable / other | the remainder (oscillation, large motion in the final window) |

Task-specific classes are added only when the template cannot express a mode. `NutThread`: *no rotation*, i.e. the hand does not turn although the nut is engaged. `PegInsert` and `GearMesh` use the template as is.

**Observability.** `peg_socket_offset` has three translation components and no rotation. For `NutThread`, rotation is read from the cumulative angle of joint 7 together with the descent of the nut; an explicit nut-to-bolt angle is added to the environment only if this proves insufficient.

**Procedure.**
1. About 30 failed episodes per task, stratified over demonstration type and model, are coded by hand from the step-by-step record and the videos.
2. The classes are turned into a rule-based classifier on the step-by-step signals; thresholds (xy tolerance, engagement height, contact force, final window, speed floor) are set from this sample.
3. The classifier is validated on 50 further episodes coded blind by a second coder; the target is Cohen's kappa of at least 0.7. The classifier and thresholds are then frozen.
4. The classifier is applied to every failed rollout of every run.

The existing evaluation results keep only a per-episode summary (`xy_mm_min`, `z_mm_min`, `force_n_max`, steps), which is not enough for this classification: the step-by-step record is required (section 10).

## 4. Step 2: demonstrations

Collected for each task: 50 scripted, 50 noisy, 50 teleoperated demonstrations, by a single operator for teleoperation.

Controls common to the three types:
- same start-state seeds, so that a scripted and a noisy demonstration of the same seed share their start (this makes noisy − scripted the only contrast that isolates one change);
- same action space (7 absolute joint targets and the gripper command), control frequency, recording pipeline and gripper protocol (closed on the object for the whole episode);
- only successful demonstrations are kept; the number of attempts and of discarded attempts is recorded per type, since the demonstrator's own success rate is a property of the set;
- the noise amplitude of `noisy` is calibrated per task from its effect on the held object (`scripts/demos/noise_effect.py`: peak xy deviation of the held object, in mm), so that "noisy" denotes a comparable perturbation across tasks, not a comparable value in joint space;
- a scripted demonstrator is a design choice, not a natural kind: its properties are those of its waypoint design and are documented with it.

## 5. Step 3: training, outcome and statistics

**Primary outcome.** For a run, the mean success rate over checkpoints 2000 to 4000 (11 checkpoints, 500 episodes each). The maximum over checkpoints is not used: checkpoint-to-checkpoint variation is large and the maximum is biased upward.

**Curves.** Multi-seed curves use `scripts/plot_sft_seeds.py`: per checkpoint, the mean of the per-seed rates, standard error `sqrt(max(s², v_bin) / S)` (`s²` the variance between seeds, `v_bin` the mean binomial variance of one evaluation), 95 % half-width `t(S−1) × SE`; a checkpoint is drawn only if every seed has a complete result.

**Confirmatory contrasts**, per task, on run-level outcomes, with model as a factor and the type × model interaction reported:
1. `noisy − scripted`;
2. `teleop − scripted`.
Holm correction over the two contrasts; effects are reported with t-based confidence intervals, not p-values alone. `teleop − noisy` is reported as exploratory.

**Power** (simulation, two-sided t test, alpha 0.05, 80 % power). Minimum detectable difference between two demonstration types, in success-rate points, as a function of the standard deviation between runs of one cell:

| SD between runs | 3 runs per type | 6 runs per type (two models pooled) |
|---|---|---|
| 2 points | 6.1 | 3.6 |
| 4 points | 12.3 | 7.2 |
| 6 points | 18.4 | 10.8 |

The SD between runs is estimated at 2 to 7 points from the standard-error bands of the PegInsert multi-seed figures; measured on PegInsert stage 1 (section 5.1): 2.59 points. Large differences (teleop against the other types) are detectable; a difference of 2 to 5 points (noisy against scripted) is at or below the detection limit and is reported as such.

### 5.1 Results: PegInsert, stage 1 (2 December 2026)

Data: the 18 PegInsert runs (2 models × 3 demonstration types × seeds 42 to 44), evaluations `eval_500_traj` (500 episodes per checkpoint). Primary outcome of a run: mean success rate over checkpoints 2000 to 4000 (11 checkpoints).
Produced by `python -m scripts.study.runs_table --runs-root runs/sft/peg_insert --eval-subdir eval_500_traj --out reports/study_q1/peg_insert --episodes`, then
`python -m scripts.study.contrasts --runs-csv reports/study_q1/peg_insert/runs.csv --out reports/study_q1/peg_insert` (files `runs.csv`, `cells.csv`, `table.md`, `contrasts.csv`, `contrasts.md`; code in `src/analysis/`).

**Primary outcome by configuration** (success rate in %, mean over 3 runs ± standard deviation between runs):

| Model | teleop | noisy | scripted |
|---|---|---|---|
| pi0.5 (LoRA) | 54.4 ± 2.8 | 27.8 ± 2.6 | 22.5 ± 0.7 |
| pi0-FAST (LoRA) | 50.3 ± 3.4 | 18.0 ± 3.3 | 15.0 ± 1.6 |

Standard deviation between runs, all six cells pooled: **2.59 points** (12 degrees of freedom). Smallest difference detected with 80 % power (two-sided t test, 5 % level): 7.9 points with 3 runs per type (one model), 4.6 points with 6 (two models pooled).

**Contrasts** (percentage points; 95 % confidence interval; exact two-sided p; Holm correction over the two confirmatory contrasts within each view):

| Contrast | View | Status | Estimate [95 % CI] | p | p (Holm) | Interaction p |
|---|---|---|---|---|---|---|
| teleop − scripted | pooled over models | confirmatory | +33.6 [+30.3, +36.8] | < 0.0001 | < 0.0001 | 0.27 |
| | pi0.5 | secondary | +31.8 [+27.2, +36.4] | < 0.0001 | < 0.0001 | |
| | pi0-FAST | secondary | +35.3 [+30.7, +39.9] | < 0.0001 | < 0.0001 | |
| noisy − scripted | pooled over models | confirmatory | +4.1 [+0.9, +7.4] | 0.017 | 0.017 | 0.47 |
| | pi0.5 | secondary | +5.3 [+0.6, +9.9] | 0.029 | 0.029 | |
| | pi0-FAST | secondary | +3.0 [−1.6, +7.7] | 0.18 | 0.18 | |
| teleop − noisy | pooled over models | exploratory | +29.4 [+26.2, +32.7] | < 0.0001 | not corrected | 0.08 |
| | pi0.5 | exploratory | +26.6 [+21.9, +31.2] | < 0.0001 | not corrected | |
| | pi0-FAST | exploratory | +32.3 [+27.7, +36.9] | < 0.0001 | not corrected | |

Method of the contrasts: one value per run; two-way model with model, demonstration type and their interaction (one cell mean per model and type, one residual variance for all cells, 12 degrees of freedom). The pooled estimate is the mean of the two per-model
differences (each model weighs the same); the interaction p is the F test that a contrast is the same for both models (`src/analysis/contrasts.py`).

**Reading**
- `teleop − scripted`: the largest effect, about 32 to 35 points, for both models; it is far outside the between-run variation (t = 22 with 12 degrees of freedom). No evidence that it differs between the models (interaction p = 0.27).
- `noisy − scripted`: a small effect, about 4 points on a base of 15 to 22 %. Significant when the two models are pooled (p = 0.017, unchanged by Holm); the interval's lower bound is 0.9 point. By model, significant for pi0.5 (p = 0.029) and not for pi0-FAST (p = 0.18).
  The pooled estimate (4.1) is at the limit of what 6 runs per type detect (4.6): the effect is detected but weakly, and a small effect that just reaches significance is likely to be overestimated.
- `teleop − noisy` (exploratory): about 29 points; the gap is larger for pi0-FAST (32.3) than for pi0.5 (26.6), interaction p = 0.08, not read as an effect.
- Ordering of the demonstration types, both models: teleop ≫ noisy ≳ scripted. Adding action noise to scripted demonstrations with clean labels improves the success rate slightly; teleoperation improves it by more than 30 points.

**What this result does not establish**
- Why teleop is better: the result is on the demonstration type, a bundle of properties (sections 6 and 7).
- Anything about the variance due to which 50 demonstrations were collected: the three seeds of a configuration train on the same demonstrations; teleop is the style of one operator.
- Anything about GearMesh and NutThread, or about tactile input (stage 2).
- The between-run standard deviation comes from 6 cells of 3 runs; it is itself uncertain, and the intervals above are conditional on it.

## 6. Step 4: relating properties to success

### 6.1 Why a correlation between demonstration-set properties and success rate is not used

- There are 3 demonstration sets per task. A rank correlation over 3 points takes only the values ±1 and ±0.5; its smallest exact two-sided p-value is 1/3. Over the 9 sets of three tasks the smallest is 5.5e-6, but the sets are confounded with the task.
- Every set-level property is a function of the demonstration type: properties cannot be separated from one another with three types.
- Training seeds measure training variance, not the variance due to which 50 demonstrations were collected.

### 6.2 Levels A and B (no additional training)

**Level A: set level, descriptive.** One table per task: each property of section 7 for each set (mean over demonstrations, bootstrap interval over demonstrations) next to the success rate of the set. A property that does not differ between types, or differs against the order of the success rates, cannot be the only explanation; no attribution is made from this table.

**Level B: rollout level.** Unit of analysis: the episodes of the evaluations at the plateau checkpoints, with the step-by-step record.
- *B1, fidelity.* For each property and run, the standardized difference between the mean over rollouts and the mean over the run's training demonstrations (divided by the standard deviation over demonstrations). Then: does fidelity predict the run's success rate across runs? Variation between seeds *within* a demonstration type is informative here, because it is not explained by the type.
- *B2, behaviour and failure.* Mixed-effects logistic regression: success ~ start-state difficulty (initial xy and height offsets, normalised) + properties of the first N steps + (1 | run) + (1 | start state). Only properties computed on the first N steps are used (N fixed per task before the analysis; default one third of the horizon): a property of the whole episode, such as the final alignment, is a consequence of the outcome. The failure classes of section 3 are analysed per demonstration type and model.
- The chain demonstration property → rollout property → success is observational.

### 6.3 Level C: intervention (conditional)

Run only if levels A and B single out a property whose association has the same sign in all three tasks and both models. The property is varied alone in the scripted generator (insertion of pauses, speed cap, noise amplitude and fraction), at two or more levels, on one model with 3 seeds. Cost: 3 to 6 SFT runs per property and task. This is the only level that supports a causal statement about a property.

### 6.4 Across tasks

Effects are reported per task, with the consistency of their sign across the three tasks. No pooled estimate is claimed beyond these three tasks.

## 7. Properties

The same definitions for every task, computed with the same function on demonstrations and on rollouts. Normalisation per task: xy offset by the xy tolerance (2.5 mm), height by the success height (`src/envs/task_geometry.py`), time by the horizon (raw step counts are reported as well). The gripper is excluded (closed throughout). Force and tactile signals are recorded by the environment in the demonstrations whether or not a model receives them.

| Group | Measures |
|---|---|
| Coverage and diversity | spread (standard deviation, range) of the initial xy and height offsets; fraction of occupied bins of a fixed grid over (normalised xy, normalised height) visited by the set; variance of the normalised action (target − current joint position) across demonstrations within the same state bin |
| Recovery | fraction of frames with xy error above tolerance in which the next step reduces it; mean distance of each path to the pointwise median path of the set (paths resampled on normalised time); number of progress reversals per demonstration (height increase or xy increase above a fixed threshold after the first descent below the engagement height) |
| Smoothness | mean absolute second difference of the commanded joint targets; mean and peak joint displacement per step; maximum over joints of |target − measured position| (command lead) |
| Timing | steps to success and their coefficient of variation; fraction of time per height band; fraction of idle steps (joint displacement below a floor) before success |
| Contact and force | peak and mean contact force; force impulse during insertion; number of force spikes above the contact threshold; steps to first contact |
| Precision | xy error when the engagement height is first crossed; path efficiency (path length in offset space divided by the straight-line distance from the start); final xy residual |
| Consistency | mean dynamic-time-warping distance between a demonstration and its nearest neighbours in initial-offset space within the same set, on normalised paths |

Thresholds, bin grids and floors are fixed in the extraction code before any analysis and are the same for all tasks.

**Selection and redundancy.** Properties are ranked by between-set variation relative to within-set variation (for example eta squared), not by prevalence: a property present to the same degree in all sets cannot explain differences between them. A principal-component or correlation-cluster analysis over the 150 demonstrations of a task gives the number of independent dimensions among the properties; if the effective rank is 3 or less, the properties are reported as a bundle.

## 8. Stage 2: contribution of tactile input

Design: the same demonstrations, seeds, start states and evaluation, with and without tactile and force input to the model; outcomes are paired by start state and episode seed.

The runs, the controls (taxels only, forces only, a constant, shuffled, trained with altered taxels), the altered evaluation, the per-task description and how each result is read are in `docs/studies/touch_experiments.md`; this section keeps the expectations by failure class.

1. *Per-episode effect.* For each start state, the difference of outcomes (with minus without tactile), in {-1, 0, +1}; the transition from the failure class without tactile to the outcome with tactile.
2. *Pre-specified expectations* (to be confirmed or refuted, not results):

| Failure class without tactile | Expected effect of tactile |
|---|---|
| contact stall | fewer failures |
| misaligned engagement | fewer failures |
| free stall | no or small effect |
| no engagement | no effect (approach is visual) |

   Property groups expected to interact with tactile: contact and force, precision, recovery. Not expected: coverage and diversity, timing.
3. *Mechanism check.* Whether tactile moves the properties of the rollouts (peak force, number of force spikes, steps to first contact) toward those of the demonstrations; the shift with tactile minus without, compared across demonstration types.
4. *Interaction with demonstration type.* success ~ tactile × demonstration type + model, read at the level of the bundle (three types).
5. *Proposed, pending decision: demonstration-side tactile gain.* Without training the policy: the gain in held-out prediction of the next action from proprioception plus tactile over proprioception alone, per demonstration set. A set with no gain is expected to show no tactile effect.

The power limits of section 5 apply to the run-level effect of tactile; the per-episode analyses use the paired outcomes.

## 9. Pre-specification and reporting

Fixed before the analysis: the failure classifier and its thresholds, the primary outcome, the confirmatory contrasts, the property list with its grids and thresholds, the window N of level B, the expectations of section 8. Confirmatory tests use the Holm correction; every other analysis is labelled exploratory and uses the Benjamini–Hochberg procedure when several are reported together. Any deviation from this document is reported with its reason.

## 10. Data

| Data | Content |
|---|---|
| Demonstrations | `ep_NNNN_seedS.npz`: images, `joint_position`, `gripper_position`, `ft_force`, `peg_socket_offset`, `actions`, `tactile`, `gripper_effort`, `prompt`, `seed` (`docs/demos/demos.md`), plus the attempt and discard counts per set |
| Evaluation results | `<run>/<eval-subdir>/results/<step>.jsonl` and `.json`: per-episode outcome, seed, steps, progress summary |
| Step-by-step record | `<run>/<eval-subdir>/trajectories/<step>/ep_<i>.npz` with `--save-trajectories` (`scripts/eval_sft.py`): `joint_position` (T+1, 7), `gripper_position` (T+1, 1), `peg_socket_offset` (T+1, 3), `ft_force` (T+1, 3), `gripper_effort` and `tactile` when sent, `actions` (T, 8), `plan_index` (T), `episode`, `seed`, `batch`, `env`, `success`, `steps`; no image; row t is the reading before action t, with one final row; same names as the demonstration files |

## 11. Limits

- The inference concerns these demonstration sets: the variance due to which 50 demonstrations were collected is not measured.
- `teleop` is the style of one operator; `scripted` is the output of one waypoint design per task.
- Levels A and B are observational; only level C supports a statement about a single property.
- Three tasks do not support a statement about tasks in general.
- Evaluation images are not bit-reproducible: two evaluations of the same weights differ by about 2 points; comparisons are statistical.
- PegInsert stage 1 was evaluated before `reset_rebuild: 2`. Without it the 100 episodes of the first batch of every checkpoint start from the same states (fresh server), while the start of an
  episode of the batches 2 to 5 depends at float level on the episodes that ran before it, hence on the policy (measured on the Robotiq: 8 environments of 24 started elsewhere after another
  episode, by up to 5 mm on the held object; `docs/envs/isaaclab_env.md`). Success rates are estimated on starts drawn from the same distribution and are not biased by this; outcomes are paired
  by start state for the first 100 episodes only. The analyses that need the start state of an episode (section 6.2, B2) read it from the first row of its recorded trajectory.

## 12. Status (2 December 2026)

| Item | State |
|---|---|
| PegInsert SFT, 2 models × 3 types × 3 seeds, no tactile | 18 runs |
| PegInsert evaluations with per-episode summaries (`eval_500`) | available |
| PegInsert evaluations with step-by-step record (`eval_500_traj`, 18 runs × 21 checkpoints, 500 episodes) | done; three pi0-FAST checkpoints (teleop seed 42 steps 0 and 2200, noisy seed 44 step 1800) were re-run after a server change with the task YAML of commit `0d84ba9` (`--task-config`): the recorded protocol is identical, the attempts of `eval_protocol.json` carry the later commit |
| GearMesh, NutThread demonstrations | environments added; scripted and noisy collection not available yet; 50 teleoperated demonstrations per task planned |
| PegInsert run-level analysis (step 3): table of runs, confirmatory contrasts | done, section 5.1 (`scripts/study/runs_table.py`, `scripts/study/contrasts.py`) |
| Stage 2 (touch): 72 configs per task written, controls and alterations implemented | `docs/studies/touch_experiments.md`; no run made |
| Failure classifier, property extraction | not written |
| Level C | decided after levels A and B |
