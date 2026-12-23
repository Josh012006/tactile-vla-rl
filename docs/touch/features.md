# Extracted touch features

What the model reads of the touch signals, in place of the raw readings, and why. Code: `src/touch/extract.py` (the features), `src/touch/history.py` (the window of the last steps),
`src/touch/feature_stats.py` (the statistics of a demonstration set), `scripts/demos/compute_touch_features.py` (writes them), `scripts/touch_feature_figures.py` (the images of this page).
The raw readings and their encoders stay as they were (`docs/touch/touch.md`): nothing here changes a run that does not ask for `features: extracted`.

## 1. What the paper does, and what we take from it

*Factorized Tactile Representation and Control for Sim-to-Real Manipulation* (Amazon, arXiv 2610.10510) does not feed the sensor to the policy as it is: it splits the tactile response of
TSF-85 pads (the same pads as ours) into three factors, each encoded on its own: **geometry** (a point set of the contact, PointNet++), **force** (two 7×4 grids) and **temporal contrast**
(`(r_t − r_(t−1)) / (r_t + r_(t−1) + ε)`, in [−1, 1], zero under the noise floor and at the first frame). Each factor gives a 64-value latent; a 3-bit mask lets the policy drop factors; an LSTM
actor is trained with PPO from scratch. It trains no VLA and uses no spectral feature. (We read it through an automatic summary of the full text: check an exact number against the paper before quoting it.)

What we keep is the idea, adapted to a VLA: the physical quantity (force, contrast) is given separately from the geometry, and *change over time* is an input. What we do differently:
the features are computed by hand (no learned point-cloud encoder), over a **fixed window of 8 steps (0.53 s at 15 Hz)** instead of a recurrent state, and they enter the action head of the VLA as
touch tokens, as the raw readings did.

## 2. The features

Two families, computed from the last 8 steps of the taxels (2 fingers × 7 rows × 4 columns, in N) and of the wrist force (3 values, N, sensor frame). 14 features:

| Feature | Family | Size | Scaling | What it is |
|---|---|---|---|---|
| `force_vec` | force | 3 | z-score | the wrist force (signed log); slog(F) = sign(F)·log1p|F| per axis, then z-scored |
| `force_norm` | force | 1 | z-score | norm of the wrist force; log1p(|F|), then z-scored |
| `force_lat_ratio` | force | 1 | as is | lateral / normal force: friction or jam; min(|F lateral| / (|F normal| + 1 N), 3) / 3   (not z-scored) |
| `force_delta` | force | 3 | z-score | change of the wrist force since the last step; slog(F now − F previous step) per axis, then z-scored |
| `win_force_mean` | force | 1 | z-score | mean |F| over the window; log1p(mean of |F| over the last 8 steps), then z-scored |
| `win_force_std` | force | 1 | z-score | std of |F| over the window; log1p(std of |F| over the last 8 steps), then z-scored |
| `taxel_total` | taxel | 2 | z-score | total taxel force per finger; log1p(sum of the 28 taxels of a finger), per finger, then z-scored |
| `taxel_asym` | taxel | 1 | as is | left / right load asymmetry; (left − right) / (left + right), 0 without contact |
| `taxel_cop` | taxel | 4 | as is | centre of pressure per finger; centre of pressure (row, column) of each finger in [−1, 1], 0 without contact |
| `taxel_area` | taxel | 2 | as is | share of taxels in contact per finger; share of the 28 taxels of a finger above 0.1 N |
| `win_taxel_mean` | taxel | 1 | z-score | mean total taxel force over the window; log1p(mean over 8 steps of the load of both fingers), then z-scored |
| `win_taxel_std` | taxel | 1 | z-score | std of the total taxel force over the window; log1p(std over 8 steps of the load of both fingers), then z-scored |
| `taxel_force` | taxel | 56 | z-score | the taxel image; log1p(taxel) of the 2 fingers as two 7×4 images, per-taxel z-score |
| `taxel_contrast` | taxel | 56 | as is | temporal contrast of each taxel; (now − previous) / (now + previous + 0.1 N) per taxel, 0 if both < 0.1 N |

`z-score`: `(x − mean) / std` with the mean and std of the demonstration set (section 4), a channel with std < 1e-6 is 0, the result is clipped to ±10. The others are already in a fixed range.
The 8-step window features use all 8 frames; the others use the current frame and, for the changes, the previous one.

**What the model gets.** The vector the action head reads is the 14 features in the order of the table (`extract.layout`), the two taxel images last:

| Selection | Vector | Image (CNN encoder) | Total |
|---|---|---|---|
| wrist force + taxels | 21 | 4 channels × 7 × 4 = 112 | 133 |
| taxels only | 11 | 112 | 123 |
| wrist force only | 10 | none | 10 |

The image has **4 channels**: `taxel_force` of the two fingers and `taxel_contrast` of the two fingers; `encoder: cnn` reads it, the other encoders read the 112 values flat.

**What is left out.** `grip_effort` is the constant 6.0 (std 0) in all four tasks: it carries no information and has no feature (asking for it with `features: extracted` is refused).
The wrist force is the already smoothed `force_sensor_smooth` and is not rotated into any task frame. No spectral feature (the paper has none either).

## 3. Time: one window, built the same way everywhere

A feature that looks back needs the previous steps at *training*, at *evaluation* and in the *RL rollouts*, and they must be the same. There is one convention, and one code path for each use:

* **The window**: the last 8 readings, oldest first, the current one last. At the start of an episode the first reading is repeated (so the contrast and the changes are 0 at step 0): `history.episode_window_index`.
* **Training** (SFT): `DemoSet.touch_windows` builds the window of every sampled row from the previous rows of the *same* episode (`history.window_rows`, never across two episodes).
  A touch perturbation (`touch_perturb`) is applied to every frame of the window with its own (episode, step) key, so a step has the same altered value in every window that contains it.
* **Rollouts and evaluations**: `TouchHistory` is updated after *every* environment step (not only when the model plans, `replan` steps apart), and `run_rollout` / `collect_round` /
  `OptimisingPolicy` add the window to the observation they give the policy (`client/touch_window/tactile`, `client/touch_window/ft_force`). It is refilled at every reset.
* **Statistics**: `feature_stats.compute_features` uses the same index as the training set.
* **The vector** is computed in one place, `TouchSpec.build_batch`, from these window keys: the training batch and the rollouts go through it.

`tests/test_touch_history.py` plays an episode through `TouchHistory` and checks it gives, at every step, exactly the window the training set serves for that row (and the same vector).
The evaluation protocol of a run (`eval_protocol.json`) now holds the sha256 of the statistics file (`touch_features_sha`): two evaluations that used different statistics are refused in one folder.

## 4. Statistics of a demonstration set, and what is deduced from the data

Two things are deduced from the demonstrations, never typed: the z-score (mean and std of each z-scored channel) and the **normal axis of the wrist force**, the axis whose mean |F| is largest
(`normal_axis`), which `force_lat_ratio` needs to split the force into normal and lateral. Both are in `assets/touch_features/<task>/<set>.json` (a file written with other constants than
the code's — window, floors — is refused). The statistics must be those of the demonstrations the model is trained on: one file per task and set, `--max-episodes` = the `num_demos` of the SFT.

CPU only, reads the `tactile` and `ft_force` arrays only (no image: no memory problem on a login node). One command per file:

```bash
# FORGE tasks: teleoperated demonstrations (50 episodes)
python -m scripts.demos.compute_touch_features --demos-dir demos/isaaclab/ForgePegInsert_Robotiq_teleop --output assets/touch_features/peg_insert/teleop.json --max-episodes 50 --survey assets/touch_features/peg_insert/teleop_survey.json
python -m scripts.demos.compute_touch_features --demos-dir demos/isaaclab/ForgeGearMesh_Robotiq_teleop --output assets/touch_features/gear_mesh/teleop.json --max-episodes 50 --survey assets/touch_features/gear_mesh/teleop_survey.json
python -m scripts.demos.compute_touch_features --demos-dir demos/isaaclab/ForgeNutThread_Robotiq_teleop --output assets/touch_features/nut_thread/teleop.json --max-episodes 50 --survey assets/touch_features/nut_thread/teleop_survey.json

# Whiteboard: the three demonstration sets (100 episodes)
python -m scripts.demos.compute_touch_features --demos-dir demos/isaaclab/Whiteboard_Robotiq_teleop --output assets/touch_features/whiteboard_wipe/teleop.json --max-episodes 100 --survey assets/touch_features/whiteboard_wipe/teleop_survey.json
python -m scripts.demos.compute_touch_features --demos-dir demos/isaaclab/Whiteboard_Robotiq_scripted --output assets/touch_features/whiteboard_wipe/scripted.json --max-episodes 100
python -m scripts.demos.compute_touch_features --demos-dir demos/isaaclab/Whiteboard_Robotiq_noisy --output assets/touch_features/whiteboard_wipe/noisy.json --max-episodes 100
```

(`--force` overwrites a file.) Each prints, per feature, the mean std of its channels, the share of channels that never move (`static`) and `eta2`, the share of the variance explained by
the progress of the episode (0 = the feature does not depend on the phase of the task, 1 = it is a clock). The printed `normal axis` must be z for the four tasks; if it is not, **say so before training**
(gear and peg have a mean force on x close to the one on z in the teleoperation statistics).

## 5. Using it in a config

Same block as the raw touch, three keys more, for the action head (the RL critic keeps the raw readings and the proxy: `RLConfig` has no such keys yet). With the CNN encoder:

```yaml
model_set:
  vlm.use_tactile: false
  vlm.use_force: false
  action_head.use_tactile: true
  action_head.use_force: true
  action_head.force_mode: measured
  action_head.force_signals: [wrist_force]        # required with use_force: the gripper effort has no feature
  action_head.encoder: cnn                        # 4-channel image; mlp / linear read the 112 values flat
  action_head.features: extracted                 # default: raw
  action_head.feature_stats: assets/touch_features/gear_mesh/teleop.json
  action_head.feature_window: 8                   # default 8; must be the window of the statistics
```

What is refused at load time, with a message: `force_mode: proxy` with extracted features, `input: constant`, no `feature_stats`, a window < 2, a statistics file written with other constants
or without the signal the model reads, demonstrations without the touch arrays. `scripts/sft.py --dry-run` prints the vector of the first batch (shape, min, max, mean).

## 6. What each feature can do for each task

A figure per task and per feature (56 images). Each one plays a **synthetic** episode of the task twice (nominal, then with the typical problem of the task), with the amplitudes and the pad pattern of
the real teleoperation statistics (`assets/touch_stats/<task>/teleop.json`) and the features computed by the real code. Left: the raw signal the feature comes from and the feature, for both runs
on the same scale; right: why it helps, what to expect, the definition. The images with taxel grids show the pads at four moments.

**Read them as hypotheses, not as measurements.** The couplings that make a feature informative (the centre of pressure shifting under torque, the load passing from one finger to the other as a nut turns)
are the physics we expect; the real demonstrations decide. The *expected value* (●●● / ●●○ / ●○○) is our prior for the task, **revised on 22 Dec 2026 with the survey of the real teleoperation demonstrations** (column *Real teleop demos*: std of the feature, and the share of its variance explained by the progress of the episode).
The survey changed the priors on the taxels: in peg, gear and whiteboard the gripper already holds the object at the start and the pads barely move (std of `taxel_total` 0.04–0.08, `taxel_area` of the whiteboard 0.011, contrast ≤ 0.07), so the taxel features there are expected to add little; the taxels matter in nut threading. The force features depend on the phase of every task. The demonstrations are successful ones: the *problem* runs of the images (jam, slip, skip) do not occur in them, so a feature that only helps there matters at deployment or in RL, not in the SFT. In the end the ablations decide.

### Peg insertion

Phases of the synthetic episode: 1 close → 2 transport → 3 align → 4 insert → 5 seated.  Problem played in the second run: *jam: the peg slips in the grip and is pushed sideways*.

| Feature | Expected value | Real teleop demos | Why it helps this task | Image |
|---|---|---|---|---|
| `force_vec` | ●●● high | std 0.405, phase explains 12 % of the variance | Once the peg hides the hole the cameras cannot tell a rim contact from a push. The wrist force can: F_x for the rim, F_z for the push. | [png](features/peg_insert/force_vec.png) |
| `force_norm` | ●●○ medium | std 0.557, phase explains 21 % of the variance | One number for 'how hard am I pushing'. The log keeps the 0.2 N of free motion and the 3 N of the push on one scale. | [png](features/peg_insert/force_norm.png) |
| `force_lat_ratio` | ●●● high | std 0.0763, phase explains 14 % of the variance | The textbook jam signature: sideways force for little normal force, with no model of the hole and no image. 0 = straight push. | [png](features/peg_insert/force_lat_ratio.png) |
| `force_delta` | ●○○ low | std 0.211, phase explains 9 % of the variance | The level says how much, the step says when: the rim is hit, the peg drops in. Alone it is weak; it times the events. | [png](features/peg_insert/force_delta.png) |
| `win_force_mean` | ●●○ medium | std 0.486, phase explains 26 % of the variance | The same information as |F| smoothed over 0.5 s: a push that has lasted, not a spike. | [png](features/peg_insert/win_force_mean.png) |
| `win_force_std` | ●○○ low | std 0.327, phase explains 25 % of the variance | Tells wiggling from steady. Insertion needs small search motions; a jam is steady. | [png](features/peg_insert/win_force_std.png) |
| `taxel_total` | ●○○ low | std 0.0621, phase explains 0 % of the variance | How firmly the peg is held. If the load on the pads falls, the peg is slipping before the images show it. | [png](features/peg_insert/taxel_total.png) |
| `taxel_asym` | ●○○ low | std 0.0411, phase explains 0 % of the variance | A peg pushed sideways leans on one finger: left-right asymmetry shows the direction of the lean. | [png](features/peg_insert/taxel_asym.png) |
| `taxel_cop` | ●●○ medium | std 0.155, phase explains 0 % of the variance | Where on the pad the peg is held. When the peg slides, the centre of pressure walks: the first sign of a slip, before any motion is visible. | [png](features/peg_insert/taxel_cop.png) |
| `taxel_area` | ●○○ low | std 0.0725, phase explains 0 % of the variance | Share of the pad in contact. Only 16 of 56 taxels carry the peg in the real data, so it moves little. | [png](features/peg_insert/taxel_area.png) |
| `win_taxel_mean` | ●○○ low | std 0.0497, phase explains 0 % of the variance | Smoothed grip load, robust to one-step noise. | [png](features/peg_insert/win_taxel_mean.png) |
| `win_taxel_std` | ●○○ low | std 0.387, phase explains 23 % of the variance | Flicker of the load over 0.5 s: only the closing and the slip make the grip change. | [png](features/peg_insert/win_taxel_std.png) |
| `taxel_force` | ●●○ medium | std 0.301, phase explains 0 % of the variance | The footprint of the peg on the pads: which taxels carry it and how much. A CNN reads the shape, not only the sum. | [png](features/peg_insert/taxel_force.png) |
| `taxel_contrast` | ●○○ low | std 0.00552, phase explains 0 % of the variance | The change of each taxel since the last step. Slip shows as a moving edge even when the total load is large. | [png](features/peg_insert/taxel_contrast.png) |

<details><summary>The 14 images of this task</summary>

**`force_vec`**

![peg_insert force_vec](features/peg_insert/force_vec.png)

**`force_norm`**

![peg_insert force_norm](features/peg_insert/force_norm.png)

**`force_lat_ratio`**

![peg_insert force_lat_ratio](features/peg_insert/force_lat_ratio.png)

**`force_delta`**

![peg_insert force_delta](features/peg_insert/force_delta.png)

**`win_force_mean`**

![peg_insert win_force_mean](features/peg_insert/win_force_mean.png)

**`win_force_std`**

![peg_insert win_force_std](features/peg_insert/win_force_std.png)

**`taxel_total`**

![peg_insert taxel_total](features/peg_insert/taxel_total.png)

**`taxel_asym`**

![peg_insert taxel_asym](features/peg_insert/taxel_asym.png)

**`taxel_cop`**

![peg_insert taxel_cop](features/peg_insert/taxel_cop.png)

**`taxel_area`**

![peg_insert taxel_area](features/peg_insert/taxel_area.png)

**`win_taxel_mean`**

![peg_insert win_taxel_mean](features/peg_insert/win_taxel_mean.png)

**`win_taxel_std`**

![peg_insert win_taxel_std](features/peg_insert/win_taxel_std.png)

**`taxel_force`**

![peg_insert taxel_force](features/peg_insert/taxel_force.png)

**`taxel_contrast`**

![peg_insert taxel_contrast](features/peg_insert/taxel_contrast.png)

</details>

### Gear meshing

Phases of the synthetic episode: 1 close → 2 transport → 3 lower → 4 mesh → 5 seated.  Problem played in the second run: *jam: tooth on tooth, no rocking, no engagement*.

| Feature | Expected value | Real teleop demos | Why it helps this task | Image |
|---|---|---|---|---|
| `force_vec` | ●●● high | std 1.01, phase explains 33 % of the variance | Meshing is a force problem: the teeth rock against each other (F_x swings by several N) before they engage. The axis and sign say which way. | [png](features/gear_mesh/force_vec.png) |
| `force_norm` | ●●○ medium | std 1.14, phase explains 53 % of the variance | The gear task has the largest forces (std 5 N): the log keeps the lowering and the jam on one scale. | [png](features/gear_mesh/force_norm.png) |
| `force_lat_ratio` | ●●○ medium | std 0.142, phase explains 52 % of the variance | Engaged teeth transmit force sideways. A high ratio with rocking is meshing; a constant ratio is the jam. | [png](features/gear_mesh/force_lat_ratio.png) |
| `force_delta` | ●○○ low | std 0.427, phase explains 3 % of the variance | Engagement is an event: the force drops in one step when the teeth slide in. The level does not show it; the delta does. | [png](features/gear_mesh/force_delta.png) |
| `win_force_mean` | ●●○ medium | std 1.1, phase explains 56 % of the variance | The level of the push over 0.5 s, free of the rocking ripple: am I still pressing too hard? | [png](features/gear_mesh/win_force_mean.png) |
| `win_force_std` | ●●● high | std 0.564, phase explains 40 % of the variance | The rocking is the signal: the std over 0.5 s measures it. Searching has a large std, stuck has a small one. | [png](features/gear_mesh/win_force_std.png) |
| `taxel_total` | ●○○ low | std 0.0452, phase explains 7 % of the variance | Torque shears the gear in the grip, so the grip load follows the meshing force. | [png](features/gear_mesh/taxel_total.png) |
| `taxel_asym` | ●○○ low | std 0.0292, phase explains 5 % of the variance | Torque loads one finger more than the other, with the sign of F_x: asymmetry is a second, independent view of the rocking. | [png](features/gear_mesh/taxel_asym.png) |
| `taxel_cop` | ●●○ medium | std 0.171, phase explains 0 % of the variance | The gear slides on the pad under torque: the centre of pressure follows the rocking, and sits offset when jammed. | [png](features/gear_mesh/taxel_cop.png) |
| `taxel_area` | ●○○ low | std 0.0553, phase explains 8 % of the variance | Share of the pad in contact; a gear held by a wide face keeps it nearly constant. | [png](features/gear_mesh/taxel_area.png) |
| `win_taxel_mean` | ●○○ low | std 0.0242, phase explains 15 % of the variance | Smoothed grip load, robust to the rocking. | [png](features/gear_mesh/win_taxel_mean.png) |
| `win_taxel_std` | ●●○ medium | std 0.614, phase explains 45 % of the variance | The grip load ripples when the gear rocks in the fingers, and not when it is jammed. | [png](features/gear_mesh/win_taxel_std.png) |
| `taxel_force` | ●●○ medium | std 0.271, phase explains 0 % of the variance | The grasp pattern: a CNN can tell a gear held by the rim from one held by the hub, and see it shear under torque. | [png](features/gear_mesh/taxel_force.png) |
| `taxel_contrast` | ●○○ low | std 0.0316, phase explains 0 % of the variance | Rocking is a back-and-forth of the load across the pad: the contrast alternates sign with it. | [png](features/gear_mesh/taxel_contrast.png) |

<details><summary>The 14 images of this task</summary>

**`force_vec`**

![gear_mesh force_vec](features/gear_mesh/force_vec.png)

**`force_norm`**

![gear_mesh force_norm](features/gear_mesh/force_norm.png)

**`force_lat_ratio`**

![gear_mesh force_lat_ratio](features/gear_mesh/force_lat_ratio.png)

**`force_delta`**

![gear_mesh force_delta](features/gear_mesh/force_delta.png)

**`win_force_mean`**

![gear_mesh win_force_mean](features/gear_mesh/win_force_mean.png)

**`win_force_std`**

![gear_mesh win_force_std](features/gear_mesh/win_force_std.png)

**`taxel_total`**

![gear_mesh taxel_total](features/gear_mesh/taxel_total.png)

**`taxel_asym`**

![gear_mesh taxel_asym](features/gear_mesh/taxel_asym.png)

**`taxel_cop`**

![gear_mesh taxel_cop](features/gear_mesh/taxel_cop.png)

**`taxel_area`**

![gear_mesh taxel_area](features/gear_mesh/taxel_area.png)

**`win_taxel_mean`**

![gear_mesh win_taxel_mean](features/gear_mesh/win_taxel_mean.png)

**`win_taxel_std`**

![gear_mesh win_taxel_std](features/gear_mesh/win_taxel_std.png)

**`taxel_force`**

![gear_mesh taxel_force](features/gear_mesh/taxel_force.png)

**`taxel_contrast`**

![gear_mesh taxel_contrast](features/gear_mesh/taxel_contrast.png)

</details>

### Nut threading

Phases of the synthetic episode: 1 grasp → 2 move → 3 engage → 4 turn → 5 tight.  Problem played in the second run: *cross-threading: the nut does not turn, force piles up*.

| Feature | Expected value | Real teleop demos | Why it helps this task | Image |
|---|---|---|---|---|
| `force_vec` | ●●● high | std 1.01, phase explains 46 % of the variance | Threading turns the nut: F_x and F_y trace a circle, F_z is the push on the thread. The phase of the circle says how far the nut has turned. | [png](features/nut_thread/force_vec.png) |
| `force_norm` | ●●○ medium | std 1.07, phase explains 55 % of the variance | The turn keeps |F| steady while its direction rotates: |F| is the engagement quality, free of the rotation. | [png](features/nut_thread/force_norm.png) |
| `force_lat_ratio` | ●●○ medium | std 0.13, phase explains 37 % of the variance | Threads convert sideways force into progress. A nut pressed down without turning has ratio ≈ 0; a good turn has a high ratio. | [png](features/nut_thread/force_lat_ratio.png) |
| `force_delta` | ●○○ low | std 0.298, phase explains 2 % of the variance | The F_x/F_y circle has a known derivative: the delta gives the angular speed. A zero delta with high force is a stuck nut. | [png](features/nut_thread/force_delta.png) |
| `win_force_mean` | ●●○ medium | std 1.05, phase explains 57 % of the variance | Threading needs a steady engagement push: not too low (slips off), not too high (cross-thread). | [png](features/nut_thread/win_force_mean.png) |
| `win_force_std` | ●●○ medium | std 0.411, phase explains 16 % of the variance | A turning nut makes the force vary continuously; a stuck one does not: a progress meter without encoder. | [png](features/nut_thread/win_force_std.png) |
| `taxel_total` | ●●● high | std 0.077, phase explains 4 % of the variance | The nut is held lightly: the real taxels read 0 most of the time. Contact only appears at the grasp and with the turn: the events to catch. | [png](features/nut_thread/taxel_total.png) |
| `taxel_asym` | ●●○ medium | std 0.0422, phase explains 12 % of the variance | As the nut turns the load passes from one finger to the other: asymmetry follows the rotation. | [png](features/nut_thread/taxel_asym.png) |
| `taxel_cop` | ●●● high | std 0.291, phase explains 2 % of the variance | The contact stripe travels along the pad as the nut turns in the fingers: its position encodes the rotation angle. | [png](features/nut_thread/taxel_cop.png) |
| `taxel_area` | ●●○ medium | std 0.108, phase explains 11 % of the variance | Share of taxels touching: jumps up at each re-grasp, and is ≈ 0 when the nut is simply hanging. | [png](features/nut_thread/taxel_area.png) |
| `win_taxel_mean` | ●●○ medium | std 0.0328, phase explains 1 % of the variance | Bursts are short: averaging 0.5 s turns them into a usable 'am I gripping' level. | [png](features/nut_thread/win_taxel_mean.png) |
| `win_taxel_std` | ●●● high | std 0.867, phase explains 3 % of the variance | The burstiness itself: a turning nut shifts its contact continuously, a stuck one does not. | [png](features/nut_thread/win_taxel_std.png) |
| `taxel_force` | ●●● high | std 0.604, phase explains 2 % of the variance | Sparse and moving: where the nut touches the pad now. A CNN reads the stripe and its position. | [png](features/nut_thread/taxel_force.png) |
| `taxel_contrast` | ●●○ medium | std 0.0851, phase explains 0 % of the variance | With such sparse contacts the contrast is the natural input: it lights only the taxels that just changed. | [png](features/nut_thread/taxel_contrast.png) |

<details><summary>The 14 images of this task</summary>

**`force_vec`**

![nut_thread force_vec](features/nut_thread/force_vec.png)

**`force_norm`**

![nut_thread force_norm](features/nut_thread/force_norm.png)

**`force_lat_ratio`**

![nut_thread force_lat_ratio](features/nut_thread/force_lat_ratio.png)

**`force_delta`**

![nut_thread force_delta](features/nut_thread/force_delta.png)

**`win_force_mean`**

![nut_thread win_force_mean](features/nut_thread/win_force_mean.png)

**`win_force_std`**

![nut_thread win_force_std](features/nut_thread/win_force_std.png)

**`taxel_total`**

![nut_thread taxel_total](features/nut_thread/taxel_total.png)

**`taxel_asym`**

![nut_thread taxel_asym](features/nut_thread/taxel_asym.png)

**`taxel_cop`**

![nut_thread taxel_cop](features/nut_thread/taxel_cop.png)

**`taxel_area`**

![nut_thread taxel_area](features/nut_thread/taxel_area.png)

**`win_taxel_mean`**

![nut_thread win_taxel_mean](features/nut_thread/win_taxel_mean.png)

**`win_taxel_std`**

![nut_thread win_taxel_std](features/nut_thread/win_taxel_std.png)

**`taxel_force`**

![nut_thread taxel_force](features/nut_thread/taxel_force.png)

**`taxel_contrast`**

![nut_thread taxel_contrast](features/nut_thread/taxel_contrast.png)

</details>

### Whiteboard wiping

Phases of the synthetic episode: 1 approach → 2 press → 3 wipe → 4 lift.  Problem played in the second run: *the eraser tilts and skips: pressure drops, half the pad unloaded*.

| Feature | Expected value | Real teleop demos | Why it helps this task | Image |
|---|---|---|---|---|
| `force_vec` | ●●● high | std 0.864, phase explains 15 % of the variance | Wiping is a friction problem: F_z is the pressing force, F_x/F_y the friction. The sign of F_x gives the direction of the stroke. | [png](features/whiteboard_wipe/force_vec.png) |
| `force_norm` | ●●○ medium | std 0.463, phase explains 42 % of the variance | The magnitude of the load: pressing too lightly leaves ink, too hard stalls the arm. Keep it near the demonstrated 5 N. | [png](features/whiteboard_wipe/force_norm.png) |
| `force_lat_ratio` | ●●○ medium | std 0.0459, phase explains 22 % of the variance | Friction over pressure is the friction coefficient of the stroke: high when the eraser drags, low when it floats. A direct measure of wiping. | [png](features/whiteboard_wipe/force_lat_ratio.png) |
| `force_delta` | ●○○ low | std 0.402, phase explains 0 % of the variance | At each reversal the friction flips: the delta marks the turnaround, which tells when the next stroke starts. | [png](features/whiteboard_wipe/force_delta.png) |
| `win_force_mean` | ●●○ medium | std 0.457, phase explains 59 % of the variance | The pressing force over 0.5 s, free of the stroke's oscillation. | [png](features/whiteboard_wipe/win_force_mean.png) |
| `win_force_std` | ●○○ low | std 0.366, phase explains 4 % of the variance | How much the force varies in 0.5 s: stroking against hovering. | [png](features/whiteboard_wipe/win_force_std.png) |
| `taxel_total` | ●○○ low | std 0.0447, phase explains 0 % of the variance | Both pads are loaded uniformly (≈ 3.6 N per taxel in the real data): the sum is the pressing force as the fingers feel it. | [png](features/whiteboard_wipe/taxel_total.png) |
| `taxel_asym` | ●○○ low | std 0.026, phase explains 1 % of the variance | Left-right asymmetry shows if the eraser is held rotated. | [png](features/whiteboard_wipe/taxel_asym.png) |
| `taxel_cop` | ●○○ low | std 0.0642, phase explains 1 % of the variance | Friction twists the eraser against the pad: the centre of pressure moves along the rows with the stroke velocity, and jumps when the eraser tilts. | [png](features/whiteboard_wipe/taxel_cop.png) |
| `taxel_area` | ●○○ low | std 0.011, phase explains 0 % of the variance | Contact area: a flat eraser loads all 56 taxels, a tilted one loads half. The cheapest 'is it flat?' signal. | [png](features/whiteboard_wipe/taxel_area.png) |
| `win_taxel_mean` | ●○○ low | std 0.00744, phase explains 6 % of the variance | A smoothed pressure level for the press phase. | [png](features/whiteboard_wipe/win_taxel_mean.png) |
| `win_taxel_std` | ●●○ medium | std 0.853, phase explains 12 % of the variance | Stick-slip makes the load flicker: a high std over 0.5 s means chatter. | [png](features/whiteboard_wipe/win_taxel_std.png) |
| `taxel_force` | ●○○ low | std 0.107, phase explains 1 % of the variance | A pressure image of the eraser: flat contact, tilt and edge pressing look different, and so does the stroke direction. | [png](features/whiteboard_wipe/taxel_force.png) |
| `taxel_contrast` | ●○○ low | std 0.0689, phase explains 0 % of the variance | Strokes shift the load between the leading and trailing edges: the contrast image shows the direction of motion. | [png](features/whiteboard_wipe/taxel_contrast.png) |

<details><summary>The 14 images of this task</summary>

**`force_vec`**

![whiteboard_wipe force_vec](features/whiteboard_wipe/force_vec.png)

**`force_norm`**

![whiteboard_wipe force_norm](features/whiteboard_wipe/force_norm.png)

**`force_lat_ratio`**

![whiteboard_wipe force_lat_ratio](features/whiteboard_wipe/force_lat_ratio.png)

**`force_delta`**

![whiteboard_wipe force_delta](features/whiteboard_wipe/force_delta.png)

**`win_force_mean`**

![whiteboard_wipe win_force_mean](features/whiteboard_wipe/win_force_mean.png)

**`win_force_std`**

![whiteboard_wipe win_force_std](features/whiteboard_wipe/win_force_std.png)

**`taxel_total`**

![whiteboard_wipe taxel_total](features/whiteboard_wipe/taxel_total.png)

**`taxel_asym`**

![whiteboard_wipe taxel_asym](features/whiteboard_wipe/taxel_asym.png)

**`taxel_cop`**

![whiteboard_wipe taxel_cop](features/whiteboard_wipe/taxel_cop.png)

**`taxel_area`**

![whiteboard_wipe taxel_area](features/whiteboard_wipe/taxel_area.png)

**`win_taxel_mean`**

![whiteboard_wipe win_taxel_mean](features/whiteboard_wipe/win_taxel_mean.png)

**`win_taxel_std`**

![whiteboard_wipe win_taxel_std](features/whiteboard_wipe/win_taxel_std.png)

**`taxel_force`**

![whiteboard_wipe taxel_force](features/whiteboard_wipe/taxel_force.png)

**`taxel_contrast`**

![whiteboard_wipe taxel_contrast](features/whiteboard_wipe/taxel_contrast.png)

</details>

## 7. Reading the real data

After the commands of section 4, look at, per task: (1) the normal axis; (2) the features that do not move (`static` near 100 %) — they carry nothing here and can be dropped from a later set;
(3) `eta2`: a feature with `eta2` near 1 is a clock of the episode (useful as a phase cue but also a way to overfit); one near 0 depends on events rather than on time;
(4) whether the ranges are those of the images (`taxel_force` of peg and gear is zero on 40 of 56 taxels). The survey JSON holds the real per-phase profiles; `scripts/touch_feature_figures.py`
does not read it yet: the images stay synthetic until it does.

## 8. What this does not cover

* One feature set (all 14) for now, on purpose: the first goal is to see whether extracted features beat the raw readings. The ablations (a family, a feature) come only if a clear effect shows.
* The learned geometry factor of the paper (point cloud) is not reproduced.
* Nothing here is trained yet: no extracted-feature run has been launched; the configs are written once the sets of section 4 exist.
