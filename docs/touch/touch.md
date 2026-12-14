# Touch in the models: what is built, how it is switched on, and the choices behind it

This sheet describes how the touch signals of the environment reach the two models (pi0.5 / pi0 and pi0-FAST), and which design choices were made
for the experiment. It states facts and decisions; which experiments to run is not decided here.

Code: `src/touch/features.py` (the signals and the vector), `src/touch/injection/` (where and how touch enters), `src/models/touch_models.py` (the
models), `src/models/touch_encoder.py` (the encoder: `linear`, `mlp`, `cnn`), `src/models/settings.py` (the YAML blocks), `src/models/openpi_policy.py` and `src/models/loading.py` (data path and weights).
Tests: `tests/test_touch_features.py`, `tests/test_model_settings.py`, `tests/test_openpi_policy.py`, `tests/test_touch_models.py`,
`tests/test_touch_models_fast.py`, `tests/test_touch_encoder.py`, `tests/test_touch_cnn_configs.py`.

## 1. In short

- Touch is **off** in the shipped model YAMLs: they are the task-only baseline, and a model with touch off is exactly the model without this code.
- Touch is given to the **action head** of a model. The `vlm` block also accepts the switches, but no injection is written for it: a model that asks
  for it stops with an error that says so (nothing is ignored silently).
- The touch signals are turned into a vector, a small encoder turns the vector into `num_tokens` **soft tokens** (vectors of the width of the
  model), and the tokens are placed **at the start of the part of the model that produces the actions**. The images and the prompt are processed as
  before and cannot read them.
- Both models are wired the same way from the user's side: the same switches, the same controls, the same data path. They differ in where the tokens
  are in the sequence (section 4).

## 2. The signals

| name | key of the environment | size | what it is |
|---|---|---|---|
| `taxels` | `extra/tactile` | 2 x 7 x 4 = 56 | net contact force of each taxel zone of the two fingers, N (robot `robotiq_2f85_tsf` only) |
| `wrist_force` | `extra/ft_force` | 3 | force measured by the wrist force sensor, N |
| `grip_effort` | `extra/gripper_effort` | 1 | PD torque demanded of the gripper's finger joint, N.m (Robotiq robots only) |
| `joint_residual` | `client/previous_joint_target` and `observation/joint_position` | 7 | a force **estimate** from the encoders: (previous joint target - measured joint position) / 0.02 rad (the "proxy"; 0 at the first step of an episode) |

The vector given to a component is, in this order, only the parts that are switched on:

    [ force part | taxels flattened (56) ]
    force part = [wrist_force (3) if selected | grip_effort (1) if selected]     (force_mode: measured)
               = [joint_residual (7)]                                             (force_mode: proxy)

Every entry is mapped by `sign(x) * log1p(|x|)`: no clip and no hand-tuned scale, the sign is kept, zero stays zero, and the large forces of a hard
contact are compressed. The vector is **not** normalised with the norm statistics of the actions and the state.

A missing signal raises an error: a vector of zeros would be a silent, wrong "no contact". The server only sends `extra/tactile` for
`robotiq_2f85_tsf` and `extra/gripper_effort` for Robotiq robots, and the demonstrations hold the signals they were recorded with.

## 3. The switches

Written in the block of the component, in `configs/model/<model>.yaml`, or given as overrides (`--set` of `scripts/probe_vla.py`,
`--model-set` of `scripts/sft.py`, `model_set:` of an experiment file) with the same names, for example `action_head.use_tactile=true`.

| key | values | default | meaning |
|---|---|---|---|
| `use_tactile` | true / false | false | the 56 taxels |
| `use_force` | true / false | false | the force signals |
| `force_mode` | `measured` / `proxy` | `measured` | read the force sensors, or estimate it from the encoders |
| `force_signals` | list of `wrist_force`, `grip_effort` | both | which measured force signals (needs `use_force` and `measured`); the order of the list does not matter |
| `input` | `real` / `zeros` / `shuffled` / `constant` | `real` | a control, section 6 |
| `touch_stats` | path of a touch statistics file | none | only with `input: constant` (section 6b) |
| `encoder` | `mlp` / `linear` / `cnn` | `mlp` | how the vector becomes tokens (section 5); `cnn` needs `use_tactile: true` |
| `hidden` | integer | 256 | width of the hidden layer of the `mlp` and of the `cnn` |
| `num_tokens` | integer | 1 | how many tokens the encoder writes |
| `cnn_channels` | list of integers | `[16, 32]` | only with `encoder: cnn`: the output channels of its convolutions, one entry per layer |
| `cnn_kernel` | integer | 3 | only with `encoder: cnn`: the (square) kernel of its convolutions |

Combinations that make no sense are refused when the YAML is read (a `force_signals` list without `use_force`, an `input` control with no signal
switched on, an unknown encoder, ...).

The shipped YAMLs list only the keys they always had (`use_lora`, `lora_rank`, `use_tactile`, `use_force`, `force_mode`). The other keys are **not**
written in them on purpose: a saved run compares the model YAML it was started with against the current one to resume, and a new key would refuse
every run saved before. An absent key is its default.

For pi0.5 the touch keys are in the `action_head` block, next to its LoRA keys. pi0-FAST has no action expert, so its `action_head` block (absent
from the shipped YAML) holds the **touch and injection keys only**; its LoRA is the `vlm` block's, and a LoRA key in its `action_head` block is refused.

## 4. Where the tokens go

Both models read their input as a sequence of tokens and run a transformer over it. The touch tokens are put where the model starts producing the
actions, so that the part of the computation that interprets the images and the task is the same as without touch.

### pi0.5 / pi0

The sequence has two parts: the prefix (images and prompt, read by the Gemma 2B) and the suffix (read by the action expert, Gemma 300M), which holds
the noisy action tokens (pi0 also has one state token there). The touch tokens are **put in front of the suffix**:

    prefix (images, prompt) | touch tokens | [state token, pi0 only] | noisy action tokens

- The prefix cannot attend to the suffix, touch tokens included (the same rule that applies to the state token of pi0): the perception is computed
  exactly as without touch.
- Every touch token attends to the prefix and to the touch tokens before it; every action token attends to the prefix and to all the touch tokens.
- The positions of the action tokens move by `num_tokens`.
- The loss and the sampling are openpi's own, unchanged.

### pi0-FAST

There is a single Gemma. The input is: image tokens, then the text of the prompt (task and discretised state), then `Action:` and the FAST action
tokens. openpi marks the first two groups as bidirectional and the action tokens as causal. The touch tokens are **inserted between the prompt text
and `Action:`**, where the causal part begins:

    image tokens | prompt text (task, state) | touch tokens | "Action:" | FAST action tokens

- The images and the prompt cannot attend to the touch tokens; `Action:` and every action token can.
- During training, `num_tokens` slots are inserted in each row of the token arrays (a dummy id, valid, causal, outside the loss) and their embeddings
  are replaced by the encoder's output. The sequence is `num_tokens` longer, and the next-token targets and the loss mask are shifted with it, so the
  loss is the same cross entropy on the same targets.
- At inference there are no action tokens yet: the slots go right after the last token of the prompt.
- The length of the sequence grows by `num_tokens` (compare with `max_token_len`, 180, of which at most 62 are used on our demonstrations).

### Why this place

- The touch signal is an information about the contact at the moment of acting, like the state. For pi0 the state already enters at this place (a
  continuous token in front of the actions); this is the same place for the touch.
- The perception part (images, prompt) is pretrained and is left as it is: touch cannot change what the model sees or understands of the task, it can
  only change how the action is decided from it. A touch signal read by the whole model would also change the representation of the images.
- The comparison between models is the same experiment: touch is read by the action decoding in both.

### Not written

- Touch for the `vlm` component (tokens in front of the images and the prompt, or the touch discretised into the prompt text): no injection exists, the
  model refuses to start with this switch.
- Several touch encoders or several injection places in one model.

## 5. The encoder, and what it adds to the model

`encoder: mlp` is linear -> swish -> linear (the shape of openpi's own time MLP); `linear` is a single linear map. The output has `num_tokens` x
(width of the model) values, cut into `num_tokens` tokens. The width is 1024 for the action expert of pi0.5 / pi0 and 2048 for the Gemma of pi0-FAST.

**`encoder: cnn`** (`src/models/touch_encoder.py`) keeps the MLP as it was (it stays the default, and a YAML without the new keys builds the encoder every earlier run was trained with) and
puts a small convolutional network in front of it, on the taxels. It reads the layout of the touch vector (section 2: `[force | taxels]`, the taxels being the last 56 values):

    taxels (56) -> (2 fingers, 7, 4) -> image (7, 4, 2), one channel per finger
                -> [conv 3x3, "same" padding, swish] x 2 (16 then 32 channels; `cnn_channels`, `cnn_kernel`) -> flatten (7 x 4 x 32 = 896)
    + the force part (the 4 measured values, unchanged; nothing when the taxels are alone) -> linear (hidden) -> swish -> linear (num_tokens x width, starts at zero)

A convolution sees a zone and its neighbours on the pad, and the two fingers at the same place, with the same weights everywhere: it is the structure the 56 values have and the MLP ignores.
No pooling (28 zones) and no normalisation layer; the input is the vector as before (`sign(x) * log1p(|x|)`, section 2). It needs the taxels: with `use_force` alone (E3) there is no image,
and the YAML is refused with a message that says so (both when it is read and when the model is built). The 40 taxels that are constant in PegInsert and GearMesh are zero images there, which the
convolutions handle without a special case. The parameters are `touch_encoder/{conv_0, conv_1, hidden, out}/{kernel, bias}`: trained with the LoRA, absent from the base checkpoints, initialised by the model
(`TOUCH_PARAM_REGEX` already matches them), saved with the checkpoints. The evaluation of a run reads the model settings from the run's `config.json` (`encoder: cnn` included), so it rebuilds the same encoder without a flag; a resume refuses a model YAML that differs from the saved one.

To ask for it: `action_head.encoder: cnn` in the experiment's `model_set` (or `--model-set action_head.encoder=cnn`), with the touch switches of E1 or E2. The 24 configs
`configs/experiment/sft/<task>/touch_cnn/<model>_lora_<demos>_cnn_<code>.yaml` are E1 (`taxels_force`; teleop, scripted, noisy) and E2 (`taxels`; teleop) with this encoder and nothing else changed
(run names `<task>_<model>_lora_<demos>_cnn_<code>_seed<N>`, 3 tasks x 2 models x 4 variants x 3 seeds = 72 runs): the comparison with the same experiment and the MLP isolates the encoder.
E3 (the force alone) has no taxels to convolve, so it has no CNN version and keeps its MLP runs. Their folder is not the one of the 48 configs of the study (`touch/`, written by `scripts/study/touch_experiments.py`), which keep the MLP.

**Curves: base, MLP and CNN.** In `scripts/plot_sft_seeds.py` the run `<demos>_cnn_<code>` is the CNN, `<demos>_<code>` the MLP and `<demos>` the base (no touch). `--color-by encoder` draws them on the same panel
(one panel per task, model and demos type; no touch grey, MLP blue, CNN red; E1/E2 as line style and marker). The same command gives each comparison separately by what its `--glob` keeps, e.g.
`--color-by encoder --every 400 --runs-root runs/sft/gear_mesh --glob '*_pi05_lora_teleop_seed4[234]' '*_pi05_lora_teleop_taxels_force_seed4[234]' '*_pi05_lora_teleop_cnn_taxels_force_seed4[234]'` for all three,
without the MLP glob for base and CNN, without the CNN glob for base and MLP. The default view and `--color-by touch` refuse a panel that holds an MLP and a CNN of the same demos type and code (they would look alike).

The **output layer starts at zero** (weights and bias): at initialisation the touch tokens are zero vectors, and the first updates grow them from
there. This does not make the model identical to the baseline at the start: the extra tokens still take part in the attention (a zero vector is
not removed from the softmax). The `input: zeros` control (section 6) is what separates "extra tokens and parameters" from "the information".

Parameters added (weights and biases), for 1 token:

| vector | `mlp`, hidden 256 | `linear` |
|---|---|---|
| force, 4 values | 0.26 M (pi0.5), 0.53 M (pi0-FAST) | 5 k, 10 k |
| taxels, 56 values | 0.28 M, 0.54 M | 58 k, 117 k |
| taxels + force, 60 values | 0.28 M, 0.54 M | 62 k, 125 k |
| taxels + force, 60 values, `cnn` (channels 16, 32, hidden 256) | 0.50 M, 0.76 M | |

(`TokenInjection.n_params(width)` gives the exact number for any setting.) Compared with the 3.4 G parameters of pi0.5, this is below 0.01 %.

## 6. The controls and the levers

What the switches allow to compare. Each comparison keeps the rest of the model and the training identical.

| lever | what it separates |
|---|---|
| all off (shipped YAML) vs touch on | the effect of touch as a whole |
| `use_tactile` / `use_force` alone or both | which signal group matters |
| `force_signals` (`wrist_force`, `grip_effort`) | which measured force signal matters |
| `force_mode: measured` vs `proxy` | a force sensor vs an estimate made from the encoders only |
| `input: zeros` vs `real` | the **information** of the signals from the **capacity** (the same tokens and parameters, trained and evaluated, with a vector of zeros of the same size) |
| `input: shuffled` vs `real` | whether the model uses the **link** between the signals and the demonstration, rather than their statistics: each training row gets the vector of another row of its batch (the previous one; the first row takes the last's), so the values keep their distribution and lose their link to the row |
| `input: constant` vs `real` | the **information** of the signals, with a signal that is there: every row is given the same vector, the mean of each channel over the demonstrations (section 6b). Unlike `zeros`, it is a plausible reading of the sensor, not an extreme one |
| `num_tokens`, `encoder`, `hidden`, `cnn_channels` | the size and the shape of the interface between the touch vector and the model (`encoder: cnn` against `mlp`: whether the layout of the taxels helps) |

Details of the controls:

- `zeros` asks for no signal: the observation does not need to carry the touch keys.
- `constant` asks for no signal either, and is given at training and at acting time (section 6b).
- `shuffled` is applied to **training batches only** (it needs at least 2 rows per batch). When the policy acts, it is given the real signals.
- Whether a training batch is long enough for `shuffled` to be a real control (the rows of one batch are from different steps or episodes, and their
  signals actually differ) is a property of the batch, not checked by the code.

## 6b. The constant control, and the alterations of the taxels

These need statistics of the demonstrations: `python -m scripts.demos.compute_touch_stats --demos-dir demos/isaaclab/ForgePegInsert_Robotiq_teleop --output assets/touch_stats/peg_insert/teleop.json --max-episodes 50`
(CPU, no model, no image: it reads the touch arrays of the `ep_*.npz` files). One file per task and demonstration set, `assets/touch_stats/<task>/<set>.json` (`src/touch/stats.py`):
for the wrist force (3), the gripper effort (1) and the taxels (56), the mean and the standard deviation of every channel over all the steps of the first `--max-episodes` episodes, in raw
units and after the map `sign(x) * log1p(|x|)`. Only what uses them needs them; the real signals, `zeros` and `shuffled` use none.

**`input: constant`** (`touch_stats: <file>` next to it, in the same block). The model has the same touch module, tokens and parameters as with real signals and is given, at every step of the
training and of the evaluation, the vector of the `log_mean` of the selected channels (the layout of the vector: force signals, then taxels). The signal is in the range of the real ones and says
nothing about the episode. It replaces `zeros` where a vector of zeros would read as something (all pads silent). The run and the evaluation print the file they read; the evaluation writes its sha256
in `eval_protocol.json` (`touch_stats_sha`). A missing file stops `scripts/sft.py` before the model is loaded, and the evaluation before anything starts.

**Alterations of the taxels** (`src/touch/perturb.py`), the small differences between a sensor and the one the model learned on:

| kind | what the policy reads |
|---|---|
| `noise` | each taxel plus a gaussian noise of `noise` times the standard deviation of that taxel over the demonstrations (raw), new at every step |
| `gain` | each taxel times a gain drawn once per episode in `[1 - gain, 1 + gain]` |
| `dead` | a fraction of the ACTIVE taxels (standard deviation > 0 over the demonstrations: 16 of the 56 in PegInsert and GearMesh, all 56 in NutThread) reads 0 for the whole episode, always `round(fraction × active)` of them |
| `finger_off` | the 28 taxels of one finger read 0 for the whole episode |

They are made on the raw readings, before the map, on the taxels only (the force signals are left alone), and are **coherent inside an episode**: the dead pads, the gains and the noise level of an
episode do not change during it. They are a function of (seed, episode, step) and nothing else, so the same inputs give the same readings whatever the batch or the order, and the levels are nested
for one episode (the pads that are dead at `dead_10` are among those of `dead_25`; `gain_30` is three times the deviation of `gain_10`). Two uses, never mixed in one run:
- **Evaluation**, `python -m scripts.eval_sft --run <run> --touch-perturb dead_25 --touch-stats assets/touch_stats/<task>/<set>.json --touch-perturb-seed 0 --output-dir <run>/eval_500_dead_25`:
  the presets are `clean`, `noise_0.1`, `noise_0.3`, `gain_10`, `gain_30`, `dead_10`, `dead_25`, `finger_off`; the episode key is the episode's seed, so every model meets the same failures on the same
  episode; one condition per output folder (it is in the protocol, a folder never mixes two). A model that would not notice (no taxels, `zeros`, `constant`) is refused.
- **Training** (`touch_perturb` of the SFT config, `docs/algos/sft.md`): a condition is drawn per (episode, epoch), the same for every step of the episode.

What this does not imitate: a change in the physics of the contact (another pad material, another friction), and a drift inside an episode.

## 7. Weights, training and loading

- The encoder's parameters are under `touch_encoder/...` in the model. openpi's freeze filter only freezes the Gemma weights that are not LoRA, so
  the encoder is **trained** with LoRA on, with LoRA off (full fine-tuning) and with LoRA on one component only.
- The base checkpoints do not hold these parameters. A model with touch is loaded with `load: weight_loader` (`load: strict` is refused with a message
  that says so): the loader takes the checkpoint weights and, for every parameter whose name matches `.*(lora|touch).*` and that the checkpoint
  lacks, the model's own initialisation. The initialisation is drawn from the seed of the policy, like the LoRA matrices.
- A checkpoint saved by the SFT holds the trained parameters, the encoder included; to evaluate it the model YAML must carry the same touch
  settings it was trained with (the encoder shape decides the parameter shapes).
- Loading is strict about everything else: a base weight missing from the checkpoint is still an error.

## 8. The data path

- The environment's observation carries the signals under the keys of section 2. For the demonstrations (`src/algos/demos.py`) they are served
  under the same keys when the `.npz` files hold them, so an SFT with touch needs no other data path.
- `rows_of(obs, prompt, policy.touch)` adds the vector of the component to each row under `touch/action_head`. openpi's input transforms rebuild
  the row from the keys they know and would drop it: `OpenPIPolicy` takes it out before the transforms and puts it back after, as the `touch` field of
  the `TouchObservation` given to the model (`plan`, `training_batch`, `training_batch_from_normalized` and the evaluation all go through it).
- openpi's `preprocess_observation` rebuilds a plain `Observation` and would drop the field too: it is wrapped once per process
  (`install_touch_preprocess`), and the result is unchanged for an observation without touch. The openpi code itself is not modified.
- With the force proxy the rollout loop adds `client/previous_joint_target` to the observation (`uses_previous_target`); the `zeros` control needs no
  signal and so does not.

## 9. What was tested, and what was not

Tested on CPU with tiny models (Gemma `dummy` variants, openpi's SigLIP tower): where the tokens are, who attends to them, that the prompt and the
images are computed without the touch, the alignment of the loss targets after the slots are inserted (pi0-FAST), that the touch changes the loss and the
samples, that the encoder receives a gradient, the weight-loader merge, the data path of the policy (`plan`, `training_batch`), and the three input
controls, the `constant` control and the alterations of the taxels (`tests/test_touch_alterations.py`).

Not tested: the real checkpoints (nothing was loaded from them with touch on), a real SFT or RL run, the memory and the step time of a model with
touch on the GPUs, pi0 (the pi0.5 code path covers it, the state token is the only difference) and the effect of any setting on the success rate.
