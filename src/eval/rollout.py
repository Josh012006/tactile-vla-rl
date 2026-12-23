"""One round of a FORGE rollout driven by a VLA policy through src/models/interface.py: chunks executed `replan` steps at a time, the
task progress recorded at every step. numpy only (no JAX): it works with any `VLAPolicy`, openpi or a test double.

Used by scripts/probe_vla.py today; an algorithm's evaluation will use it too.
"""
from __future__ import annotations

import time
from typing import Callable, List, Optional, Sequence

import numpy as np

from src.envs import protocol as P
from src.eval.progress import progress_sample, progress_summary
from src.models.interface import VLAPolicy, take
from src.touch.history import TouchHistory, with_touch_window


def looks_like(raw_chunk: np.ndarray, q_plan: np.ndarray) -> dict:
    """Indicator only: is the raw chunk closer to zero (offsets) or to the current joint state (absolute targets)?"""
    raw = np.asarray(raw_chunk, dtype=np.float64)[:, :7]
    q = np.asarray(q_plan, dtype=np.float64)[:7]
    d_off, d_abs = float(np.abs(raw).mean()), float(np.abs(raw - q).mean())
    return {"mean_abs_raw": d_off, "mean_abs_raw_minus_state": d_abs, "looks_like": "offsets" if d_off < d_abs else "absolute"}


def with_previous_target(obs: dict, actions: np.ndarray, steps_done: Sequence[int]) -> dict:
    """`obs` (N environments) + `client/previous_joint_target`, what a force PROXY reads (src/touch/features.py): the joint targets last commanded to each environment (the first 7 values of the
    last action sent), and the measured joints themselves (a zero residual) for an environment that has not acted yet. `actions`, `steps_done`: indexed like `obs` (all N)."""
    q = np.asarray(obs[P.JOINT_POSITION], np.float32)[:, :7]
    acted = np.asarray(steps_done) > 0
    return {**obs, P.PREVIOUS_TARGET: np.where(acted[:, None], np.asarray(actions, np.float32)[:, :7], q).astype(np.float32)}


# The readings recorded at every step by `record_series`, under the names the demonstration files use (docs/demos/demos.md): no image. A key the server does not send (taxels, finger effort) is left out.
SERIES_KEYS = {P.JOINT_POSITION: "joint_position", P.GRIPPER_POSITION: "gripper_position", P.PEG_SOCKET_OFFSET: "peg_socket_offset", P.FT_FORCE: "ft_force",
               P.GRIPPER_EFFORT: "gripper_effort", P.TACTILE: "tactile"}


def series_row(obs: dict, env: int) -> dict:
    """The SERIES_KEYS readings of environment `env` in an observation, copied (the arrays of `obs` are the client's buffers)."""
    return {name: np.array(np.asarray(obs[key])[env], dtype=np.float32) for key, name in SERIES_KEYS.items() if key in obs}


def series_arrays(rows: List[dict], actions: List[np.ndarray], plan_index: List[int]) -> dict:
    """The step-by-step record of one episode as arrays. `rows[t]` is the reading BEFORE action t, with one more row at the end (after the last action): T + 1 rows for T actions.
    The first T rows line up with `actions`, the way a demonstration file does. `plan_index[t]` is the chunk (0-based) that action t came from."""
    out = {name: np.stack([r[name] for r in rows]) for name in rows[0]} if rows else {}
    out["actions"] = np.stack(actions).astype(np.float32) if actions else np.zeros((0, P.ACTION_DIM), np.float32)
    out["plan_index"] = np.asarray(plan_index, np.int32)
    return out


def run_rollout(env, policy: VLAPolicy, steps: int, replan: int, seed: int = 0,
                on_step: Optional[Callable[[int, object, List[int]], None]] = None, *, round_id: int = 0, active: Optional[Sequence[bool]] = None,
                row_seeds: Optional[Callable[[int, int], int]] = None, pad_to: Optional[int] = None,
                on_env_done: Optional[Callable[[int, dict], None]] = None, record_series: bool = False,
                obs_filter: Optional[Callable[[dict, Sequence[int]], dict]] = None,
                end_probe: Optional[Callable[[List[int]], dict]] = None) -> dict:
    """One round (one episode per environment) driven by `policy` (src/models/interface.py: one batched call for the environments that
    need a new chunk). `env` is a VectorEnvClient. A chunk is executed `replan` steps, then the model is called again from the new
    observation. Stops at `steps` steps or when every episode has ended. auto_reset is off: nothing starts by itself.
    A policy with `uses_previous_target` (a component with the force proxy) is given `client/previous_joint_target` with every observation (`with_previous_target`); the others see the
    observation as the server sent it.
    A policy with `touch_window` > 1 (a component that reads extracted touch features, src/touch/extract.py) is given the last `touch_window` steps of the taxels and the wrist force with every
    observation (`client/touch_window/*`, src/touch/history.py): the loop keeps them after the reset and after EVERY step, not only when the model plans, and the first observation fills the window at
    the start of an episode, as the training set does. `obs_filter` is applied to every step that enters the window, with the steps the environment has taken at that step.
    `on_step(t, res, plans_per_env)` is called after the reset (t = 0) and after every step: used to record the video.

    The round is `reset(seed=seed, round=round_id)`: the start of every environment is a function of those, of the number of environments and of its index.
    `active` (default: all): the environments that play. The others are held where they are (their joint targets are their own joint positions) and the policy
    is never called for them; they still exist in the simulator, so the start states of the others do not depend on which ones play. The rollout ends when every
    ACTIVE episode has ended.
    `row_seeds(env, k)` -> the seed of the sampling noise of the k-th plan (0-based) of environment `env` (`VLAPolicy.plan(row_seeds=...)`); `pad_to`: the batch size
    of every model call (`VLAPolicy.plan(pad_to=...)`). `on_env_done(env, summary)` is called when the episode of an environment ends, with its entry of `envs`.
    `record_series`: every playing environment's readings and actions at every step (`series_arrays`) go in its entry as `series`. Off by default: the entries are then what they always were.
    `obs_filter(obs, steps_done)`: what stands between the environment and the policy (the alterations of the taxels, src/touch/perturb.py `EpisodeFilter`): the observation the policy is
    given is its result, `steps_done[e]` being the steps environment e has taken. What is recorded (the series, the progress, the videos) is what the environment sent. None (default): the
    policy sees the observation as the server sent it.
    `end_probe(ended)`: called right after the step in which the episodes of the environments `ended` (a list) end, before their summaries are made: it reads what the server holds at that
    moment (the whiteboard task: the share of the writing erased, the picture of the board) and returns {environment: dict}; each dict is added to that environment's summary. None (default):
    nothing is read and the summaries are what they always were."""
    n, prompt = env.num_envs, env.spec.prompt
    semantics = policy.info.output_semantics
    replan = max(1, min(int(replan), policy.info.action_horizon))
    play = np.ones(n, bool) if active is None else np.asarray(active, bool)
    if play.shape != (n,):
        raise ValueError(f"active must have one entry per environment ({n}), got shape {play.shape}")
    res = env.reset(seed=seed, round=round_id)
    start = res.start                                          # what the server says about the starts of this round (GearMesh: where the gear is held, whether the start is valid), None if it says nothing
    actions = np.zeros((n, P.ACTION_DIM), np.float32)         # rows of environments that ended are ignored by the server (not acting)
    chunk: List[Optional[np.ndarray]] = [None] * n
    used = [0] * n
    ended = ~play                                              # an environment that does not play never asks the policy for anything
    plans: List[dict] = []
    track = [[] for _ in range(n)]              # |target - joint state after the step| (rad, max over the 7 joints), per step
    first_q = np.array(res.obs[P.JOINT_POSITION], dtype=np.float32)
    window = int(getattr(policy, "touch_window", 1) or 1)
    history = TouchHistory(n, window) if window > 1 else None            # the last `window` steps of the touch signals of each environment, for extracted features
    if history is not None:
        history.push(obs_filter(res.obs, [0] * n) if obs_filter is not None else res.obs)
    n_plans = [0] * n
    plan_ms = [[] for _ in range(n)]            # wall time of the model calls that planned for each environment (shared with the others of the batch)
    decoded = [[0, 0] for _ in range(n)]       # pi0-FAST: [chunks, chunks that could not be decoded] per environment
    progress = [[{"t": 0, **progress_sample(res.obs, e)}] for e in range(n)]
    finished: dict = {}                        # env -> its summary, taken on the step its episode ended (the flags of `res` only say what happened on the LAST step)
    probed: dict = {}                          # env -> what `end_probe` read on the step its episode ended
    rec_rows: List[List[dict]] = [[] for _ in range(n)]       # record_series: readings before each action, then the last ones
    rec_actions: List[List[np.ndarray]] = [[] for _ in range(n)]
    rec_plans: List[List[int]] = [[] for _ in range(n)]

    def summary(e: int) -> dict:
        out = {"env": e, "success": bool(res.success[e]), "terminated": bool(res.terminated[e]), "truncated": bool(res.truncated[e]),
               "steps": len(track[e]), "tracking_err_max_rad": max(track[e]) if track[e] else None,
               "tracking_err_mean_rad": float(np.mean(track[e])) if track[e] else None,
               "joint_motion_rad": float(np.abs(np.asarray(res.obs[P.JOINT_POSITION][e]) - first_q[e]).max()),
               "progress": progress_summary(progress[e], bool(res.success[e])), "progress_series": progress[e], "plan_wall_ms": list(plan_ms[e])}
        if decoded[e][0]:
            out["decode"] = {"chunks": decoded[e][0], "failed": decoded[e][1], "failed_rate": decoded[e][1] / decoded[e][0]}
        if start is not None:
            out["start_grasp_mm"] = float(start["start_grasp_mm"][e])
            out["start_valid"] = bool(start["start_valid"][e])
        if e in probed:
            out.update(probed[e])
        if record_series:
            out["series"] = series_arrays(rec_rows[e], rec_actions[e], rec_plans[e])
        return out

    if record_series:
        for e in range(n):
            if play[e]:
                rec_rows[e].append(series_row(res.obs, e))
    if on_step:
        on_step(0, res, n_plans)
    t = 0
    while t < steps and not bool(ended[play].all()) and not res.all_done:
        need = [e for e in range(n) if not ended[e] and (chunk[e] is None or used[e] >= replan)]
        if need:
            kwargs = {}
            if row_seeds is not None:
                kwargs["row_seeds"] = [row_seeds(e, n_plans[e]) for e in need]
            if pad_to is not None:
                kwargs["pad_to"] = pad_to
            t_call = time.monotonic()
            seen = obs_filter(res.obs, [len(x) for x in track]) if obs_filter is not None else res.obs
            obs_in = with_previous_target(seen, actions, [len(x) for x in track]) if getattr(policy, "uses_previous_target", False) else seen
            obs_in = with_touch_window(obs_in, history)
            plan = policy.plan(take(obs_in, need), prompt, **kwargs)
            wall_ms = 1e3 * (time.monotonic() - t_call)           # includes the conversions around the model call
            valid = getattr(policy, "last_valid", None)
            for k, e in enumerate(need):
                q_plan = np.asarray(res.obs[P.JOINT_POSITION][e], dtype=np.float32)
                raw = plan.raw[k, 0]
                chunk[e], used[e] = plan.targets[k, 0], 0
                n_plans[e] += 1
                plan_ms[e].append(round(wall_ms, 1))
                if valid is not None and len(valid) == len(need):
                    decoded[e][0] += 1
                    decoded[e][1] += int(not valid[k, 0])
                plans.append({"step": t, "env": e, "batch": len(need), "raw_shape": list(raw.shape), "q_plan": q_plan.tolist(),
                              "raw_first": raw[0].tolist(), "raw_last": raw[-1].tolist(),
                              "infer_ms": plan.infer_ms, "wall_ms": round(wall_ms, 1), **looks_like(raw, q_plan)})
        for e in range(n):
            if not play[e]:                                       # held where it is
                actions[e, :7] = np.asarray(res.obs[P.JOINT_POSITION][e], dtype=np.float32)[:7]
                actions[e, 7] = float(np.asarray(res.obs[P.GRIPPER_POSITION][e]).reshape(-1)[0])
            elif not ended[e]:
                actions[e] = chunk[e][used[e]]
                used[e] += 1
                if record_series:
                    rec_actions[e].append(np.array(actions[e], dtype=np.float32))
                    rec_plans[e].append(n_plans[e] - 1)
        res = env.step(actions, auto_reset=False)
        for e in range(n):
            if not ended[e]:
                track[e].append(float(np.abs(actions[e, :7] - res.obs[P.JOINT_POSITION][e][:7]).max()))
                progress[e].append({"t": t + 1, **progress_sample(res.obs, e)})
                if record_series:
                    rec_rows[e].append(series_row(res.obs, e))
        if history is not None:
            history.push(obs_filter(res.obs, [len(x) for x in track]) if obs_filter is not None else res.obs)
        newly = [e for e in range(n) if play[e] and not ended[e] and bool(res.done[e])]
        ended = ended | res.done
        t += 1
        if on_step:
            on_step(t, res, n_plans)
        if newly and end_probe is not None:
            probed.update(end_probe(list(newly)))
        for e in newly:
            finished[e] = summary(e)
            if on_env_done:
                on_env_done(e, finished[e])
    per_env = [finished.get(e) or summary(e) for e in range(n)]
    return {"steps_run": t, "replan": replan, "semantics_used": semantics, "all_done": bool(ended[play].all()), "envs": per_env, "plans": plans}
