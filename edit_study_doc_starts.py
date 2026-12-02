"""docs/studies/q1_demo_properties.md: the start states of the PegInsert evaluations of stage 1 (made before `reset_rebuild: 2`) and the three re-run checkpoints. Run from the repository root.
Every replacement is an exact string that must occur exactly once: nothing is written unless all of them do."""
from pathlib import Path

PATH = Path("docs/studies/q1_demo_properties.md")
EDITS = [
    ("**every run and checkpoint is evaluated on the same 500 start states and the same episode seeds**, so outcomes are paired by start state.",
     "**every run and checkpoint is evaluated on the same 500 episode seeds and the same sequence of resets**. With `reset_rebuild: 2` (server setting of GearMesh, NutThread and of every later PegInsert run: "
     "the PhysX scene is created again before every reset pass) the start state of an episode is an exact function of (master seed, K, environment, round), so outcomes are paired by start state. "
     "The PegInsert evaluations of stage 1 predate this setting (section 11)."),
    ("- Evaluation images are not bit-reproducible: two evaluations of the same weights differ by about 2 points; comparisons are statistical.",
     "- Evaluation images are not bit-reproducible: two evaluations of the same weights differ by about 2 points; comparisons are statistical.\n"
     "- PegInsert stage 1 was evaluated before `reset_rebuild: 2`. Without it the 100 episodes of the first batch of every checkpoint start from the same states (fresh server), while the start of an\n"
     "  episode of the batches 2 to 5 depends at float level on the episodes that ran before it, hence on the policy (measured on the Robotiq: 8 environments of 24 started elsewhere after another\n"
     "  episode, by up to 5 mm on the held object; `docs/envs/isaaclab_env.md`). Success rates are estimated on starts drawn from the same distribution and are not biased by this; outcomes are paired\n"
     "  by start state for the first 100 episodes only. The analyses that need the start state of an episode (section 6.2, B2) read it from the first row of its recorded trajectory."),
    ("| PegInsert evaluations with step-by-step record (`eval_500_traj`, all 21 checkpoints) | `--save-trajectories` implemented; evaluations to run |",
     "| PegInsert evaluations with step-by-step record (`eval_500_traj`, 18 runs × 21 checkpoints, 500 episodes) | done; three pi0-FAST checkpoints (teleop seed 42 steps 0 and 2200, noisy seed 44 step 1800) "
     "were re-run after a server change with the task YAML of commit `0d84ba9` (`--task-config`): the recorded protocol is identical, the attempts of `eval_protocol.json` carry the later commit |"),
]
text = PATH.read_text()
for old, new in EDITS:
    if text.count(old) != 1:
        raise SystemExit(f"{PATH}: expected exactly one occurrence of {old[:70]!r}, found {text.count(old)}: nothing written")
    text = text.replace(old, new)
PATH.write_text(text)
print(f"updated {PATH}")
