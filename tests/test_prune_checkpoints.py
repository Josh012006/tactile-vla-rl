"""scripts/study/prune_checkpoints.py: it deletes the weights of a checkpoint only when everything planned for it is complete, keeps what it is told to keep, never deletes without --apply,
and leaves meta.json and assets. CPU, standard library, in a temporary folder."""
import fcntl
import json
import os

import pytest

from scripts.study import prune_checkpoints as PR
from scripts.study import touch_experiments as TE

STEPS = list(range(200, 4001, 200))
E1 = "peg_insert_pi05_lora_teleop_taxels_force_seed42"
BASE = "peg_insert_pi05_lora_scripted_seed43"


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(PR, "ROOT", tmp_path)
    (tmp_path / "runs" / "sft" / "peg_insert").mkdir(parents=True)
    return tmp_path / "runs" / "sft" / "peg_insert"


def make_run(base, name, steps=STEPS, size=100, ended=True, snapshot=True):
    run = base / name
    for s in steps:
        d = run / "checkpoints" / str(s)
        (d / "params").mkdir(parents=True)
        (d / "params" / "weights").write_bytes(b"x" * size)
        (d / "assets").mkdir()
        (d / "meta.json").write_text("{}")
    if snapshot:
        (run / "resume").mkdir(parents=True)
        (run / "resume" / "state").write_bytes(b"s" * 50)
    (run / "summary.json").write_text(json.dumps({"stopped": False if ended else True}))
    return run


def evaluated(run, steps, subdir="eval_500_traj", n=500):
    for s in steps:
        f = run / subdir / "results" / f"{s}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"n_episodes": n}))


def params(run):
    return sorted(int(d.name) for d in (run / "checkpoints").iterdir() if (d / "params").exists())


def run_main(*argv):
    return PR.main(list(argv))


def test_nothing_is_deleted_without_apply(runs, capsys):
    run = make_run(runs, BASE)
    evaluated(run, STEPS)
    assert run_main("--run", BASE) == 0
    assert params(run) == STEPS
    assert "nothing deleted" in capsys.readouterr().out


def test_an_evaluated_checkpoint_loses_its_weights_and_keeps_meta_and_assets(runs):
    run = make_run(runs, BASE)
    evaluated(run, STEPS)
    run_main("--run", BASE, "--apply")
    assert params(run) == [4000]                                                                         # default keep: 4000
    for s in STEPS:
        d = run / "checkpoints" / str(s)
        assert (d / "meta.json").is_file() and (d / "assets").is_dir()
        assert (d / "PRUNED").exists() == (s != 4000)
    assert (run / "resume" / "state").exists()                                                           # the snapshot only goes with --drop-snapshot


def test_a_checkpoint_that_is_not_evaluated_yet_or_only_in_part_is_kept(runs, capsys):
    run = make_run(runs, BASE)
    evaluated(run, [200, 400])
    evaluated(run, [600], n=499)                                                                          # 499 of 500 episodes: not complete
    run_main("--run", BASE, "--apply")
    assert 200 not in params(run) and 400 not in params(run)
    assert 600 in params(run) and 800 in params(run)
    assert "step 600: waits" in capsys.readouterr().out


def test_keep_lists_for_every_run_and_for_one_seed(runs):
    a, b = make_run(runs, "peg_insert_pi05_lora_scripted_seed42"), make_run(runs, "peg_insert_pi05_lora_scripted_seed43")
    for r in (a, b):
        evaluated(r, STEPS)
    run_main("--glob", "peg_insert_pi05_lora_scripted_seed4[23]", "--keep", "4000", "--keep-seed", "42:1000,2000,3000", "--apply")
    assert params(a) == [1000, 2000, 3000, 4000]
    assert params(b) == [4000]


def test_the_altered_evaluations_are_awaited_for_the_steps_that_have_them_on_E1_E2_E5_teleop_only(runs):
    run = make_run(runs, E1)
    evaluated(run, STEPS)
    run_main("--run", E1, "--keep", "4000", "--apply")
    assert params(run) == [3600, 3800, 4000]                                                              # 3600 and 3800 wait for the seven altered folders
    for c in TE.CONDITIONS[1:]:
        evaluated(run, [3600], subdir=f"eval_500_{c}")
    evaluated(run, [3800], subdir="eval_500_noise_0.1")                                                    # one of seven: still waits
    run_main("--run", E1, "--keep", "4000", "--apply")
    assert params(run) == [3800, 4000]
    scripted = make_run(runs, "peg_insert_pi05_lora_scripted_taxels_force_seed42")                         # not evaluated under altered taxels: nothing to wait for
    evaluated(scripted, STEPS)
    run_main("--run", "peg_insert_pi05_lora_scripted_taxels_force_seed42", "--apply")
    assert params(scripted) == [4000]
    e3 = make_run(runs, "peg_insert_pi05_lora_teleop_force_seed42")                                        # E3 reads no taxel
    evaluated(e3, STEPS)
    run_main("--run", "peg_insert_pi05_lora_teleop_force_seed42", "--apply")
    assert params(e3) == [4000]
    run_main("--run", E1, "--no-altered", "--apply")
    assert params(run) == [4000]


def test_a_checkpoint_an_evaluation_holds_is_not_touched(runs, capsys):
    run = make_run(runs, BASE)
    evaluated(run, STEPS)
    lock = run / "eval_500_traj" / "locks" / "1000.lock"
    lock.parent.mkdir(parents=True)
    with open(lock, "wb") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        run_main("--run", BASE, "--apply")
    assert 1000 in params(run) and 800 not in params(run)
    assert "holds" in capsys.readouterr().out
    run_main("--run", BASE, "--apply")                                                                    # the lock is free again
    assert params(run) == [4000]


def test_a_checkpoint_being_written_is_not_touched(runs):
    run = make_run(runs, BASE)
    evaluated(run, STEPS)
    (run / "checkpoints" / "1200" / "meta.json").unlink()
    run_main("--run", BASE, "--apply")
    assert 1200 in params(run)


def test_the_snapshot_goes_only_for_a_run_that_ended_and_only_when_asked(runs):
    ended, running = make_run(runs, BASE), make_run(runs, "peg_insert_pi05_lora_noisy_seed43", ended=False)
    run_main("--run", BASE, "peg_insert_pi05_lora_noisy_seed43", "--drop-snapshot", "--apply")
    assert not (ended / "resume").exists() and (running / "resume").exists()


def test_a_second_run_does_nothing_more_and_a_pruned_checkpoint_is_not_counted_twice(runs, capsys):
    run = make_run(runs, BASE, size=1024 ** 2)
    evaluated(run, STEPS)
    run_main("--run", BASE, "--apply")
    capsys.readouterr()
    run_main("--run", BASE)
    out = capsys.readouterr().out
    assert "delete 0 (0.0 GiB)" in out and "would delete: 0.0 GiB" in out


def test_a_link_inside_a_checkpoint_is_refused_and_a_foreign_name_too(runs, tmp_path):
    run = make_run(runs, BASE, steps=[200, 4000])
    evaluated(run, [200, 4000])
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("precious")
    import shutil
    shutil.rmtree(run / "checkpoints" / "200" / "params")
    os.symlink(outside, run / "checkpoints" / "200" / "params")
    run_main("--run", BASE)                                                                                # the plan lists it, the deletion refuses
    with pytest.raises(RuntimeError, match="not a plain folder"):
        run_main("--run", BASE, "--apply")
    assert (outside / "keep.txt").read_text() == "precious"
    with pytest.raises(SystemExit):
        run_main("--run", "no_such_run")
    with pytest.raises(SystemExit):
        run_main("--run", BASE, "--keep-seed", "42-1000")


def test_the_run_names_the_study_writes_are_the_ones_it_recognises():
    for task, model, demos, exp in TE.cells():
        info = PR.parse_run(TE.run_name(task, model, demos, exp, 43))
        assert info and (info["task"], info["model"], info["demos"], info["seed"]) == (task, model, demos, "43")
        assert bool(PR.altered_conditions(info)) == (demos == "teleop" and exp in TE.PERTURBED_EXPERIMENTS)
    for task, model, demos in [("peg_insert", "pi05", "teleop"), ("gear_mesh", "pi0_fast", "noisy")]:
        info = PR.parse_run(TE.baseline_run_name(task, model, demos, 44))
        assert info and info["code"] is None and PR.altered_conditions(info) == ()


def test_the_cnn_runs_are_recognised_and_have_no_altered_evaluations():
    for task, model, demos, code in [("peg_insert", "pi05", "teleop", "cnn_taxels_force"), ("nut_thread", "pi0_fast", "scripted", "cnn_taxels_force"),
                                     ("gear_mesh", "pi05", "noisy", "cnn_taxels_force"), ("gear_mesh", "pi0_fast", "teleop", "cnn_taxels")]:
        info = PR.parse_run(f"{task}_{model}_lora_{demos}_{code}_seed43")
        assert info and (info["task"], info["model"], info["demos"], info["code"], info["seed"]) == (task, model, demos, code, "43")
        assert PR.altered_conditions(info) == ()
    assert PR.parse_run("peg_insert_pi05_lora_teleop_cnn_force_seed42") is None            # E3 has no CNN version
