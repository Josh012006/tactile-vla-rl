"""The whiteboard touch configs: E1 (taxels + force) and E2 (taxels) with the CNN encoder, E3 (force alone) with the MLP, in configs/experiment/sft/whiteboard_wipe/touch_cnn/ and touch/.

The whiteboard runs only E1 (teleop, scripted, noisy), E2 and E3 (teleop), 10 configs for the two models (30 runs with the three seeds), and they save a checkpoint every 400 steps. They are not
part of scripts/study/touch_experiments.py (its 48 configs per task are those of the three FORGE tasks): this file is what checks them."""
from pathlib import Path

import pytest
import yaml

from scripts import sft as cli
from src.algos import sft
from src.models.interface import ROOT, apply_overrides, load_model_cfg, norm_stats_source
from src.models.settings import parse_model_settings
from src.touch.injection import InjectionSettings

BASE = ROOT / "configs" / "experiment" / "sft" / "whiteboard_wipe"
MODELS = ("pi05", "pi0_fast")
# (demonstrations, experiment code, folder, cnn): E1 x 3 demonstration types and E2 with the CNN, E3 with the MLP
VARIANTS = [("teleop", "taxels_force", "touch_cnn", True), ("scripted", "taxels_force", "touch_cnn", True), ("noisy", "taxels_force", "touch_cnn", True),
            ("teleop", "taxels", "touch_cnn", True), ("teleop", "force", "touch", False)]
CELLS = [(m, d, c, f, cnn) for m in MODELS for d, c, f, cnn in VARIANTS]
STEPS = " ".join(str(s) for s in range(400, 4001, 400))
DIM = {"taxels_force": 60, "taxels": 56, "force": 4}


def stem(model, demos, code, cnn):
    return f"{model}_lora_{demos}_cnn_{code}" if cnn else f"{model}_lora_{demos}_{code}"


def path(model, demos, code, folder, cnn):
    return BASE / folder / f"{stem(model, demos, code, cnn)}.yaml"


def load(file):
    return yaml.safe_load(Path(file).read_text())


def test_there_are_ten_configs_and_no_other_in_the_two_folders():
    found = sorted(str(p.relative_to(ROOT)) for folder in ("touch", "touch_cnn") for p in (BASE / folder).glob("*.yaml"))
    assert found == sorted(str(path(*cell).relative_to(ROOT)) for cell in CELLS) and len(found) == 2 * 5 == 10        # 6 + 2 CNN configs for E1 / E2 and 2 for E3: 30 runs with the three seeds
    assert len(list((BASE / "touch_cnn").glob("*_cnn_taxels_force.yaml"))) == 6 and len(list((BASE / "touch_cnn").glob("*_cnn_taxels.yaml"))) == 2
    assert sorted(p.name for p in (BASE / "touch").glob("*.yaml")) == ["pi05_lora_teleop_force.yaml", "pi0_fast_lora_teleop_force.yaml"]


@pytest.mark.parametrize("model,demos,code,folder,cnn", CELLS)
def test_a_config_is_the_no_touch_whiteboard_config_with_touch_and_a_checkpoint_every_400_steps(model, demos, code, folder, cnn):
    raw = load(path(model, demos, code, folder, cnn))
    base = load(BASE / f"{model}_lora_{demos}.yaml")
    assert raw["name"] == f"whiteboard_wipe_{stem(model, demos, code, cnn)}_seed42" and raw["name"].endswith("_seed42")
    assert cli.name_for_seed(raw["name"], 43) == raw["name"].replace("seed42", "seed43")
    for key in ("model", "full", "task", "demos"):
        assert raw[key] == base[key], key                                            # same model, env YAML and demonstrations as the baseline
    assert raw["set"] == {**base["set"], "save_interval": 400}                       # the same recipe, seed and 100 demonstrations; one more key
    assert {k: v for k, v in raw["model_set"].items() if k.startswith("norm_stats")} == {k: v for k, v in base["model_set"].items() if k.startswith("norm_stats")}
    assert raw["demos"] == [f"demos/isaaclab/Whiteboard_Robotiq_{demos}"]
    assert (ROOT / raw["task"]).is_file() and (ROOT / "assets" / "touch_stats" / "whiteboard_wipe" / f"{demos}.json").is_file()
    assert ("CNN" in raw["description"]) == cnn and "every 400 steps" in raw["description"]


@pytest.mark.parametrize("model,demos,code,folder,cnn", CELLS)
def test_the_model_settings_give_the_signals_and_the_encoder_of_the_experiment(model, demos, code, folder, cnn):
    raw = load(path(model, demos, code, folder, cnn))
    cfg_model = load_model_cfg(model)
    cfg = apply_overrides(cfg_model, cli.model_overrides(cfg_model, raw["full"], raw["model_set"]))
    settings = parse_model_settings(cfg)
    head = settings.action_head
    assert head.injection == (InjectionSettings(encoder="cnn") if cnn else InjectionSettings())
    assert (head.touch.use_tactile, head.touch.use_force, head.touch.dim) == (code != "force", code != "taxels", DIM[code])
    assert not settings.vlm.touch.enabled and settings.any_lora
    assert cfg["load"] == "weight_loader" and norm_stats_source(cfg) == (ROOT / "assets" / "norm_stats" / "whiteboard_wipe", f"{model}_{demos}")
    assert (ROOT / "assets" / "norm_stats" / "whiteboard_wipe" / f"{model}_{demos}" / "norm_stats.json").is_file()
    cfg_sft = sft.load_config(overrides=raw["set"])
    assert (cfg_sft.num_demos, cfg_sft.seed, cfg_sft.save_interval, cfg_sft.output_root) == (100, 42, 400, "runs/sft/whiteboard_wipe")


@pytest.mark.parametrize("model,demos,code,folder,cnn", CELLS)
def test_the_commands_in_the_header_point_at_this_file_this_run_and_the_ten_checkpoints(model, demos, code, folder, cnn):
    text = path(model, demos, code, folder, cnn).read_text()
    rel = f"configs/experiment/sft/whiteboard_wipe/{folder}/{stem(model, demos, code, cnn)}.yaml"
    run = f"runs/sft/whiteboard_wipe/whiteboard_wipe_{stem(model, demos, code, cnn)}_seed42"
    assert f"--experiment {rel}" in text and f"--resume {run}" in text and f"--run {run} --steps {STEPS} " in text and f"--output-dir {run}/eval_500_traj" in text
    assert "--dependency=afterok:$SFT" in text and "--n-episodes 500 --seed 42" in text
    assert "--save-trajectories --save-videos --video-episodes 2 --save-boards --board-episodes 2" in text         # what the no-touch whiteboard evaluations save
