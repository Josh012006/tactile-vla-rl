"""The CNN-encoder configs, configs/experiment/sft/<task>/touch_cnn/<model>_lora_teleop_cnn_taxels_force.yaml: E1 on teleop with `action_head.encoder: cnn`, nothing else changed
(so that the comparison with E1 teleop and the MLP isolates the encoder). They sit in their own folder: scripts/study/touch_experiments.py owns `touch/` (the 48 configs of the study)."""
from pathlib import Path

import pytest
import yaml

from scripts import sft as cli
from scripts.study import touch_experiments as TE
from src.algos import sft
from src.models.interface import ROOT, apply_overrides, load_model_cfg, norm_stats_source
from src.models.settings import parse_model_settings
from src.touch.injection import InjectionSettings

CELLS = [(t, m) for t in TE.TASKS for m in TE.MODELS]


def path(task, model, folder="touch_cnn", name="cnn_taxels_force"):
    return ROOT / "configs" / "experiment" / "sft" / task / folder / f"{model}_lora_teleop_{name}.yaml"


def load(file):
    return yaml.safe_load(Path(file).read_text())


def test_there_is_one_per_task_and_model_and_the_study_folder_is_untouched():
    found = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "configs" / "experiment" / "sft").glob("*/touch_cnn/*.yaml"))
    assert found == sorted(str(path(t, m).relative_to(ROOT)) for t, m in CELLS) and len(found) == 6
    assert not [p for p in (ROOT / "configs" / "experiment" / "sft").glob("*/touch/*.yaml") if "cnn" in p.name]      # the 48 files of the study keep the MLP


@pytest.mark.parametrize("task,model", CELLS)
def test_a_cnn_config_is_its_e1_teleop_config_with_the_cnn_encoder_and_a_name_of_its_own(task, model):
    cnn, e1 = load(path(task, model)), load(path(task, model, "touch", "taxels_force"))
    assert cnn["name"] == f"{task}_{model}_lora_teleop_cnn_taxels_force_seed42" and cnn["name"] != e1["name"] and cnn["name"].endswith("_seed42")
    assert cli.name_for_seed(cnn["name"], 43) == cnn["name"].replace("seed42", "seed43")
    for key in ("model", "full", "task", "demos", "set"):
        assert cnn[key] == e1[key], key                                                              # same demonstrations, seed, output root, recipe
    assert cnn["model_set"] == {**e1["model_set"], "action_head.encoder": "cnn"}                      # the one added key
    assert "CNN" in cnn["description"] and (ROOT / cnn["task"]).is_file()
    text = path(task, model).read_text()
    assert f"configs/experiment/sft/{task}/touch_cnn/{model}_lora_teleop_cnn_taxels_force.yaml" in text and f"runs/sft/{task}/{cnn['name']}" in text       # the commands in the header point at this file and this run


@pytest.mark.parametrize("task,model", CELLS)
def test_the_model_settings_are_e1s_with_the_cnn_encoder(task, model):
    raw = load(path(task, model))
    base = load_model_cfg(model)
    cfg = apply_overrides(base, cli.model_overrides(base, raw["full"], raw["model_set"]))
    settings = parse_model_settings(cfg)
    head = settings.action_head
    assert head.injection == InjectionSettings(encoder="cnn") and head.injection.cnn_channels == (16, 32) and head.injection.cnn_kernel == 3
    assert (head.touch.use_tactile, head.touch.use_force, head.touch.dim) == (True, True, 60) and not settings.vlm.touch.enabled and settings.any_lora
    assert cfg["load"] == "weight_loader" and norm_stats_source(cfg) == (ROOT / "assets" / "norm_stats" / task, f"{model}_teleop")
    mlp = load(path(task, model, "touch", "taxels_force"))
    assert parse_model_settings(apply_overrides(base, cli.model_overrides(base, mlp["full"], mlp["model_set"]))).action_head.injection == InjectionSettings()      # E1 itself is still the MLP
    cfg_sft = sft.load_config(overrides=raw["set"])
    assert (cfg_sft.num_demos, cfg_sft.seed, cfg_sft.output_root) == (50, 42, f"runs/sft/{task}")


@pytest.mark.parametrize("model", list(TE.MODELS))
def test_the_shipped_model_yamls_are_unchanged_the_cnn_is_asked_for_in_the_experiment(model):
    cfg = load_model_cfg(model)
    head = cfg.get("action_head") or {}
    assert not {"encoder", "cnn_channels", "cnn_kernel"} & set(head)       # a saved run compares its model YAML: no new key
    assert parse_model_settings(cfg).action_head.injection == InjectionSettings()
