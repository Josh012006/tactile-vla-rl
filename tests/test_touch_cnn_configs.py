"""The CNN-encoder configs, configs/experiment/sft/<task>/touch_cnn/<model>_lora_<demos>_cnn_<code>.yaml: E1 (taxels_force, teleop / scripted / noisy) and E2 (taxels, teleop) with
`action_head.encoder: cnn`, nothing else changed (so that the comparison with the same experiment and the MLP isolates the encoder). E3 (the force alone) has no taxels to convolve and
no CNN config. They sit in their own folder: scripts/study/touch_experiments.py owns `touch/` (the 48 configs of the study)."""
from pathlib import Path

import pytest
import yaml

from scripts import sft as cli
from scripts.study import touch_experiments as TE
from src.algos import sft
from src.models.interface import ROOT, apply_overrides, load_model_cfg, norm_stats_source
from src.models.settings import parse_model_settings
from src.touch.injection import InjectionSettings

VARIANTS = [("teleop", "taxels_force"), ("scripted", "taxels_force"), ("noisy", "taxels_force"), ("teleop", "taxels")]          # (demonstrations, experiment code): E1 x 3, E2 x 1
CELLS = [(t, m, d, c) for t in TE.TASKS for m in TE.MODELS for d, c in VARIANTS]


def path(task, model, demos="teleop", code="taxels_force", cnn=True):
    """The CNN config, or (cnn=False) the study's MLP config of the same experiment."""
    if cnn:
        return ROOT / "configs" / "experiment" / "sft" / task / "touch_cnn" / f"{model}_lora_{demos}_cnn_{code}.yaml"
    return ROOT / "configs" / "experiment" / "sft" / task / "touch" / f"{model}_lora_{demos}_{code}.yaml"


def load(file):
    return yaml.safe_load(Path(file).read_text())


def test_there_is_one_per_task_model_and_variant_and_the_study_folder_is_untouched():
    found = sorted(str(p.relative_to(ROOT)) for task in TE.TASKS for p in (ROOT / "configs" / "experiment" / "sft" / task).glob("touch_cnn/*.yaml"))          # the whiteboard has its own (tests/test_whiteboard_touch_configs.py)
    assert found == sorted(str(path(*cell).relative_to(ROOT)) for cell in CELLS) and len(found) == 3 * 2 * 4 == 24                 # 18 runs of E1 (3 demos types), 6 of E2, per seed
    assert not [p for p in (ROOT / "configs" / "experiment" / "sft").glob("*/touch/*.yaml") if "cnn" in p.name]      # the 48 files of the study keep the MLP
    for task in TE.TASKS:                                                                                              # the globs of the launch commands
        assert len(list((ROOT / "configs" / "experiment" / "sft" / task).glob("touch_cnn/*_cnn_taxels_force.yaml"))) == 6
        assert len(list((ROOT / "configs" / "experiment" / "sft" / task).glob("touch_cnn/*_cnn_taxels.yaml"))) == 2


@pytest.mark.parametrize("task,model,demos,code", CELLS)
def test_a_cnn_config_is_its_mlp_config_with_the_cnn_encoder_and_a_name_of_its_own(task, model, demos, code):
    cnn, mlp = load(path(task, model, demos, code)), load(path(task, model, demos, code, cnn=False))
    assert cnn["name"] == f"{task}_{model}_lora_{demos}_cnn_{code}_seed42" and cnn["name"] != mlp["name"] and cnn["name"].endswith("_seed42")
    assert cli.name_for_seed(cnn["name"], 43) == cnn["name"].replace("seed42", "seed43")
    for key in ("model", "full", "task", "demos", "set"):
        assert cnn[key] == mlp[key], key                                                             # same demonstrations, seed, output root, recipe
    assert cnn["model_set"] == {**mlp["model_set"], "action_head.encoder": "cnn"}                     # the one added key
    assert "CNN" in cnn["description"] and (ROOT / cnn["task"]).is_file()
    text = path(task, model, demos, code).read_text()
    assert f"configs/experiment/sft/{task}/touch_cnn/{model}_lora_{demos}_cnn_{code}.yaml" in text and f"runs/sft/{task}/{cnn['name']}" in text       # the commands in the header point at this file and this run


@pytest.mark.parametrize("task,model,demos,code", CELLS)
def test_the_model_settings_are_the_experiments_with_the_cnn_encoder(task, model, demos, code):
    raw = load(path(task, model, demos, code))
    base = load_model_cfg(model)
    cfg = apply_overrides(base, cli.model_overrides(base, raw["full"], raw["model_set"]))
    settings = parse_model_settings(cfg)
    head = settings.action_head
    assert head.injection == InjectionSettings(encoder="cnn") and head.injection.cnn_channels == (16, 32) and head.injection.cnn_kernel == 3
    assert (head.touch.use_tactile, head.touch.use_force, head.touch.dim) == (True, code == "taxels_force", 60 if code == "taxels_force" else 56)
    assert not settings.vlm.touch.enabled and settings.any_lora
    assert cfg["load"] == "weight_loader" and norm_stats_source(cfg) == (ROOT / "assets" / "norm_stats" / task, f"{model}_{demos}")
    mlp = load(path(task, model, demos, code, cnn=False))
    assert parse_model_settings(apply_overrides(base, cli.model_overrides(base, mlp["full"], mlp["model_set"]))).action_head.injection == InjectionSettings()      # the study's config is still the MLP
    cfg_sft = sft.load_config(overrides=raw["set"])
    assert (cfg_sft.num_demos, cfg_sft.seed, cfg_sft.output_root) == (50, 42, f"runs/sft/{task}")


@pytest.mark.parametrize("model", list(TE.MODELS))
def test_the_shipped_model_yamls_are_unchanged_the_cnn_is_asked_for_in_the_experiment(model):
    cfg = load_model_cfg(model)
    head = cfg.get("action_head") or {}
    assert not {"encoder", "cnn_channels", "cnn_kernel"} & set(head)       # a saved run compares its model YAML: no new key
    assert parse_model_settings(cfg).action_head.injection == InjectionSettings()
