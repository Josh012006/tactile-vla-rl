"""The E7 configs, configs/experiment/sft/<task>/touch_features/<model>_lora_<demos>_features.yaml: the raw CNN run (touch_cnn, taxels + force) with extracted touch features, nothing else changed."""
from pathlib import Path

import pytest
import yaml

from src.touch.features import TouchSpec

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("peg_insert", "gear_mesh", "nut_thread", "whiteboard_wipe")
MODELS = ("pi05", "pi0_fast")
SETS = ("teleop", "scripted", "noisy")
EXTRACTED_KEYS = {"action_head.force_signals", "action_head.features", "action_head.feature_stats", "action_head.feature_window"}


def load(path):
    return yaml.safe_load(path.read_text())


CASES = [(t, m, d) for t in TASKS for m in MODELS for d in SETS]


@pytest.mark.parametrize("task,model,demos", CASES)
def test_the_e7_config_is_the_raw_cnn_run_with_extracted_features(task, model, demos):
    base = ROOT / "configs/experiment/sft" / task
    e7 = load(base / "touch_features" / f"{model}_lora_{demos}_features.yaml")
    raw = load(base / "touch_cnn" / f"{model}_lora_{demos}_cnn_taxels_force.yaml")
    assert e7["name"] == f"{task}_{model}_lora_{demos}_features_seed42"
    for key in ("model", "full", "task", "demos"):
        assert e7[key] == raw[key]
    assert e7["set"]["seed"] == 42 and e7["set"]["save_interval"] == 400
    assert {k: v for k, v in e7["set"].items() if k != "save_interval"} == {k: v for k, v in raw["set"].items() if k != "save_interval"}
    assert set(e7["model_set"]) - set(raw["model_set"]) == EXTRACTED_KEYS
    assert {k: v for k, v in e7["model_set"].items() if k not in EXTRACTED_KEYS} == raw["model_set"]
    head = {k.split(".", 1)[1]: v for k, v in e7["model_set"].items() if k.startswith("action_head.")}
    spec = TouchSpec.from_mapping(head, "action_head")
    assert spec.extracted and spec.dim == 133 and spec.window == 8
    assert head["feature_stats"] == f"assets/touch_features/{task}/{demos}.json" and (ROOT / head["feature_stats"]).is_file()
