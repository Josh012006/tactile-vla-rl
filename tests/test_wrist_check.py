"""The wrist image check (src/envs/wrist_check.py) and the demo scanner (scripts/demos/check_wrist_images.py): numpy only."""
from pathlib import Path

import numpy as np
import pytest
import yaml

from scripts.demos import check_wrist_images
from src.envs.wrist_check import DEFAULT_THRESHOLD, REFERENCE_PATH, load_reference, reduce_images, wrist_glitches, wrist_scores

ROOT = Path(__file__).resolve().parents[1]


def good_image(size=224, seed=0):
    """A view from the hand: the reference blown up to 224, resampled to `size` (nearest), plus a little sensor-like noise."""
    ref, _ = load_reference()
    big = np.kron(ref, np.ones((4, 4), dtype=np.float32))
    idx = np.arange(size) * 224 // size
    big = big[idx][:, idx]
    noise = np.random.default_rng(seed).normal(0, 2.0, big.shape)
    return np.clip(np.stack([big + noise] * 3, axis=-1), 0, 255).astype(np.uint8)


def wrong_image(size=224):
    """What was seen: a dark slab with a bright cross, no gripper."""
    img = np.full((size, size, 3), 30, np.uint8)
    img[size // 2 - 3: size // 2 + 3, :] = 200
    img[:, size // 2 - 3: size // 2 + 3] = 200
    return img


def test_reference_asset_is_there_and_sane():
    assert REFERENCE_PATH.exists()
    ref, mask = load_reference()
    assert ref.shape == (56, 56) and mask.shape == (56, 56) and mask.dtype == bool
    assert 0.3 < mask.mean() < 0.9 and 0 <= ref.min() and ref.max() <= 255


@pytest.mark.parametrize("size", [224, 112, 256])
def test_good_view_is_below_the_threshold_and_wrong_view_above(size):
    assert wrist_scores(good_image(size))[0] < DEFAULT_THRESHOLD / 3
    assert wrist_scores(wrong_image(size))[0] > DEFAULT_THRESHOLD


def test_batch_and_single_image_and_flags():
    batch = np.stack([good_image(), wrong_image(), good_image(seed=1)])
    assert wrist_glitches(batch).tolist() == [False, True, False]
    assert wrist_scores(batch[1]).shape == (1,)               # a single image is accepted


def test_reduce_images_is_a_block_mean_for_224():
    img = np.zeros((1, 224, 224, 3), np.uint8)
    img[0, :4, :4] = 100
    small = reduce_images(img)
    assert small.shape == (1, 56, 56) and small[0, 0, 0] == 100 and small[0, 0, 1] == 0
    with pytest.raises(ValueError):
        reduce_images(np.zeros((224, 224), np.uint8))


def test_scanner_reports_whole_partial_and_clean_episodes(tmp_path, capsys):
    clean = np.stack([good_image(seed=s) for s in range(6)])
    partial = clean.copy()
    partial[3:5] = wrong_image()
    whole = np.stack([wrong_image()] * 6)
    np.savez(tmp_path / "ep_0000_seed1.npz", wrist_image=clean)
    np.savez(tmp_path / "ep_0001_seed2.npz", wrist_image=partial)
    np.savez(tmp_path / "ep_0002_seed3.npz", wrist_image=whole)
    np.savez(tmp_path / "ep_0003_seed4.npz", other=np.zeros(3))
    assert check_wrist_images.main(["--demos-dir", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "ep_0000_seed1.npz" in out and "WHOLE EPISODE" in out and "PARTIAL" in out and "no wrist_image array" in out
    assert "1 of 3 episodes clean" in out
    assert check_wrist_images.main(["--demos-dir", str(tmp_path), "--pattern", "ep_0000*.npz"]) == 0


@pytest.mark.parametrize("task", ["peg_insert", "gear_mesh", "nut_thread"])
def test_yaml_leaves_the_check_off_by_default(task):
    cfg = yaml.safe_load((ROOT / "configs" / "task" / f"{task}_forge.yaml").read_text())
    assert cfg["wrist_check"] == 0
