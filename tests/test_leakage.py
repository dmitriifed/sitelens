"""The leakage check: the committed splits, by building and by pixels."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sitelens.leakage import keys_in_several, window_overlap

ROOT = Path(__file__).parents[1]
WINDOW = ["window_col_off", "window_row_off", "window_width", "window_height"]
SPLITS = {
    "train": ROOT / "analysis/splits/train_ids.csv",
    "val": ROOT / "analysis/splits/val_ids.csv",
    "test": ROOT / "model/weights/test_split.csv",
}


def test_keys_in_several_finds_a_key_on_two_sides_or_twice_on_one():
    assert keys_in_several({"train": [1, 2], "test": [3]}) == {}
    assert keys_in_several({"train": [1, 2], "test": [2, 3]}) == {2: ["train", "test"]}
    assert keys_in_several({"train": [1, 1]}) == {1: ["train", "train"]}


def test_window_overlap():
    others = np.array([[0, 0, 10, 10]])
    windows = np.array([
        [0, 0, 10, 10],    # the same window
        [5, 0, 10, 10],    # half inside
        [2, 2, 4, 4],      # inside
        [10, 0, 10, 10],   # touches the edge only
        [20, 20, 5, 5],    # apart
    ])
    np.testing.assert_allclose(window_overlap(windows, others), [1, 0.5, 1, 0, 0])
    assert window_overlap(windows, others[:0]).tolist() == [0] * 5
    with pytest.raises(ValueError):
        window_overlap(np.zeros((2, 3)), others)


@pytest.fixture(scope="module")
def data():
    labels = pd.read_csv(ROOT / "data/noto_crops/labels.csv")
    labels["name"] = labels["filepath"].str.extract(r"(bldg_\d+\.png)")[0]
    fids = pd.read_csv(ROOT / "data/noto_crops/crop_fids.csv")
    labels = labels.merge(fids[["name", "fid"]], on="name", validate="one_to_one")
    # model/train.py drops repeated s_fid, keeping the first row: the working set.
    working = labels.drop_duplicates("s_fid").set_index("s_fid")
    splits = {name: pd.read_csv(path)["s_fid"] for name, path in SPLITS.items()}
    return labels, working, splits


def test_every_split_row_is_one_building_and_no_building_is_on_two_sides(data):
    labels, working, splits = data
    assert keys_in_several(splits) == {}
    by_fid = {name: working.loc[s_fids, "fid"].tolist() for name, s_fids in splits.items()}
    assert keys_in_several(by_fid) == {}
    assert sum(len(f) for f in by_fid.values()) == len(working) == 1967


def test_the_buildings_in_no_split_are_the_ones_dropped_for_a_shared_s_fid(data):
    """s_fid is not a unique key: of the 28 buildings called "manual", model/train.py
    kept the first and dropped 27, which are in no split."""
    labels, working, splits = data
    in_splits = set(working.loc[pd.concat(splits.values()), "fid"])
    left_out = labels[~labels["fid"].isin(in_splits)]
    manual = labels[labels["s_fid"] == "manual"]
    assert len(labels) == 1994 and len(manual) == 28
    assert set(left_out["fid"]) == set(manual["fid"].iloc[1:])


def test_test_crops_share_pixels_with_training_crops_as_measured(data):
    """Pinned, not passed: a random split by building leaves neighbours' crops on both
    sides. The same figures as analysis/checks/crop_overlap_check.py; if they change,
    the split or the crops have changed, and so must the README."""
    labels, working, splits = data
    share = window_overlap(working.loc[splits["test"], WINDOW].to_numpy(),
                           working.loc[splits["train"], WINDOW].to_numpy())
    assert len(share) == 296
    assert (int((share > 0).sum()), int((share >= 0.25).sum()), int((share >= 0.5).sum())) == (289, 247, 140)
