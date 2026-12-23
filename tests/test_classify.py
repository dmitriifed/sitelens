import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from sitelens.classify import PRECISION, WEIGHTS_SHA256, build_model, classify, load_weights

FIXTURES = Path(__file__).parent / "fixtures"
DATA = Path(__file__).parents[1] / "data" / "noto_crops"
PUBLISHED = ["bldg_000985.png", "bldg_000986.png", "bldg_000988.png"]


@pytest.fixture
def weights_path():
    """The published weights, from SITELENS_WEIGHTS; CI downloads them by sha256 first."""
    path = os.environ.get("SITELENS_WEIGHTS")
    if path and Path(path).is_file():
        return Path(path)
    if os.environ.get("SITELENS_REQUIRE_WEIGHTS") == "1":
        pytest.fail("SITELENS_WEIGHTS must name the published weights file")
    pytest.skip("set SITELENS_WEIGHTS to the published weights file to run this test")


@pytest.fixture
def random_model():
    torch.manual_seed(0)
    return build_model().eval()


def published_crops():
    return np.stack([np.asarray(Image.open(FIXTURES / name).convert("RGB")) for name in PUBLISHED])


def test_published_weights_reproduce_predictions_csv(weights_path):
    labels = pd.read_csv(DATA / "labels.csv")
    labels["name"] = labels["filepath"].str.extract(r"(bldg_\d+\.png)")[0]
    predictions = pd.read_csv(DATA / "predictions.csv").merge(labels[["s_fid", "name"]], on="s_fid")
    expected = predictions.set_index("name").loc[PUBLISHED]

    model = load_weights(weights_path)
    assert model.weights_sha256 == WEIGHTS_SHA256
    probabilities = classify(published_crops(), model, device="cpu")

    # predictions.csv stores 4 decimals.
    np.testing.assert_allclose(probabilities, expected["pred_prob"], atol=2e-4)
    assert list((probabilities >= 0.5).astype(int)) == list(expected["pred_label"])


def test_weights_with_another_sha256_are_refused(tmp_path):
    fake = tmp_path / "fake.pt"
    fake.write_bytes(b"not the published weights")
    with pytest.raises(ValueError, match="sha256"):
        load_weights(fake)


def test_one_probability_per_crop_in_any_batch_size(random_model):
    rng = np.random.default_rng(0)
    crops = rng.integers(0, 256, size=(5, 64, 64, 3), dtype=np.uint8)

    whole = classify(crops, random_model, device="cpu")
    in_pairs = classify(crops, random_model, device="cpu", batch_size=2)

    assert whole.shape == (5,) and ((whole >= 0) & (whole <= 1)).all()
    np.testing.assert_allclose(in_pairs, whole, atol=1e-6)
    assert classify(crops[:0], random_model, device="cpu").shape == (0,)


def test_precision_is_ieee_during_the_pass_and_restored_after(random_model):
    seen = []
    random_model.register_forward_pre_hook(
        lambda module, args: seen.append(torch.backends.cudnn.conv.fp32_precision)
    )
    previous = torch.backends.cudnn.conv.fp32_precision
    try:
        torch.backends.cudnn.conv.fp32_precision = "tf32"
        classify(published_crops(), random_model, device="cpu")
        assert seen == [PRECISION] and torch.backends.cudnn.conv.fp32_precision == "tf32"
    finally:
        torch.backends.cudnn.conv.fp32_precision = previous


@pytest.mark.parametrize(
    "bad",
    [np.zeros((2, 64, 64, 3), np.float32), np.zeros((64, 64, 3), np.uint8), np.zeros((2, 64, 64, 4), np.uint8)],
    ids=["float", "one-crop", "rgba"],
)
def test_wrong_input_raises(bad, random_model):
    with pytest.raises(ValueError, match="N x H x W x 3 uint8"):
        classify(bad, random_model, device="cpu")


@pytest.mark.gpu
def test_gpu_equals_cpu_in_ieee_fp32(random_model):
    rng = np.random.default_rng(1)
    crops = rng.integers(0, 256, size=(16, 64, 64, 3), dtype=np.uint8)
    previous = torch.backends.cudnn.conv.fp32_precision

    on_cpu = classify(crops, random_model, device="cpu")
    on_gpu = classify(crops, random_model, device="cuda")

    np.testing.assert_allclose(on_gpu, on_cpu, atol=2e-4)
    assert torch.backends.cudnn.conv.fp32_precision == previous
