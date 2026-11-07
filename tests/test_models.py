"""Evaluation metrics, DTW baseline, augmentation and the neural models on tiny synthetic data."""
import numpy as np
import pandas as pd
import torch

from jslr.evaluate import N_CLASSES, per_word, summarise, top_k_hits
from jslr.models.augment import augment, temporal_jitter
from jslr.models.conformer import PoseConformer
from jslr.models.dtw_knn import class_scores, downsample, dtw
from jslr.models.gru import GRUClassifier
from jslr.models.transformer import PoseTransformer
from jslr.train import feature_columns


def test_top_k_hits():
    scores = np.zeros((3, N_CLASSES))
    scores[0, 4] = 1                      # true 4: top-1
    scores[1, [7, 8, 9, 10, 3]] = [5, 4, 3, 2, 1]   # true 3: fifth place, top-5 but not top-1
    scores[2, 0] = 1                      # true 50: miss
    y = np.array([4, 3, 50])
    assert top_k_hits(scores, y, 1).tolist() == [True, False, False]
    assert top_k_hits(scores, y, 5).tolist() == [True, True, False]


def test_summarise_and_per_word():
    meta = pd.DataFrame({"item_id": [1, 1, 2], "word": ["a", "a", "b"], "prefecture": ["GM", "NR", "GM"],
                         "signer_id": ["GM_01", "NR_01", "GM_02"], "category": ["x", "x", "y"]})
    scores = np.zeros((3, N_CLASSES))
    scores[0, 0] = scores[1, 5] = scores[2, 1] = 1     # words 1 right, wrong, 2 right
    m = summarise(scores, meta)
    assert m["top1"] == 2 / 3 and m["signers"] == 3
    assert m["per_prefecture"]["GM"]["top1"] == 1.0 and m["per_prefecture"]["NR"]["top1"] == 0.0
    pw = per_word(scores, meta).set_index("item_id")
    assert pw.loc[1, "n"] == 2 and pw.loc[1, "top1"] == 0.5


def test_dtw_is_zero_for_identical_and_handles_shifts():
    t = np.linspace(0, 2 * np.pi, 32)
    a = np.stack([np.sin(t), np.cos(t)], axis=1).astype(np.float32)
    assert dtw(a, a, 4) == 0.0
    shifted = np.roll(a, 2, axis=0)
    assert 0 < dtw(a, shifted, 4) < float(((a - shifted) ** 2).sum())   # warping beats the plain distance


def test_dtw_nearest_neighbour_finds_the_right_word():
    rng = np.random.default_rng(0)
    protos = rng.normal(size=(N_CLASSES, 16, 4)).astype(np.float32)
    ytr = np.arange(N_CLASSES)
    Xte = protos[[3, 40]] + 0.01 * rng.normal(size=(2, 16, 4)).astype(np.float32)
    sc = class_scores(Xte, protos, ytr, frames=16, band=2)
    assert sc.shape == (2, N_CLASSES) and sc.argmax(axis=1).tolist() == [3, 40]


def test_downsample_averages_blocks():
    X = np.arange(8, dtype=np.float32).reshape(1, 8, 1)
    assert downsample(X, 4)[0, :, 0].tolist() == [0.5, 2.5, 4.5, 6.5]


def test_augment_keeps_shape_and_is_identity_with_zero_strength():
    x = torch.randn(4, 64, 98)
    assert augment(x).shape == x.shape
    same = augment(x, rotate_deg=0, scale=0, shear=0, shift=0, jitter=0, noise=0)
    assert torch.allclose(same, x, atol=1e-6)
    assert torch.allclose(temporal_jitter(x, 0.0), x, atol=1e-5)


def test_rotation_preserves_pair_norms():
    x = torch.randn(2, 8, 10)
    out = augment(x, rotate_deg=30, scale=0, shear=0, shift=0, jitter=0, noise=0)
    n = lambda a: a.reshape(2, 8, 5, 2).norm(dim=-1)
    assert torch.allclose(n(out), n(x), atol=1e-5)


def test_models_output_class_logits():
    x = torch.randn(3, 64, 98)
    assert GRUClassifier(98)(x).shape == (3, N_CLASSES)
    assert PoseTransformer(98, length=64)(x).shape == (3, N_CLASSES)
    assert PoseConformer(98)(x).shape == (3, N_CLASSES)


def test_feature_columns():
    assert feature_columns(["pose", "dominant_hand", "other_hand"]).tolist() == list(range(98))
    assert feature_columns(["dominant_hand"]).tolist() == list(range(14, 56))
