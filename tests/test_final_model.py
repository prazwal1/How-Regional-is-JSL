import numpy as np
import torch
import yaml

from jslr.final_model import build_model, load_and_predict


def test_save_load_predict_roundtrip(tmp_path):
    cfg = {"model": {"kind": "conformer", "d_model": 16, "heads": 2, "layers": 1, "ffn_dim": 32, "kernel": 5,
                     "dropout": 0.1}}
    model = build_model(cfg, 8, 12, 100).eval()
    X = np.random.default_rng(0).normal(size=(3, 12, 8)).astype("float32")
    mean, std = X.mean(axis=(0, 1)), X.std(axis=(0, 1))
    torch.save(model.state_dict(), tmp_path / "weights.pt")
    np.savez(tmp_path / "normalization.npz", mean=mean, std=std)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    import json
    (tmp_path / "labels.json").write_text(json.dumps({str(i): f"w{i}" for i in range(100)}))
    out = load_and_predict(tmp_path, X)
    with torch.no_grad():
        ref = model(torch.tensor((X - mean) / std)).softmax(1).argmax(1).numpy()
    assert len(out) == 3 and len(out[0]) == 5
    assert [o[0][0] for o in out] == [f"w{j}" for j in ref]
    assert abs(sum(p for _, p in load_and_predict(tmp_path, X, top=100)[0]) - 1) < 1e-4
