"""Controlled M3 seed42 experiment: only CrossEntropy class weighting changes."""
import json
from pathlib import Path
import platform
import shutil

import run_comparison as base
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix


def weighted_loss(logits, strength, y, c, cfg):
    weights = logits.new_tensor(cfg["class_weights"])
    cls = torch.nn.functional.cross_entropy(logits, c, weight=weights)
    reg = torch.nn.functional.smooth_l1_loss(strength, y, beta=1.0)
    return cls + cfg["lambda_reg"] * reg


def test_loss(weights):
    logits = torch.tensor([[1.0, 0.2, -0.4], [0.1, 1.2, 0.3], [0.0, 0.4, 0.8], [0.3, 0.7, 0.1]])
    labels = torch.tensor([0, 1, 2, 1])
    y = torch.tensor([-1., 0., 1., 0.])
    r = torch.tensor([-.5, .2, .8, -.1])
    w = torch.tensor(weights, dtype=logits.dtype)
    manual = (-logits.log_softmax(1)[torch.arange(4), labels] * w[labels]).sum() / w[labels].sum()
    expected = manual + torch.nn.functional.smooth_l1_loss(r, y)
    assert torch.allclose(weighted_loss(logits, r, y, labels, {"class_weights": weights, "lambda_reg": 1.}), expected)
    assert torch.allclose(weighted_loss(logits, r, y, labels, {"class_weights": [1., 1., 1.], "lambda_reg": 1.}),
                          base.loss_fn(logits, r, y, labels, {"lambda_reg": 1.}))


def diagnostic(name, pred_path, record, out):
    df = pd.read_csv(pred_path)
    names = ["Negative", "Neutral", "Positive"]
    report = classification_report(df.true_class, df.pred_class, labels=[0, 1, 2], target_names=names, output_dict=True, zero_division=0)
    matrix = confusion_matrix(df.true_class, df.pred_class, labels=[0, 1, 2])
    counts = np.bincount(df.pred_class.to_numpy(), minlength=3)
    pd.DataFrame(matrix, index=names, columns=names).to_csv(out / f"{name}_confusion_matrix.csv", index_label="true_class")
    per_class = pd.DataFrame({k: report[k] for k in names}).T
    per_class.to_csv(out / f"{name}_per_class_metrics.csv", index_label="class")
    row = {"model": name, "seed": 42, **{k: record[k] for k in base.CORE},
           "best_epoch": record["best_epoch"], "parameter_count": record["parameter_count"],
           "selection_valid_loss": record["valid_loss"],
           "selection_loss": "CE + SmoothL1" if name == "Baseline" else "Weighted CE + SmoothL1"}
    for i, cls in enumerate(names):
        key = cls.lower()
        for metric in ["precision", "recall", "f1-score"]:
            row[key + "_" + metric.replace("-score", "")] = report[cls][metric]
        row[key + "_predicted_count"] = int(counts[i])
    return row, {"per_class": {k: report[k] for k in names},
        "confusion_matrix_true_rows_predicted_columns": matrix.tolist(),
        "prediction_distribution": dict(zip(names, map(int, counts))),
        "true_neutral_predictions": dict(zip(names, map(int, matrix[1])))}


def main():
    root = Path(__file__).resolve().parent
    frozen = root / "outputs_final_m3"
    original = root / "outputs"
    manifest = json.loads((frozen / "freeze_manifest.json").read_text())
    frozen_sha = base.digest(frozen / "final_model.pt")
    assert frozen_sha == manifest["files_sha256"]["final_model.pt"]
    assert base.digest(base.__file__) == manifest["files_sha256"]["run_comparison.py"]
    cfg = json.loads((root / "config.json").read_text())
    original_cfg = json.loads((original / "config.json").read_text())
    assert cfg == original_cfg
    assert base.digest(cfg["data"]) == manifest["data_sha256"]
    assert torch.cuda.is_available()
    torch.set_num_threads(cfg["threads"])
    out = root / "outputs_weighted_ce"
    out.mkdir(exist_ok=False)
    cfg.update(output=str(out), models=["M3"], seeds=[42])
    train, valid, ids = base.load_data(cfg["data"], out)
    with np.load(original / "preprocessing.npz") as old, np.load(out / "preprocessing.npz") as new:
        assert set(old.files) == set(new.files)
        assert all(np.array_equal(old[k], new[k]) for k in old.files)
    counts = torch.bincount(train.tensors[-1], minlength=3).cpu().numpy()
    assert len(counts) == 3 and np.all(counts > 0)
    weights = (len(train) / (3 * counts.astype(np.float64))).tolist()
    cfg["class_weights"] = weights
    cfg["class_weight_formula"] = "N_train / (3 * N_train_class)"
    cfg["class_weight_source"] = "attachment2 train classification_labels only"
    cfg["classification_loss"] = "weighted CrossEntropyLoss, reduction=mean"
    test_loss(weights)
    info = {"class_order": ["Negative", "Neutral", "Positive"], "train_counts": counts.tolist(),
            "N_train": len(train), "K": 3, "class_weights": weights, "formula": cfg["class_weight_formula"]}
    print("TRAIN_ONLY_CLASS_WEIGHTS " + json.dumps(info), flush=True)
    base.write_json(out / "class_weights.json", info)
    base.write_json(out / "config.json", cfg)
    for name in ["run_comparison.py", "run_weighted_ce.py"]:
        shutil.copyfile(root / name, out / name)
    shutil.copyfile(frozen / "requirements_freeze.txt", out / "requirements_freeze.txt")
    env = {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__,
           "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
           "source_sha256": base.digest(__file__), "base_source_sha256": base.digest(base.__file__),
           "data_sha256": manifest["data_sha256"], "baseline_model_sha256": frozen_sha,
           "only_changed_training_component": "CrossEntropy class weight",
           "early_stopping": "minimum valid total loss of the current arm; patience=8, min_delta=0",
           "loss_aggregation": "same pre-existing evaluation function: batch loss multiplied by sample count; weighted CE uses PyTorch weighted mean per batch",
           "test_use": "none: no access to test entry, no evaluation or tuning", "attachment4_accessed": False}
    base.write_json(out / "environment.json", env)
    base.loss_fn = weighted_loss
    result = base.train_one("M3", 42, cfg, train, valid, ids, out, torch.device("cuda"))
    baseline_result = json.loads((frozen / "final_metrics.json").read_text())
    paths = {"Baseline": frozen / "M3_seed42" / "valid_predictions.csv",
             "Weighted_CE": out / "M3_seed42" / "valid_predictions.csv"}
    assert all(pd.read_csv(p).id.tolist() == ids for p in paths.values())
    assert result["parameter_count"] == baseline_result["parameter_count"]
    rows, diagnostics = [], {}
    for name, record in [("Baseline", baseline_result), ("Weighted_CE", result)]:
        row, details = diagnostic(name, paths[name], record, out)
        rows.append(row)
        diagnostics[name] = details
    pd.DataFrame(rows).to_csv(out / "baseline_vs_weighted_ce.csv", index=False)
    assert base.digest(frozen / "final_model.pt") == frozen_sha
    base.write_json(out / "diagnostics.json", diagnostics)
    base.write_json(out / "completion.json", {"status": "complete", "experiment": "one controlled Weighted CE run",
        "baseline_preserved": True, "final_model_replaced": False, "test_evaluated": False, "attachment4_accessed": False})
    print("VALID_COMPARISON " + json.dumps(rows), flush=True)
    print("CONTROLLED_EXPERIMENT_COMPLETE; baseline preserved; no final-model replacement", flush=True)


if __name__ == "__main__":
    main()
