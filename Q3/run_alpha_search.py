"""One-factor softened class-weight search; train/valid only."""
import json
from pathlib import Path
import shutil

import run_comparison as base
import run_weighted_ce as weighted
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]


def main():
    root = Path(__file__).resolve().parent
    baseline = root / "outputs_final_m3"
    full_weight = root / "outputs_weighted_ce"
    original_cfg = json.loads((root / "config.json").read_text())
    frozen = json.loads((baseline / "freeze_manifest.json").read_text())
    full_cfg = json.loads((full_weight / "config.json").read_text())
    full_env = json.loads((full_weight / "environment.json").read_text())
    assert base.digest(base.__file__) == frozen["files_sha256"]["run_comparison.py"]
    assert base.digest(weighted.__file__) == full_env["source_sha256"]
    assert base.digest(original_cfg["data"]) == frozen["data_sha256"]
    fixed_keys = [k for k in original_cfg if k not in ["output", "models", "seeds"]]
    for key in fixed_keys:
        assert original_cfg[key] == full_cfg[key], key
    protected = [baseline / "final_model.pt", baseline / "M3_seed42" / "best_model.pt", full_weight / "M3_seed42" / "best_model.pt"]
    protected_hashes = {str(p): base.digest(p) for p in protected}
    assert protected_hashes[str(baseline / "final_model.pt")] == frozen["files_sha256"]["final_model.pt"]
    assert torch.cuda.is_available()
    torch.set_num_threads(original_cfg["threads"])
    out = root / "outputs_alpha_search"
    out.mkdir(exist_ok=False)
    train, valid, ids = base.load_data(original_cfg["data"], out)
    with np.load(baseline / "preprocessing.npz") as old, np.load(out / "preprocessing.npz") as new:
        assert set(old.files) == set(new.files)
        assert all(np.array_equal(old[k], new[k]) for k in old.files)
    counts = torch.bincount(train.tensors[-1], minlength=3).numpy()
    frequency_weights = len(train) / (3 * counts.astype(np.float64))
    assert np.allclose(frequency_weights, full_cfg["class_weights"], rtol=0, atol=1e-14)
    weighted.test_loss(frequency_weights.tolist())
    weight_table = {str(a): (frequency_weights ** a).tolist() for a in ALPHAS}
    base.write_json(out / "search_config.json", {"shared_config": original_cfg, "seed": 42,
        "alphas": ALPHAS, "class_order": ["Negative", "Neutral", "Positive"],
        "train_counts": counts.tolist(), "formula": "(N_train/(3*N_train_class))**alpha",
        "weights": weight_table, "reused_endpoints": [0, 1],
        "early_stopping": "same current-arm validation total loss; patience 8; min_delta 0",
        "source_hashes": {p.name: base.digest(p) for p in [Path(base.__file__), Path(weighted.__file__), Path(__file__)]},
        "data_sha256": frozen["data_sha256"], "test_evaluated": False, "attachment4_accessed": False})
    for filename in ["run_comparison.py", "run_weighted_ce.py", "run_alpha_search.py"]:
        shutil.copyfile(root / filename, out / filename)
    shutil.copyfile(full_weight / "requirements_freeze.txt", out / "requirements_freeze.txt")
    print("TRAIN_ONLY_ALPHA_WEIGHTS " + json.dumps(weight_table), flush=True)
    base.loss_fn = weighted.weighted_loss
    valid_loader = DataLoader(valid, batch_size=original_cfg["batch_size"], shuffle=False, num_workers=0)
    rows, diagnostics = [], {}
    for alpha in ALPHAS:
        name = f"alpha_{alpha:g}"
        cfg = dict(original_cfg, seeds=[42], models=["M3"], output=str(out / name),
                   class_weights=weight_table[str(alpha)], class_weight_alpha=alpha,
                   classification_loss="weighted CrossEntropyLoss, reduction=mean",
                   class_weight_source="attachment2 train classification_labels only")
        arm = out / name
        arm.mkdir()
        base.write_json(arm / "config.json", cfg)
        if alpha in [0., 1.]:
            prior = baseline if alpha == 0 else full_weight
            run_dir = prior / "M3_seed42"
            result = json.loads((run_dir / "result.json").read_text())
            ckpt = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=True)
            for key in fixed_keys:
                assert ckpt["config"][key] == cfg[key], key
            assert ckpt["seed"] == 42 and ckpt["model"] == "M3"
            if alpha == 1:
                assert np.allclose(ckpt["config"]["class_weights"], cfg["class_weights"], rtol=0, atol=1e-14)
            base.seed_all(42)
            model = base.Candidate("M3", cfg).cuda()
            model.load_state_dict(ckpt["state_dict"])
            checked, _ = base.evaluate(model, valid_loader, cfg, torch.device("cuda"))
            for key in [*base.CORE, "valid_loss"]:
                assert np.isclose(result[key], checked[key], atol=1e-7), (alpha, key)
            base.write_json(arm / "reused_run.json", {"source": str(run_dir), "checkpoint_sha256": base.digest(run_dir / "best_model.pt"),
                "reason": "identical previous seed42 endpoint; all shared settings and metrics verified", "result": result})
            del model
            origin = "reused_verified_endpoint"
        else:
            result = base.train_one("M3", 42, cfg, train, valid, ids, arm, torch.device("cuda"))
            run_dir = arm / "M3_seed42"
            origin = "new_training"
        pred_path = run_dir / "valid_predictions.csv"
        pred = pd.read_csv(pred_path)
        assert pred.id.tolist() == ids
        row, details = weighted.diagnostic(name, pred_path, result, arm)
        row.update(alpha=alpha, result_origin=origin, negative_weight=cfg["class_weights"][0],
                   neutral_weight=cfg["class_weights"][1], positive_weight=cfg["class_weights"][2],
                   neutral_prediction_fraction=row["neutral_predicted_count"] / len(valid),
                   valid_true_neutral_count=int((valid.tensors[-1] == 1).sum()),
                   training_time=result["training_time"], epochs_run=result["epochs_run"],
                   source_checkpoint=str(run_dir / "best_model.pt"))
        row["selection_loss"] = "CE + SmoothL1" if alpha == 0 else f"CE weights^(alpha={alpha:g}) + SmoothL1"
        rows.append(row)
        diagnostics[name] = details
        pd.DataFrame(rows).sort_values("alpha").to_csv(out / "class_weight_alpha_search.csv", index=False)
        base.write_json(out / "diagnostics.json", diagnostics)
        print("ALPHA_COMPLETE " + json.dumps(row), flush=True)
    assert all(base.digest(Path(p)) == sha for p, sha in protected_hashes.items())
    base.write_json(out / "completion.json", {"status": "complete", "alphas_evaluated": ALPHAS,
        "new_trainings": 3, "verified_reused_trainings": 2, "baseline_preserved": True,
        "final_model_replaced": False, "test_evaluated": False, "attachment4_accessed": False})
    print("ALPHA_SEARCH_COMPLETE; no further experiments; frozen predictor not replaced", flush=True)


if __name__ == "__main__":
    main()
