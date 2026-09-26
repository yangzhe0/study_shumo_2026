"""Fixed-alpha multi-seed validation. No test evaluation or attachment4 access."""
import json
from pathlib import Path
import shutil

import run_comparison as base
import run_weighted_ce as weighted
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ALPHAS = [0.5, 0.75]
SEEDS = [42, 2026, 3407]
METRICS = [*base.CORE, *[f"{c}_{m}" for c in ["negative", "neutral", "positive"]
                       for m in ["precision", "recall", "f1", "predicted_count"]],
           "best_epoch", "training_time"]


def save_summary(out, rows):
    df = pd.DataFrame(rows).sort_values(["alpha", "seed"])
    df.to_csv(out / "alpha_stability_runs.csv", index=False)
    summary = df.groupby("alpha")[METRICS].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary["n_seeds"] = df.groupby("alpha").size()
    summary.to_csv(out / "alpha_stability_summary.csv")


def main():
    root = Path(__file__).resolve().parent
    previous = root / "outputs_alpha_search"
    search = json.loads((previous / "search_config.json").read_text())
    shared = search["shared_config"]
    assert base.digest(base.__file__) == search["source_hashes"]["run_comparison.py"]
    assert base.digest(weighted.__file__) == search["source_hashes"]["run_weighted_ce.py"]
    assert base.digest(shared["data"]) == search["data_sha256"]
    assert torch.cuda.is_available()
    torch.set_num_threads(shared["threads"])
    out = root / "outputs_alpha_stability"
    out.mkdir(exist_ok=False)
    train, valid, ids = base.load_data(shared["data"], out)
    with np.load(previous / "preprocessing.npz") as old, np.load(out / "preprocessing.npz") as new:
        assert set(old.files) == set(new.files)
        assert all(np.array_equal(old[k], new[k]) for k in old.files)
    counts = torch.bincount(train.tensors[-1], minlength=3).numpy()
    w = len(train) / (3 * counts.astype(np.float64))
    assert counts.tolist() == search["train_counts"]
    weighted.test_loss(w.tolist())
    base.loss_fn = weighted.weighted_loss
    source_hashes = {p.name: base.digest(p) for p in [Path(base.__file__), Path(weighted.__file__), Path(__file__)]}
    frozen_path = root / "outputs_final_m3" / "final_model.pt"
    frozen_sha = base.digest(frozen_path)
    cfg_record = {"alphas": ALPHAS, "seeds": SEEDS, "shared_config": shared,
        "std_definition": "sample standard deviation, ddof=1", "train_counts": counts.tolist(),
        "weights": {str(a): (w ** a).tolist() for a in ALPHAS}, "source_hashes": source_hashes,
        "data_sha256": search["data_sha256"], "reused_seed": 42,
        "test_evaluated": False, "attachment4_accessed": False}
    base.write_json(out / "experiment_config.json", cfg_record)
    for name in source_hashes:
        shutil.copyfile(root / name, out / name)
    shutil.copyfile(root / "outputs_weighted_ce" / "requirements_freeze.txt", out / "requirements_freeze.txt")
    loader = DataLoader(valid, batch_size=shared["batch_size"], shuffle=False, num_workers=0)
    rows, diagnostics = [], {}
    for seed in SEEDS:
        for alpha in ALPHAS:
            tag = f"alpha_{alpha:g}_seed{seed}"
            arm = out / tag
            arm.mkdir()
            cfg = json.loads((previous / f"alpha_{alpha:g}" / "config.json").read_text())
            for k, v in shared.items():
                if k not in ["output", "models", "seeds"]:
                    assert cfg[k] == v, k
            assert np.allclose(cfg["class_weights"], w ** alpha, rtol=0, atol=1e-14)
            cfg.update(output=str(arm), seeds=[seed])
            base.write_json(arm / "config.json", cfg)
            if seed == 42:
                run_dir = previous / f"alpha_{alpha:g}" / "M3_seed42"
                result = json.loads((run_dir / "result.json").read_text())
                ckpt = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=True)
                assert ckpt["seed"] == seed and ckpt["model"] == "M3"
                for k, v in cfg.items():
                    if k != "output":
                        assert ckpt["config"][k] == v, k
                base.seed_all(seed)
                model = base.Candidate("M3", cfg).cuda()
                model.load_state_dict(ckpt["state_dict"])
                metrics, _ = base.evaluate(model, loader, cfg, torch.device("cuda"))
                for k in [*base.CORE, "valid_loss"]:
                    assert np.isclose(metrics[k], result[k], atol=1e-7), k
                del model
                base.write_json(arm / "reused_run.json", {"source": str(run_dir), "checkpoint_sha256": base.digest(run_dir / "best_model.pt"), "result": result})
                origin = "verified_reused_seed42"
            else:
                result = base.train_one("M3", seed, cfg, train, valid, ids, arm, torch.device("cuda"))
                run_dir = arm / f"M3_seed{seed}"
                origin = "new_training"
            pred_path = run_dir / "valid_predictions.csv"
            assert pd.read_csv(pred_path).id.tolist() == ids
            row, diag = weighted.diagnostic(tag, pred_path, result, arm)
            row.update(alpha=alpha, seed=seed, training_time=result["training_time"],
                       epochs_run=result["epochs_run"], result_origin=origin,
                       source_checkpoint=str(run_dir / "best_model.pt"))
            row["selection_loss"] = f"Weighted CE (alpha={alpha}) + SmoothL1"
            rows.append(row)
            diagnostics[tag] = diag
            save_summary(out, rows)
            base.write_json(out / "diagnostics.json", diagnostics)
            print("ARM_COMPLETE " + json.dumps(row), flush=True)
    assert base.digest(frozen_path) == frozen_sha
    base.write_json(out / "completion.json", {"status": "complete", "new_trainings": 4,
        "reused_verified_runs": 2, "test_evaluated": False, "attachment4_accessed": False,
        "frozen_model_replaced": False})
    print("ALPHA_STABILITY_COMPLETE; no further training", flush=True)


if __name__ == "__main__":
    main()
