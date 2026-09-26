"""Finalize the selected M3 predictor. Does not access attachment4."""
import json
from pathlib import Path
import platform
import shutil

import run_comparison as base
import numpy as np
import pandas as pd
import torch


def main():
    root = Path(__file__).resolve().parent
    prior = root / "outputs"
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    old_env = json.loads((prior / "environment.json").read_text(encoding="utf-8"))
    assert base.digest(base.__file__) == old_env["source_sha256"]
    assert base.digest(cfg["data"]) == old_env["data_sha256"]
    assert torch.cuda.is_available()
    torch.set_num_threads(cfg["threads"])
    out = root / "outputs_final_m3"
    cfg.update(output=str(out), seeds=[42], models=["M3"])
    out.mkdir(exist_ok=False)
    base.write_json(out / "config.json", cfg)
    summary = pd.read_csv(root / "outputs_mult" / "model_comparison_summary.csv").set_index("model")
    decision = {
        "selected_model": "M3", "seed": 42,
        "seed_rule": "First predeclared comparison seed, not best-seed selection",
        "selection_evidence": "Mean rank of Accuracy, Macro-F1, MAE, Pearson across the same three seeds",
        "average_rank": {m: float(r.average_rank) for m, r in summary.iterrows()},
        "final_training": "Independent final run of unchanged architecture and hyperparameters; not a new tuning trial",
        "training_split": "attachment2 train (3395)",
        "early_stopping_split": "attachment2 valid (728)",
        "attachment4_accessed": False,
        "selection_caveat": "Validation was used for model selection, so these scores are not an unbiased final test estimate",
        "explanation_status": "Not implemented; gate weights are not validated attributions",
    }
    base.write_json(out / "selection_decision.json", decision)
    for filename in ["run_comparison.py", "run_final_m3.py"]:
        shutil.copyfile(root / filename, out / filename)
    shutil.copyfile(prior / "requirements_freeze.txt", out / "requirements_freeze.txt")
    shutil.copyfile(root / "outputs_mult" / "model_comparison_summary.csv", out / "selection_comparison.csv")
    train, valid, ids = base.load_data(cfg["data"], out)
    with np.load(prior / "preprocessing.npz") as old, np.load(out / "preprocessing.npz") as new:
        assert set(old.files) == set(new.files)
        assert all(np.array_equal(old[k], new[k]) for k in old.files)
    result = base.train_one("M3", 42, cfg, train, valid, ids, out, torch.device("cuda"))
    run = out / "M3_seed42"
    old_ckpt = torch.load(prior / "M3_seed42" / "best_model.pt", map_location="cpu", weights_only=True)
    final_ckpt = torch.load(run / "best_model.pt", map_location="cpu", weights_only=True)
    same_weights = all(torch.equal(v, old_ckpt["state_dict"][k]) for k, v in final_ckpt["state_dict"].items())
    baseline_result = json.loads((prior / "M3_seed42" / "result.json").read_text())
    same_metrics = all(np.isclose(result[k], baseline_result[k], atol=1e-7) for k in (*base.CORE, "valid_loss"))
    assert same_weights and same_metrics, "Investigate deterministic reproducibility before freezing"
    # Freeze the selected predictor: record hashes, and provide a checkpoint
    # containing its preprocessing parameters and metadata for later consumers.
    with np.load(out / "preprocessing.npz") as norms:
        final_ckpt["preprocessing"] = {k: torch.from_numpy(norms[k].copy()) for k in norms.files}
    final_ckpt["class_order"] = ["Negative", "Neutral", "Positive"]
    final_ckpt["preprocessing_rule"] = json.loads((out / "data_audit.json").read_text())
    final_ckpt["predictor_frozen"] = True
    torch.save(final_ckpt, out / "final_model.pt")
    loaded = torch.load(out / "final_model.pt", map_location="cpu", weights_only=True)
    assert loaded["predictor_frozen"] and all(torch.equal(v, loaded["state_dict"][k]) for k, v in final_ckpt["state_dict"].items())
    manifest = {
        "status": "predictor_frozen", "model": "M3", "seed": 42,
        "result": result, "reproduces_previous_seed42_weights": same_weights,
        "reproduces_previous_seed42_metrics": same_metrics,
        "data_sha256": old_env["data_sha256"],
        "files_sha256": {name: base.digest(out / name) for name in ["final_model.pt", "preprocessing.npz", "config.json", "run_comparison.py", "run_final_m3.py"]},
        "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                        "numpy": np.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)},
        "attachment4_accessed": False, "final_explanations_implemented": False,
    }
    base.write_json(out / "freeze_manifest.json", manifest)
    base.write_json(out / "final_metrics.json", result)
    print("FINAL_PREDICTOR_FROZEN " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
