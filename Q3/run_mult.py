"""Uses unchanged baseline data, train, loss and evaluation functions."""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys

import run_comparison as base
import numpy as np
import pandas as pd
import torch
from mult_adapted import MulTAdapted


def self_test(cfg):
    torch.set_num_threads(cfg["threads"])
    base.seed_all(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MulTAdapted("M4_MulT", cfg).to(device)
    xs = [torch.randn(3, 48, d, device=device) for d in base.DIMS]
    lengths = torch.tensor([48, 7, 1])
    model.eval()
    with torch.no_grad():
        c, r, _ = model(xs, lengths)
        altered = [x.clone() for x in xs]
        for x in altered:
            x[1, 7:] = 1e5
            x[2, 1:] = -1e5
        cc, rr, _ = model(altered, lengths)
        assert torch.allclose(c, cc, atol=1e-6) and torch.allclose(r, rr, atol=1e-6), "padding leaked"
        assert c.shape == (3, 3) and r.shape == (3,)
        assert torch.all(r.abs() <= 3)
        for i in range(3):
            one_c, one_r, _ = model([x[i:i+1] for x in xs], lengths[i:i+1])
            assert torch.allclose(one_c[0], c[i], atol=1e-5), "batch-dependent inference"
        zero_x = [x.clone() for x in xs]
        zero_x[2].zero_()
        zc, zr, _ = model(zero_x, lengths)
        assert torch.isfinite(zc).all() and torch.isfinite(zr).all()
    model.train()
    c, r, _ = model(xs, lengths)
    loss = base.loss_fn(c, r, torch.tensor([-1., 0., 1.], device=device),
                        torch.tensor([0, 1, 2], device=device), cfg)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    count = sum(p.numel() for p in model.parameters())
    print("SELF_TEST_PASSED", device, "parameters", count, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config_mult.json")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    if args.self_test:
        self_test(cfg)
        return
    assert torch.cuda.is_available()
    torch.set_num_threads(cfg["threads"])
    previous = Path(cfg["baseline_output"])
    old_cfg = json.loads((previous / "config.json").read_text())
    old_env = json.loads((previous / "environment.json").read_text())
    for key in ["data", "seeds", "batch_size", "epochs", "patience", "lr", "weight_decay",
                "lambda_reg", "gradient_clip", "dropout", "threads"]:
        assert cfg[key] == old_cfg[key], f"Unfair shared setting: {key}"
    assert base.digest(base.__file__) == old_env["source_sha256"]
    assert base.digest(cfg["data"]) == old_env["data_sha256"]
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=False)
    base.write_json(out / "config.json", cfg)
    import sklearn
    env = {"python": platform.python_version(), "torch": str(torch.__version__),
           "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
           "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
           "data_sha256": old_env["data_sha256"],
           "source_hashes": {f: base.digest(f) for f in ["run_comparison.py", "mult_adapted.py", "run_mult.py", args.config]},
           "reference_commit": cfg["reference_commit"],
           "checkpoint_selection": old_env["checkpoint_selection"],
           "std_definition": old_env["std_definition"],
           "training_time_definition": old_env["training_time_definition"]}
    base.write_json(out / "environment.json", env)
    (out / "requirements_freeze.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True))
    train, valid, ids = base.load_data(cfg["data"], out)
    with np.load(previous / "preprocessing.npz") as old, np.load(out / "preprocessing.npz") as new:
        assert set(old.files) == set(new.files)
        for key in old.files:
            assert np.array_equal(old[key], new[key]), key
    baseline = pd.read_csv(previous / "model_comparison.csv")
    assert len(baseline) == 9
    old_preds = pd.read_csv(previous / "M1_seed42" / "valid_predictions.csv")
    assert ids == old_preds.id.tolist()
    # Substitute only the network factory. All training/evaluation code is reused verbatim.
    base.Candidate = MulTAdapted
    results = []
    for seed in cfg["seeds"]:
        results.append(base.train_one("M4_MulT", seed, cfg, train, valid, ids, out, torch.device("cuda")))
        pd.DataFrame(results).to_csv(out / "mult_runs.csv", index=False)
    all_rows = baseline.to_dict("records") + results
    base.summarize(out, all_rows)
    base.write_json(out / "completion.json", {"status": "complete", "new_runs": 3,
        "total_compared_runs": len(all_rows), "final_model_selected": False, "attachment4_accessed": False})
    print("ALL_THREE_MULT_RUNS_COMPLETE; no final model selected", flush=True)


if __name__ == "__main__":
    main()
