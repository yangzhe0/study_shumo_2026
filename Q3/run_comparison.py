"""Train/valid-only candidate comparison; never accesses attachment4 or evaluates test."""
import argparse
import hashlib
import json
import os
import pickle
import platform
import random
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, TensorDataset

MODALITIES = ("text", "audio", "vision")
DIMS = (768, 74, 35)
CORE = ("accuracy", "macro_f1", "mae", "pearson")


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def extract_split(s):
    ids = list(s["id"])
    n = len(ids)
    b = np.asarray(s["text_bert"])
    assert b.shape == (n, 3, 50)
    assert np.isin(b[:, 1], [0, 1]).all()
    mask = b[:, 1].astype(bool)
    assert not np.any(np.diff(mask.astype(int), axis=1) > 0)
    lengths = mask.sum(1).astype(np.int64) - 2
    assert np.all(lengths >= 1)
    assert np.all(b[:, 0, 0] == 101)
    assert np.all(b[np.arange(n), 0, lengths + 1] == 102)
    content_mask = np.arange(48)[None, :] < lengths[:, None]
    xs = []
    for name, dim in zip(MODALITIES, DIMS):
        raw = np.asarray(s[name])
        assert raw.shape == (n, 50, dim), (name, raw.shape)
        assert np.isfinite(raw).all(), name
        # Source indices 1..48; truncate SEP/padding with the content mask.
        x = raw[:, 1:49, :].astype(np.float32, copy=True)
        x[~content_mask] = 0
        xs.append(x)
    y = np.asarray(s["regression_labels"], dtype=np.float32).reshape(-1)
    c_raw = np.asarray(s["classification_labels"])
    assert np.isfinite(y).all() and np.all(np.abs(y) <= 3)
    assert np.isin(c_raw, [0, 1, 2]).all()
    c = c_raw.astype(np.int64)
    assert np.array_equal(c, np.where(y < 0, 0, np.where(y > 0, 2, 1)))
    assert len(y) == n and len(set(ids)) == n
    return xs, lengths, y, c, ids, content_mask


def load_data(path, out):
    # PKL is a single serialized dictionary, so deserialization necessarily
    # materializes its top-level entries. Only train/valid are accessed below.
    with open(path, "rb") as f:
        data = pickle.load(f)
    train = extract_split(data["train"])
    valid = extract_split(data["valid"])
    del data
    assert not (set(train[4]) & set(valid[4]))
    assert not ({s.split("$_$")[0] for s in train[4]} & {s.split("$_$")[0] for s in valid[4]})
    normalizers, audit = {}, {}
    for i, name in enumerate(MODALITIES):
        tx, vx = train[0][i], valid[0][i]
        tz = np.all(tx == 0, axis=-1)
        vz = np.all(vx == 0, axis=-1)
        # Unknown all-zero feature rows stay exactly zero. They are not relabeled missing.
        fit_mask = train[5] & ~tz
        mean = tx[fit_mask].mean(0, dtype=np.float64).astype(np.float32)
        std = tx[fit_mask].std(0, dtype=np.float64).astype(np.float32)
        std[std < 1e-6] = 1
        for x, zero, content in [(tx, tz, train[5]), (vx, vz, valid[5])]:
            np.subtract(x, mean, out=x)
            np.divide(x, std, out=x)
            x[zero | ~content] = 0
            assert np.isfinite(x).all()
        normalizers[name + "_mean"] = mean
        normalizers[name + "_std"] = std
        audit[name] = {"fit_rows_train_only": int(fit_mask.sum()),
                       "train_zero_content_rows": int((tz & train[5]).sum()),
                       "valid_zero_content_rows": int((vz & valid[5]).sum())}
    np.savez(out / "preprocessing.npz", **normalizers)
    write_json(out / "data_audit.json", {"train_n": len(train[4]), "valid_n": len(valid[4]),
        "modalities": audit, "mask": "text_bert attention mask; remove boundary 101/102 tokens",
        "zero_rows": "preserved as zero, unknown origin, retained in content sequence",
        "test": "not accessed for preprocessing, training, selection, or evaluation",
        "original_position": "processed index + 1 (zero-based)",
        "train_class_counts": np.bincount(train[3], minlength=3).tolist(),
        "valid_class_counts": np.bincount(valid[3], minlength=3).tolist()})
    def dataset(s):
        return TensorDataset(*[torch.from_numpy(x) for x in s[0]],
                             torch.from_numpy(s[1]), torch.from_numpy(s[2]), torch.from_numpy(s[3]))
    return dataset(train), dataset(valid), valid[4]


class Encoder(nn.Module):
    def __init__(self, dim, cfg):
        super().__init__()
        self.projection = nn.Linear(dim, 128)
        self.gru = nn.GRU(128, 64, batch_first=True, bidirectional=True)

    def forward(self, x, lengths):
        x = self.projection(x)
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        encoded, _ = self.gru(packed)
        seq, _ = pad_packed_sequence(encoded, batch_first=True, total_length=x.shape[1])
        mask = torch.arange(x.shape[1], device=x.device)[None] < lengths.to(x.device)[:, None]
        return (seq * mask[..., None]).sum(1) / lengths.to(x.device)[:, None]


class ResidualExpert(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, width), nn.ReLU(), nn.Dropout(dropout), nn.Linear(width, 128))

    def forward(self, x):
        return x + self.net(x)


class Candidate(nn.Module):
    def __init__(self, name, cfg):
        super().__init__()
        self.name = name
        self.encoders = nn.ModuleList([Encoder(d, cfg) for d in DIMS])
        if name == "M1":
            self.fusion = nn.Sequential(nn.Linear(384, 128), nn.ReLU(), nn.Dropout(cfg["dropout"]))
        else:
            self.router = nn.Sequential(nn.Linear(384, cfg["router_hidden"]), nn.ReLU(),
                                        nn.Linear(cfg["router_hidden"], 3))
            if name == "M2":
                self.shared = ResidualExpert(cfg["m2_shared_bottleneck"], cfg["dropout"])
            elif name == "M3":
                self.experts = nn.ModuleList([ResidualExpert(cfg["m3_expert_bottleneck"], cfg["dropout"]) for _ in DIMS])
            else:
                raise ValueError(name)
        self.classification_head = nn.Linear(128, 3)
        self.regression_head = nn.Linear(128, 1)

    def forward(self, xs, lengths):
        hs = [enc(x, lengths) for enc, x in zip(self.encoders, xs)]
        concat = torch.cat(hs, dim=1)
        alpha = None
        if self.name == "M1":
            h = self.fusion(concat)
        else:
            alpha = self.router(concat).softmax(dim=1)
            expert_h = hs if self.name == "M2" else [e(x) for e, x in zip(self.experts, hs)]
            h = (torch.stack(expert_h, dim=1) * alpha[..., None]).sum(1)
            if self.name == "M2":
                h = self.shared(h)
        return self.classification_head(h), 3 * torch.tanh(self.regression_head(h).squeeze(1)), alpha


def loss_fn(logits, strength, y, c, cfg):
    cls = nn.functional.cross_entropy(logits, c)
    reg = nn.functional.smooth_l1_loss(strength, y, beta=1.0)
    return cls + cfg["lambda_reg"] * reg


def evaluate(model, loader, cfg, device):
    model.eval()
    probs, pred, ys, cs, losses = [], [], [], [], 0.0
    with torch.no_grad():
        for *xs, lengths, y, c in loader:
            xs, y, c = [x.to(device) for x in xs], y.to(device), c.to(device)
            logits, strength, _ = model(xs, lengths)
            losses += loss_fn(logits, strength, y, c, cfg).item() * len(y)
            probs.append(logits.softmax(1).cpu().numpy())
            pred.append(strength.cpu().numpy()); ys.append(y.cpu().numpy()); cs.append(c.cpu().numpy())
    probs, pred, ys, cs = [np.concatenate(v) for v in (probs, pred, ys, cs)]
    pearson = float(np.corrcoef(ys, pred)[0, 1]) if np.std(pred) > 0 and np.std(ys) > 0 else None
    metrics = {"accuracy": float(accuracy_score(cs, probs.argmax(1))),
        "macro_f1": float(f1_score(cs, probs.argmax(1), labels=[0, 1, 2], average="macro", zero_division=0)),
        "mae": float(mean_absolute_error(ys, pred)), "pearson": pearson,
        "valid_loss": losses / len(ys)}
    return metrics, {"true_class": cs, "true_strength": ys, "pred_class": probs.argmax(1),
        "pred_strength": pred, "p_negative": probs[:, 0], "p_neutral": probs[:, 1], "p_positive": probs[:, 2]}


def summarize(out, rows):
    df = pd.DataFrame(rows)
    df.to_csv(out / "model_comparison.csv", index=False)
    keys = list(CORE) + ["valid_loss", "best_epoch", "training_time", "parameter_count"]
    summary = df.groupby("model", sort=True)[keys].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary["n_seeds"] = df.groupby("model").size()
    for key in CORE:
        summary[key + "_rank"] = summary[key + "_mean"].rank(ascending=(key == "mae"), method="average")
    summary["average_rank"] = summary[[k + "_rank" for k in CORE]].mean(axis=1)
    summary.to_csv(out / "model_comparison_summary.csv")


def train_one(name, seed, cfg, train, valid, ids, out, device):
    seed_all(seed)
    run = out / f"{name}_seed{seed}"
    run.mkdir()
    model = Candidate(name, cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train, batch_size=cfg["batch_size"], shuffle=True, generator=generator, num_workers=0)
    valid_loader = DataLoader(valid, batch_size=cfg["batch_size"], shuffle=False, num_workers=0)
    params = sum(p.numel() for p in model.parameters())
    best, stale, history = float("inf"), 0, []
    torch.cuda.synchronize()
    start = time.perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total = 0.0
        for *xs, lengths, y, c in train_loader:
            xs, y, c = [x.to(device) for x in xs], y.to(device), c.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, strength, _ = model(xs, lengths)
            loss = loss_fn(logits, strength, y, c, cfg)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss: {name} seed {seed}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"])
            optimizer.step()
            total += loss.item() * len(y)
        metrics, predictions = evaluate(model, valid_loader, cfg, device)
        if metrics["pearson"] is None:
            raise RuntimeError("Undefined Pearson; stop instead of silently ranking")
        row = dict(epoch=epoch, train_loss=total / len(train), **metrics)
        history.append(row)
        pd.DataFrame(history).to_csv(run / "history.csv", index=False)
        print(json.dumps(dict(model=name, seed=seed, **row)), flush=True)
        if metrics["valid_loss"] < best:
            best, stale, best_epoch, best_metrics = metrics["valid_loss"], 0, epoch, metrics
            torch.save({"state_dict": model.state_dict(), "config": cfg, "model": name, "seed": seed,
                        "best_epoch": epoch, "valid_metrics": metrics}, run / "best_model.pt")
            pd.DataFrame(dict(id=ids, **predictions)).to_csv(run / "valid_predictions.csv", index=False)
        else:
            stale += 1
        if stale >= cfg["patience"]:
            break
    torch.cuda.synchronize()
    duration = time.perf_counter() - start
    # Check the persisted checkpoint using exactly the same evaluation function.
    ckpt = torch.load(run / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    checked, _ = evaluate(model, valid_loader, cfg, device)
    for key in best_metrics:
        assert np.isclose(checked[key], best_metrics[key], atol=1e-7), key
    result = dict(model=name, seed=seed, best_epoch=best_epoch, **best_metrics,
                  parameter_count=params, training_time=duration, epochs_run=len(history))
    write_json(run / "result.json", result)
    print("RUN_COMPLETE " + json.dumps(result), flush=True)
    return result


def self_test(cfg):
    torch.set_num_threads(2)
    xs = [torch.randn(3, 48, d) for d in DIMS]
    lengths = torch.tensor([48, 7, 1])
    parameter_counts = {}
    base_encoders = None
    for name in cfg["models"]:
        seed_all(42)
        model = Candidate(name, cfg)
        encoders = model.encoders.state_dict()
        if base_encoders is None:
            base_encoders = {k: v.clone() for k, v in encoders.items()}
        else:
            assert all(torch.equal(base_encoders[k], v) for k, v in encoders.items())
        model.eval()
        a, b, w = model(xs, lengths)
        altered = [x.clone() for x in xs]
        for x in altered:
            x[1, 7:] = 1000; x[2, 1:] = -1000
        aa, bb, _ = model(altered, lengths)
        assert torch.allclose(a, aa) and torch.allclose(b, bb), "padding leaked"
        assert a.shape == (3, 3) and b.shape == (3,)
        if w is not None:
            assert torch.allclose(w.sum(1), torch.ones(3))
        loss_fn(a, b, torch.tensor([-1., 0., 1.]), torch.tensor([0, 1, 2]), cfg).backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        parameter_counts[name] = sum(p.numel() for p in model.parameters())
    print("SELF_TEST_PASSED", parameter_counts, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    if args.self_test:
        self_test(cfg)
        return
    assert torch.cuda.is_available(), "CUDA required for this comparison"
    torch.set_num_threads(cfg["threads"])
    out = Path(cfg["output"])
    out.mkdir(exist_ok=False, parents=True)
    write_json(out / "config.json", cfg)
    import sklearn
    import subprocess
    env = {"python": platform.python_version(), "torch": str(torch.__version__),
           "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
           "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
           "source_sha256": digest(__file__), "data_sha256": digest(cfg["data"]),
           "config_sha256": digest(args.config), "std_definition": "sample standard deviation (ddof=1)",
           "checkpoint_selection": "minimum valid CE + lambda * SmoothL1; patience 8, min_delta 0",
           "training_time_definition": "training, per-epoch validation and checkpoint I/O; excludes data preprocessing and final reload check"}
    write_json(out / "environment.json", env)
    (out / "requirements_freeze.txt").write_text(subprocess.check_output([os.sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")
    train, valid, ids = load_data(cfg["data"], out)
    rows = []
    # Interleave models by seed to reduce confounding from server load over time.
    for seed in cfg["seeds"]:
        for name in cfg["models"]:
            rows.append(train_one(name, seed, cfg, train, valid, ids, out, torch.device("cuda")))
            summarize(out, rows)
    write_json(out / "completion.json", {"status": "complete", "runs": len(rows), "final_model_selected": False})
    print("ALL_NINE_RUNS_COMPLETE; comparison only; no final model selected", flush=True)


if __name__ == "__main__":
    main()
