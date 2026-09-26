"""Q2 local missingness model. Reuse verified frozen BERT views; train only new heads."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
sys.dont_write_bytecode = True

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
OLD = (ROOT / '../Q2').resolve()
sys.path.insert(0, str(OLD / 'scripts'))
import input_contract as contract
import run_baseline as base

BASE_RUN = Path(os.environ.get('Q2_CACHE_DIR',
                OLD / 'outputs/baseline/20260925T030124586603Z')).resolve()
SOURCE = Path(os.environ.get('Q2_ALIGNED_50',
             ROOT / '../../题目/E题数据/附件2-数据集特征文件/aligned_50.pkl')).resolve()
BERT_DIR = Path(os.environ.get('Q2_BERT_DIR',
                Path(os.environ.get('MODELING_WEIGHTS', ROOT.parent.parent / 'weights')) / 'bert')).resolve()


class LocalFusion(nn.Module):
    """Temporal context and observed-key cross-modal attention before pooling."""

    def __init__(self, variant='robust', dim=64, use_cross=True, use_gate=True):
        super().__init__()
        self.variant = variant
        self.use_cross = use_cross
        self.use_gate = use_gate
        self.dim = dim
        self.proj = nn.ModuleList(nn.Sequential(nn.LayerNorm(n), nn.Linear(n, dim), nn.GELU())
                                  for n in (768, 74, 35))
        self.missing_token = nn.Parameter(torch.zeros(3, dim))
        self.modality = nn.Parameter(torch.randn(3, dim) * .02)
        self.unknown_token = nn.Parameter(torch.zeros(3, dim))
        self.position = nn.Parameter(torch.randn(50, dim) * .02)
        self.temporal = nn.ModuleList(nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)
                                      for _ in range(3))
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.cross_out = nn.Linear(dim, dim)
        self.cross_norm = nn.LayerNorm(dim)
        self.evidence = nn.Linear(dim, 1)
        self.gate = nn.Sequential(nn.Linear(dim + 2, 32), nn.GELU(), nn.Linear(32, 1))
        self.head = nn.Sequential(nn.LayerNorm(dim + 6), nn.Linear(dim + 6, 64),
                                  nn.GELU(), nn.Dropout(.3))
        self.cls = nn.Linear(64, 3)
        self.reg = nn.Linear(64, 1)

    def encode(self, text, audio, vision, content, missing, unknown):
        if content.dtype != torch.bool or missing.dtype != torch.bool or unknown.dtype != torch.bool:
            raise ValueError('Masks must be boolean')
        b, length = content.shape
        if length != 50 or missing.shape != (b, length, 3):
            raise ValueError('Bad input shapes')
        observed = content.unsqueeze(-1) & ~missing
        pieces = []
        for m, x in enumerate((text, audio, vision)):
            # Values at masked/padded positions never enter projection or temporal convolution.
            safe = torch.where(observed[:, :, m, None], x, torch.zeros_like(x))
            raw = self.proj[m](safe)
            h = torch.where(observed[:, :, m, None], raw, self.missing_token[m])
            h = h + self.modality[m] + self.position[None, :length]
            h = h + unknown[:, :, m, None].to(h.dtype) * self.unknown_token[m]
            h = h * content[:, :, None]
            local = self.temporal[m](h.transpose(1, 2)).transpose(1, 2)
            pieces.append((h + local) * content[:, :, None])
        h = torch.stack(pieces, dim=2)  # [B,L,M,D]
        if self.use_cross:
            q, k, v = self.q(h), self.k(h), self.v(h)
            scores = torch.einsum('blmd,blnd->blmn', q, k) / self.dim ** .5
            keys = observed[:, :, None, :]
            scores = scores.masked_fill(~keys, -1e4)
            weights = scores.softmax(-1) * keys.to(scores.dtype)
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
            received = torch.einsum('blmn,blnd->blmd', weights, v)
            h = self.cross_norm(h + self.cross_out(received))
            h = h * content[:, :, None, None]
        return h

    def forward(self, text, audio, vision, content, missing, unknown):
        h = self.encode(text, audio, vision, content, missing, unknown)
        visible = content.unsqueeze(-1) & ~missing
        scores = self.evidence(h).squeeze(-1).masked_fill(~content.unsqueeze(-1), -1e4)
        attn = scores.softmax(1) * content.unsqueeze(-1)
        attn = attn / attn.sum(1, keepdim=True).clamp_min(1e-8)
        pooled = (attn.unsqueeze(-1) * h).sum(1)
        count = content.sum(1).clamp_min(1).unsqueeze(-1)
        coverage = visible.sum(1) / count
        unknown_rate = (unknown & visible).sum(1) / count
        if self.use_gate:
            gate_input = torch.cat((pooled, coverage.unsqueeze(-1), unknown_rate.unsqueeze(-1)), -1)
            gates = self.gate(gate_input).squeeze(-1).softmax(-1)
        else:
            gates = torch.full_like(coverage, 1 / 3)
        fused = (gates.unsqueeze(-1) * pooled).sum(1)
        z = self.head(torch.cat((fused, coverage, unknown_rate), -1))
        return self.cls(z), 3 * self.reg(z).squeeze(-1).tanh(), gates[:, None, :].expand(-1, content.shape[1], -1)


def selftest():
    torch.manual_seed(2026)
    content = torch.zeros(2, 50, dtype=torch.bool)
    content[:, 1:12] = True
    missing = torch.zeros(2, 50, 3, dtype=torch.bool)
    missing[:, 5, 0] = True
    unknown = torch.zeros_like(missing)
    x = [torch.randn(2, 50, d) for d in (768, 74, 35)]
    args = [*x, content, missing, unknown]
    for cross, gate in ((True, True), (False, True), (True, False)):
        model = LocalFusion(use_cross=cross, use_gate=gate)
        model.eval()
        with torch.no_grad():
            a = model(*args)
            changed = [t.clone() for t in args]
            for m in range(3):
                changed[m][~content] = 9999
            changed[0][:, 5] = 9999
            b = model(*changed)
            assert torch.allclose(a[0], b[0], atol=1e-6)
            assert torch.allclose(a[1], b[1], atol=1e-6)
            all_missing = missing.clone()
            all_missing[content] = True
            z = model(*x, content, all_missing, unknown)
            assert torch.isfinite(z[0]).all() and torch.isfinite(z[1]).all()
        model.train()
        logits, strength, _ = model(*args)
        loss = F.cross_entropy(logits, torch.tensor([0, 2])) + F.smooth_l1_loss(strength, torch.tensor([-.5, .5])) / 3
        loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    model = LocalFusion(use_cross=True).eval()
    with torch.no_grad():
        h0 = model.encode(*args)
        altered = [t.clone() for t in args]
        altered[1][:, 5, 0] += 100
        h1 = model.encode(*altered)
        assert (h0[:, 5, 0] - h1[:, 5, 0]).abs().max() > 1e-5
    return {'padding_and_masked_value_invariance': True, 'all_missing_finite': True,
            'forward_backward_finite': True, 'missing_text_receives_audio_information': True}


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--selftest', action='store_true')
    parser.add_argument('--variant', choices=('full', 'no_cross', 'no_gate'), default='full')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--epochs', type=int, default=25)
    args = parser.parse_args()
    tests = selftest()
    if args.selftest:
        print(json.dumps(tests))
        return
    cfg = json.loads((OLD / 'configs/baseline.json').read_text())
    cfg.update(seeds=[args.seed], variants=[args.variant], epochs=args.epochs,
               cache_from=str(BASE_RUN), model='local_temporal_cross_modal_before_pooling',
               use_cross=args.variant != 'no_cross', use_gate=args.variant != 'no_gate')
    if args.epochs != 25:
        raise ValueError('Formal comparison requires 25 epochs')
    torch.set_num_threads(cfg['threads'])
    torch.use_deterministic_algorithms(True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out = Path(os.environ.get('Q2_RUN_ROOT', ROOT / 'outputs/local_fusion')).resolve() / stamp
    out.mkdir(parents=True, exist_ok=False)
    write(out / 'config.json', cfg)
    write(out / 'selftest.json', tests)
    write(out / 'status.json', {'stage': 'preparing', 'utc': stamp})
    snap = out / 'code_snapshot'
    snap.mkdir()
    for src in (Path(__file__), OLD / 'scripts/run_baseline.py', OLD / 'scripts/input_contract.py',
                OLD / 'configs/baseline.json'):
        shutil.copy2(src, snap / src.name)
    (out / 'dependencies.freeze.txt').write_bytes(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
    source = SOURCE
    prior = json.loads((BASE_RUN / 'provenance.json').read_text())
    if contract.digest(source) != prior['input_sha256']:
        raise ValueError('Raw aligned input differs from prior verified baseline')
    for name, hash_value in prior['bert_files'].items():
        if contract.digest(BERT_DIR / name) != hash_value:
            raise ValueError(f'BERT file changed: {name}')
    for split in ('train', 'valid'):
        meta = json.loads((BASE_RUN / f'{split}_cache.json').read_text())
        if contract.digest(BASE_RUN / f'{split}_bert_views.npy') != meta['sha256']:
            raise ValueError(f'BERT view cache changed: {split}')
    write(out / 'provenance.json', {'source': str(source), 'source_sha256': prior['input_sha256'],
          'bert_file_sha256': prior['bert_files'],
          'cache_sha256': {s: json.loads((BASE_RUN / f'{s}_cache.json').read_text())['sha256'] for s in ('train', 'valid')},
          'code_sha256': {p.name: contract.digest(p) for p in snap.iterdir()},
          'test_used': False, 'attachment3_used': False})
    with source.open('rb') as stream:
        raw = pickle.load(stream)  # Trusted local competition file, same path/hash as prior baseline.
    batches = {s: raw[s] for s in ('train', 'valid')}
    del raw
    _, _, _, content = contract.validated_text_bert(batches['train']['text_bert'], 'train')
    previous_stats = np.load(BASE_RUN / 'normalization.npz')
    stats = {}
    for name in ('audio', 'vision'):
        values = np.asarray(batches['train'][name])[content]
        mean, std = values.mean(0), values.std(0)
        std[std < 1e-6] = 1
        if not np.array_equal(mean, previous_stats[name + '_mean']) or not np.array_equal(std, previous_stats[name + '_std']):
            raise ValueError('Train-only normalization differs from prior baseline')
        stats[name] = (mean, std)
    np.savez(out / 'normalization.npz', **{n + '_' + k: v for n, pair in stats.items()
                                               for k, v in zip(('mean', 'std'), pair)})
    train = base.Inputs(batches['train'], 'train', stats, out, cfg, bert=None)
    valid = base.Inputs(batches['valid'], 'valid', stats, out, cfg, bert=None)
    if set(train.ids) & set(valid.ids):
        raise ValueError('Train/valid ID overlap')
    del batches
    scenarios = base.make_scenarios(cfg)
    write(out / 'scenarios.json', scenarios)
    base.Model = lambda variant: LocalFusion(variant, use_cross=cfg['use_cross'], use_gate=cfg['use_gate'])
    write(out / 'status.json', {'stage': 'training', 'variant': args.variant, 'seed': args.seed})
    base.train(out, train, valid, scenarios, cfg)
    write(out / 'status.json', {'stage': 'complete', 'variant': args.variant, 'seed': args.seed,
                                'utc': datetime.now(timezone.utc).isoformat()})
    print(out, flush=True)


if __name__ == '__main__':
    main()
