"""Rebuild frozen BERT train/valid views needed by the recorded Q2 training runner.

This is a reproducibility entrypoint, not part of final inference. It does not
train a predictor and it never uses test labels or Attachment 3.
"""
import argparse
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
sys.dont_write_bytecode = True

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

ROOT = Path(__file__).resolve().parents[1]
OLD = (ROOT / '../Q2').resolve()
sys.path.insert(0, str(OLD / 'scripts'))

import numpy as np
import torch
from transformers import BertModel
import input_contract as contract
import run_baseline as base

BASE_RUN = Path(os.environ.get('Q2_CACHE_DIR',
                OLD / 'outputs/baseline/20260925T030124586603Z')).resolve()
SOURCE = Path(os.environ.get('Q2_ALIGNED_50',
              ROOT / '../../题目/E题数据/附件2-数据集特征文件/aligned_50.pkl')).resolve()
BERT = Path(os.environ.get('Q2_BERT_DIR',
            Path(os.environ.get('MODELING_WEIGHTS', ROOT.parent.parent / 'weights')) / 'bert')).resolve()


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    cfg = json.loads((OLD / 'configs/baseline.json').read_text())
    cfg['cache_from'] = None
    expected = json.loads((ROOT / 'submission_config.json').read_text())
    if not SOURCE.exists() or not BERT.is_dir():
        raise FileNotFoundError('Place official Attachment 2 and fixed BERT in the documented sibling paths')
    hashes = {name: contract.digest(BERT / name) for name in expected['bert_files_sha256']
              if (BERT / name).is_file()}
    if hashes != expected['bert_files_sha256']:
        raise ValueError('BERT files do not match frozen hashes')
    freeze = json.loads((ROOT / 'docs/final_freeze.json').read_text())
    if contract.digest(SOURCE) != freeze['checkpoint_entries'][0]['source_sha256']:
        raise ValueError('Attachment 2 aligned_50 hash differs from frozen input')
    if args.check_only:
        print(json.dumps({'resources_verified': True, 'cache_destination': str(BASE_RUN),
                          'test_or_attachment3_used': False}, ensure_ascii=False))
        return
    if BASE_RUN.exists():
        raise FileExistsError(f'Refusing to overwrite existing cache: {BASE_RUN}')
    BASE_RUN.mkdir(parents=True)
    torch.set_num_threads(cfg['threads'])
    torch.use_deterministic_algorithms(True)
    snapshot = BASE_RUN / 'code_snapshot'
    snapshot.mkdir()
    for file in (Path(__file__), OLD / 'scripts/run_baseline.py',
                 OLD / 'scripts/input_contract.py', OLD / 'configs/baseline.json'):
        shutil.copy2(file, snapshot / file.name)
    (BASE_RUN / 'dependencies.freeze.txt').write_bytes(
        subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
    save(BASE_RUN / 'config.json', cfg)
    save(BASE_RUN / 'provenance.json', {'input_sha256': contract.digest(SOURCE),
                                       'bert_files': hashes, 'test_used': False,
                                       'attachment3_used': False,
                                       'code_sha256': {file.name: contract.digest(file)
                                                       for file in snapshot.iterdir()}})
    with SOURCE.open('rb') as stream:
        raw = pickle.load(stream)  # Trusted competition file after SHA256 check.
    batches = {split: raw[split] for split in ('train', 'valid')}
    del raw
    _, _, _, content = contract.validated_text_bert(batches['train']['text_bert'], 'train')
    stats = {}
    for name in ('audio', 'vision'):
        values = np.asarray(batches['train'][name])[content]
        mean, std = values.mean(0), values.std(0)
        std[std < 1e-6] = 1
        stats[name] = (mean, std)
    np.savez(BASE_RUN / 'normalization.npz', **{
        name + '_' + key: value for name, pair in stats.items()
        for key, value in zip(('mean', 'std'), pair)})
    bert = BertModel.from_pretrained(BERT, local_files_only=True,
                                     attn_implementation='eager').to(cfg['device']).eval()
    for parameter in bert.parameters():
        parameter.requires_grad_(False)
    train = base.Inputs(batches['train'], 'train', stats, BASE_RUN, cfg, bert)
    valid = base.Inputs(batches['valid'], 'valid', stats, BASE_RUN, cfg, bert)
    if set(train.ids) & set(valid.ids):
        raise ValueError('Train/valid IDs overlap')
    save(BASE_RUN / 'status.json', {'stage': 'cache_complete', 'test_used': False,
                                    'attachment3_used': False})
    print(BASE_RUN)


if __name__ == '__main__':
    main()
