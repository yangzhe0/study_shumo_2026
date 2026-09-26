"""Portable A3 inference from the Q2 submission subpackage; no labels or fitting."""
import argparse
import json
import os
from pathlib import Path
import sys
sys.dont_write_bytecode = True

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

ROOT = Path(__file__).resolve().parents[1]
OLD = (ROOT / '../Q2').resolve()
sys.path.insert(0, str(OLD / 'scripts'))
sys.path.insert(0, str(OLD / 'src'))

import numpy as np
import torch
from transformers import BertModel

from input_contract import digest
from final_inference import load_attachment3, prepare, predict, csv_predictions
from run_local_fusion import LocalFusion


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--attachment3-aligned-dir', type=Path, required=True)
    parser.add_argument('--bert-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    freeze = json.loads((ROOT / 'docs/final_freeze.json').read_text())
    require(freeze['model'] == 'local_fusion_full_three_seed_ensemble', 'Unexpected frozen model')
    cfg = json.loads((ROOT / 'submission_config.json').read_text())
    manifest = json.loads((ROOT / 'attachment3_input_hashes.json').read_text())
    require(len(manifest) == 30, 'Expected 30 input hashes')
    files = sorted(args.attachment3_aligned_dir.resolve().glob('附件3_[0-9][0-9].pkl'))
    require(len(files) == 30, 'Expected 30 Attachment 3 files')
    require([file.stem for file in files] == [f'附件3_{i:02}' for i in range(1, 31)],
            'Attachment 3 IDs are not complete and ordered')
    bert_dir = args.bert_dir.resolve()
    require(all((bert_dir / name).is_file() and digest(bert_dir / name) == expected
                for name, expected in cfg['bert_files_sha256'].items()),
            'BERT files differ from frozen input')
    for entry in freeze['checkpoint_entries']:
        require(digest(ROOT / entry['checkpoint']) == entry['checkpoint_sha256'],
                f"Checkpoint hash mismatch for seed {entry['seed']}")
    stats_file = ROOT / freeze['checkpoint_entries'][0]['run'] / 'normalization.npz'
    require(digest(stats_file) == freeze['checkpoint_entries'][0]['normalization_sha256'],
            'Train normalization hash mismatch')
    stats = np.load(stats_file)
    torch.set_num_threads(cfg['threads'])
    torch.use_deterministic_algorithms(True)
    device = cfg['device'] if cfg['device'] != 'cuda' or torch.cuda.is_available() else 'cpu'
    bert = BertModel.from_pretrained(bert_dir, local_files_only=True,
                                     attn_implementation='eager').to(device).eval()
    for parameter in bert.parameters():
        parameter.requires_grad_(False)
    models = []
    for entry in freeze['checkpoint_entries']:
        checkpoint = torch.load(ROOT / entry['checkpoint'], weights_only=True, map_location='cpu')
        require(checkpoint['variant'] == 'full' and checkpoint['seed'] == entry['seed'],
                'Checkpoint model/seed mismatch')
        require(checkpoint['epoch'] == entry['selected_epoch'], 'Checkpoint epoch mismatch')
        model = LocalFusion('full', use_cross=True, use_gate=True).to(device).eval()
        model.load_state_dict(checkpoint['model'], strict=True)
        models.append(model)
    ids, a3 = load_attachment3(files, manifest)
    require(ids == [f'附件3_{i:02}' for i in range(1, 31)], 'Unexpected Attachment 3 IDs')
    prepared = prepare(a3, stats, bert, device, cfg['bert_batch'], attachment3=True)
    probabilities, strengths, _ = predict(models, prepared, device, cfg['eval_batch'])
    require(np.isfinite(probabilities).all() and np.isfinite(strengths).all(),
            'Nonfinite predictions')
    require(np.allclose(probabilities.sum(-1), 1, atol=1e-6),
            'Class probabilities do not sum to one')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    csv_predictions(args.output, ids, probabilities, strengths)
    print(json.dumps({'output': str(args.output), 'sha256': digest(args.output),
                      'n': len(ids)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
