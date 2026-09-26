"""Copy the current, immutable Q1 plotting inputs; never recompute experiments."""
from pathlib import Path
import hashlib
import json
import shutil
import stat

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]
OUT = BASE / 'source_data/q1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_bytes(src, dst):
    if dst.exists():
        dst.chmod(dst.stat().st_mode | stat.S_IWRITE)
    if dst.exists() and sha(src) == sha(dst):
        return
    shutil.copyfile(src, dst)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    files = ['results/statistics.json', 'results/automatic_diagnostics_100.csv',
             'results/summary_100.csv', 'evidence/asr_audit.json']
    for name in ['04_normal_correspondence', '05_mismatch_case']:
        files.append(f'results/{name}_source.json')
    for key in ['sample_181201990630', 'sample_841d2f0b2bb5']:
        files += [f'results/{key}/{name}' for name in
                  ['metadata.json', 'alignment.json', 'quality.json', 'features.npz']]
        files += [f'native/{key}/audio_16k.wav', f'data/raw/{key}.mp4']
    files += [f'experiments/text/{name}' for name in
              ['metrics.csv', 'token_cosines.csv', 'representation_changes.csv', 'summary.json']]
    files += [f'experiments/alignment/{name}' for name in
              ['shift_summary.csv', 'shift_words.csv', 'parameter_summary.csv', 'typical_curves.csv', 'protocol.json', 'shift_protocol.json']]
    files += [f'experiments/typical_window/{name}' for name in
              ['window_details.json', 'audio_observations.csv', 'vision_observations.csv', 'verification.json']]
    records = []
    for name in files:
        src, dst = ROOT / name, OUT / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        copy_bytes(src, dst)
        assert sha(src) == sha(dst), name
        records.append({'path': name, 'sha256': sha(src), 'bytes': src.stat().st_size})
    manifest = {'source_root': 'Q1', 'release': json.loads((ROOT/'config/delivery_revision.json').read_text('utf-8-sig')),
                'files': records, 'note': 'Exact byte copies of existing measured results and two original source videos.'}
    (OUT/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', 'utf-8')
    print(json.dumps({'files': len(records), 'bytes': sum(r['bytes'] for r in records)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
