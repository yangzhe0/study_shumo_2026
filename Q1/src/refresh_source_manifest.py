"""Refresh delivery references from verified current files without changing features."""
from pathlib import Path
import argparse
import csv
from verify_source_manifest import FIELDS, LAYOUTS, read_rows, read_json, sha, require, verify


def refresh(root, layout='project'):
    root = Path(root).resolve()
    manifest, summary, sample_dir = LAYOUTS[layout]
    path = root / manifest
    old = read_rows(path)
    rows = read_rows(root / summary)
    require(len(old) == len(rows) == 100, 'Expected 100 rows before refresh')
    require([r['sample_id'] for r in old] == [r['sample_id'] for r in rows],
            'Refuse to repair a reordered or inconsistent source manifest')
    updated = []
    for previous, sample in zip(old, rows):
        key = sample['key']
        require(previous['key'] == key, f'{key}: source key changed')
        relative = f'{sample_dir}/{key}/features.npz'
        meta = read_json(root / sample_dir / key / 'metadata.json')
        actual = sha(root / relative)
        require(actual == meta['feature_sha256'], f'{key}: actual feature differs from metadata; stop')
        require(previous['feature_sha256'] in (actual, meta['original_full_feature_sha256']),
                f'{key}: old source hash is neither current nor known historical hash; stop')
        require(previous['source_sha256'] == meta['source_sha256'], f'{key}: source hash changed')
        require(previous['native_feature_sha256'] == meta['v1_feature_sha256'], f'{key}: native hash changed')
        row = {field: previous[field] for field in FIELDS[:6]}
        row.update(feature_sha256=actual, original_full_feature_sha256=meta['original_full_feature_sha256'],
                   source_availability='bundled' if layout == 'project' else 'external_official_input',
                   current_source_path=meta['original']['video_path'] if layout == 'project' else '',
                   feature_path=relative,
                   native_feature_availability='bundled' if layout == 'project' else 'external_native_cache',
                   native_feature_path=meta['v1_feature_path'] if layout == 'project' else '')
        updated.append(row)
    temporary = path.with_suffix('.csv.refreshing')
    try:
        with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(updated)
        before = path.read_bytes()
        temporary.replace(path)
        try:
            return verify(root, layout)
        except Exception:
            path.write_bytes(before)
            raise
    finally:
        if temporary.exists():
            temporary.unlink()


if __name__ == '__main__':
    import json
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--layout', choices=LAYOUTS, default='project')
    a = p.parse_args()
    print(json.dumps(refresh(a.root, a.layout), ensure_ascii=True, indent=2))
