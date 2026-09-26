"""Validate sample references as well as file bytes, using only the standard library."""
from pathlib import Path, PurePosixPath
import argparse
import csv
import hashlib
import json
import re

FIELDS = (
    'sample_id', 'key', 'source_path', 'source_sha256', 'feature_sha256',
    'native_feature_sha256', 'original_full_feature_sha256',
    'source_availability', 'current_source_path', 'feature_path',
    'native_feature_availability', 'native_feature_path',
)
LAYOUTS = {
    'project': ('results/source_manifest_100.csv', 'results/summary_100.csv', 'results'),
    'submission': ('data/source_manifest_100.csv', 'data/summary_100.csv', 'dataset/samples'),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text('utf-8-sig'))


def read_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        require(len(reader.fieldnames or []) == len(set(reader.fieldnames or [])),
                f'Duplicate CSV columns: {path}')
        require(all(None not in r and all(v is not None for v in r.values()) for r in rows),
                f'Malformed CSV rows: {path}')
        return rows


def order_sha(ids):
    return hashlib.sha256(json.dumps(ids, ensure_ascii=True, separators=(',', ':')).encode()).hexdigest()


def local_file(root, relative):
    require(bool(relative) and '\\' not in relative and ':' not in relative,
            f'Expected a portable relative path: {relative}')
    path = PurePosixPath(relative)
    require(not path.is_absolute() and '..' not in path.parts,
            f'Out-of-package path: {relative}')
    resolved = (root / relative).resolve()
    require(resolved.is_relative_to(root), f'Out-of-package path: {relative}')
    require(resolved.is_file(), f'Missing referenced file: {relative}')
    return resolved


def verify(root, layout='project'):
    root = Path(root).resolve()
    require(layout in LAYOUTS, f'Unknown layout: {layout}')
    manifest_path, summary_path, sample_dir = LAYOUTS[layout]
    rows = read_rows(local_file(root, manifest_path))
    summary = read_rows(local_file(root, summary_path))
    revision = read_json(local_file(root, 'config/delivery_revision.json'))
    schema = read_json(local_file(root, 'config/source_manifest_schema.json'))
    require(revision['artifact_kind'] == layout, 'Delivery layout differs from verifier layout')
    require(schema['schema_version'] == 'q1-source-manifest/2.0', 'Unknown source-manifest schema')
    require(set(schema['fields']) == set(FIELDS), 'Source-manifest schema fields differ')
    require(len(rows) == len(summary) == revision['sample_count'] == 100,
            'Expected exactly 100 source and summary rows')
    require(all(set(r) == set(FIELDS) for r in rows), 'Source-manifest columns differ from schema')
    ids = [r['sample_id'] for r in rows]
    keys = [r['key'] for r in rows]
    require(len(set(ids)) == len(set(keys)) == 100, 'Duplicate sample_id or key in source manifest')
    require(ids == [r['sample_id'] for r in summary] and keys == [r['key'] for r in summary],
            'Source-manifest sample identity or order differs from summary')
    require(order_sha(ids) == revision['sample_order_sha256'], 'Sample order differs from delivery lock')
    require(set(keys) == {p.parent.name for p in (root / sample_dir).glob('*/features.npz')},
            'Missing or extra per-sample features')
    inventory = None
    if layout == 'project':
        inventory = read_rows(local_file(root, 'data/inventory_100.csv'))
        require([r['sample_id'] for r in inventory] == ids, 'Inventory sample order differs')
        require(set(keys) == {p.parent.name for p in (root / 'native').glob('*/features.npz')},
                'Missing or extra native features')
    for i, row in enumerate(rows):
        key, sid = row['key'], row['sample_id']
        require(bool(re.fullmatch(r'[A-Za-z0-9_-]+', key)), f'Unsafe sample key: {key}')
        require(row['feature_path'] == f'{sample_dir}/{key}/features.npz', f'{sid}: wrong feature_path')
        feature = local_file(root, row['feature_path'])
        meta = read_json(local_file(root, f'{sample_dir}/{key}/metadata.json'))
        require(meta['sample_id'] == sid and meta['key'] == key, f'{sid}: metadata identity differs')
        require(meta['original']['sample_id'] == sid, f'{sid}: original identity differs')
        for field, metadata_field in [('feature_sha256', 'feature_sha256'),
                                      ('source_sha256', 'source_sha256'),
                                      ('native_feature_sha256', 'v1_feature_sha256'),
                                      ('original_full_feature_sha256', 'original_full_feature_sha256')]:
            require(bool(re.fullmatch(r'[a-f0-9]{64}', row[field])), f'{sid}: invalid {field}')
            require(row[field] == meta[metadata_field], f'{sid}: {field} differs from metadata')
        require(sha(feature) == row['feature_sha256'], f'{sid}: feature_sha256 differs from file')
        require(row['source_sha256'] == meta['original']['sha256'], f'{sid}: original source hash differs')
        require(bool(row['source_path']), f'{sid}: missing historical source path')
        if layout == 'project':
            require(row['source_availability'] == row['native_feature_availability'] == 'bundled',
                    f'{sid}: project inputs cannot be downgraded to external')
            require(row['current_source_path'] == inventory[i]['video_path'] == meta['original']['video_path'],
                    f'{sid}: current_source_path differs from inventory or metadata')
            require(sha(local_file(root, row['current_source_path'])) == row['source_sha256'],
                    f'{sid}: source_sha256 differs from file')
            require(row['native_feature_path'] == meta['v1_feature_path'] == f'native/{key}/features.npz',
                    f'{sid}: native_feature_path differs')
            require(sha(local_file(root, row['native_feature_path'])) == row['native_feature_sha256'],
                    f'{sid}: native_feature_sha256 differs from file')
        else:
            require(row['source_availability'] == 'external_official_input' and not row['current_source_path'],
                    f'{sid}: submission must explicitly declare external official media')
            require(row['native_feature_availability'] == 'external_native_cache' and not row['native_feature_path'],
                    f'{sid}: submission must explicitly declare external native features')
    asr_path = local_file(root, 'evidence/asr_audit.json')
    require(sha(asr_path) == revision['asr_sha256'], 'ASR bytes differ from delivery lock')
    asr = read_json(asr_path)
    content_hash = hashlib.sha256(json.dumps(asr, ensure_ascii=True, sort_keys=True,
                                            separators=(',', ':')).encode()).hexdigest()
    require(content_hash == revision['asr_json_sha256'], 'ASR records differ from delivery lock')
    asr_ids = [r['sample_id'] for r in asr['samples']]
    require(len(asr_ids) == len(set(asr_ids)) == 100 and set(asr_ids) == set(ids),
            'ASR sample coverage differs')
    return dict(status='passed', layout=layout, delivery_revision=revision['delivery_revision'],
                experiment_release=revision['experiment_release'], sample_count=100,
                sample_identity_and_order='passed', feature_manifest_metadata_files='passed_100',
                historical_full_hashes='matched_metadata_100_not_rehashed_original_archives',
                source_files=('verified_100' if layout == 'project' else 'external_not_byte_verified'),
                native_files=('verified_100' if layout == 'project' else 'external_not_byte_verified'),
                asr_hash_and_sample_coverage='passed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--layout', choices=LAYOUTS, default='project')
    args = parser.parse_args()
    print(json.dumps(verify(args.root, args.layout), ensure_ascii=True, indent=2))


if __name__ == '__main__':
    main()
