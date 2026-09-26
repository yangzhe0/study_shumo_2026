"""Standalone Q1 entry point. All project paths are relative to this file."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'src'))


def execute(script, *args):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    subprocess.run([sys.executable, '-B', str(ROOT / 'src' / script), *map(str, args)],
                   cwd=ROOT, env=env, check=True)


def new_output(parser, supplied, default):
    target = supplied.resolve() if supplied else ROOT / default
    protected = ['data','native','results','evidence','models','src','paper','config','experiments','authoring','tools']
    if target == ROOT or any(target == ROOT/p or target.is_relative_to(ROOT/p) for p in protected):
        parser.error('Choose an independent output directory; retained inputs/results are protected.')
    return target


def verify_files():
    """Check payload bytes and the identities, paths and hashes referenced by CSV/JSON."""
    manifest = ROOT / 'MANIFEST.sha256'
    if not manifest.is_file():
        raise FileNotFoundError('MANIFEST.sha256 is missing')
    count = 0
    for line in manifest.read_text('utf-8').splitlines():
        digest, relative = line.split('  ', 1)
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError(f'Out-of-package path: {relative}')
        with path.open('rb') as f:
            actual = hashlib.file_digest(f, 'sha256').hexdigest()
        if actual != digest:
            raise ValueError(f'File changed: {relative}')
        count += 1
    print(json.dumps({'manifest': 'passed', 'files_verified': count}))
    from platform_tools import model_dir
    weights = model_dir('bert').parent
    weight_count = 0
    for line in (weights / 'MANIFEST.sha256').read_text('utf-8').splitlines():
        digest, relative = line.split('  ', 1)
        path = (weights / relative).resolve()
        if not path.is_relative_to(weights):
            raise ValueError(f'Out-of-weights path: {relative}')
        with path.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != digest:
                raise ValueError(f'Weight resource changed: {relative}')
        weight_count += 1
    print(json.dumps({'weights': 'passed', 'files_verified': weight_count}))
    from verify_source_manifest import verify
    print(json.dumps(verify(ROOT, 'project'), ensure_ascii=True, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['verify', 'reproduce', 'text-experiment',
        'figures', 'paper', 'native', 'audit-media', 'audit-vision', 'asr-new', 'typical-experiment',
        'alignment-experiment', 'alignment-report', 'full-reproduce', 'asr-replay'])
    parser.add_argument('--output', type=Path, help='Independent output directory; ASR commands take a JSON file')
    parser.add_argument('--limit', type=int, help='Native extraction sample count (default: all 100)')
    args = parser.parse_args()
    if args.output is not None and args.command in ['figures','paper','verify','text-experiment']:
        parser.error('--output is not supported by this command')
    if args.command == 'verify':
        verify_files()
    elif args.command == 'reproduce':
        target = args.output.resolve() if args.output else ROOT / 'reproduced'
        # Preserve final results, input data, and immutable evidence.
        if target == ROOT or any(target == ROOT/p or target.is_relative_to(ROOT/p)
                                for p in ['data', 'native', 'results', 'evidence', 'models', 'src', 'paper', 'config', 'experiments']):
            parser.error('Choose a new output directory, not a retained input/result directory.')
        execute('build_features.py', '--output-dir', target)
        from verify_reproduction import verify
        report = verify(target)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif args.command == 'text-experiment':
        execute('run_experiment.py')
        execute('verify_experiment.py')
        from verify_reproduction import verify_text
        print(json.dumps(verify_text(), ensure_ascii=False, indent=2))
    elif args.command == 'native':
        target = args.output.resolve() if args.output else ROOT / 'reproduced_native'
        if target == ROOT or any(target == ROOT/p or target.is_relative_to(ROOT/p)
                                for p in ['native', 'data', 'results', 'evidence', 'models', 'src', 'paper', 'config', 'experiments']):
            parser.error('Native extraction requires a new output directory.')
        extra = ['--output', target]
        if args.limit is not None: extra += ['--limit', args.limit]
        execute('run_native.py', *extra)
    elif args.command == 'figures':
        execute('install_figure_revision.py', '--render')
    elif args.command == 'full-reproduce':
        target = new_output(parser,args.output,'reproduced_full')
        if target.exists() and any(target.iterdir()):
            parser.error('A full raw rerun needs a new empty output directory.')
        target.mkdir(parents=True,exist_ok=True)
        execute('run_native.py','--output',target/'native')
        execute('media_audit.py','--output',target/'evidence/media_audit.json')
        execute('visual_quality.py','--native-dir',target/'native','--output-dir',target/'evidence')
        execute('replay_asr.py','--native-dir',target/'native','--output',target/'evidence/asr_audit.json')
        execute('build_features.py','--native-dir',target/'native','--input-dir',target/'evidence','--output-dir',target/'results')
        # An extraction success must not be reported as a reproduction success.
        try:
            execute('compare_full_reproduction.py',target/'results','--require-exact')
        except subprocess.CalledProcessError as exc:
            if exc.returncode != 2:
                raise
            print(f'Raw pipeline completed; retained baseline differs. See {target / "results/full_comparison.json"}', file=sys.stderr)
            raise SystemExit(2)
    elif args.command == 'asr-replay':
        extra=['--output',args.output] if args.output else []
        execute('replay_asr.py',*extra)
    elif args.command == 'alignment-experiment':
        target=new_output(parser,args.output,'reproduced_alignment')
        os.environ['Q1_ALIGNMENT_OUTPUT']=str(target)
        execute('alignment_experiment.py', 'parameters')
        execute('alignment_shift_experiment.py','--output',target)
        execute('alignment_experiment.py', 'shifts')
        execute('report_alignment_experiment.py')
        execute('verify_alignment_experiment.py')
    elif args.command == 'alignment-report':
        target=new_output(parser,args.output,'reproduced_alignment')
        os.environ['Q1_ALIGNMENT_OUTPUT']=str(target)
        execute('report_alignment_experiment.py')
        execute('verify_alignment_experiment.py')
    elif args.command == 'typical-experiment':
        target=new_output(parser,args.output,'reproduced_typical')
        execute('typical_window_experiment.py','--output',target)
    elif args.command == 'paper':
        execute('build_documents.py')
    else:
        extra=[]
        if args.output:extra=['--output-dir' if args.command=='audit-vision' else '--output',args.output]
        execute({'audit-media':'media_audit.py', 'audit-vision':'visual_quality.py',
                 'asr-new':'asr_audit.py'}[args.command],*extra)


if __name__ == '__main__':
    main()
