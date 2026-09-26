"""Render the manuscript's two existing case samples with the paper viewer layout.

Run from the complete workspace; no inference or feature processing is performed.
The distinct filenames keep school-figure installation from reverting these cases.
"""
from pathlib import Path
import hashlib
import json
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
VIEWER = ROOT.parent / 'q1_viewer'


def install():
    if not (VIEWER / 'v2_exporter.py').is_file():
        raise FileNotFoundError('Re-rendering requires the sibling q1_viewer source; paper compilation uses retained PNGs.')
    sys.path.insert(0, str(VIEWER))
    import v2_exporter
    from v2_data import get_sample
    records = []
    destination = ROOT / 'paper/figures'
    with tempfile.TemporaryDirectory(prefix='q1_paper_figures_') as temp:
        v2_exporter.EXPORTS = Path(temp)
        for label, sid, stem in [
            ('normal', '-UuX1xuaiiE$_$3', '04_normal_correspondence_paper'),
            ('mismatch', '-iRBcNs9oI8$_$6', '05_mismatch_case_paper'),
        ]:
            sample = get_sample(sid)
            result = v2_exporter.export_v2(sample, 0, sample.duration, layout='double', width_px=2400)
            files = []
            for item in result['files']:
                source = Path(temp) / item['name']
                target = destination / (stem + source.suffix)
                shutil.copyfile(source, target)
                files.append(dict(path=target.relative_to(ROOT).as_posix(),
                                  sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
            records.append(dict(label=label, sample_id=sid, range=result['range'],
                                presentation=result['presentation'], files=files))
    report = {'revision': 'viewer-paper-cases-20260925', 'figures': records,
              'source': 'same V2 arrays and candidate boundaries as the manuscript',
              'renderer': 'q1_viewer/paper_figure.py',
              'model_execution': False, 'source_arrays_modified': False}
    (ROOT / 'evidence/viewer_paper_figures.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('Installed two paper case figures (PNG, SVG, evidence JSON).')


if __name__ == '__main__':
    install()
