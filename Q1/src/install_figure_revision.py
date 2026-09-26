"""Generate and install Q1 figures using this project's source data and MS."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from platform_tools import configure_media_path

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def install(source, render=False):
    source=Path(source).resolve()
    configure_media_path()
    if render:
        for script in ['prepare_q1_sources.py','render_q1.py','prepare_q1_visual_assets.py','build_q1_browser_figures.py','render_browser.py','render_paper_cases.py']:
            subprocess.run([sys.executable,str(source/'src'/script)],check=True)
    report=json.loads((source/'render_report.json').read_text('utf-8'))
    inputs=json.loads((source/'source_data/q1/manifest.json').read_text('utf-8'))
    assert len(report['figures'])==11
    cases=json.loads((source/'paper_case_render_report.json').read_text('utf-8'))
    assert len(cases['figures'])==2
    for item in cases['figures']:
        for path,digest in item['source_files'].items():
            assert sha(ROOT/path)==digest,f'Stale case figure input: {path}'
    report['figures']+=cases['figures']
    for item in inputs['files']:
        assert sha(ROOT/item['path'])==item['sha256'],f'Stale figure input: {item["path"]}'
    for item in report['figures']:
        png=source/'final'/f'{item["name"]}.png'
        assert sha(png)==item['sha256'],f'Figure differs from render report: {png.name}'
    for item in report['figures']:
        png=source/'final'/f'{item["name"]}.png'
        for target in [ROOT/'paper/figures',ROOT/'paper/figures/Q1']:
            target.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(png,target/png.name)
    (ROOT/'paper/figure_build.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),'utf-8')
    print('Installed 13 freshly rendered figures, including both paper cases and selected HTML c1.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT/'authoring/picture')
    parser.add_argument('--render',action='store_true')
    args=parser.parse_args()
    install(args.source,args.render)
