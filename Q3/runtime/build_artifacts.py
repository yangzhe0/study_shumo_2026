"""Build Q3 figures and paper into a new directory without replacing author files."""
from pathlib import Path
import hashlib,json,os,re,shutil,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def figures(out):
    out=Path(out);(out/'figures').mkdir(parents=True,exist_ok=True)
    before={str(p.relative_to(ROOT)):sha(p) for folder in ['paper','outputs_q3_final','outputs_alpha_search','figure_sources'] for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    env=dict(os.environ,Q3_FIGURE_OUTPUT=str(out),MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1')
    scripts=['picture/restyle_paper_figures.py','plots/results_figures.py','plots/distribution_figures.py','picture/add_method_figures.py']
    for script in scripts:
        with (out/(Path(script).stem+'.log')).open('w') as log:
            subprocess.run([sys.executable,'-B',str(ROOT/'figure_sources'/script)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    paper_refs=re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{figures/([^}]+)\}',(ROOT/'paper/sections/q3.tex').read_text('utf-8'))
    # The historical Q3 TeX source names the original vector assets.  The
    # regenerated delivery is intentionally raster-only, so resolve those
    # references to the same basename with a PNG suffix for the build check.
    used=[str(Path(name).with_suffix('.png')) for name in paper_refs]
    assert len(used)==12 and all((out/'figures'/name).is_file() for name in used)
    assert all(sha(ROOT/p)==digest for p,digest in before.items())
    report={'status':'passed','paper_figures':paper_refs,'raster_figures':used,'all_12_regenerated':True,'frozen_sources_unchanged':True,
            'source_sha256':before,'output_sha256':{p.name:sha(p) for p in (out/'figures').iterdir() if p.is_file()},
            'scope':'New render in Noto Sans CJK SC/STIX, not byte-identical to historical image files; no model or attribution recomputation.'}
    (out/'figure_build.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),'utf-8')
    return {k:v for k,v in report.items() if k not in ['source_sha256','output_sha256']}
def paper(out):
    out=Path(out);source=ROOT/'paper'
    before={str(p.relative_to(source)):sha(p) for p in source.rglob('*') if p.is_file()}
    shutil.copytree(source,out,dirs_exist_ok=True)
    for i in range(3):
        proc=subprocess.run(['xelatex','-interaction=nonstopmode','-halt-on-error','main.tex'],cwd=out,capture_output=True)
        (out/f'compile_{i+1}.log').write_bytes(proc.stdout+proc.stderr)
        if proc.returncode:raise RuntimeError(proc.stdout.decode('utf-8','replace')[-2000:])
    log=(out/'main.log').read_text('utf-8','replace')
    assert not re.search(r'(Citation|Reference).*undefined|There were undefined references|Missing character:',log)
    assert all(sha(source/p)==h for p,h in before.items())
    report={'status':'passed','pdf':str(out/'main.pdf'),'original_paper_unchanged':True,'source_sha256':before,
            'overfull_boxes':log.count('Overfull'),'scope':'Original author TeX and original figures recompiled without scientific edits.'}
    (out/'paper_build.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),'utf-8')
    return {k:v for k,v in report.items() if k!='source_sha256'}
