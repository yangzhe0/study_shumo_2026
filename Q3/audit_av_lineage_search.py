"""Read source/docs only; never open dataset pickle or test result files."""
from pathlib import Path
import os,re,json,hashlib
ROOT=Path('/home/yz/数学建模比赛')
OUT=ROOT/'Q3/outputs_q3_final/av_lineage_audit'
OUT.mkdir(exist_ok=True)
skip={'.git','.venv','venv','node_modules','__pycache__','models','.cache','temp','backups'}
extensions={'.py','.ipynb','.md','.txt','.rst','.yaml','.yml','.sh','.m','.r'}
pattern=re.compile(r'aligned_50|unaligned|word.?align|word.?timestamp|segment.?bound|forced.?align|mmsdk|computational.sequence|feature.?extract|特征提取|对齐版本',re.I)
matches=[];inventory=[];excluded=[]
for directory,dirs,files in os.walk(ROOT):
    for name in list(dirs):
        if name in skip:
            excluded.append(str(Path(directory)/name));dirs.remove(name)
    for name in files:
        p=Path(directory)/name
        if p.suffix.lower() not in extensions:continue
        if 'test' in name.lower() and p.suffix.lower() not in {'.py','.ipynb'}:continue
        if p.stat().st_size>5_000_000:excluded.append(str(p));continue
        if OUT in p.parents:continue
        inventory.append(str(p))
        try:text=p.read_text(encoding='utf-8')
        except (UnicodeError,OSError):continue
        lines=text.splitlines()
        hits=[{'line':i+1,'text':line[:700]} for i,line in enumerate(lines) if pattern.search(line)]
        if hits:matches.append({'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'hits':hits})
(OUT/'search_evidence.json').write_text(json.dumps({'root':str(ROOT),'files_examined':len(inventory),'inventory':inventory,'excluded':excluded,'matches':matches},ensure_ascii=False,indent=2))
print(json.dumps({'files_examined':len(inventory),'matched_files':len(matches),'paths':[{'path':m['path'],'hits':len(m['hits'])} for m in matches]},ensure_ascii=False))
