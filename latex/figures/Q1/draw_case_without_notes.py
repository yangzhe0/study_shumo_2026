"""Render the retained paper case layout directly from Q1 observations."""
from pathlib import Path
from types import SimpleNamespace
import hashlib, json, math, subprocess
import numpy as np
import soundfile as sf
import matplotlib as mpl
from matplotlib import font_manager
import argparse, sys, types
parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args()
OUT=Path(args.output);OUT.mkdir(parents=True,exist_ok=True);QA=OUT/'qa';QA.mkdir(exist_ok=True)
PROJECT=Path(__file__).resolve().parents[3]
layout_path=PROJECT/'Q1/authoring/picture/src/paper_figure.py'
layout=layout_path.read_text()
# Rasterize hatch fills so internal PDF QA respects their clip rectangles.
layout=layout.replace('hatch="////", linewidth=.25)', 'hatch="////", linewidth=.25, rasterized=True)')
# Keep untimed-word labels readable on missing-data hatching.
layout=layout.replace('ha="center", va="top", fontsize=8.5)', 'ha="center", va="top", fontsize=8.5, bbox=None if word["valid_time"] else dict(facecolor=COLORS["missing"],edgecolor="none",pad=.8))')
layout=layout.replace('    rows.append(("note", len(note_lines) * .16 + .08))', '')
start=layout.index('    ax = composer.row(rows[-1][1])')
end=layout.index('    fig.canvas.draw()',start)
layout=layout[:start]+layout[end:]
module=types.ModuleType('paper_case_layout');sys.modules[module.__name__]=module
exec(compile(layout,str(layout_path),'exec'),module.__dict__)
FigureOptions,build_figure=module.FigureOptions,module.build_figure
sys.path.insert(0,str(PROJECT/'.agents/skills/nature-figure/scripts'))
from audit_panel_alignment import require_matplotlib_panel_alignment

BASE=PROJECT/'Q1/authoring/picture'
ROOT=BASE.parents[1]
font_manager.fontManager.addfont('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf')
mpl.rcParams.update({'font.family':['DejaVu Sans','Droid Sans Fallback'],'mathtext.fontset':'stix','font.size':8.5,
    'text.parse_math':False,'axes.unicode_minus':False,'pdf.fonttype':42,
    'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','path.simplify':False})

def read(path):return json.loads(path.read_text('utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

records=[]
for key,stem in [('sample_181201990630','04_normal_correspondence_paper'),('sample_841d2f0b2bb5','05_mismatch_case_paper')]:
    folder=ROOT/'results'/key
    meta=read(folder/'metadata.json');alignment=read(folder/'alignment.json')
    with np.load(folder/'features.npz') as data:z={k:data[k] for k in data.files}
    words=alignment['words']
    for i,word in enumerate(words):
        word['index']=i;word['valid_time']=word.get('alignment_valid') is True
    duration=meta['duration'];video=ROOT/meta['original']['video_path']
    def thumbnail(row):
        index=int(z['vision_sample_indices'][row])
        dest=OUT/'frames'/f'{key}_{index}_paper.jpg'
        dest.parent.mkdir(parents=True,exist_ok=True)
        subprocess.run(['ffmpeg','-v','error','-i',str(video),'-vf',f'select=eq(n\\,{index}),scale=320:-2','-fps_mode','vfr','-frames:v','1','-q:v','3','-y',str(dest)],check=True)
        return dest
    pcm,rate=sf.read(ROOT/'native'/key/'audio_16k.wav',dtype='float32',always_2d=True)
    pcm=pcm.mean(axis=1);last=min(len(pcm),int(math.floor(duration*rate)))
    edges=np.linspace(0,last,min(last,1800)+1,dtype=int)
    bins=[[int(a)/rate,int(b)/rate,float(pcm[a:b].min()),float(pcm[a:b].max())] for a,b in zip(edges[:-1],edges[1:])]
    frames=[dict(row=i,native_index=int(z['vision_sample_indices'][i]),time=float(t)/1e6) for i,t in enumerate(z['native_vision_time_us'])]
    sample=SimpleNamespace(duration=duration,z=z,words=words,times=z['time_index_us']/1e6,thumbnail=thumbnail)
    snapshot=dict(time_basis=alignment['time_basis'],frames=frames,waveform=dict(bins=bins))
    figure,bbox,presentation=build_figure(sample,snapshot,0,duration,FigureOptions('double',2400,600))
    dest=OUT/stem
    heatmaps=figure.axes[2:5]
    require_matplotlib_panel_alignment(figure,axes=heatmaps,panel_ids=['audio','vision','text'],column_groups=[['audio','vision','text']],json_out=QA/(stem+'.alignment.json'),strict=True)
    figure.savefig(dest.with_suffix('.png'),dpi=600,bbox_inches=bbox,pad_inches=0,facecolor='white')
    figure.savefig(QA/(stem+'.pdf'),bbox_inches=bbox,pad_inches=0,facecolor='white')
    figure.savefig(QA/(stem+'_preview.png'),dpi=150,bbox_inches=bbox,pad_inches=0,facecolor='white')
    figure.clear()
    record=dict(name=stem,sample_id=meta['sample_id'],sha256=sha(dest.with_suffix('.png')),presentation=presentation,
        source_files={p.relative_to(ROOT).as_posix():sha(p) for p in [video,ROOT/'native'/key/'audio_16k.wav',folder/'features.npz',folder/'alignment.json',folder/'metadata.json']},
        font='DejaVu Sans + Droid Sans Fallback',renderer_sha256=sha(Path(__file__)),layout_sha256=sha(layout_path))
    dest.with_suffix('.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),'utf-8')
    records.append(record)
(OUT/'paper_case_render_report.json').write_text(json.dumps(dict(figures=records),ensure_ascii=False,indent=2),'utf-8')
print('Rendered both paper case figures from Q1 source observations.')
