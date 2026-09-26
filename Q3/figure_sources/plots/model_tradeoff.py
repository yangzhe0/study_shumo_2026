from pathlib import Path
import os
OUTPUT=Path(os.environ['Q3_FIGURE_OUTPUT'])
import re,json,hashlib
import numpy as np
import matplotlib.pyplot as plt
from style_config import apply_style,export,MODEL,MARKERS,WIDTH_CM
ROOT=Path(__file__).resolve().parents[2];apply_style()
src=ROOT/'paper/sections/q3.tex';s=src.read_text(encoding='utf-8')
rows=[]
for name in ['M1','M2','M3','M4']:
 line=next(x for x in s.splitlines() if x.startswith(name+' ') and '&' in x)
 values=[float(re.search(r'\$([0-9.]+)',x)[1]) for x in line.split('&')[1:]]
 rows.append({'model':name,**dict(zip(['accuracy','macro_f1','mae','pearson'],values))})
assert [list(r.values())[1:] for r in rows]==[[62.55,56.11,.6041,.6363],[62.36,55.95,.6080,.6364],[62.55,56.14,.6048,.6391],[62.55,57.95,.6512,.6032]]
fig,(a,b)=plt.subplots(1,2,figsize=(WIDTH_CM/2.54,8.2/2.54),gridspec_kw={'width_ratios':[1.3,1]},layout='constrained')
offsets={'M1':(9,-33),'M2':(30,10),'M3':(32,37),'M4':(-13,-35)}
for r in rows:
 n=r['model'];c=MODEL[n]
 a.scatter(r['mae'],r['macro_f1'],s=55 if n=='M3' else 35,marker=MARKERS[n],facecolor='white',edgecolor=c,linewidth=1.8 if n=='M3' else 1.1,zorder=4)
 a.annotate(f"{n}\n({r['mae']:.4f}, {r['macro_f1']:.2f}%)",(r['mae'],r['macro_f1']),xytext=offsets[n],textcoords='offset points',ha='right' if n=='M4' else 'left',va='center',fontsize=8,color=c,arrowprops={'arrowstyle':'-','color':c,'lw':.65})
 i=int(n[1])-1
 b.scatter(r['pearson'],i,s=60 if n=='M3' else 35,marker=MARKERS[n],facecolor='white',edgecolor=c,linewidth=1.8 if n=='M3' else 1.1,zorder=4)
 b.annotate(f"{r['pearson']:.4f}",(r['pearson'],i),xytext=(0,12),textcoords='offset points',ha='center',color=c,fontsize=9)
a.set(xlim=(.598,.661),ylim=(55.35,58.4),xlabel='MAE（越低越好）',ylabel='Macro-F1 / %（越高越好）')
a.set_xticks([.60,.62,.64,.66]);a.grid(alpha=.7);a.set_title('(a) 分类—回归性能权衡',loc='left',pad=12)
b.set(xlim=(.595,.648),ylim=(3.55,-.65),xlabel='Pearson（越高越好）');b.set_yticks(range(4),['M1','M2','M3','M4']);b.set_xticks([.60,.62,.64]);b.grid(axis='x',alpha=.7);b.set_title('(b) 强度相关性',loc='left',pad=12)
export(fig,OUTPUT/'figures/model_tradeoff');plt.close(fig)
out=OUTPUT/'source_data/model_tradeoff';out.mkdir(parents=True,exist_ok=True)
(out/'data_audit.json').write_text(json.dumps({'source':str(src),'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'stage':'candidate structures; three-seed means; ordinary CE; not final alpha=.75 M3','rows':rows,'rounding':'exact displayed table means','training':False,'predictions_recomputed':False},ensure_ascii=False,indent=2))
