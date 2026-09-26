"""PNG-only manuscript layout fixes, using frozen Q3 evidence without inference."""
from pathlib import Path
import argparse,os,sys,json,hashlib,re,types
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle,FancyArrowPatch
ROOT=Path(__file__).resolve().parents[3];Q=ROOT/'Q3'
parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args()
OUT=Path(args.output);OUT.mkdir(parents=True,exist_ok=True);QA=OUT/'qa';QA.mkdir(exist_ok=True)
font_manager.fontManager.addfont('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf')
FAMILY=['DejaVu Sans','Droid Sans Fallback']
plt.rcParams.update({'font.family':FAMILY,'font.sans-serif':FAMILY,'font.size':8,'axes.labelsize':8,'axes.titlesize':9,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7.5,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'dejavusans'})
sys.path.insert(0,str(ROOT/'.agents/skills/nature-figure/scripts'))
from audit_panel_alignment import require_matplotlib_panel_alignment
C=['#4C78A8','#C88B38','#599579'];F='#826AA6';INK='#343B43';GRAY='#89919A'
records=[]
def save(fig,name,**align):
 from matplotlib.text import Text
 for t in fig.findobj(Text):t.set_fontfamily(FAMILY)
 fig.canvas.draw();require_matplotlib_panel_alignment(fig,json_out=QA/(name+'.alignment.json'),strict=True,**align)
 fig.savefig(OUT/(name+'.png'),dpi=600,facecolor='white')
 # Vector is an internal geometry audit intermediate, never a manuscript asset.
 fig.savefig(QA/(name+'.pdf'),facecolor='white')
 fig.savefig(QA/(name+'_preview.png'),dpi=200,facecolor='white')
 records.append({'name':name,'sha256':hashlib.sha256((OUT/(name+'.png')).read_bytes()).hexdigest()});plt.close(fig)
def sheet(h):
 f,a=plt.subplots(figsize=(168/25.4,h/25.4));f.subplots_adjust(left=.015,right=.985,bottom=.035,top=.97);a.set(xlim=(0,20),ylim=(0,10));a.axis('off');return f,a
def txt(a,x,y,s,fs=8,c=INK):return a.text(x,y,s,ha='center',va='center',fontsize=fs,color=c,linespacing=1.5)
def box(a,x,y,w,h,s,c=F,fs=8):
 a.add_patch(Rectangle((x-w/2,y-h/2),w,h,edgecolor=c,facecolor='#FAFAFC',lw=.7));return txt(a,x,y,s,fs)
def arrow(a,pts,c=GRAY,dashed=False):
 if len(pts)>2:a.plot(*zip(*pts[:-1]),color=c,lw=.8,ls='--' if dashed else '-')
 a.add_patch(FancyArrowPatch(pts[-2],pts[-1],arrowstyle='-|>',mutation_scale=8,color=c,lw=.8,linestyle='--' if dashed else '-'))
def overview():
 f,a=sheet(77);xs=[2,6,10,14,18]
 contents=['冻结 M3\n\n分类 + 回归','模态删除\n+\n精确 Shapley','滑窗遮挡\n+\n积分梯度 IG','条件充分性\n与\n随机窗口对照','特征位置\n↓\n核对原始内容']
 for i,(x,title,body) in enumerate(zip(xs,['预测','模态解释','局部定位','可信性检验','原始证据'],contents)):
  txt(a,x,9.15,f'{i+1:02}  {title}',9,F);box(a,x,6.3,3.35,4.3,body,fs=8.5)
  if i<4:arrow(a,[(x+1.68,6.3),(x+2.32,6.3)])
 box(a,12.3,1.4,4.8,1.8,'文本词元\n原文字符',C[0],8.5)
 box(a,17.75,1.4,4.3,1.8,'目标短语\n音频片段 / PTS帧',C[2],8)
 arrow(a,[(18,4.15),(18,3.3),(12.3,3.3),(12.3,2.3)],C[0]);arrow(a,[(18,3.3),(17.75,2.3)],C[2])
 save(f,'q3_method_overview_v2')
def architecture():
 f,a=sheet(109)
 for x,t in [(3.1,'a  独立时序编码'),(10.2,'b  专家与路由'),(17.4,'c  双任务输出')]:txt(a,x,9.6,t,9)
 box(a,10.2,8.45,4.3,1.15,'Router  384 → 64 → 3\nReLU → Softmax',F,8)
 ys=[6.55,4.35,2.15]
 for idx,(y,col,dim,mod) in enumerate(zip(ys,C,[768,74,35],['T','A','V'])):
  txt(a,.65,y,mod,9,col)
  box(a,2.65,y,2.7,1.35,f'{dim} → 128\nBiGRU 64 × 2',col,7.5)
  arrow(a,[(4,y),(4.5,y)],col)
  box(a,5.45,y,1.8,1.35,'有效位置\n均值池化',col,7.5)
  txt(a,5.45,y-.93,'h'+mod,8,col)
  arrow(a,[(6.35,y),(8.25,y)],col)
  # Separate pre-expert tap feeds the router.
  tapx=6.6+.27*idx
  arrow(a,[(tapx,y),(tapx,8.45-.24*idx),(8.05,8.45-.24*idx)],col)
  box(a,9.65,y,2.8,1.35,f'Expert {mod}\n128 → 16 → 128',col,7.5)
  arrow(a,[(11.05,y),(11.6,y)],col);txt(a,12,y,'×',13,col)
  ctrlx=12.65+.24*idx
  arrow(a,[(12.35,8.6-.20*idx),(ctrlx,8.6-.20*idx),(ctrlx,y+.5),(12,y+.5),(12,y+.35)],F,True)
  txt(a,11.7,y+.7,'g'+mod,8,F)
  if idx==0:arrow(a,[(12.4,y),(14.15,y),(14.15,4.9)],col)
  elif idx==1:arrow(a,[(12.4,y),(13.525,y)],col)
  else:arrow(a,[(12.4,y),(14.15,y),(14.15,3.8)],col)
 box(a,14.15,4.35,1.25,1.1,'Σ',F,13)
 txt(a,14.5,7.2,'加权融合',8,F)
 for y,title,body in [(6.6,'分类头','128 → 3\nSoftmax'),(2.3,'回归头','128 → 1\n3 tanh(·)')]:
  box(a,17.7,y,3.5,1.95,title+'\n'+body,F,8)
  arrow(a,[(14.8,4.35),(15.35,4.35),(15.35,y),(15.95,y)],F)
 # Small line-style key is a legend, not a prose caption.
 a.plot([8.2,8.9],[.4,.4],color=GRAY,lw=.8);txt(a,9.65,.4,'特征',7.5)
 a.plot([11,11.7],[.4,.4],color=F,lw=.8,ls='--');txt(a,12.45,.4,'权重',7.5)
 save(f,'q3_m3_architecture_v2')
def tradeoff():
 source=Q/'paper/sections/q3.tex';s=source.read_text();rows=[]
 for n in ['M1','M2','M3','M4']:
  line=next(x for x in s.splitlines() if x.startswith(n+' ') and '&' in x);v=[float(re.search(r'\$([0-9.]+)',x)[1]) for x in line.split('&')[1:]];rows.append(v)
 assert rows==[[62.55,56.11,.6041,.6363],[62.36,55.95,.6080,.6364],[62.55,56.14,.6048,.6391],[62.55,57.95,.6512,.6032]]
 f,axs=plt.subplots(1,2,figsize=(168/25.4,90/25.4));f.subplots_adjust(left=.11,right=.97,bottom=.19,top=.83,wspace=.38)
 colors=['#697782','#9AA2A9',F,'#515A63'];markers=['o','s','D','^'];coords=[(.612,55.63),(.621,55.96),(.612,56.55),(.638,57.67)]
 for i,(v,c,m,pos) in enumerate(zip(rows,colors,markers,coords)):
  axs[0].scatter(v[2],v[1],s=28,marker=m,facecolors='white',edgecolors=c,zorder=3)
  axs[0].annotate('M'+str(i+1),xy=(v[2],v[1]),xytext=pos,fontsize=8,color=c,arrowprops={'arrowstyle':'-','lw':.65,'color':c},ha='left',va='center')
  axs[1].scatter(v[3],i,s=28,marker=m,facecolors='white',edgecolors=c,zorder=3)
  axs[1].annotate(f'{v[3]:.4f}',xy=(v[3],i),xytext=(0,11),textcoords='offset points',ha='center',fontsize=8,color=c)
 axs[0].set(xlim=(.598,.661),ylim=(55.3,58.4),xlabel='MAE',ylabel='Macro-F1 (%)');axs[0].set_xticks([.60,.62,.64,.66])
 axs[1].set(xlim=(.594,.649),ylim=(3.55,-.72),xlabel='Pearson');axs[1].set_yticks(range(4),['M1','M2','M3','M4']);axs[1].set_xticks([.60,.62,.64])
 for ax,title in zip(axs,['a  分类与回归指标','b  强度相关性']):ax.set_title(title,loc='left',pad=12);ax.grid(False)
 save(f,'model_tradeoff')
def other_plots():
 # Execute only the existing read-only renderer, intercepting output before save.
 os.environ['Q3_FIGURE_OUTPUT']=str(OUT);sys.path.insert(0,str(Q/'figure_sources/plots'));import style_config
 def updated_style():return None
 def capture(fig,path):
  name=Path(path).name
  if name=='representative_local_strips':
   for ax in fig.axes:
    for t in list(ax.texts):t.remove()
   save(fig,name)
  elif name=='validation_performance_triptych':
   for t in list(fig.axes[1].texts):t.remove()
   fig.set_layout_engine(None);fig.set_size_inches(168/25.4,80/25.4)
   for ax,x in zip(fig.axes,[.095,.410,.725]):
    ax.set_position([x,.32,.225,.4725]);ax.set_box_aspect(1)
    ax.title.set_fontsize(9)
   fig.axes[0].set_xticks(range(3),['负向','中性','正向'],rotation=0,ha='center')
   fig.axes[0].set_yticks(range(3),['负向','中性','正向'])
   fig.axes[2].legend(loc='upper center',bbox_to_anchor=(.5,-.24),fontsize=7.5)
   save(fig,name)
 style_config.apply_style=updated_style;style_config.export=capture
 p=Q/'figure_sources/plots/results_figures.py';exec(compile(p.read_text(),str(p),'exec'),{'__file__':str(p),'__name__':'layout_capture'})
overview();tradeoff();architecture();other_plots()
(OUT/'render_manifest.json').write_text(json.dumps({'figures':records,'caption_in_image':False,'new_model_execution':False},ensure_ascii=False,indent=2))
