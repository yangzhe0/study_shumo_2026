"""Accepted manuscript schematics; PNG delivery, internal PDF geometry QA."""
from pathlib import Path
import sys,json,hashlib,argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle,FancyArrowPatch,Circle,Arc
ROOT=Path(__file__).resolve().parents[3]
parser=argparse.ArgumentParser(description='Render the accepted overview PNG figures into an explicit output directory.')
parser.add_argument('--output',type=Path,required=True)
BASE=parser.parse_args().output.resolve()
OUT=BASE/'figures'; QA=BASE/'qa'; EVID=BASE/'evidence'
for folder in (OUT,QA,EVID):folder.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT/'.agents/skills/nature-figure/scripts'))
from audit_panel_alignment import require_matplotlib_panel_alignment
font_manager.fontManager.addfont('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf')
FONTS=['DejaVu Sans','Droid Sans Fallback']
plt.rcParams.update({'font.family':FONTS,'font.size':7.5,'pdf.fonttype':42,'axes.unicode_minus':False,'axes.linewidth':.6})
INK='#263849'; GREY='#6E7C86'; GRID='#D9E0E5'; BLUE='#3978A7'; ORANGE='#BC7929'; GREEN='#418873'; PURPLE='#78639C'; RED='#BA645B'
PALE={BLUE:'#EAF2F8',ORANGE:'#FCF2E4',GREEN:'#E8F3EE',PURPLE:'#F0EBF5',RED:'#FAEAE6',GREY:'#F2F4F5'}
Z=np.load(ROOT/'Q1/results/sample_181201990630/features.npz')
WORDS=json.loads((ROOT/'Q1/results/sample_181201990630/alignment.json').read_text())['words']
S=next(s for s in json.loads((ROOT/'Q3/figure_sources/data/site_data.json').read_text())['samples'] if s['id']=='16')

def text(ax,x,y,s,sz=7.5,c=INK,ha='left',weight='normal',va='center'):
 return ax.text(x,y,s,fontsize=sz,color=c,ha=ha,va=va,weight=weight,linespacing=1.35,zorder=6)
def box(ax,x,y,w,h,c=GRID,fill='white',lw=.7,hatch=None):
 p=Rectangle((x,y),w,h,ec=c,fc=fill,lw=lw,zorder=2);ax.add_patch(p)
 if hatch:
  line(ax,[x+.3,x+w-.3],[y+.3,y+h-.3],c,.45)
  line(ax,[x+.3,x+w-.3],[y+h-.3,y+.3],c,.45)
 return p
def line(ax,x,y,c=GREY,lw=.7,ls='-'):ax.plot(x,y,color=c,lw=lw,ls=ls,zorder=3)
def arrow(ax,x1,y1,x2,y2,c=GREY,ls='-',rad=0):
 ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=8,lw=.75,color=c,linestyle=ls,connectionstyle=f'arc3,rad={rad}',zorder=4))
def node(ax,x,y,label,c=PURPLE,r=3.4):
 ax.add_patch(Circle((x,y),r,fc=PALE[c],ec=c,lw=.8,zorder=4));text(ax,x,y,label,7,c,'center')
def band(ax,letter,title,right=''):
 text(ax,2,60,letter,9.5,INK,weight='bold');text(ax,8,60,title,9.5,INK,weight='bold')
 if right:text(ax,178,60,right,7,GREY,'right')
 line(ax,[2,178],[56.5,56.5],GRID)
def heading(ax,x,s):text(ax,x,52,s,8,INK,weight='bold')
def cells(ax,x,y,n,c,missing=(),unknown=(),pad=(),w=2.8,h=3.4,gap=.6):
 for i in range(n):
  xx=x+i*(w+gap);fc=PALE[c];ec=c;hatch=None
  if i in missing:fc=PALE[RED];ec=RED
  if i in pad:fc=PALE[GREY];ec=GRID;hatch='///'
  box(ax,xx,y,w,h,ec,fc,.65,hatch)
  if i in unknown:text(ax,xx+w/2,y+h/2,'?',6.5,PURPLE,'center')
  if i in missing:line(ax,[xx+.5,xx+w-.5],[y+.6,y+h-.6],RED,.55)
def setup(n,height=198):
 fig,axs=plt.subplots(n,1,figsize=(180/25.4,height/25.4),dpi=160,squeeze=False)
 fig.subplots_adjust(left=0,right=1,top=1,bottom=0,hspace=.025)
 for ax in axs.flat:ax.set(xlim=(0,180),ylim=(0,64));ax.axis('off')
 return fig,list(axs.flat)
def save(fig,axs,name):
 for tx in fig.findobj(plt.Text):tx.set_fontfamily(FONTS)
 require_matplotlib_panel_alignment(fig,axes=axs,json_out=QA/(name+'.alignment.json'))
 fig.savefig(OUT/(name+'.png'),dpi=600,facecolor='white')
 fig.savefig(QA/(name+'.pdf'),facecolor='white')
 fig.savefig(QA/(name+'_preview.png'),dpi=170,facecolor='white')
 plt.close(fig)

def overview():
 fig,axs=setup(3)
 a,b,c=axs
 band(a,'a','问题一 · 从异步观测到可追溯时间窗','附件1 · 100条')
 heading(a,3,'原词编码与时间定位');heading(a,62,'按物理时间分配');heading(a,128,'独立有效性与来源')
 # Original words have their own index axis, not a fabricated time coordinate.
 for x,w,ww in [(3,'My',8),(12,'goal',11),(24,'is',7),(32,'to',7),(40,'…',7)]:
  box(a,x,42,ww,5,BLUE,PALE[BLUE]);text(a,x+ww/2,44.5,w,7.2,BLUE,'center')
 arrow(a,26,41,26,37,BLUE);text(a,26,34.5,'BERT 原词表示',7.8,BLUE,'center')
 # Separate timestamp path from audio, with explicit gate and rejected word.
 text(a,3,26,'语音 → ASR 候选时间',7.4,ORANGE)
 arrow(a,26,23.5,26,20.5,ORANGE)
 text(a,26,17.5,'顺序匹配 / 质量门控',7.4,ORANGE,'center')
 text(a,3,9,'My',7.4,RED);text(a,12,9,'保留原词；时间无效',7.1,GREY)
 arrow(a,47,34.5,61,44,BLUE);arrow(a,47,17.5,61,40,ORANGE)
 # Exact zoom of real accepted intervals and native observations.
 X=lambda time:65+(time-.5)*52
 for v in [.5,1,1.5]:
  line(a,[X(v),X(v)],[19,46],GRID,.65,'--');text(a,X(v),16,f'{v:.1f}',7,GREY,'center')
 text(a,117,11.5,'时间 / s',7,GREY,'right');text(a,65,11.5,'A/V 窗内有效均值',6.8,GREY)
 for word in WORDS[1:4]:
  st=max(.5,word['start_sec']);en=min(1.5,word['end_sec'])
  box(a,X(st),40,X(en)-X(st),5,BLUE,PALE[BLUE]);text(a,(X(st)+X(en))/2,42.5,word['word'],7.2,BLUE,'center')
 for key,mask,y,col,lab in [('native_audio_time_us','native_audio_speech_mask',33,ORANGE,'A'),('native_vision_time_us','native_vision_valid',25,GREEN,'V')]:
  tm=Z[key]/1e6;sel=(tm>=.5)&(tm<1.5)&Z[mask].astype(bool)
  a.scatter(X(tm[sel]),np.full(sel.sum(),y),s=5 if lab=='A' else 9,c=col,marker='|' if lab=='A' else '.',zorder=4)
  text(a,61,y,lab,7,col,'right')
 # Exact split of word is across the 1 s boundary.
 line(a,[X(.84),X(1)],[38,38],BLUE,1.3);line(a,[X(1),X(1.28)],[38,38],BLUE,1.3)
 text(a,(X(.84)+X(1))/2,35.8,'.16',6.4,BLUE,'center');text(a,(X(1)+X(1.28))/2,35.8,'.28',6.4,BLUE,'center')
 text(a,65,6,'[0.5, 1.0):  5/9 h(goal) + 4/9 h(is)',7,BLUE)
 arrow(a,119,30,126,30,PURPLE)
 text(a,135,44.8,'9个真实窗',7.1,INK);text(a,168,44.8,'填充',7.1,GREY,'center')
 for r,(lab,key,col) in enumerate([('T','text_mask',BLUE),('A','audio_mask',ORANGE),('V','vision_mask',GREEN),('时间','time_mask',PURPLE)]):
  y=36-r*5.5;text(a,129,y+1.7,lab,7,col,'right')
  for i,v in enumerate(Z[key]):box(a,132+i*3.1,y,2.5,3.4,col if v else GRID,PALE[col] if v else 'white')
  for i in range(3):box(a,163+i*3.1,y,2.5,3.4,GRID,PALE[GREY],hatch='///')
 line(a,[161,161],[18,42],GREY,.6,':')
 text(a,132,12,'特征矩阵 + 时间区间',7.3,PURPLE)
 text(a,132,6,'词 / 音频帧 / 视频PTS索引',6.9,GREY)
 # Q2 schematic explicitly marked as cropped position example.
 band(b,'b','问题二 · 缺口中的信息从哪里来','附件2 / 3 · 独立 LocalFusion')
 heading(b,3,'输入状态（局部示意）');heading(b,64,'邻域 + 同位置交互');heading(b,130,'池化、门控与双输出')
 for r,(lab,col) in enumerate([('T',BLUE),('A',ORANGE),('V',GREEN)]):
  y=39-r*7;text(b,3,y+1.7,lab,7.5,col)
  cells(b,9,y,12,col,missing=[4,5,6] if r==0 else [],unknown=[8] if r==1 else [],pad=[11],w=2.6,gap=.8)
 text(b,9,46,'…  对齐位置 t  …',7,GREY)
 text(b,9,20,'共50个位置；内容≤48',7,GREY)
 cells(b,4,10,1,BLUE,w=3);text(b,9,11.7,'观测',7,BLUE)
 cells(b,25,10,1,BLUE,missing=[0],w=3);text(b,30,11.7,'缺口',7,RED)
 cells(b,4,3,1,BLUE,unknown=[0],w=3);text(b,9,4.7,'来源不明',7,PURPLE)
 cells(b,36,3,1,GREY,pad=[0],w=3);text(b,41,4.7,'填充',7,GREY)
 arrow(b,52,33,61,33,PURPLE)
 # Local temporal width 3, same-position attention using observed modalities.
 for x,lab,col in [(70,'t−1',BLUE),(90,'t',RED),(110,'t+1',BLUE)]:
  node(b,x,40,lab,col,r=4)
 arrow(b,74.5,40,85.5,40,BLUE);arrow(b,105.5,40,94.5,40,BLUE)
 text(b,90,47,'T · 局部卷积 k=3',7,BLUE,'center')
 node(b,76,22,'A',ORANGE);node(b,104,22,'V',GREEN)
 arrow(b,78,25,87,36,ORANGE);arrow(b,102,25,93,36,GREEN)
 text(b,90,15,'可观测 K/V → Q',7.3,PURPLE,'center')
 text(b,90,7,'同一位置 t',7,GREY,'center')
 arrow(b,117,33,127,33,PURPLE)
 for y,col in [(43,BLUE),(35,ORANGE),(27,GREEN)]:
  cells(b,131,y-1.7,3,col,w=1.7,gap=.6,h=3.4)
  arrow(b,138.5,y,145,35+(y-35)*.3,col)
 node(b,149,35,'Σ',PURPLE,r=4)
 text(b,148,46.5,'门控',7.4,PURPLE,'center')
 arrow(b,153.5,36.5,158,42,PURPLE);arrow(b,153.5,33.5,158,27,PURPLE)
 for x,lab,col in [(161,'−',BLUE),(167,'0',ORANGE),(173,'+',GREEN)]:node(b,x,42,lab,col,r=2.5)
 text(b,167,49,'极性',7.3,INK,'center')
 line(b,[160,175],[26,26],INK,.7)
 for x,label in [(160,'−3'),(167.5,'0'),(175,'3')]:line(b,[x,x],[25,27],INK,.65);text(b,x,22,label,6.6,GREY,'center')
 text(b,167.5,32,'强度',7.3,INK,'center')
 text(b,130,14,'内容池化：含缺失表示',7,GREY)
 text(b,130,7,'门控输入：覆盖率 / 不明率',7,GREY)
 # Q3. All interventions are parallel branches through same frozen model.
 band(c,'c','问题三 · 固定模型，改变输入，回溯证据','附件4 · 样本16')
 heading(c,3,'整模态删除对照');heading(c,63,'文本滑窗 · 长5 / 步长1');heading(c,128,'关键窗与原文对应')
 for r,lab in enumerate(['完整','−T','−A','−V']):
  y=43-r*8;text(c,3,y,lab,7,INK)
  for m,col in enumerate([BLUE,ORANGE,GREEN]):box(c,15+m*6,y-1.6,4.5,3.2,col,PALE[GREY] if r==m+1 else PALE[col],hatch='///' if r==m+1 else None)
  arrow(c,33,y,39,31,PURPLE)
 node(c,44,31,'M3',PURPLE,r=5)
 text(c,44,43,'冻结',7,PURPLE,'center')
 arrow(c,49.5,31,58,31,PURPLE)
 text(c,3,10,'|Δ强度| → 主模态 T',7.3,BLUE)
 text(c,3,4,'Shapley / IG / 随机对照',7,GREY)
 # Measured independent scales, non-smoothed curves, maxima highlighted.
 for key,y0,h,color,title,maxstart,scale in [('reg',31,11,BLUE,'|Δ强度|',S['regStart'],1.2),('cls',12,11,RED,'|ΔP(原类别)|',S['clsStart'],.18)]:
  xx=np.array([w['start'] for w in S['windows']]);yy=np.array([w[key] for w in S['windows']])
  px=69+xx/11*45;py=y0+yy/scale*h
  line(c,[69,114],[y0,y0],GRID);line(c,[69,69],[y0,y0+h],GRID)
  c.plot(px,py,color=color,lw=1,marker='o',ms=2,zorder=4)
  c.plot(px[maxstart],py[maxstart],marker='o',ms=4,color=color,zorder=5)
  text(c,64,y0+h,str(scale),6,GREY,'right');text(c,64,y0,'0',6,GREY,'right')
  text(c,71,y0+h+4,title,7,color)
  for v in [0,5,11]:text(c,69+v/11*45,y0-3,str(v),6.5,GREY,'center')
 text(c,114,4,'窗口起点（位置）',7,GREY,'right')
 arrow(c,118,30,125,30,PURPLE)
 text(c,129,44,'回归 [3, 8)',7.6,BLUE,weight='bold');text(c,129,38,S['reg_key_text_fragment'],7.4,BLUE)
 text(c,129,30,'分类 [4, 9)',7.6,RED,weight='bold');text(c,129,24,S['cls_key_text_fragment'],7.4,RED)
 # Conditional deletion/retention on main modality; other streams intact.
 text(c,129,15,'删 R',7,GREY);cells(c,144,13.3,9,BLUE,missing=[3,4,5],w=2.4,gap=.7,h=3)
 text(c,129,9,'留 R',7,GREY);cells(c,144,7.3,9,BLUE,missing=[0,1,2,6,7,8],w=2.4,gap=.7,h=3)
 text(c,129,3,'示意 · 其余模态固定',6.8,GREY)
 save(fig,axs,'task_overview')

def lock(ax,x,y,c):
 ax.add_patch(Arc((x,y+2.8),4,5,theta1=0,theta2=180,ec=c,lw=1,zorder=3));box(ax,x-3,y-2,6,5,c,PALE[c]);text(ax,x,y+.3,'•',7,c,'center')

def data_roles():
 # Three independent full-width panels: input split, Q2 role lane, Q3 role lane.
 fig,axs=setup(3,height=184)
 a,b,c=axs
 band(a,'a','数据对象与使用范围')
 # Standalone Q1 source and actual physical-time product.
 text(a,4,49,'附件1 · 100条',8,BLUE,weight='bold')
 for i in range(3):box(a,5+i*2,34+i*2,14,9,BLUE,PALE[BLUE])
 text(a,27,41,'视频 + 原文',7.5,BLUE)
 arrow(a,50,41,62,41,BLUE)
 text(a,68,44,'Q1 · 时间组织',8,BLUE,weight='bold')
 for r,col in enumerate([BLUE,ORANGE,GREEN]):cells(a,69,32-r*4.7,8,col,w=2.6,h=3,gap=.8)
 text(a,105,31,'0.5 s / 窗',7.5,GREY)
 text(a,105,24,'特征、掩码、源索引',7.2,GREY)
 line(a,[4,176],[17,17],GRID)
 text(a,4,10,'附件2 · 4850条',8,PURPLE,weight='bold')
 # Exactly proportional split, with labels placed above/below respective segments.
 x=65;tot=109
 for count,col,label in [(3395,BLUE,'train 3395'),(728,ORANGE,'valid 728'),(727,GREY,'test 727')]:
  w=tot*count/4850;box(a,x,5,w,6,'white',col,.5);text(a,x+w/2,13,label,7.2,col,'center');x+=w
 # Q2 independent lane, separate input, training, freeze, application layers.
 band(b,'b','问题二 · 缺失鲁棒预测','附件2 · 50位置 · T768 / A74 / V35')
 for x,label in [(4,'输入与预处理（示意）'),(60,'学习与选择'),(112,'冻结'),(140,'冻结后使用')]:heading(b,x,label)
 text(b,4,44,'原词 → 冻结 BERT',7.4,BLUE)
 for r,col in enumerate([BLUE,ORANGE,GREEN]):cells(b,5,32-r*5,11,col,missing=[4,5,6] if r==1 else [],w=2.4,gap=.65,h=3)
 text(b,4,15,'A / V：train 统计量',7.2,GREY)
 text(b,4,8,'内容 / 缺口 / 不明状态',7.2,GREY)
 arrow(b,44,31,55,31,ORANGE)
 # Separate training and selection: data role symbols feed candidate model.
 text(b,60,43,'train',7.5,BLUE,weight='bold');arrow(b,68,39,77,32,BLUE)
 text(b,88,43,'valid',7.5,ORANGE,weight='bold');arrow(b,95,39,86,32,ORANGE)
 box(b,58,22,45,11,ORANGE,PALE[ORANGE]);text(b,80.5,27.5,'LocalFusion',8,INK,'center')
 text(b,60,15,'完整 + 63种连续缺失',7.2,GREY)
 text(b,60,8,'3种子分别选轮',7.2,GREY)
 arrow(b,104,27.5,111,27.5,ORANGE)
 lock(b,117,27.5,ORANGE);text(b,117,17,'3模型',7.4,ORANGE,'center')
 line(b,[129,129],[5,48],GRID,.9,'--')
 # Independent downstream branches: neither output is input to the other.
 arrow(b,121,29,140,27,ORANGE);arrow(b,121,26,140,9,ORANGE)
 text(b,143,44,'附件3 · 30条',7.6,ORANGE,weight='bold')
 cells(b,143,33.5,8,ORANGE,missing=[3,4],w=2.9,gap=.8,h=3.6)
 arrow(b,158,33,158,30,ORANGE);text(b,143,27,'无标签双任务预测',7.2,GREY)
 text(b,143,17,'test · 727条',7.6,GREY,weight='bold')
 arrow(b,158,14,158,12,GREY);text(b,143,9,'冻结后性能核对',7.2,GREY)
 # Q3. Its precomputed features, model and scaling are independent.
 band(c,'c','问题三 · 冻结预测与干预解释','附件2 · 50位置 · T768 / A74 / V35')
 for x,label in [(4,'输入与预处理（示意）'),(60,'学习与选择'),(112,'冻结'),(140,'冻结后使用')]:heading(c,x,label)
 text(c,4,44,'官方预计算 T / A / V',7.4,PURPLE)
 for r,col in enumerate([BLUE,ORANGE,GREEN]):cells(c,5,32-r*5,11,col,w=2.4,gap=.65,h=3)
 text(c,4,15,'三模态：train 统计量',7.2,GREY)
 text(c,4,8,'排除原全零行；保留零值',7.2,GREY)
 arrow(c,44,31,55,31,PURPLE)
 text(c,60,43,'train',7.5,BLUE,weight='bold');arrow(c,68,39,77,32,BLUE)
 text(c,88,43,'valid',7.5,ORANGE,weight='bold');arrow(c,95,39,86,32,ORANGE)
 box(c,58,22,45,11,PURPLE,PALE[PURPLE]);text(c,80.5,27.5,'M1 / M2 / M3',8,INK,'center')
 text(c,60,15,'模型比较 / 权重 α',7.2,GREY)
 text(c,60,8,'独立训练与选择',7.2,GREY)
 arrow(c,104,27.5,111,27.5,PURPLE)
 lock(c,117,27.5,PURPLE);text(c,117,17,'M3',7.4,PURPLE,'center');text(c,117,11,'α=.75',7,PURPLE,'center');text(c,117,5,'seed 42',6.8,PURPLE,'center')
 line(c,[129,129],[5,48],GRID,.9,'--')
 arrow(c,121,29,138,26,PURPLE)
 text(c,141,45,'附件4 · 20条',7.6,PURPLE,weight='bold')
 text(c,141,37,'对齐特征',7.3,PURPLE);arrow(c,152,34,152,29,PURPLE)
 text(c,141,26,'预测 / 删除 / 滑窗',7.2,PURPLE)
 text(c,141,17,'原文 / 声音 / 画面',7.2,GREEN)
 arrow(c,152,14,152,10,GREEN);text(c,141,6,'位置 → 媒体证据',7.2,GREEN)
 line(c,[158,158,135,135],[23,21,21,6],PURPLE,.6);arrow(c,135,6,139,6,PURPLE)
 save(fig,axs,'data_roles')

if __name__=='__main__':
 overview();data_roles()
 manifest={'version':3,'backend':'matplotlib','delivery_format':'PNG','dpi':600,'embedded_caption':False,'production_replaced':False,'new_inference':False,'sources':{},'outputs':{}}
 for rel in ['Q1/results/sample_181201990630/alignment.json','Q1/results/sample_181201990630/features.npz','Q2/model/scripts/run_local_fusion.py','Q3/figure_sources/data/site_data.json','latex/sections/frontmatter.tex']:
  manifest['sources'][rel]=hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()
 for name in ['task_overview','data_roles']:manifest['outputs'][name]=hashlib.sha256((OUT/(name+'.png')).read_bytes()).hexdigest()
 (EVID/'render_manifest_v3.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
