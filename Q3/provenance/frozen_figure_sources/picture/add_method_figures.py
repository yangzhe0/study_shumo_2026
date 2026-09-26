from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle,Circle,Polygon,FancyArrowPatch
P=Path(__file__).resolve().parents[1]
OUT=P/'final';OUT.mkdir(exist_ok=True)
import sys
sys.path.insert(0,str(P.parent/'plots'))
from style_config import apply_style,export,MODALITY,FUSION,INK,BASELINE,METRIC
apply_style()
C=list(MODALITY.values());F=FUSION;GRAY=BASELINE

def page(h):
 f,a=plt.subplots(figsize=(16.8/2.54,h/2.54));f.subplots_adjust(left=.012,right=.988,top=.98,bottom=.02);a.set(xlim=(0,20),ylim=(0,h));a.axis('off');return f,a
def text(a,x,y,s,size=8.5,color=INK,ha='center',weight='normal'):
 a.text(x,y,s,ha=ha,va='center',fontsize=size,color=color,fontweight=weight,linespacing=1.35)
def rect(a,x,y,w,h,c=GRAY,fill='white',lw=.8):a.add_patch(Rectangle((x-w/2,y-h/2),w,h,facecolor=fill,edgecolor=c,lw=lw))
def arrow(a,pts,c=GRAY,dash=False):
 for p,q in zip(pts[:-2],pts[1:-1]):a.plot([p[0],q[0]],[p[1],q[1]],color=c,lw=.85,ls='--' if dash else '-')
 a.add_patch(FancyArrowPatch(pts[-2],pts[-1],arrowstyle='-|>',mutation_scale=8,lw=.85,color=c,linestyle='--' if dash else '-'))
def vector(a,x,y,c,n=5):
 for i in range(n):rect(a,x+.11*i,y,.09,.45,c,c,.4)
def save(f,n):
 export(f,OUT/n);plt.close(f)

f,a=page(10.4)
text(a,.2,10.0,'(a) 三路独立编码',10,ha='left',weight='bold')
text(a,7.5,10.0,'(b) 模态专家与动态融合',10,ha='left',weight='bold')
text(a,16.4,10.0,'(c) 双任务输出',10,ha='left',weight='bold')
for x,w in [(3.45,6.5),(11.35,8.05),(18.0,3.55)]:a.plot([x-w/2,x+w/2],[9.65,9.65],color='#CCD1D6',lw=.65)
# Router branch is distinct and explicitly driven by pre-expert pooled states.
rect(a,10.4,8.65,4.1,1.1,F,'#F4F0F8')
text(a,10.4,8.84,'Router · 384 → 64 → 3',9)
text(a,10.4,8.38,'ReLU → Softmax',8.5,F)
text(a,5.3,8.65,r'Concat $(h_T,h_A,h_V)$',8.5)
arrow(a,[(7.2,8.65),(8.35,8.65)],F)
ys=[6.9,4.85,2.8]
for i,(y,col,name,dim,m) in enumerate(zip(ys,C,['Text','Audio','Vision'],[768,74,35],'TAV')):
 # Lane tint separates the parallel streams without surrounding every label.
 rect(a,6.75,y,13.0,1.50,'none',matplotlib.colors.to_rgba(col,.055),0)
 text(a,1.03,y+.43,name,9,col,weight='bold')
 # Schematic input tensor, uniform cells: no invented feature values.
 for row in range(3):
  for k in range(4):rect(a,.59+k*.22,y+.08-row*.15,.18,.12,col,matplotlib.colors.to_rgba(col,.18),.4)
 text(a,1.02,y-.54,str(dim)+'维',8,col)
 arrow(a,[(1.7,y),(2.0,y)],col)
 rect(a,3.6,y,3.1,1.14,col,'white')
 text(a,3.6,y+.28,f'Linear {dim} → 128',8.5)
 text(a,3.6,y-.25,'BiGRU 64 × 2',9)
 arrow(a,[(5.15,y),(5.66,y)],col)
 vector(a,5.80,y,col);text(a,6.0,y-.59,r'$h_'+m+'$',10,col)
 text(a,6.02,y+.55,'Mean Pool',8)
 # Collect pooled h before the expert into the router branch.
 a.plot(6.48,y,'o',ms=2.5,color=col)
 x=6.7+.21*i
 arrow(a,[(6.48,y),(x,y),(x,7.72+.17*i),(5.3,7.72+.17*i),(5.3,8.32)],col)
 arrow(a,[(6.5,y),(8.0,y)],col)
 # Bottleneck expert: hourglass indicates the true 128 -> 16 -> 128 dimensions.
 a.add_patch(Polygon([(8.05,y+.49),(8.72,y+.19),(9.32,y+.49),(9.32,y-.49),(8.72,y-.19),(8.05,y-.49)],closed=True,facecolor=matplotlib.colors.to_rgba(col,.17),edgecolor=col,lw=1))
 text(a,8.68,y,'16',8,col)
 text(a,8.68,y+.75,'Expert '+m,9,col)
 text(a,8.68,y-.72,'128 → 16 → 128',8)
 arrow(a,[(9.35,y),(10.0,y)],col);vector(a,10.05,y,col);text(a,10.3,y-.58,r'$E_'+m+'$',10,col)
 a.add_patch(Circle((11.75,y),.23,facecolor='white',edgecolor=col,lw=1));text(a,11.75,y,'×',12,col)
 arrow(a,[(10.65,y),(11.52,y)],col)
 # g controls weighting, not encoder features.
 arrow(a,[(12.45,8.65),(13.05,8.65),(13.05,y+.51),(11.75,y+.51),(11.75,y+.23)],F,True)
 text(a,12.35,y+.60,r'$g_'+m+'$',10,F)
 arrow(a,[(11.98,y),(14.4,y),(14.4,4.85)],col)
 a.plot([6.9,7.4],[y+.93,y+.93],alpha=0)
a.add_patch(Circle((14.4,4.85),.38,facecolor='#F4F0F8',edgecolor=F,lw=1.1));text(a,14.4,4.85,'Σ',15,F)
text(a,14.4,7.95,'加权融合',9,F)
text(a,14.4,7.35,r'$F=\sum_m g_mE_m$',9)
arrow(a,[(14.78,4.85),(15.9,4.85),(15.9,6.25),(16.48,6.25)],F)
arrow(a,[(15.9,4.85),(15.9,3.7),(16.48,3.7)],F)
rect(a,18.0,6.25,3.0,1.6,F,'#F4F0F8');text(a,18,6.72,'分类头',10);text(a,18,6.24,'128 → 3 · Softmax',8.5);text(a,18,5.78,'Neg / Neu / Pos',9)
rect(a,18.0,3.7,3.0,1.6,F,'#F4F0F8');text(a,18,4.17,'回归头',10);text(a,18,3.69,'128 → 1',9);text(a,18,3.23,r'$3\tanh(\cdot)\in[-3,3]$',9)
a.plot([.2,19.7],[1.55,1.55],color='#CCD1D6',lw=.65)
text(a,.4,.92,r'Expert: $E_m=h_m+\mathrm{MLP}_m(h_m)$',8.5,ha='left')
text(a,8.65,.92,'MLP: Linear → ReLU → Dropout(0.2) → Linear',8)
text(a,16.6,.92,'实线：特征   虚线：权重',8)
text(a,.4,.36,'Mean Pool只汇总有效位置；Router输入为Expert之前的池化表示。',8,GRAY,ha='left')
save(f,'q3_m3_architecture_v2')

# Five-stage overview: method groups on a horizontal reading path.
f,a=page(8.2)
centers=[2.05,6.0,9.95,13.9,17.85]
headers=['预测','模态解释','局部定位','可信性检验','原始证据']
for i,(x,head) in enumerate(zip(centers,headers)):
 text(a,x-1.65,7.7,f'{i+1:02d}',12,F,ha='left')
 text(a,x-.86,7.7,head,10,ha='left',weight='bold')
 a.plot([x-1.65,x+1.65],[7.24,7.24],color='#CCD1D6',lw=.8)
 if i<4:arrow(a,[(x+1.65,5.22),(x+2.25,5.22)],GRAY)
 # Small ground for the method group, not a large UI card.
 rect(a,x,5.22,3.28,3.3,'#D6D9DE','#FAFAFB',.5)
# Input and prediction schematic with modality-specific lines.
for j,col in enumerate(C):
 vector(a,1.14,6.24-j*.5,col,4)
 arrow(a,[(1.8,6.24-j*.5),(2.58,6.24-j*.5)],col)
text(a,2.73,5.65,'M3',11,F)
text(a,2.05,4.50,'分类 + 回归',10)
text(a,2.05,3.94,'冻结模型',8.5,GRAY)
text(a,6,6.26,'Modality Ablation',9)
text(a,6,5.67,'+',10,GRAY)
text(a,6,5.10,'Exact Shapley',9)
text(a,6,4.24,'主要参考模态',9,F)
text(a,9.95,6.26,'Sliding Occlusion',9)
text(a,9.95,5.67,'+',10,GRAY)
text(a,9.95,5.10,'Integrated Gradients',8.5)
text(a,9.95,4.24,'关键窗口',9,F)
text(a,13.9,6.23,'Conditional',9);text(a,13.9,5.75,'Sufficiency',9)
text(a,13.9,5.18,'vs.',8.5,GRAY);text(a,13.9,4.59,'Random Window',9)
text(a,17.85,6.24,'特征位置',10);arrow(a,[(17.85,5.85),(17.85,5.2)])
text(a,17.85,4.65,'核验来源关系',9)
text(a,2.05,2.98,'附件2 / 附件4\naligned_50',8.5,GRAY)
text(a,6,2.98,'删除作用决定主模态\nShapley补充方向性',8,GRAY)
text(a,9.95,2.98,'遮挡窗口为主\nIG提供梯度证据',8,GRAY)
text(a,13.9,2.98,'同长度随机对照\n另外两模态保持完整',8,GRAY)
arrow(a,[(17.85,3.57),(17.85,2.24),(13.0,2.24),(13.0,1.7)],C[0])
arrow(a,[(17.85,2.24),(17.85,1.7)],'#C96A62')
rect(a,12.7,1.03,4.2,1.20,C[0],'white');text(a,12.7,1.26,'Text → token / 字符',9,C[0]);text(a,12.7,.77,'原文可核验 · reliable',8.5)
rect(a,17.65,1.03,4.2,1.20,'#C96A62','white');text(a,17.65,1.26,'Audio / Vision',9);text(a,17.65,.77,'媒体映射 unresolved',8.5,'#C96A62')
text(a,.4,1.2,'同一冻结M3上的五层解释',10,ha='left',weight='bold')
# Requested: remove the bottom-left sample-status annotation.
save(f,'q3_method_overview_v2')

"""Appendix to the approved method_figure_v2 renderer; no model execution."""
import re,json,hashlib
import numpy as np
source=P.parent/'paper_final_unified/sections/q3.tex'
tex=source.read_text(encoding='utf-8')
table=tex[tex.index('\\label{tab:q3_alpha}'):]
table=table[:table.index('\\end{table}')]
rows=[]
for line in table.splitlines():
 if re.match(r'^(0|0\.25|0\.5|0\.75|1) &',line):rows.append([float(v.strip()) for v in line.replace('\\\\','').split('&')])
expected=[[0,63.05,57.18,25.54,81.95,.6028],[.25,62.77,58.44,32.61,77.81,.6026],[.5,63.19,60.38,42.93,73.67,.6026],[.75,63.46,61.61,49.46,69.82,.6025],[1,62.23,61.09,55.43,63.91,.6070]]
assert rows==expected,'Table 7.3 differs; do not silently edit values'
v=np.array(rows)
f,axs=plt.subplots(1,2,figsize=(16.8/2.54,7.2/2.54),layout='constrained')
for ax in axs:
 ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',color='#E2E5E9',lw=.55);ax.set_axisbelow(True)
 ax.set_xticks(v[:,0],['0','0.25','0.5','0.75','1']);ax.set_xlabel('软化指数 α');ax.axvline(.75,color=GRAY,ls='--',lw=1)
axs[0].set_title('(a) 分类指标',loc='left',fontsize=10)
for idx,col,name in [(2,METRIC['Macro-F1'],'Macro-F1'),(3,METRIC['Neutral Recall'],'Neutral Recall'),(4,METRIC['Positive Recall'],'Positive Recall')]:
 axs[0].plot(v[:,0],v[:,idx],'-o',color=col,ms=4,lw=1.4,label=name);axs[0].scatter([.75],[v[3,idx]],s=35,facecolor='white',edgecolor=col,zorder=4)
axs[0].set_ylim(20,99);axs[0].set_ylabel('分类指标 / %');axs[0].legend(loc='upper left',ncol=1,fontsize=8,frameon=False)
axs[0].text(.73,94,'最终折中取值',ha='center',fontsize=8,color=INK)
axs[1].set_title('(b) 回归误差',loc='left',fontsize=10)
axs[1].plot(v[:,0],v[:,5],'-o',color=F,ms=4,lw=1.4)
axs[1].scatter([.75],[v[3,5]],s=35,facecolor='white',edgecolor=F,zorder=4)
axs[1].set_ylabel('MAE');axs[1].set_ylim(.6020,.6088)
axs[1].ticklabel_format(axis='y',style='plain',useOffset=False)
axs[1].annotate('0.6025',(.75,.6025),xytext=(.55,.60365),arrowprops={'arrowstyle':'-','color':GRAY,'lw':.75},fontsize=9,color=F)
save(f,'q3_alpha_sensitivity')

f,a=page(8.8)
text(a,.45,8.3,'(a) 文本证据：可核验的回溯链',10,ha='left',weight='bold')
text(a,10.75,8.3,'(b) 音视频证据：保留特征空间解释',10,ha='left',weight='bold')
for l,r in [(.45,9.5),(10.75,19.65)]:a.plot([l,r],[7.85,7.85],color='#CDD3DA',lw=.7)
steps=[(6.8,'模型关键位置'),(5.4,'BERT token'),(4.0,'Character offset'),(2.6,'原始文本')]
for i,(y,lab) in enumerate(steps):
 rect(a,4.9,y,5.9,.82,C[0],'white');text(a,4.9,y,lab,10)
 if i:arrow(a,[(4.9,steps[i-1][0]-.41),(4.9,y+.41)],C[0])
text(a,4.9,1.33,'文本 token / 字符已核验',9,C[0]);text(a,4.9,.68,'reliable',11,C[0],weight='bold')
arrow(a,[(4.9,2.19),(4.9,1.65)],C[0])
rect(a,15.05,6.8,6.8,.82,C[2],'white');text(a,15.05,6.8,'Audio / Vision 关键位置',10)
rect(a,15.05,5.4,6.8,.82,GRAY,'#F7F8FA');text(a,15.05,5.4,'aligned_50 特征位置',10)
arrow(a,[(15.05,6.39),(15.05,5.81)],C[2])
arrow(a,[(15.05,4.99),(15.05,4.40)],'#C96A62',True)
rect(a,15.05,3.9,6.8,.95,'#C96A62','white');text(a,15.05,3.9,'原始媒体时间来源：not confirmed',9,'#C96A62')
text(a,15.05,2.99,'05 / 13 / 14：unresolved',10,'#C96A62',weight='bold')
text(a,11.0,2.08,'× 不按 position/50 × duration 换算',8.5,ha='left')
text(a,11.0,1.45,'× 不假设固定 fps',8.5,ha='left')
text(a,11.0,.82,'× 同索引文本 ≠ 已确认的音视频来源',8.5,ha='left')
save(f,'q3_evidence_boundary')

names=['q3_method_overview_v2','q3_m3_architecture_v2','q3_alpha_sensitivity','q3_evidence_boundary']
source_dir=P/'source_data/method_figures';source_dir.mkdir(parents=True,exist_ok=True)
(source_dir/'alpha_from_table.json').write_text(json.dumps({'columns':['alpha','accuracy','macro_f1','neutral_recall','positive_recall','mae'],'rows':rows,'source':'paper_final_unified/sections/q3.tex: tab:q3_alpha'},ensure_ascii=False,indent=2))
audit={'no_training':True,'model_loaded':False,'new_results_computed':False,'alpha_matches_existing_table':True,'font_zh':'Noto Serif CJK SC','font_en':'Times New Roman','width_cm':16.8,'png_dpi':450,'png_width_px':2976,'figures':names,'router_input':'run_comparison.py Candidate.forward: concat(hs), before experts','media_unresolved':['05','13','14']}
(source_dir/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
import shutil
for n in names:
 for ext in ['pdf','png','svg']:shutil.copy2(OUT/(n+'.'+ext),P.parent/'paper_final_unified/figures'/(n+'.'+ext))
