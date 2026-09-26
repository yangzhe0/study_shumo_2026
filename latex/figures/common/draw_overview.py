"""Draw manuscript task/data schematics from the verified project interfaces."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
ROOT=Path(__file__).resolve().parents[3]
FONT=FontProperties(fname=str(ROOT/'Q1/authoring/picture/assets/fonts/NotoSansCJKsc-Regular.otf'))
plt.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none'})
OUT=Path(__file__).parent

def text(ax,x,y,s,size=9,color='#253445',ha='center'):
 ax.text(x,y,s,fontproperties=FONT,fontsize=size,color=color,ha=ha,va='center',linespacing=1.6)
def box(ax,x,y,w,h,s,color):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012,rounding_size=0.02',facecolor=color,edgecolor='#9AA7B5',linewidth=.7))
 text(ax,x+w/2,y+h/2,s)
def arrow(ax,a,b):
 ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=9,linewidth=.9,color='#657487'))
def save(fig,name):
 fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight',pad_inches=.06)
 fig.savefig(OUT/(name+'.png'),dpi=220,bbox_inches='tight',pad_inches=.06)
 plt.close(fig)
fig,ax=plt.subplots(figsize=(7.1,3.25));ax.set(xlim=(-.025,1.025),ylim=(0,1));ax.axis('off')
for y,name,src,method,result,c in [
 (.70,'问题一','附件1：100条原始视频','特征提取与时间对齐','时序特征、掩码\n原始素材对应记录','#EAF1F8'),
 (.40,'问题二','附件2：训练与验证\n附件3：局部缺失输入','局部交互与鲁棒预测','30条极性与强度\n缺失规律与误差分析','#EAF4EF'),
 (.10,'问题三','附件2：训练与验证\n附件4：特征与原媒体','预测与分层解释','20条预测与解释\n关键位置及回溯核验','#F3EEF7')]:
 text(ax,.06,y+.11,name,10)
 box(ax,.15,y,.25,.22,src,c);box(ax,.45,y,.25,.22,method,c);box(ax,.75,y,.24,.22,result,c)
 arrow(ax,(.40,y+.11),(.45,y+.11));arrow(ax,(.70,y+.11),(.75,y+.11))
save(fig,'task_overview')
fig,ax=plt.subplots(figsize=(7.1,3.2));ax.set(xlim=(-.025,1.025),ylim=(0,1));ax.axis('off')
box(ax,.01,.68,.25,.25,'训练集：3395条\n拟合各自的预处理与模型','#EAF1F8')
box(ax,.01,.32,.25,.25,'验证集：728条\n方案选择与性能分析','#EAF1F8')
box(ax,.38,.66,.22,.25,'问题二冻结模型\n三种子集成','#EAF4EF')
box(ax,.38,.28,.22,.25,'问题三冻结模型\n预测与解释','#F3EEF7')
box(ax,.73,.66,.25,.25,'附件3：30条\n无标签专项推理','#EAF4EF')
box(ax,.73,.28,.25,.25,'附件4：20条\n无标签专项推理与回溯','#F3EEF7')
for y in [.805,.445]:
 for z in [.785,.405]:arrow(ax,(.26,y),(.38,z))
arrow(ax,(.60,.785),(.73,.785));arrow(ax,(.60,.405),(.73,.405))
text(ax,.50,.10,'附件2测试集727条：仅用于问题二冻结后的补充评价',8.5)
save(fig,'data_roles')
