from pathlib import Path
import os
OUTPUT=Path(os.environ['Q3_FIGURE_OUTPUT'])
import json,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
ROOT=Path(__file__).resolve().parents[2];OUT=OUTPUT/'figures';OUT.mkdir(exist_ok=True)
from style_config import apply_style,export,MODALITY,CLASS
apply_style()
paths=[ROOT/'outputs_q3_final/modality_ablation_valid.csv',ROOT/'figure_sources/data/site_data.json']
hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
d=pd.read_csv(paths[0]);assert len(d)==728
cm=np.zeros((3,3),int)
for t,p in zip(d.true_class,d.pred_class):cm[int(t),int(p)]+=1
assert cm.tolist()==[[135,40,31],[31,91,62],[33,69,236]]
mae=np.mean(np.abs(d.pred_reg-d.true_reg));pearson=np.corrcoef(d.true_reg,d.pred_reg)[0,1]
assert round(mae,4)==.6025 and round(pearson,4)==.6363
def save(f,name):
 export(f,OUT/name);plt.close(f)
names=['Negative','Neutral','Positive'];cols=list(CLASS.values())
f,axs=plt.subplots(1,3,figsize=(16.8/2.54,7.6/2.54),gridspec_kw={'width_ratios':[1.13,1.07,1]},layout='constrained')
a,b,c=axs
a.imshow(cm/cm.sum(1,keepdims=True),vmin=0,vmax=1,cmap='Blues')
for i in range(3):
 for j in range(3):a.text(j,i,f'{cm[i,j]}\n{100*cm[i,j]/cm[i].sum():.1f}%',ha='center',va='center',fontsize=8.5,color='white' if cm[i,j]/cm[i].sum()>.55 else '#24364A')
a.set_xticks(range(3),names,rotation=40,ha='right',fontsize=8);a.set_yticks(range(3),names,fontsize=8)
a.set_xlabel('预测类别');a.set_ylabel('真实类别');a.set_title('(a) 分类混淆',loc='left',fontsize=10,pad=10)
a.set_xticks(np.arange(-.5,3,.999999),minor=True);a.set_yticks(np.arange(-.5,3,1),minor=True);a.grid(which='minor',color='white',lw=1);a.tick_params(which='minor',length=0)
for i,(name,col) in enumerate(zip(names,cols)):
 s=d[d.true_class==i];b.scatter(s.true_reg,s.pred_reg,s=8,color=col,alpha=.53,linewidths=.25,edgecolors='white',label=name,rasterized=False)
b.plot([-3,3],[-3,3],ls='--',c='#606770',lw=1,label='理想线 y=x')
b.set(xlim=(-3.2,3.2),ylim=(-3.2,3.2),xlabel='真实情感强度',ylabel='预测情感强度');b.set_xticks([-3,0,3]);b.set_yticks([-3,0,3]);b.set_box_aspect(1)
b.set_title('(b) 强度回归',loc='left',fontsize=10,pad=10)
b.text(.04,.97,'MAE = 0.6025\nPearson = 0.6363',transform=b.transAxes,va='top',fontsize=8,bbox={'facecolor':'white','edgecolor':'none','alpha':.9,'pad':1})
b.legend(loc='upper center',bbox_to_anchor=(.5,-.24),ncol=2,fontsize=7.5,columnspacing=.7,handletextpad=.25)
res=d.pred_reg-d.true_reg
c.hist(res,bins=30,color='#80A7A0',edgecolor='white',lw=.4)
c.axvline(0,c='#BD796F',ls='--',lw=1.2,label='零残差线')
c.set(xlabel='残差（预测 − 真实）',ylabel='样本数');c.set_title('(c) 残差分布',loc='left',fontsize=10,pad=10);c.legend(loc='upper right',fontsize=8);c.set_box_aspect(1)
save(f,'validation_performance_triptych')

site=json.loads(paths[1].read_text());colors=list(MODALITY.values())
f,axs=plt.subplots(3,1,figsize=(16.8/2.54,12.2/2.54),sharex=True,layout='constrained')
rows=[]
for i,(sid,mod,col,ax) in enumerate(zip(['16','13','14'],['Text','Audio','Vision'],colors,axs)):
 s=next(x for x in site['samples'] if x['id']==sid);assert s['main_modality']==mod
 ps=np.arange(1,s['effective_length']+1)
 values=np.array([np.mean([w['reg'] for w in s['windows'] if int(p) in w['positions']]) for p in ps])
 ax.bar(ps,values,width=.73,color=col,edgecolor='white',lw=.3)
 # Shade the actual valid positions, not inferred seconds or frame numbers.
 selected=s['regPositions'];ax.axvspan(min(selected)-.5,max(selected)+.5,color='#BBA8D5',alpha=.30,zorder=0)
 ax.set_xlim(-.5,49.5);ax.set_ylim(0,max(values)*1.3);ax.grid(axis='y',alpha=.17);ax.set_axisbelow(True)
 ax.set_ylabel('位置展示值',fontsize=9)
 ax.set_title(f"({chr(97+i)}) ID {sid} · {mod}主导 · 关键窗口 {s['key_window']}",loc='left',fontsize=10,pad=8)
 note='文本证据已核验；片段 “'+s['reg_key_text_fragment']+'”' if mod=='Text' else '媒体映射 unresolved；仅表示特征位置'
 ax.text(.985,.89,note,ha='right',va='top',transform=ax.transAxes,fontsize=8,color='#505760')
 # Draw no values for padded/special positions; absence is not zero attribution.
 ax.tick_params(labelbottom=True);ax.set_xticks([0,10,20,30,40,49])
 rows.append({'id':sid,'modality':mod,'position':ps.tolist(),'value':values.tolist(),'key_window':s['key_window'],'effective_positions':selected,'display_rule':'mean absolute regression occlusion effect over saved windows covering each content position'})
axs[-1].set_xlabel('aligned_50 特征位置（非媒体时间）')
save(f,'representative_local_strips')
(OUT/'display_data.json').write_text(json.dumps({'local_rows':rows,'cm':cm.tolist(),'mae':float(mae),'pearson':float(pearson),'n':len(d),'sources':hashes,'no_new_attribution':True,'note':'Each local row is a different sample; y-axis scales differ and are not cross-modality contribution shares.'},ensure_ascii=False,indent=2))
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
