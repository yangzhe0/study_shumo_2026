from pathlib import Path
import json,hashlib,shutil,re
import numpy as np
import pandas as pd
from q3_plot_style import apply_style,COLORS
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
FINAL=ROOT/'picture/final';FINAL.mkdir(exist_ok=True)
SRC=ROOT/'picture/source_data/restyle';SRC.mkdir(parents=True,exist_ok=True)
PAPER=ROOT/'paper_final_unified'
backup=ROOT/'picture/before_restyle';backup.mkdir(exist_ok=True)
for f in (PAPER/'figures').iterdir():
 if f.is_file() and not (backup/f.name).exists():shutil.copy2(f,backup/f.name)
protected=[ROOT/'outputs_q3_final/m3_weighted_alpha075_seed42_final.pt',* (PAPER/'data').glob('*'),PAPER/'sections/q3.tex']
hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in protected if p.is_file()}
fonts=apply_style()
colors=[COLORS[m] for m in ['Text','Audio','Vision']];names=['Text','Audio','Vision'];short=['T','A','V'];cases=['16','13','14']
def read(relative):
 p=ROOT/relative;target=SRC/p.name;shutil.copy2(p,target)
 return json.loads(p.read_text()) if p.suffix=='.json' else pd.read_csv(p,dtype={'id':str})
valid=read('outputs_q3_final/modality_ablation_valid.csv')
diag=read('outputs_alpha_search/diagnostics.json')
site=read('outputs_q3_final/attachment4_final/site_assets/data.json')
counts={m:int((valid.main_modality==m).sum()) for m in names}
assert counts==dict(Text=588,Audio=42,Vision=98)
cm=np.zeros((3,3),dtype=int)
for t,p in zip(valid.true_class,valid.pred_class):cm[int(t),int(p)]+=1
manifest=[]
def export(fig,name):
 from matplotlib.text import Text
 for i,ax in enumerate(fig.axes):
  title=ax.get_title(); ax.set_title('')
  ax.set_title('     '+title,loc='left',fontsize=10.5)
  ax.text(0,1.02,chr(65+i),transform=ax.transAxes,fontsize=11,fontweight='semibold',va='bottom')
  if name=='figure_B_local_dual':
   lo,hi=ax.get_ylim();ax.set_ylim(lo,hi+(hi-lo)*.50)
   if ax.get_legend():ax.legend(loc='upper right',fontsize=8.5)
  for text in ax.findobj(Text):
   if text.get_fontsize()<8:text.set_fontsize(8)
 fig.set_facecolor('white');fig.tight_layout(pad=1.1,h_pad=1.5,w_pad=1.4)
 for ext in ['png','pdf']:
  fig.savefig(FINAL/(name+'.'+ext),dpi=600,facecolor='white')
  shutil.copy2(FINAL/(name+'.'+ext),PAPER/'figures'/(name+'.'+ext))
 fig.savefig(FINAL/(name+'_preview.png'),dpi=150,facecolor='white')
 manifest.append({'figure':name,'width_cm':fig.get_figwidth()*2.54,'height_cm':fig.get_figheight()*2.54})
 plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(16.8/2.54,6.3/2.54),gridspec_kw={'width_ratios':[1,1,1.12]})
base_cm=np.array(diag['alpha_0']['confusion_matrix_true_rows_predicted_columns'])
for ax,m,title in zip(axs[:2],[base_cm,cm],['普通CE（seed=42）','最终模型（α=0.75）']):
    vals=m/m.sum(1,keepdims=True);ax.imshow(vals,vmin=0,vmax=1,cmap='Blues')
    for i in range(3):
        for j in range(3):ax.text(j,i,str(m[i,j]),ha='center',va='center',color='white' if vals[i,j]>.55 else '#2B2B2B',fontsize=12)
    ax.set_xticks(range(3),['Neg','Neu','Pos']);ax.set_yticks(range(3),['Neg','Neu','Pos']);ax.set_xlabel('预测类别');ax.set_ylabel('真实类别');ax.set_title(title)
ax=axs[2];ax.scatter(valid.true_reg,valid.pred_reg,s=10,c='#8C6BB1',alpha=.25,linewidths=0);ax.plot([-3,3],[-3,3],ls='--',c='#7A7A7A',lw=1)
ax.set(xlim=(-3.1,3.1),ylim=(-3.1,3.1),xlabel='真实情感强度',ylabel='预测情感强度',title='冻结模型回归（n=728）')
export(fig,'validation_errors')
fig,axs=plt.subplots(1,2,figsize=(16.8/2.54,7.4/2.54))
parts=axs[0].boxplot([valid[k+'_effect_norm'].to_numpy()*100 for k in ['text','audio','vision']],tick_labels=['Text','Audio','Vision'],showfliers=False,patch_artist=True,showmeans=True,meanprops={'marker':'D','markerfacecolor':'#8C6BB1','markeredgecolor':'white','markersize':6})
for box,c in zip(parts['boxes'],colors):box.set(facecolor=c,alpha=.55)
axs[0].set(ylabel='归一化回归作用 / %',ylim=(-2,102),title='逐样本作用分布（n=728）')
axs[1].bar(['Text','Audio','Vision'],list(counts.values()),color=colors,width=.55)
for i,v in enumerate(counts.values()):axs[1].text(i,v+10,f'{v} / {v/728*100:.2f}%',ha='center')
axs[1].set(ylim=(0,660),ylabel='样本数',title='主要参考模态分布')
export(fig,'modality_effects')
fig,axs=plt.subplots(3,2,figsize=(16.8/2.54,18/2.54),gridspec_kw={'width_ratios':[.85,1.7]})
for row,sid in enumerate(['16','13','14']):
    s=next(s for s in site['samples'] if s['id']==sid);ax=axs[row,0]
    vals=[s[k+'_effect_norm']*100 for k in ['text','audio','vision']]
    ax.barh(['Text','Audio','Vision'],vals,color=colors,height=.58);ax.invert_yaxis();ax.set_xlim(0,115)
    for y,v in enumerate(vals):ax.text(v+1,y,f'{v:.2f}%',va='center',fontsize=9)
    ax.set_title(f"ID {sid} · {s['main_modality']}主导");ax.set_xlabel('归一化回归作用 / %')
    ax=axs[row,1];positions=list(range(1,s['effective_length']+1))
    values=[np.mean([w['reg'] for w in s['windows'] if p in w['positions']]) for p in positions]
    c=colors[['Text','Audio','Vision'].index(s['main_modality'])]
    ax.plot(positions,values,c=c,lw=1.8,marker='o',ms=2.5);ax.fill_between(positions,values,color=c,alpha=.10)
    ps=s['regPositions'];ax.axvspan(min(ps)-.5,max(ps)+.5,color=c,alpha=.2)
    ax.set(xlabel='原始aligned_50内容位置（非秒数）',ylabel='覆盖窗口平均绝对影响',title=f"{s['main_modality']}局部重要性 · 关键窗口{s['key_window']}")
    ax.set_xlim(.5,max(positions)+.5);ax.grid(axis='y',alpha=.2)
export(fig,'case_local_importance')


valid=read('outputs_q3_final/attribution_crosscheck/valid_attribution.csv')
a4=read('outputs_q3_final/attribution_crosscheck/attachment4_results_enhanced.csv')
pos=read('outputs_q3_final/attribution_crosscheck/attachment4_ig_positions.csv')
occ=read('outputs_q3_final/attachment4_final/attachment4_windows.csv')
faith=read('outputs_q3_final/evidence_faithfulness_valid.csv')
assert round(valid.main_agreement.mean()*100,2)==97.12
assert round(valid.reg_window_iou.mean(),4)==.2189
fig,axs=plt.subplots(3,2,figsize=(16.8/2.54,18/2.54))
for i,sid in enumerate(cases):
    r=a4[a4.id==sid].iloc[0]
    vals=np.array([r['existing_ablation_'+m] for m in short]);vals=vals/(vals.sum()+1e-8)*100
    sh=np.array([r['shapley_share_'+m] for m in short])*100
    for ax,v,title in [(axs[i,0],vals,'现有模态删除'),(axs[i,1],sh,'精确Shapley')]:
        ax.barh(names,v,color=colors,height=.55);ax.invert_yaxis();ax.set_xlim(0,140);ax.set_xlabel('归一化绝对作用 / %');ax.set_title(f"ID {sid} · {r.main_modality}主导 · {title}")
        for k,x in enumerate(v):
            suffix=f"\nφ={r['phi_reg_'+short[k]]:+.4f}" if ax==axs[i,1] else ''
            ax.text(x+1,k,f'{x:.2f}%'+suffix,va='center',fontsize=9)
export(fig,'figure_A_modality_dual')

fig,axs=plt.subplots(6,1,figsize=(16.8/2.54,21/2.54))
for i,sid in enumerate(cases):
    r=a4[a4.id==sid].iloc[0];p=pos[(pos.id==sid)&(pos.target=='reg')];w=occ[(occ.id==sid)&(occ.valid_window==True)]
    ip=json.loads(r.ig_reg_positions.replace("'",'"')) if isinstance(r.ig_reg_positions,str) else r.ig_reg_positions
    oldpos=json.loads(r.best_reg_effective_positions)
    ax=axs[2*i];ax.plot(p.position,p.ig_mean_abs,color=colors[i],marker='o',ms=3);ax.axvspan(min(ip)-.45,max(ip)+.45,color='#C96A62',alpha=.16,label='IG有效窗口');ax.axvspan(min(oldpos)-.45,max(oldpos)+.45,facecolor='none',edgecolor='#7A7A7A',hatch='//',label='原遮挡有效窗口')
    ax.set_title(f"ID {sid} · {r.main_modality} · IG {r.ig_key_window} / 遮挡 {r.occlusion_key_window} · IoU={r.window_iou:.3f}")
    ax.set(xlabel='内容位置（非秒数）',ylabel='mean |IG|');ax.legend(loc='upper right',fontsize=8)
    ax=axs[2*i+1];ax.plot(w.window_start,w.local_reg_effect,color='#7A7A7A',marker='o',ms=3)
    igstart=int(r.ig_key_window[1:].split(',')[0]);ocstart=int(r.occlusion_key_window[1:].split(',')[0]);ax.axvline(igstart,color='#C96A62',ls='--',label='IG选窗起点');ax.axvline(ocstart,color='#7A7A7A',ls=':',label='遮挡选窗起点')
    ax.set(xlabel='名义窗口起点 s；窗口为 [s,s+5)',ylabel='绝对回归删除影响');ax.legend(fontsize=8)
export(fig,'figure_B_local_dual')

fig=plt.figure(figsize=(16.8/2.54,14/2.54)); gs=fig.add_gridspec(2,2); axs=[fig.add_subplot(gs[0,:]),fig.add_subplot(gs[1,0]),fig.add_subplot(gs[1,1])]
groups=[valid]+[valid[valid.existing_ablation_main_modality==m] for m in names]
rates=[g.main_agreement.mean()*100 for g in groups]
axs[0].bar(['全部']+names,rates,color=['#8C6BB1']+colors)
for i,(g,v) in enumerate(zip(groups,rates)):axs[0].text(i,v+2,f'{v:.2f}%\nn={len(g)}',ha='center',fontsize=8)
axs[0].set(ylim=(0,119),ylabel='主导一致率 / %',title='Shapley vs 模态删除')
axs[1].hist(valid.reg_window_iou,bins=np.linspace(0,1,11),color='#8C6BB1',edgecolor='white');axs[1].axvline(valid.reg_window_iou.mean(),color='#C96A62',ls='--',label=f'均值 {valid.reg_window_iou.mean():.4f}');axs[1].set(xlabel='有效位置集合IoU',ylabel='样本数',title='IG vs 遮挡（回归）');axs[1].legend(fontsize=8)
means=[];random=[];ns=[]
for t in ['reg','cls']:
    g=faith.dropna(subset=['random_Suff_'+t]);means.append(g['Suff_'+t].mean());random.append(g['random_Suff_'+t].mean());ns.append(len(g))
xx=np.arange(2);axs[2].bar(xx-.18,means,.36,color='#8C6BB1',label='关键窗口');axs[2].bar(xx+.18,random,.36,color='#7A7A7A',label='原随机对照');axs[2].set_xticks(xx,[f'reg (n={ns[0]})',f'cls (n={ns[1]})']);axs[2].set(ylabel='条件Suff（越小越好）',title='关键窗口与随机窗口');axs[2].legend(fontsize=8)
export(fig,'figure_C_validation_consistency')


assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==v for p,v in hashes.items())
(FINAL/'style_audit.json').write_text(json.dumps({'fonts':fonts,'figures':manifest,'protected_hashes':hashes,'protected_unchanged':True,'source_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in SRC.iterdir()},'model_loaded':False,'attributions_recomputed':False},ensure_ascii=False,indent=2))
print(json.dumps(manifest,ensure_ascii=False))
