"""Read saved results only; generate the four publication figures and audit."""
from pathlib import Path
import hashlib, json, re, runpy, shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from style_config import ROOT, apply_style, export, WIDTH_CM, MODALITY, CLASS, METRIC

apply_style()
out=ROOT/'results/figures'; out.mkdir(parents=True,exist_ok=True)
sources=[ROOT/'paper_final_unified/sections/q3.tex',ROOT/'outputs_q3_final/modality_ablation_valid.csv',ROOT/'outputs_q3_final/attribution_crosscheck/valid_attribution.csv']
def hashes(): return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
before=hashes()
rows=[]
for line in sources[0].read_text(encoding='utf-8').splitlines():
    if re.match(r'^(0|0\.25|0\.5|0\.75|1) & [0-9]',line) and len(line.split('&'))==6:
        rows.append([float(x.strip().replace('\\','')) for x in line.split('&')])
a=np.array(rows)
assert a.shape==(5,6) and np.array_equal(a[:,0],[0,.25,.5,.75,1])
fig,axes=plt.subplots(1,2,figsize=(WIDTH_CM/2.54,7.8/2.54),layout='constrained')
for col,name,marker in [(2,'Macro-F1','o'),(3,'Neutral Recall','s'),(4,'Positive Recall','^')]:
    axes[0].plot(a[:,0],a[:,col],color=METRIC[name],marker=marker,ms=4,label=name)
axes[0].set(ylabel='分类指标 / %',ylim=(20,105)); axes[0].set_yticks([20,40,60,80,100]); axes[0].legend(loc='upper center',fontsize=7.5,ncol=1)
axes[1].plot(a[:,0],a[:,5],color=METRIC['MAE'],marker='o',ms=4)
axes[1].set(ylabel='MAE',ylim=(.602,.6088)); axes[1].ticklabel_format(axis='y',style='plain',useOffset=False)
for ax,title in zip(axes,['(a) 分类指标的折中','(b) 回归误差']):
    ax.set_title(title,loc='left',pad=10); ax.set_xlabel(r'$\alpha$')
    ax.set_xticks(a[:,0],['0','0.25','0.5','0.75','1.0']); ax.grid(alpha=.7)
    ax.axvline(.75,color='#717780',ls='--',lw=.8,zorder=0)
    ax.text(.73,.17,r'$\alpha=0.75$',transform=ax.get_xaxis_transform(),ha='right',fontsize=8)
export(fig,out/'alpha_sensitivity');plt.close(fig)

pred=pd.read_csv(sources[1]);shap=pd.read_csv(sources[2]);assert len(pred)==len(shap)==728
assert pred.id.is_unique and shap.id.is_unique
assert set(pred.id.astype(str))==set(shap.id.astype(str))
rng=np.random.default_rng(42)
def boxes(ax,arrays,labels,colors):
    bp=ax.boxplot(arrays,positions=range(3),widths=.38,patch_artist=True,showfliers=False,
        medianprops={'color':'#343B43','linewidth':1.1},whiskerprops={'linewidth':.8},capprops={'linewidth':.8})
    for i,(v,c,box) in enumerate(zip(arrays,colors,bp['boxes'])):
        box.set(facecolor=c,alpha=.24,edgecolor=c,linewidth=1)
        # All observations, including boxplot outliers, are retained in this layer.
        ax.scatter(i+rng.uniform(-.19,.19,len(v)),v,s=4,alpha=.18,c=c,edgecolors='none',zorder=1)
    ax.set_xticks(range(3),labels);ax.set_xlim(-.5,2.5);ax.grid(axis='y',alpha=.55);ax.set_axisbelow(True)

fig,ax=plt.subplots(figsize=(WIDTH_CM/2.54,7.9/2.54),layout='constrained')
vals=[shap['phi_reg_'+m].to_numpy() for m in ['T','A','V']]
assert all(np.isfinite(v).all() for v in vals)
boxes(ax,vals,list(MODALITY),list(MODALITY.values()))
ax.axhline(0,color='#515A63',ls='--',lw=1,label='零归因线',zorder=2)
ax.set_ylabel(r'$\phi_{\mathrm{reg}}$');ax.legend(loc='upper right')
ax.set_title('验证集模态归因分布（每模态 n = 728）',loc='left',pad=10)
export(fig,out/'signed_shapley_distribution');plt.close(fig)

e=pred.pred_reg.to_numpy()-pred.true_reg.to_numpy()
groups=[e[pred.true_class.to_numpy()==i] for i in range(3)]
assert [len(v) for v in groups]==[206,184,338]
fig,axes=plt.subplots(1,2,figsize=(WIDTH_CM/2.54,8.1/2.54),layout='constrained')
labels=[f'{n}\n(n = {len(v)})' for n,v in zip(CLASS,groups)]
boxes(axes[0],[abs(v) for v in groups],labels,list(CLASS.values()))
boxes(axes[1],groups,labels,list(CLASS.values()))
axes[0].set_title('(a) 各真实类别绝对误差',loc='left',pad=10);axes[0].set_ylabel(r'$|\hat y-y|$')
axes[1].set_title('(b) 各真实类别残差',loc='left',pad=10);axes[1].set_ylabel(r'$\hat y-y$')
axes[1].axhline(0,color='#515A63',ls='--',lw=1,label='零残差线');axes[1].legend(loc='upper right')
for ax in axes:ax.set_xlabel('真实类别')
export(fig,out/'class_error_distribution');plt.close(fig)

runpy.run_path(str(ROOT/'plots/model_tradeoff.py'),run_name='__main__')
for ext in ['.png','.svg','.pdf','_preview.png']:
    shutil.copy2(ROOT/('picture/final/model_tradeoff'+ext),out/('model_tradeoff'+ext))
stats={n:{'n':len(v),'MAE':float(np.abs(v).mean()),'residual_mean':float(v.mean()),'residual_median':float(np.median(v)),'residual_Q1':float(np.quantile(v,.25)),'residual_Q3':float(np.quantile(v,.75))} for n,v in zip(CLASS,groups)}
assert before==hashes()
audit={'source_sha256':before,'source_files_unchanged':True,'new_training_or_inference':False,'quantile_method':'linear','jitter_seed':42,'jitter_changes_x_only':True,'all_outliers_retained_as_scatter':True,'alpha_table':rows,'class_statistics':stats,'overall_MAE':float(abs(e).mean()),'overall_Pearson':float(np.corrcoef(pred.pred_reg,pred.true_reg)[0,1]),'shapley_efficiency_max_abs_residual':float(np.max(np.abs(sum(vals)-(shap.f_reg_full-shap.f_reg_empty)))),'model_comparison':json.loads((ROOT/'picture/source_data/model_tradeoff/data_audit.json').read_text()),'unresolved_media':'No media mapping or time axes used; 05/13/14 status unchanged.'}
(out/'figure_data_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(stats,ensure_ascii=False,indent=2))
