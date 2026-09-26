"""Render auxiliary attribution figures from saved frozen results only.
Does not change the existing figure 7.1/7.2/7.3 or any paper/model outputs.
"""
from pathlib import Path
import json,hashlib,shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs_q3_final/attribution_crosscheck'
FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
audit=json.loads((OUT/'audit.json').read_text())
valid=pd.read_csv(OUT/'valid_attribution.csv',dtype={'id':str})
a4=pd.read_csv(OUT/'attachment4_results_enhanced.csv',dtype={'id':str})
pos=pd.read_csv(OUT/'attachment4_ig_positions.csv',dtype={'id':str})
occ=pd.read_csv(ROOT/'attachment4_final/attachment4_windows.csv',dtype={'id':str})
faith=pd.read_csv(ROOT/'outputs_q3_final/evidence_faithfulness_valid.csv')
font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family':font.get_name(),'font.size':10,'axes.unicode_minus':False,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
colors=['#118773','#d27b27','#347abc'];names=['Text','Audio','Vision'];short=['T','A','V'];cases=['16','13','14']
def export(fig,name):
    fig.savefig(FIG/(name+'.png'),dpi=190,bbox_inches='tight');fig.savefig(FIG/(name+'.svg'),bbox_inches='tight');plt.close(fig)

fig,axs=plt.subplots(3,2,figsize=(10,8))
for i,sid in enumerate(cases):
    r=a4[a4.id==sid].iloc[0]
    vals=np.array([r['existing_ablation_'+m] for m in short]);vals=vals/(vals.sum()+1e-8)*100
    sh=np.array([r['shapley_share_'+m] for m in short])*100
    for ax,v,title in [(axs[i,0],vals,'现有模态删除'),(axs[i,1],sh,'精确Shapley')]:
        ax.barh(names,v,color=colors,height=.55);ax.invert_yaxis();ax.set_xlim(0,140);ax.set_xlabel('归一化绝对作用 / %');ax.set_title(f"ID {sid} · {r.main_modality}主导 · {title}")
        for k,x in enumerate(v):
            suffix=f"\nφ={r['phi_reg_'+short[k]]:+.4f}" if ax==axs[i,1] else ''
            ax.text(x+1,k,f'{x:.2f}%'+suffix,va='center',fontsize=9)
fig.suptitle('图A  模态级双方法归因（回归方向相对于全零基线）',y=1.01)
fig.tight_layout(h_pad=2);export(fig,'figure_A_modality_dual')

fig,axs=plt.subplots(6,1,figsize=(10,13))
for i,sid in enumerate(cases):
    r=a4[a4.id==sid].iloc[0];p=pos[(pos.id==sid)&(pos.target=='reg')];w=occ[(occ.id==sid)&(occ.valid_window==True)]
    ip=json.loads(r.ig_reg_positions.replace("'",'"')) if isinstance(r.ig_reg_positions,str) else r.ig_reg_positions
    oldpos=json.loads(r.best_reg_effective_positions)
    ax=axs[2*i];ax.plot(p.position,p.ig_mean_abs,color=colors[i],marker='o',ms=3);ax.axvspan(min(ip)-.45,max(ip)+.45,color='#b43c4a',alpha=.16,label='IG有效窗口');ax.axvspan(min(oldpos)-.45,max(oldpos)+.45,facecolor='none',edgecolor='#243b58',hatch='//',label='原遮挡有效窗口')
    ax.set_title(f"ID {sid} · {r.main_modality} · IG {r.ig_key_window} / 遮挡 {r.occlusion_key_window} · IoU={r.window_iou:.3f}")
    ax.set(xlabel='内容位置（非秒数）',ylabel='mean |IG|');ax.legend(loc='upper right',fontsize=8)
    ax=axs[2*i+1];ax.plot(w.window_start,w.local_reg_effect,color='#243b58',marker='o',ms=3)
    igstart=int(r.ig_key_window[1:].split(',')[0]);ocstart=int(r.occlusion_key_window[1:].split(',')[0]);ax.axvline(igstart,color='#b43c4a',ls='--',label='IG选窗起点');ax.axvline(ocstart,color='#243b58',ls=':',label='遮挡选窗起点')
    ax.set(xlabel='名义窗口起点 s；窗口为 [s,s+5)',ylabel='绝对回归删除影响');ax.legend(fontsize=8)
fig.suptitle('图B  主要模态内IG与原滑窗遮挡（保持另外两模态完整）',y=1.005)
fig.tight_layout(h_pad=2);export(fig,'figure_B_local_dual')

fig,axs=plt.subplots(1,3,figsize=(13,3.8))
groups=[valid]+[valid[valid.existing_ablation_main_modality==m] for m in names]
rates=[g.main_agreement.mean()*100 for g in groups]
axs[0].bar(['全部']+names,rates,color=['#263c57']+colors)
for i,(g,v) in enumerate(zip(groups,rates)):axs[0].text(i,v+2,f'{v:.1f}%\nn={len(g)}',ha='center',fontsize=8)
axs[0].set(ylim=(0,119),ylabel='主导一致率 / %',title='Shapley vs 模态删除')
axs[1].hist(valid.reg_window_iou,bins=np.linspace(0,1,11),color='#347abc',edgecolor='white');axs[1].axvline(valid.reg_window_iou.mean(),color='#b43c4a',ls='--',label=f'均值 {valid.reg_window_iou.mean():.3f}');axs[1].set(xlabel='有效位置集合IoU',ylabel='样本数',title='IG vs 遮挡（回归）');axs[1].legend(fontsize=8)
means=[];random=[];ns=[]
for t in ['reg','cls']:
    g=faith.dropna(subset=['random_Suff_'+t]);means.append(g['Suff_'+t].mean());random.append(g['random_Suff_'+t].mean());ns.append(len(g))
xx=np.arange(2);axs[2].bar(xx-.18,means,.36,color='#118773',label='关键窗口');axs[2].bar(xx+.18,random,.36,color='#a5b3c2',label='原随机对照');axs[2].set_xticks(xx,[f'reg (n={ns[0]})',f'cls (n={ns[1]})']);axs[2].set(ylabel='条件Suff（越小越好）',title='既有Suff结果：完全保留');axs[2].legend(fontsize=8)
fig.tight_layout();export(fig,'figure_C_validation_consistency')

summary=audit['summary'];v=summary['valid'];a=summary['attachment4'];metrics=[('模态主导一致率',v['overall']['main_agreement'])]+[(m+'主导一致率',v['by_existing_main'][m]['main_agreement']) for m in names]+[('IG/Occlusion平均IoU',v['overall']['reg']['mean_iou']),('IG/Occlusion中位IoU',v['overall']['reg']['median_iou']),('IoU>=0.5比例',v['overall']['reg']['iou_ge_05'])]
for t in ['reg','cls']:
    g=faith.dropna(subset=['random_Suff_'+t]);metrics.append(('Suff_'+t+'优于随机比例',float((g['Suff_'+t]<g['random_Suff_'+t]).mean())))
pd.DataFrame(metrics,columns=['metric','value']).to_csv(OUT/'consistency_summary.csv',index=False)
# Baseline and implementation details accompany results, not inferred from a figure.
lines=['# 冻结M3多方法解释审计','',f"Checkpoint：`{audit['checkpoint']}`",f"SHA256：`{audit['checkpoint_sha256']}`",'',
'## 1. 实施范围与五层结构','',
'本轮复用原run_comparison.Candidate、冻结权重、标准化参数、valid与附件4已有预测及窗口；没有训练、优化器更新、改结构、改window_size/stride或重选主模态。新文件单独保存在attribution_crosscheck，原结果不覆盖。',
'', '1. Prediction：完整输入的原分类与回归结果。','2. Modality：原LOMO删除敏感性 + 8子集精确Shapley。','3. Local：原主要模态内滑窗遮挡 + 条件IG。','4. Faithfulness/Consistency：主导一致性、窗口重合与原Suff随机对照；Comp仅作选窗机制检查。','5. Evidence：保留token/字符映射；未确认A/V媒体继续unresolved。','',
'## 2. 基线、目标与数值实现','',
'Shapley枚举8个子集，缺失模态用标准化后全零张量替换，内容长度与padding不变。基线由显式--baseline参数选择，当前仅开放经审核的standardized_zero；没有读取train重新拟合均值或擅自切换基线。未来原始train均值经同一标准化后通常对应零，但全零行处理及聚合方式必须另行定义和审计。',
'回归保留有符号φ，百分比用|φ|归一化；分类Shapley始终解释Full预测类别概率。φ之和等于Full与空子集的输出差，逐样本核验通过。正负号是相对该基线的输出方向，不是“支持真标签”或因果方向。另保存TA/TV/AV/TAV的Harsanyi交互dividend，避免把单独Shapley值误称为交互值。',
'IG只插值原LOMO选定的主要模态，其他两模态保持真实输入。回归目标是强度；分类目标为固定Full类别logit。50个Gauss-Legendre节点数值积分，不是50个随机点；聚合固定为mean(abs(IG),feature)。有符号特征归因求和只用于完备性检查，不能以绝对聚合分数检查完备性。',
'模型始终eval、参数requires_grad=False，只对输入求梯度。因cuDNN不支持eval RNN反传，IG阶段关闭cuDNN后端而不切换train模式；端点输出与原前向值在2e-6容差内核验一致。',
'每个候选窗口的IG分数是其有效内容位置均值；仍用原50坐标、长度5、步长1，空交集排除，并列取最早窗口。主IoU按有效位置集合计算；另存名义长度5区间的IoU、重叠数和exact_match，以免边界处不足5位置被误算。未用Shapley主模态替换原IG解释模态。',
'分类IG的logit与原分类遮挡的概率目标不同，其重合只能视为辅助跨目标检查；主汇总使用回归IG与回归遮挡。没有为提高一致率调整步数、选窗规则或旧结果。',
'', '## 3. valid汇总（728条）','', '| 指标 | 数值 |','|---|---:|']
lines += [f'| {name} | {value:.6f} |' for name,value in metrics]
lines+=['','| 原主导模态 | n | Shapley主导一致率 | 回归IG平均IoU | 中位IoU | IoU≥0.5 |','|---|---:|---:|---:|---:|---:|']
for m in names:
    g=v['by_existing_main'][m];lines.append(f"| {m} | {g['n']} | {g['main_agreement']:.4%} | {g['reg']['mean_iou']:.6f} | {g['reg']['median_iou']:.6f} | {g['reg']['iou_ge_05']:.4%} |")
lines += ['',f"Top-2顺序一致率：{v['overall']['top2_order_agreement']:.4%}；Top-2集合一致率：{v['overall']['top2_set_agreement']:.4%}；每样本三模态Spearman的均值：{v['overall']['mean_spearman']:.6f}。只有三个排序对象，该均值不作显著性证据。",'',
'模态不一致ID与完整值保存于valid_modality_disagreements.csv；不追求100%一致。LOMO是其余两模态完整时的删除敏感性，Shapley是不同组合边际作用的加权平均。局部不一致也不删除样本、不改原关键窗口：梯度路径积分与离散大幅遮挡衡量角度不同。','',
'## 4. IG数值完备性与解释限制','',
'用signed IG总和与Full减条件零基线端点差对照；诊断容差为abs(residual)≤0.001+0.01*abs(endpoint difference)，只是数值质量标记，不作为筛选一致性样本的条件。',
'','| 数据 | 目标 | 超出诊断容差数量 | 最大绝对残差 |','|---|---|---:|---:|']
for split in ['valid','attachment4']:
    for t in ['reg','cls']:
        g=summary[split]['overall'][t];lines.append(f"| {split} | {t} | {g['convergence_flagged']} | {g['max_abs_completeness_residual']:.8f} |")
lines+=['','50步是本次固定设置；标记样本保留在全量统计中，不能把所有梯度积分都宣称精确收敛。IG绝对值只用于同一主要模态内位置排序，不跨Text/Audio/Vision比较绝对量。各方法共享模型和零基线，不是独立现实真值验证。','',
'## 5. 既有Sufficiency结果','',
'回归配对712条，662条严格优于随机（92.9775%）；分类配对710条，636条严格优于随机（89.5775%）。回归16条、分类18条无合法不同等长窗口，不计分母。两其他模态仍完整，因此是条件充分性。原Comp、Suff、随机窗口及其种子均未改变；Comp超过随机100%受最大删除选窗机制影响，不作为独立证明。','',
'## 6. 附件4增强与媒体状态','',
f"全量20条均新增归因。Shapley与旧主导一致率{a['overall']['main_agreement']:.4%}；回归IG平均IoU={a['overall']['reg']['mean_iou']:.6f}。", 
'增强CSV：attachment4_results_enhanced.csv。保留原CSV全部列及原值，并增加signed φ、share、Shapley主导、IG/遮挡窗口、有效IoU。Text主导且token映射可靠时，ig_top_tokens按位置重要性前20%（向上取整、相同分数按位置）保存token、原文字符、offset和分数；occlusion_text_span使用原精确字符片段。',
'unresolved媒体ID：05、13、14。原audio_start/audio_end及关键帧字段仍空。Text的reliable只指文本映射，不升级为音视频可靠。没有新增或伪造时间、帧号、声调、音量、表情。','',
'## 7. 新增图表及文件','',
'旧图7.1/7.2/7.3及论文原目录未改。本轮只新增图A模态双方法、图B局部双方法、图C验证集一致性；PNG用于预览，SVG为矢量版本。选用同一附件4案例16/Text、13/Audio、14/Vision；该主导仍按旧删除法。汇总表保存consistency_summary.csv。',
'新增工程代码：read_valid_only.py、augment_attribution_final.py、finalize_attribution_final.py、plot_attribution_crosscheck.py、verify_attribution_outputs.py。新增结果：valid/attachment4的attribution、coalitions、ig_positions、ig_windows、modality_disagreements CSV；增强附件4CSV；audit.json；本报告和图表。旧代码无修改。',
'', '## 8. 保留结果与审计','',
'原预测类别/强度、原三模态删除值、原主导模态、原回归/分类关键窗口、原Comp/Suff与随机对照、原token/媒体映射全部保留；新Shapley主导或IG关键窗可能不同，均作为新列而不覆盖。所有旧受保护文件前后SHA256完全一致，清单保存在audit.json。',
'valid读取采用关闭FRAME预取的定向pickle解释器，在728条split完成即停止，并核对保存valid的全部ID、类别与回归标签；遇到test key提前中止。本次没有反序列化test payload、没有test评价。文件中valid之前可能需要顺序解析train以保留pickle memo依赖，未以train做拟合或调参。',
'旧文件hash覆盖冻结权重、标准化、模型配置与outputs_q3_final既有文件；本轮新增输出独立目录，无替换。完整输入和LOMO重新前向以2e-6绝对容差核验，仍保留旧CSV原数值而不覆盖为重算浮点数。','',
'运行记录：748条归因计算完成后，文本token导出因q3环境缺少transformers中断；使用既有why环境执行finalize_attribution_final.py完成导出，没有重复模型推理。冒烟运行完成参数张量前后核验；全量运行结束后核验checkpoint及受保护文件哈希。独立输出检查另存verification.json。',
'可用于论文的结论：新增方法提供模型内部的跨方法一致性诊断，而非使原模型更准确或使媒体回溯自动可靠。若局部重合偏低，应报告方法差异及基线/积分局限，不能强行称为相互验证成功。']
(OUT/'explainability_audit.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps({'figures':3,'metrics':metrics},ensure_ascii=False))
