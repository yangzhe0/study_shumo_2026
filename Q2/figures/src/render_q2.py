"""Rebuild Q2 paper figure candidates from frozen, read-only evidence.

No training, test selection, or use of Attachment 3 labels occurs here.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path
sys.dont_write_bytecode = True

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT.parent
OUT = ROOT / 'figures'
FIG = WORK / 'latex' / 'figures' / 'Q2'
DATA = OUT / 'source_data'
MODEL = ROOT / 'model' / 'outputs'
COL = {'T':'#4C78A8','A':'#E28E2C','V':'#59A14F','ours':'#8C6BB1',
       'miss':'#C96A62','base':'#7A7A7A','ink':'#2B2B2B',
       'grid':'#DDE2E7','light':'#F5F7FA'}
CLASS = {'Negative':'#667F92','Neutral':'#7A7A7A','Positive':'#A69368'}
SOURCE = []
CAPTIONS = {}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def source(path):
    path = Path(path)
    SOURCE.append({'path': str(path.relative_to(WORK)), 'sha256': sha(path)})
    return path


def first(pattern):
    matches = sorted(MODEL.glob(pattern))
    assert len(matches) == 1, (pattern, len(matches))
    return source(matches[0])


def axstyle(ax, grid=True):
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['left','bottom']].set_color(COL['grid'])
    ax.tick_params(length=0, pad=4)
    if grid:
        ax.grid(axis='y', color=COL['grid'], linewidth=.55, zorder=0)
    ax.set_axisbelow(True)


def panel(ax, letter, title):
    ax.set_title(f'{letter}  {title}', loc='left', fontsize=10.5, fontweight='normal', pad=10)


def save(fig, name, caption):
    fig.savefig(FIG / f'{name}.png', dpi=600, facecolor='white', bbox_inches='tight', pad_inches=.13)
    plt.close(fig)
    CAPTIONS[name] = caption


def setup():
    FIG.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    from matplotlib import font_manager
    assert font_manager.findfont('Noto Sans CJK SC', fallback_to_default=False)
    assert font_manager.findfont('STIXGeneral', fallback_to_default=False)
    plt.rcParams.update({'font.family':'Noto Sans CJK SC','mathtext.fontset':'stix',
                         'font.size':9,'axes.labelsize':9,'xtick.labelsize':8.3,
                         'ytick.labelsize':8.3,'legend.fontsize':8.5,
                         'axes.edgecolor':COL['grid'],'text.color':COL['ink'],
                         'axes.labelcolor':COL['ink'],'xtick.color':COL['ink'],
                         'ytick.color':COL['ink'],'figure.facecolor':'white',
                         'savefig.facecolor':'white'})


def data_portrait(valid):
    train_path = source(DATA/'train_states.npz')
    train = np.load(train_path)
    assert len(train['labels']) == 3395 and len(valid['labels']) == 728
    labels = ['Negative','Neutral','Positive']
    colors = [CLASS[x] for x in labels]
    fig,axs=plt.subplots(1,2,figsize=(10.4,3.55), gridspec_kw={'width_ratios':[.8,1.2]})
    x=np.arange(3); w=.32
    for i,(d,name) in enumerate([(train,'Train'),(valid,'Valid')]):
        counts=np.bincount(d['labels'],minlength=3)
        axs[0].bar(x+(i-.5)*w,counts,w,color=COL['ours'] if i==0 else COL['base'],label=f'{name} (n={len(d["labels"])})',zorder=3)
        for j,n in enumerate(counts): axs[0].text(x[j]+(i-.5)*w,n+25,str(n),ha='center',fontsize=8)
    panel(axs[0],'A','三类样本数量');axs[0].set_xticks(x,labels);axs[0].set_ylabel('样本数');axs[0].legend(frameon=False,loc='upper left');axs[0].set_ylim(0,1950);axstyle(axs[0])
    bins=np.linspace(-3,3,19)
    for j,c in enumerate(labels):
        z=valid['strength'][valid['labels']==j]
        axs[1].hist(z,bins=bins,color=colors[j],alpha=.48,label=f'{c} (n={len(z)})',edgecolor='white',linewidth=.4)
    panel(axs[1],'B','Valid 的原始强度分布');axs[1].set_xlabel('情感强度');axs[1].set_ylabel('样本数');axs[1].legend(frameon=False);axstyle(axs[1])
    fig.tight_layout(w_pad=2);save(fig,'01_data_portrait','附件2 train/valid 的类别数量与 valid 原始强度分布；强度 0 与分类编号 0 不混同。')


def mask_example(valid):
    # Deterministic median-content-length example; the span is the saved middle/30% simulation.
    lengths=valid['content'].sum(1)
    candidates=np.flatnonzero((lengths>=20)&(lengths<=35))
    med=np.median(lengths[candidates]);i=int(candidates[np.argmin(abs(lengths[candidates]-med))])
    span=valid['artificial_spans'][4,i]
    assert span.any() and np.all(~span | valid['content'][i])
    state=np.zeros((3,50),int)
    for m in range(3):
        state[m,valid['padding'][i]]=0
        state[m,valid['special'][i]]=1
        state[m,valid['content'][i]]=2
        state[m,valid['unknown'][i,:,m]]=3
    simulated=state.copy();simulated[0,span]=4
    cmap=ListedColormap(['#ECEFF2','#B8C1C9','#97AFCA','#D9C4AE',COL['miss']])
    fig=plt.figure(figsize=(10.4,3.8));gs=fig.add_gridspec(2,2,width_ratios=[4.3,1],height_ratios=[1,1],wspace=.12,hspace=.45)
    for row,arr in enumerate([state,simulated]):
        ax=fig.add_subplot(gs[row,0]);ax.imshow(arr,aspect='auto',interpolation='nearest',cmap=cmap,vmin=0,vmax=4)
        ax.set_yticks(range(3),['Text','Audio','Vision']);ax.set_xticks([0,9,19,29,39,49],[1,10,20,30,40,50]);ax.set_xlabel('对齐位置')
        panel(ax,'A' if row==0 else 'B','原始状态' if row==0 else 'Text 中段 30% 连续遮挡')
        ax.tick_params(length=0);ax.spines[:].set_visible(False)
    ax=fig.add_subplot(gs[:,1]);ax.axis('off')
    for k,(label,c) in enumerate([('padding','#ECEFF2'),('special','#B8C1C9'),('content','#97AFCA'),('unknown','#D9C4AE'),('人工缺失',COL['miss'])]):
        ax.add_patch(plt.Rectangle((.05,.86-k*.17),.18,.10,facecolor=c,edgecolor=COL['grid']))
        ax.text(.30,.91-k*.17,label,va='center',fontsize=9)
    ax.text(.05,.03,f'valid 序号: {i+1}\n有效位置: {lengths[i]}；遮挡位置: {span.sum()}',fontsize=8,va='bottom')
    save(fig,'02_mask_semantics','保存的 valid 状态与中段 30% 人工缺失掩码；按对齐位置绘制，不表示秒。')


def a3_masks():
    sys.path[:0]=[str(ROOT/'Q2/scripts')]
    from final_inference import load_attachment3
    from input_contract import validated_text_bert
    rawdir=WORK/'题目/E题数据/附件3-模态缺失特征样本/对齐版本'
    files=sorted(rawdir.glob('附件3_[0-9][0-9].pkl'))
    manifest=source(ROOT/'model/attachment3_input_hashes.json')
    ids,raw=load_attachment3(files,json.loads(manifest.read_text()))
    for p in files: source(p)
    tokens,_,_,content=validated_text_bert(raw['text_bert'],'A3')
    unk=(tokens==100)&content
    az=np.all(raw['audio']==0,axis=-1)&content
    vz=np.all(raw['vision']==0,axis=-1)&content
    common=unk&az&vz
    assert common.sum()==131 and common.any(1).sum()==27
    assert ((vz&~common).sum()==4)
    state=np.where(content,1,0).astype(np.uint8)
    state[common]=2; state[vz&~common]=3
    np.savez_compressed(DATA/'a3_masks.npz',ids=np.asarray(ids),state=state,common=common,content=content)
    runs=np.sum(common & ~np.pad(common[:,:-1],((0,0),(1,0))),axis=1)
    assert (runs>=2).sum()==24
    cmap=ListedColormap(['#EDF0F2','#AABED1',COL['miss'],COL['V']])
    fig=plt.figure(figsize=(10.5,8.0));gs=fig.add_gridspec(1,2,width_ratios=[5,1],wspace=.12)
    ax=fig.add_subplot(gs[0]);ax.imshow(state,aspect='auto',interpolation='nearest',cmap=cmap,vmin=0,vmax=3)
    ax.set_yticks(np.arange(30),[x.replace('附件3_','#') for x in ids]);ax.set_xticks([0,9,19,29,39,49],[1,10,20,30,40,50]);ax.set_xlabel('对齐位置');ax.tick_params(length=0);ax.spines[:].set_visible(False);panel(ax,'A','30 条输入的逐位置状态')
    ax2=fig.add_subplot(gs[1],sharey=ax);y=np.arange(30);ax2.barh(y,common.sum(1),color=COL['miss'],height=.65);ax2.invert_yaxis();ax2.set_xlabel('共同哨兵数');ax2.set_xlim(0,16);ax2.tick_params(axis='y',left=False,labelleft=False);axstyle(ax2,False);panel(ax2,'B','缺口数量')
    fig.text(.14,.025,'灰：非正文位置    蓝：正文可观测    红：三模态共同哨兵    绿：额外视觉零值（unknown）',fontsize=8.5)
    save(fig,'03_a3_mask_atlas','附件3原始对齐输入按共同 [UNK]+Audio/Vision 零向量规则识别；27/30 条有共同哨兵，24/30 条有至少两段离散哨兵。绿点不归入已知缺失。')


def architecture():
    # Compact two-column scientific diagram so labels remain legible at paper width.
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig,ax=plt.subplots(figsize=(10.5,4.5));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    def box(x,y,w,h,label,fill,fs=9):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.012,rounding_size=.012',
                                   facecolor=fill,edgecolor=COL['grid'],linewidth=1))
        ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=fs)
    def arrow(p,q):
        ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=10,
                                    linewidth=1,color=COL['base'],shrinkA=2,shrinkB=2))
    ys=[.75,.45,.15]
    for y,name,dim,key in zip(ys,['Text · 冻结 BERT','Audio','Vision'],[768,74,35],['T','A','V']):
        fill={'T':'#EAF0F6','A':'#FBF1E3','V':'#EDF5EA'}[key]
        box(.02,y,.16,.14,f'{name}\n{dim}维',fill)
        box(.23,y,.16,.14,'投影 + 状态/位置嵌入\n64维',fill,8.5)
        box(.44,y,.12,.14,'局部卷积',fill)
        arrow((.18,y+.07),(.23,y+.07));arrow((.39,y+.07),(.44,y+.07))
        arrow((.56,y+.07),(.62,.775))
    box(.62,.70,.34,.15,'同位置跨模态注意力\n仅使用可观测 key','#F1EDF6')
    box(.62,.48,.34,.15,'各模态内容位置注意力池化\n缺口表示参与正文池化','#F1EDF6')
    box(.62,.26,.34,.15,'样本级门控\n表示 + 覆盖率 + unknown率','#F1EDF6')
    box(.62,.035,.16,.13,'三类极性','#F1EDF6')
    box(.80,.035,.16,.13,'强度 [-3,3]','#F1EDF6')
    arrow((.79,.70),(.79,.63));arrow((.79,.48),(.79,.41))
    arrow((.79,.26),(.70,.17));arrow((.79,.26),(.88,.17))
    ax.text(.02,.96,'A  三模态局部编码',fontsize=10.5,fontweight='bold')
    ax.text(.62,.96,'B  同位置交互与双任务输出',fontsize=10.5,fontweight='bold')
    save(fig,'04_model_flow','与正式 LocalFusion 源码相符的计算路径。门控为样本级，不含补全重构或随时间变化的权重。')


def training_curves():
    df=pd.read_csv(source(DATA/'epoch_curves.csv'))
    assert len(df)==75 and set(df.seed)=={2026,2027,2028}
    fig,axs=plt.subplots(1,2,figsize=(10.5,3.6))
    for seed,grp in df.groupby('seed'):
        c={2026:COL['T'],2027:COL['A'],2028:COL['V']}[seed]
        for ax,key in zip(axs,['train_objective','valid_selection']):ax.plot(grp.epoch,grp[key],color=c,lw=1.8,label=str(seed))
    for seed,ep in [(2026,5),(2027,6),(2028,4)]:
        val=df[(df.seed==seed)&(df.epoch==ep)].valid_selection.iloc[0]
        axs[1].scatter([ep],[val],color={2026:COL['T'],2027:COL['A'],2028:COL['V']}[seed],edgecolors='white',s=45,zorder=4)
    for ax,name in zip(axs,['训练目标值','Valid 选轮目标值']):ax.set_xlabel('训练轮次');ax.set_ylabel(name);axstyle(ax)
    panel(axs[0],'A','训练目标');panel(axs[1],'B','Valid 选轮与冻结轮次');axs[1].legend(title='种子',frameon=False,ncol=3)
    fig.tight_layout(w_pad=2);save(fig,'05_training_curves','三种子 25 轮原始训练记录；Valid 标记分别为第 5、6、4 轮，体现固定选轮过程。')


def missing_figures(per,result):
    full=per[(per.variant=='full')&(per.scenario!='clean')].copy()
    full[['modal','position','fraction']]=full.scenario.str.split('_',expand=True)
    base=per[(per.variant=='baseline')&(per.scenario!='clean')].copy()
    base[['modal','position','fraction']]=base.scenario.str.split('_',expand=True)
    for df in (full,base):df['fraction']=df.fraction.astype(float)
    fig,axs=plt.subplots(1,3,figsize=(10.5,3.35))
    for ax,key,label in zip(axs,['accuracy','macro_f1','mae'],['Accuracy','Macro-F1','MAE']):
        for d,c,lab in [(full,COL['ours'],'LocalFusion'),(base,COL['base'],'Baseline')]:
            z=d.groupby('fraction')[key].mean();ax.plot(z.index*100,z.values,color=c,lw=1.9,marker='o',markersize=4,label=lab)
        ax.set_xticks([10,30,50]);ax.set_xlabel('遮挡比例 (%)');ax.set_ylabel(label);axstyle(ax)
    panel(axs[0],'A','极性准确率');panel(axs[1],'B','三类均衡表现');panel(axs[2],'C','强度误差');axs[0].legend(frameon=False)
    fig.tight_layout(w_pad=1.5);save(fig,'06_missing_fraction','63种 valid 模拟遮挡按比例平均；两模型使用相同场景。MAE 越低越好。')
    fig,axs=plt.subplots(1,2,figsize=(10.5,3.8))
    mods=['T','A','V','TA','TV','AV','TAV'];fracs=[.1,.3,.5]
    for ax,key,title in [(axs[0],'accuracy','Accuracy'),(axs[1],'mae','MAE')]:
        arr=np.array([[full[(full.modal==m)&(full.fraction==f)][key].mean() for f in fracs] for m in mods])
        colors=LinearSegmentedColormap.from_list('q2',['#F5F7FA',COL['ours'] if key=='accuracy' else COL['miss']])
        ax.imshow(arr,aspect='auto',cmap=colors,vmin=.55 if key=='accuracy' else .55,vmax=.68 if key=='accuracy' else .68)
        for i in range(7):
            for j in range(3):ax.text(j,i,f'{arr[i,j]:.3f}',ha='center',va='center',fontsize=8,color='white' if arr[i,j]>.63 else COL['ink'])
        ax.set_xticks(range(3),['10%','30%','50%']);ax.set_yticks(range(7),mods);ax.set_xlabel('遮挡比例');ax.tick_params(length=0);ax.spines[:].set_visible(False);panel(ax,'A' if key=='accuracy' else 'B',title)
    fig.tight_layout(w_pad=2);save(fig,'07_modality_fraction','LocalFusion 按缺失模态组合与比例归并，三个起点取算术平均。T/A/V为文本/语音/视觉。')
    fig,ax=plt.subplots(figsize=(10.5,3.7))
    x=np.arange(3);w=.11
    for k,m in enumerate(mods):
        z=full[full.modal==m].groupby('position').accuracy.mean().reindex(['start','middle','end'])
        ax.bar(x+(k-3)*w,z.values,w,color={'T':COL['T'],'A':COL['A'],'V':COL['V'],'TA':'#759DB8','TV':'#80AA87','AV':'#B7A080','TAV':COL['ours']}[m],label=m,zorder=3)
    ax.set_xticks(x,['前段','中段','后段']);ax.set_ylim(.50,.69);ax.set_ylabel('Accuracy');axstyle(ax);panel(ax,'A','同一遮挡比例集合下的起点差异');ax.legend(frameon=False,ncol=7,loc='upper center',bbox_to_anchor=(.5,1.0));fig.tight_layout();save(fig,'08_missing_position','LocalFusion 的三个遮挡起点；每根柱在10/30/50%比例上取平均。纵轴未从零开始。')


def ablation(result,summary):
    names=['baseline','text_only','no_cross','no_gate','full']
    aliases=['Baseline','Text only','No cross','No gate','LocalFusion']
    fig,axs=plt.subplots(1,2,figsize=(10.5,3.65))
    for ax,kind,key,title in [(axs[0],'clean','macro_f1','完整输入 · Macro-F1'),(axs[1],'missing_mean','mae','模拟缺失 · MAE')]:
        vals=[result['variants'][n][kind][key] for n in names]
        ax.barh(np.arange(5),vals,color=[COL['base'],COL['T'],'#B2A3C3','#C3A7B8',COL['ours']],height=.58,zorder=3)
        ax.set_yticks(np.arange(5),aliases);ax.invert_yaxis();ax.set_xlim(.48,.66 if key=='macro_f1' else .72)
        for i,v in enumerate(vals):ax.text(v+.003,i,f'{v:.3f}',va='center',fontsize=8)
        ax.set_xlabel('Macro-F1' if key=='macro_f1' else 'MAE（越低越好）');axstyle(ax);panel(ax,'A' if key=='macro_f1' else 'B',title)
    fig.tight_layout(w_pad=3);save(fig,'09_ablation','Valid 五种已训练变体的 ensemble 对照。No cross 同时去掉残差 LayerNorm，不能解释为纯跨模态注意力独立效应。')


def multispan(multi):
    df=pd.DataFrame([x for x in multi['scenarios'] if x['variant']=='full'])
    assert len(df)==8
    names=df.scenario.str.replace('_middle_0.3','',regex=False).str.replace('_',' ',regex=False)
    fig,ax=plt.subplots(figsize=(10.5,4.0));y=np.arange(len(df))
    for i,row in df.iterrows():
        ax.plot([row.single_accuracy,row.multispan_accuracy],[i,i],color=COL['grid'],lw=2,zorder=1)
    ax.scatter(df.single_accuracy,y,color=COL['base'],s=42,label='单段',zorder=3)
    ax.scatter(df.multispan_accuracy,y,color=COL['miss'],marker='D',s=37,label='多段',zorder=3)
    ax.set_yticks(y,names);ax.invert_yaxis();ax.set_xlabel('Accuracy');ax.set_xlim(min(df[['single_accuracy','multispan_accuracy']].min())-.025,max(df[['single_accuracy','multispan_accuracy']].max())+.045);axstyle(ax,False);panel(ax,'A','等量遮挡：单段与多段');ax.legend(frameon=False,loc='lower right')
    fig.tight_layout();save(fig,'10_multispan','Valid 八个等量遮挡条件，连接同条件单段和多段 Accuracy；多段平均下降约1.00个百分点，配对区间跨零。')


def valid_errors(pred,result):
    cats=['Negative','Neutral','Positive'];cm=np.asarray(result['variants']['full']['clean']['confusion_matrix'])
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.0))
    ax=axs[0];ax.imshow(cm,cmap=LinearSegmentedColormap.from_list('cm',['#F5F7FA',COL['ours']]),vmin=0,vmax=cm.max())
    for i in range(3):
        for j in range(3):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>150 else COL['ink'],fontsize=10)
    ax.set_xticks(range(3),cats);ax.set_yticks(range(3),cats);ax.set_xlabel('预测极性');ax.set_ylabel('真实极性');ax.tick_params(length=0);panel(ax,'A','Valid 混淆矩阵')
    err=pred[pred.true_polarity!=pred.pred_polarity]
    neutral=err.true_polarity.eq('Neutral').sum()
    weak=((err.true_polarity!='Neutral')&(err.true_intensity.abs()<=.5)).sum()
    rest=len(err)-neutral-weak
    assert len(err)==255 and (neutral,weak,rest)==(108,71,76)
    ax=axs[1];sizes=[neutral,weak,rest];ax.barh([0],sizes,left=np.r_[0,np.cumsum(sizes)[:-1]],color=[COL['base'],COL['miss'],COL['ours']],height=.35)
    for i,(n,x) in enumerate(zip(sizes,np.r_[0,np.cumsum(sizes)[:-1]])):
        ax.text(x+n/2,0,f'{n}\n{n/255:.1%}',ha='center',va='center',color='white',fontsize=9)
    ax.set_yticks([]);ax.set_xlim(0,255);ax.set_xlabel('错误样本数');axstyle(ax,False);panel(ax,'B','255 个错误的互斥分组')
    ax.legend(['真实中性','弱非中性 |y|≤0.5','其他'],loc='lower center',bbox_to_anchor=(.5,-.27),ncol=3,frameon=False)
    fig.tight_layout(w_pad=2);save(fig,'11_valid_errors','Valid 完整输入 728 条，错 255 条；真实中性错误108、弱非中性错误71，两组互斥合计179/255。')


def regression(pred):
    fig,axs=plt.subplots(1,2,figsize=(10.5,3.9))
    x=pred.true_intensity.to_numpy();y=pred.pred_intensity.to_numpy();e=y-x
    ax=axs[0];ax.hexbin(x,y,gridsize=24,cmap=LinearSegmentedColormap.from_list('density',['#F5F7FA',COL['ours']]),mincnt=1);ax.plot([-3,3],[-3,3],ls='--',lw=1,color=COL['base']);ax.set(xlim=(-3,3),ylim=(-3,3),xlabel='真实强度',ylabel='预测强度');axstyle(ax,False);panel(ax,'A','Valid 强度预测')
    ax=axs[1];bins=np.linspace(-3,3,13);idx=np.digitize(x,bins)-1;means=[];maes=[];xx=[];nn=[]
    for k in range(len(bins)-1):
        z=e[idx==k]
        if len(z)>=5:xx.append((bins[k]+bins[k+1])/2);means.append(z.mean());maes.append(abs(z).mean());nn.append(len(z))
    ax.plot(xx,means,'o-',color=COL['ours'],label='平均残差（预测－真实）')
    ax.plot(xx,maes,'s-',color=COL['miss'],label='平均绝对误差')
    ax.axhline(0,color=COL['grid'],lw=1);ax.set(xlabel='真实强度分箱中心',ylabel='强度误差');axstyle(ax);panel(ax,'B','按真实强度分箱的误差');ax.legend(frameon=False)
    fig.tight_layout(w_pad=2);save(fig,'12_valid_regression','Valid 完整输入 728 条真实/预测强度；B仅展示样本数至少5的分箱，曲线无置信区间。')


def a3_predictions(pred):
    assert len(pred)==30
    probs=pred[['prob_negative','prob_neutral','prob_positive']].to_numpy();s=pred.pred_intensity.to_numpy()
    fig=plt.figure(figsize=(10.5,8.2));gs=fig.add_gridspec(1,2,width_ratios=[1.2,1],wspace=.16)
    y=np.arange(30);ax=fig.add_subplot(gs[0]);left=np.zeros(30)
    for j,(name,col) in enumerate(CLASS.items()):
        ax.barh(y,probs[:,j],left=left,color=col,height=.72,label=name);left+=probs[:,j]
    ax.set_xlim(0,1);ax.invert_yaxis();ax.set_yticks(y,[str(i).zfill(2) for i in range(1,31)]);ax.set_xlabel('分类概率');axstyle(ax,False);panel(ax,'A','附件3：三类概率');ax.legend(loc='upper center',bbox_to_anchor=(.5,1.01),frameon=False,ncol=3)
    ax2=fig.add_subplot(gs[1],sharey=ax);ax2.axvline(0,color=COL['grid'],lw=1);colors=[CLASS[q] for q in pred.pred_polarity]
    ax2.hlines(y,0,s,color=colors,lw=1.5);ax2.scatter(s,y,c=colors,s=20,zorder=3);ax2.set_xlim(-3,3);ax2.set_xlabel('预测强度');ax2.tick_params(axis='y',left=False,labelleft=False);axstyle(ax2,False);panel(ax2,'B','附件3：预测强度')
    save(fig,'13_a3_predictions','附件3全部30条无标签预测：概率和回归强度为两个独立输出。编号08分类Positive而强度为负，保留原始模型结果；此图不表示准确率。')


def paired_example(valid,ensemble):
    names=list(ensemble['scenario_names']);p=ensemble['probabilities'];labels=ensemble['labels']
    keys=['clean','T_middle_0.3','TA_middle_0.3','TAV_middle_0.3']
    ix=[names.index(k) for k in keys];m=ix[-1]
    good=p[0].argmax(1)==labels;bad=p[m].argmax(1)!=labels
    candidates=np.flatnonzero(good&bad&(valid['content'].sum(1)>=20))
    assert len(candidates)==41
    delta=p[0,np.arange(len(labels)),labels]-p[m,np.arange(len(labels)),labels]
    i=int(candidates[np.argmin(np.abs(delta[candidates]-np.median(delta[candidates])))])
    assert i==351 and np.array_equal(valid['sample_ids'],ensemble['sample_ids'])
    span=valid['artificial_spans'][4,i]
    fig=plt.figure(figsize=(10.5,5.1));gs=fig.add_gridspec(2,2,width_ratios=[1.35,1],height_ratios=[1,1],wspace=.22,hspace=.35)
    ax=fig.add_subplot(gs[:,0]);colors=ListedColormap(['#E9EDF0','#AABED1',COL['miss']])
    strip=np.zeros((4*3,50),dtype=int)
    for row,mods in enumerate([[],[0],[0,1],[0,1,2]]):
        for modality in range(3):
            r=row*3+modality
            strip[r,valid['content'][i]]=1
            if modality in mods:strip[r,span]=2
    ax.imshow(strip,aspect='auto',cmap=colors,interpolation='nearest',vmin=0,vmax=2)
    for r in (2.5,5.5,8.5):ax.axhline(r,color='white',lw=4)
    ax.set_yticks(np.arange(12),['Text','Audio','Vision']*4)
    ax.set_xticks([0,9,19,29,39,49],[1,10,20,30,40,50]);ax.set_xlabel('对齐位置');ax.tick_params(length=0);ax.spines[:].set_visible(False)
    for row,lab in enumerate(['完整','仅文本缺失','文本+语音缺失','三模态缺失']):
        ax.text(50,row*3+1,lab,va='center',fontsize=8.5)
    ax.set_xlim(-.5,59);panel(ax,'A','同一样本的遮挡位置')
    ax2=fig.add_subplot(gs[0,1]);vals=p[ix,i,:];x=np.arange(4);w=.22
    for j,(c,colour) in enumerate(CLASS.items()):ax2.bar(x+(j-1)*w,vals[:,j],w,color=colour,label=c,zorder=3)
    ax2.set_xticks(x,['完整','仅T','T+A','T+A+V']);ax2.set_ylabel('分类概率');ax2.set_ylim(0,.65);axstyle(ax2);panel(ax2,'B','极性概率变化');ax2.legend(frameon=False,ncol=3,loc='upper right')
    ax3=fig.add_subplot(gs[1,1]);strength=ensemble['strength'][ix,i]
    ax3.plot(x,strength,'o-',color=COL['ours'],lw=1.8);ax3.axhline(ensemble['target'][i],color=COL['base'],ls='--',lw=1,label='真实强度')
    ax3.set_xticks(x,['完整','仅T','T+A','T+A+V']);ax3.set_ylabel('预测强度');axstyle(ax3);panel(ax3,'C','强度变化');ax3.legend(frameon=False)
    save(fig,'14_paired_mask_example',f'Valid样本序号{i+1}（ID {valid["sample_ids"][i]}）；从有效内容至少20位置、完整输入正确、TAV中段30%遮挡后错误的41条中，按真实类概率下降的中位数选取。仅展示个例，不作总体效应。')


def information_transfer():
    """Exact structural paths at a missing text position; no estimated weights."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig,ax=plt.subplots(figsize=(10.5,4.45));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    def rect(x,y,w,h,s,fc,fs=9):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.006,rounding_size=.009',
                                   edgecolor=COL['grid'],facecolor=fc,linewidth=1))
        ax.text(x+w/2,y+h/2,s,ha='center',va='center',fontsize=fs)
    def arrow(p,q,color=COL['base'],style='-|>',lw=1.1):
        ax.add_patch(FancyArrowPatch(p,q,arrowstyle=style,mutation_scale=9,linewidth=lw,
                                    color=color,shrinkA=1.5,shrinkB=1.5))
    ax.text(.025,.945,'A  对齐位置 $t$ 的输入状态',fontsize=10.5)
    ax.text(.38,.945,'B  缺口处的信息传递',fontsize=10.5)
    ax.text(.735,.945,'C  汇总与预测',fontsize=10.5)
    rows=[(.73,'Text',COL['T']),( .54,'Audio',COL['A']),(.35,'Vision',COL['V'])]
    for y,name,color in rows:
        ax.text(.025,y+.06,name,va='center',fontsize=9,color=color)
        for j,(x,label) in enumerate([(.12,'$t-1$'),(.20,'$t$'),(.28,'$t+1$')]):
            absent=name=='Text' and j==1
            rect(x,y,.062,.12,'缺口' if absent else label,COL['miss'] if absent else {'Text':'#EAF0F6','Audio':'#FBF1E3','Vision':'#EDF5EA'}[name],8.5)
    # The missing token and neighboring text positions enter the depthwise temporal convolution.
    rect(.40,.665,.13,.14,'Text 缺口表示\n+ 邻域卷积','#EAF0F6')
    arrow((.262,.79),(.40,.735),COL['miss']);arrow((.342,.78),(.40,.78),COL['T'])
    rect(.40,.48,.13,.12,'Audio 可观测 key','#FBF1E3')
    rect(.40,.315,.13,.12,'Vision 可观测 key','#EDF5EA')
    # Route from the t cells below their right-hand neighbours, then into the observed-key boxes.
    ax.plot([.231,.231,.38],[.54,.475,.475],color=COL['A'],lw=1.1)
    arrow((.38,.475),(.40,.54),COL['A'])
    ax.plot([.231,.231,.38],[.35,.285,.285],color=COL['V'],lw=1.1)
    arrow((.38,.285),(.40,.375),COL['V'])
    rect(.57,.48,.135,.16,'同位置 cross-attention\nText query ← A / V', '#F1EDF6',8.4)
    arrow((.53,.73),(.57,.59),COL['T']);arrow((.53,.54),(.57,.54),COL['A']);arrow((.53,.375),(.57,.51),COL['V'])
    rect(.745,.69,.22,.12,'三路内容位置 attention pooling','#F1EDF6',8.5)
    rect(.745,.49,.22,.12,'样本级 gate\n表示/覆盖率/unknown率','#F1EDF6',8.2)
    rect(.745,.285,.105,.12,'极性三分类','#F1EDF6')
    rect(.86,.285,.105,.12,'强度回归','#F1EDF6')
    arrow((.705,.56),(.745,.75),COL['ours']);arrow((.855,.69),(.855,.61),COL['ours'])
    arrow((.855,.49),(.80,.405),COL['ours']);arrow((.855,.49),(.91,.405),COL['ours'])
    ax.text(.025,.075,'红色为已知人工缺口；箭头表示允许的信息路径，不编码实测权重。模型直接预测，没有缺失特征重构。',fontsize=8.5)
    save(fig,'15_information_transfer','结构示意：文本位置t缺失、声画位置t可观测时，文本缺口表示与相邻位置进入局部卷积，跨模态交互只以可观测声画为key；之后才池化并作样本级门控。箭头不表示实际注意力权重。')


def main():
    setup()
    valid=np.load(first('local_fusion/20260925T125343675756Z/valid_states.npz'))
    per=pd.read_csv(first('ensemble_valid/*/per_scenario.csv'))
    result=json.loads(first('ensemble_valid/*/result.json').read_text())
    pred=pd.read_csv(first('final_delivery/*/valid_clean_predictions.csv'))
    a3pred=pd.read_csv(first('final_delivery/*/attachment3_predictions.csv'))
    multi=json.loads(first('new_multispan_valid/*/result.json').read_text())
    summary=json.loads(first('local_fusion_summary/*/result.json').read_text())
    ensemble=np.load(first('ensemble_valid/*/full_ensemble_valid.npz'))
    source(ROOT/'model/scripts/run_local_fusion.py')
    source(Path(__file__))
    data_portrait(valid);mask_example(valid);a3_masks();architecture();training_curves()
    missing_figures(per,result);ablation(result,summary);multispan(multi)
    valid_errors(pred,result);regression(pred);a3_predictions(a3pred);paired_example(valid,ensemble);information_transfer()
    entries=[]
    for name,caption in CAPTIONS.items():
        p=FIG/f'{name}.png'
        entries.append({'figure':str(p.relative_to(WORK)),'sha256':sha(p),'bytes':p.stat().st_size,'caption':caption})
    from PIL import Image, ImageDraw
    tiles=[]
    for item in entries:
        p=WORK/item['figure'];im=Image.open(p).convert('RGB');im.thumbnail((520,310))
        tile=Image.new('RGB',(540,345),'white');tile.paste(im,((540-im.width)//2,12))
        ImageDraw.Draw(tile).text((12,322),p.stem,fill=COL['ink']);tiles.append(tile)
    overview=Image.new('RGB',(1620,1725),'#EDF0F2')
    for i,tile in enumerate(tiles):overview.paste(tile,((i%3)*540,(i//3)*345))
    overview.save(FIG/'contact_sheet.png',optimize=True)
    derived=[{'path':str(p.relative_to(ROOT)),'sha256':sha(p)} for p in sorted(DATA.glob('*'))]
    manifest={'renderer':str(Path(__file__).relative_to(ROOT)),'dpi':600,'font':'Noto Sans CJK SC / STIX','figures':entries,'sources':SOURCE,'derived_data':derived,
              'scope':'Frozen Q2 model and existing valid evidence; no training or model selection; Attachment 3 input/prediction has no labels.'}
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(f'Created {len(entries)} figures, {sum(x["bytes"] for x in entries)/1e6:.2f} MB')


if __name__=='__main__': main()
