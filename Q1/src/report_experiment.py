"""Plot only the measured attachment-1 feature sensitivity experiment."""
from pathlib import Path
import csv,json,re,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
BASE=Path(__file__).resolve().parent; SOURCE=ROOT/'experiments/text'; RELEASE=ROOT/'paper'
FIG=RELEASE/'figures'; DATA=SOURCE
plt.rcParams.update({'font.family':'SimSun','axes.unicode_minus':False,'font.size':12,
                     'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,
                     'svg.fonttype':'path','text.parse_math':False,'savefig.facecolor':'white'})
BLUE,ORANGE='#235d82','#b86b26'

def load(name): return list(csv.DictReader((SOURCE/name).open(encoding='utf-8-sig')))

def save(fig,name):
    chinese=[t for t in fig.findobj(match=matplotlib.text.Text) if re.search(r'[\u4e00-\u9fff]',t.get_text())]
    for _ in range(10):
        fig.canvas.draw(); width=fig.get_tightbbox(fig.canvas.get_renderer()).width+.12
        desired=12*width/(16.5/2.54)
        if all(abs(t.get_fontsize()-desired)<.002 for t in chinese): break
        for t in chinese: t.set_fontsize(desired); t.set_fontweight('normal')
    for ext in ['pdf','png']: fig.savefig(FIG/f'{name}.{ext}',dpi=300,bbox_inches='tight',pad_inches=.06)
    plt.close(fig)

def main():
    metrics=load('metrics.csv'); tokens=load('token_cosines.csv'); rows=load('representation_changes.csv')
    summary=json.loads((SOURCE/'summary.json').read_text('utf-8')); ids=summary['changed_ids']
    fig,axs=plt.subplots(2,1,figsize=(7.5,6.0),layout='constrained')
    bars=axs[0].bar(range(3),[int(r['changed_samples']) for r in metrics],color=['#9aa5ac',BLUE,ORANGE],width=.55)
    axs[0].bar_label(bars,labels=['0 / 100','1 / 100','4 / 100'],padding=5)
    axs[0].set(xticks=range(3),xticklabels=['A 原文','B 去身份注释','C 再去独立引号'],ylim=(0,5.2),yticks=range(6),ylabel='修改样本数 / 条',title='(a) 附件一：100条样本的处理范围')
    values={v:[r for r in tokens if r['sample_id']==ids[0] and r['variant']==v] for v in 'BC'}
    for v,c,m in [('B',BLUE,'o'),('C',ORANGE,'s')]:
        ys=[float(r['cosine']) for r in values[v]]
        other=[float(r['cosine']) for r in values['C' if v=='B' else 'B']]
        axs[1].plot(range(4),ys,color=c,marker=m,label=f'{v} 对 A')
        for j,y in enumerate(ys): axs[1].annotate(f'{y:.3f}',(j,y),xytext=(0,10 if y>other[j] else -17),textcoords='offset points',ha='center',color=c,fontsize=10)
    axs[1].axhline(1,color='#7a8388',ls='--',lw=1)
    axs[1].set(xticks=range(4),xticklabels=[r['text'] for r in values['B']],ylim=(.74,1.025),ylabel='与原文词向量的余弦相似度',title='(b) Reagan案例：四个共同正文词')
    axs[1].legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,.96)); axs[1].grid(axis='y',alpha=.2)
    save(fig,'06_text_preprocessing_features')

    fig,axs=plt.subplots(2,1,figsize=(7.5,5.7),layout='constrained'); x=np.arange(4)
    for v,c,off in [('B',BLUE,-.16),('C',ORANGE,.16)]:
        selected=[next(r for r in rows if r['sample_id']==sid and r['variant']==v) for sid in ids]
        for ax,key in zip(axs,['mean_token_cosine','relative_l2']):
            ys=[float(r[key]) for r in selected]; bars=ax.bar(x+off,ys,width=.3,color=c,label=f'{v} 对 A')
            ax.bar_label(bars,labels=[f'{y:.3f}' for y in ys],padding=3,fontsize=10)
    for ax in axs: ax.set(xticks=x,xticklabels=['S1','S2','S3','S4']); ax.grid(axis='y',alpha=.15)
    axs[0].set(ylim=(0,1.28),yticks=np.arange(0,1.01,.2),ylabel='共同正文Token平均余弦',title='(a) 四条受影响样本：表示方向变化')
    axs[0].legend(frameon=False,ncol=2,loc='upper center'); axs[0].axhline(1,color='#7a8388',ls='--',lw=1)
    axs[1].set(ylim=(0,.72),ylabel='正文向量相对变化量',title='(b) 相对变化量：0表示向量完全相同',xlabel='S1至S4按正文所列样本顺序')
    save(fig,'07_text_preprocessing_sensitivity')
    print('Published two figures and attachment-1-only data/code.')

if __name__=='__main__': main()
