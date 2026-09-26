"""Render measured alignment diagnostics; no model inference or feature mutation."""
from pathlib import Path
import csv, hashlib, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__import__('os').environ.get('Q1_ALIGNMENT_OUTPUT', ROOT/'experiments/alignment')).resolve()
FIG=(ROOT/'paper/figures') if (ROOT/'results').is_dir() else ROOT/'figures'
def rows(name):return list(csv.DictReader((OUT/name).open(encoding='utf-8-sig')))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def setup():
    font=ROOT/'tools/fonts/NotoSansCJKsc-Regular.otf'
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':'Noto Sans CJK SC','mathtext.fontset':'stix',
        'font.size':8,'axes.labelsize':9,'axes.titlesize':9,'xtick.labelsize':8,'ytick.labelsize':8,
        'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,
        'axes.labelcolor':'#2B2B2B','text.color':'#2B2B2B','axes.edgecolor':'#7A7A7A',
        'savefig.facecolor':'white','pdf.fonttype':42,'axes.unicode_minus':False})
def save(fig,name):
    FIG.mkdir(parents=True,exist_ok=True)
    for ext in ['pdf','png']:fig.savefig(FIG/f'{name}.{ext}',dpi=600,bbox_inches='tight',pad_inches=.06)
    plt.close(fig)
def main():
    setup();summary=rows('shift_summary.csv');words=rows('shift_words.csv');params=rows('parameter_summary.csv')
    colors=['#4C78A8','#8C6BB1','#59A14F']
    fig,ax=plt.subplots(1,2,figsize=(6.8,2.65),layout='constrained',gridspec_kw={'width_ratios':[1.15,1]})
    tail=[]
    for r,color in zip(summary,colors):
        delta=float(r['shift_sec']);x=np.sort([float(w['max_residual_sec']) for w in words if w['status']=='matched' and float(w['shift_sec'])==delta])
        ax[0].step(x,100*np.arange(1,len(x)+1)/len(x),where='post',color=color,lw=1.3,label=f'平移{delta:g} s，n={len(x)}')
        tail.append(f'{delta:g} s：{100*np.mean(x>.25):.1f}%')
    ax[0].set(xlim=(0,.25),ylim=(0,101),xlabel='最大端点平移残差 / s',ylabel='累计比例 / %',title='A  可匹配且时间有效的词')
    ax[0].legend(loc='lower right',frameon=False)
    ax[0].text(.20,.58,'超出右界的比例\n'+'；'.join(tail),transform=ax[0].transAxes,fontsize=7)
    x=np.arange(3);w=.34
    for shift,field,color,label in [(-w/2,'lost_words','#C96A62','相对原解码丢失'),(w/2,'added_words','#7A7A7A','平移后新增')]:
        bars=ax[1].bar(x+shift,[int(r[field]) for r in summary],w,color=color,label=label)
        ax[1].bar_label(bars,padding=3,fontsize=8)
    ax[1].set(xticks=x,xticklabels=['0.25','0.5','1'],xlabel='输入前补静音 / s',ylabel='规范化词数',ylim=(0,150),title='B  解码内容也会变化')
    ax[1].legend(loc='upper right',frameon=False,fontsize=7)
    save(fig,'09_alignment_shift')
    selected=[next(r for r in params if r['configuration']==name) for name in ['window_0p25','baseline','window_1p0']]
    fig,ax=plt.subplots(1,2,figsize=(6.8,2.45),layout='constrained');x=np.arange(3)
    bars=ax[0].bar(x,[float(r['joint_coverage_percent']) for r in selected],color='#8C6BB1',width=.55)
    ax[0].bar_label(bars,fmt='%.2f',padding=3)
    ax[0].set(xticks=x,xticklabels=['0.25','0.5','1'],xlabel='窗口宽度 / s',ylabel='时长加权联合覆盖 / %',ylim=(0,80),title='A  有效窗口覆盖')
    for mod,color,label in [('audio','#E28E2C','语音，96条'),('vision','#59A14F','视觉，90条')]:
        values=[float(r[mod+'_nrmse']) for r in selected]
        ax[1].plot(x,values,'o-',color=color,label=label,lw=1.3,ms=4)
        for j,y in enumerate(values):ax[1].annotate(f'{y:.3f}',(j,y),xytext=(0,6),textcoords='offset points',ha='center',fontsize=8)
    ax[1].set(xticks=x,xticklabels=['0.25','0.5','1'],xlabel='窗口宽度 / s',ylabel='归一化平滑损失',ylim=(0,1.08),title='B  原生变化的保留代价')
    ax[1].legend(frameon=False,loc='lower right')
    save(fig,'10_alignment_window_tradeoff')
    curves=rows('typical_curves.csv');fig,axes=plt.subplots(2,3,figsize=(6.8,3.25),sharex=True,sharey='row',layout='constrained')
    for col,(name,width) in enumerate([('window_0p25',.25),('baseline',.5),('window_1p0',1)]):
        for row,(mod,color,label) in enumerate([('audio','#E28E2C','响度 / sone'),('vision','#59A14F','归一化唇点纵坐标差')]):
            ax=axes[row,col];native=[r for r in curves if r['modality']==mod and r['kind']=='native']
            ax.scatter([float(r['time_sec']) for r in native],[float(r['value']) for r in native],s=3,c='#7A7A7A',alpha=.6,label='原生有效观测',rasterized=True)
            pooled=[r for r in curves if r['modality']==mod and r['kind']==name]
            for k,r in enumerate(pooled):ax.hlines(float(r['value']),float(r['time_sec']),float(r['end_sec']),color=color,lw=1.6,label='窗口均值' if k==0 else None)
            if col==0:ax.set_ylabel(label)
            if row==0:ax.set_title(f'{chr(65+col)}  {width:g} s窗口')
            else:ax.set_xlabel('原素材时间 / s')
            ax.set_xlim(0,4.5)
    axes[0,0].legend(frameon=False,fontsize=7)
    save(fig,'11_alignment_native_curves')
    anomalies=[]
    for p in sorted((OUT/'decodes').glob('*.json')):
        d=json.loads(p.read_text('utf-8'));delta=d['signature']['shift_sec']
        for i,w in enumerate(d['words']):
            if 0<=w['start']<w['end']<=delta:
                anomalies.append(dict(sample_id=d['signature']['sample_id'],shift_sec=delta,word_index=i,
                    word=w['word'],start_sec=w['start'],end_sec=w['end'],decode=p.name))
    with (OUT/'inserted_silence_anomalies.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['sample_id','shift_sec','word_index','word','start_sec','end_sec','decode']);writer.writeheader();writer.writerows(anomalies)
    sources={'figures':{'09_alignment_shift':['shift_words.csv','shift_summary.csv'],
        '10_alignment_window_tradeoff':['parameter_summary.csv'], '11_alignment_native_curves':['typical_curves.csv']},
        'source_sha256':{name:sha(OUT/name) for name in ['shift_words.csv','shift_summary.csv','parameter_summary.csv','typical_curves.csv']},
        'script_sha256':sha(Path(__file__)), 'font':'Noto Sans CJK SC; OFL license in tools/fonts/LICENSE.txt',
        'scope':'Descriptive whole-cohort measurements, no confidence bands or predictive accuracy claims.'}
    (OUT/'figure_sources.json').write_text(json.dumps(sources,ensure_ascii=False,indent=2)+'\n','utf-8')
    print('Alignment figures, source hashes and anomaly table written; see project AGENTS.md.')
if __name__=='__main__':main()
