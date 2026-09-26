"""Render all 11 Q1 figures from frozen measurements on the school server.

Usage: /opt/miniconda3/bin/python src/render_q1.py
No training, feature extraction, experiment recomputation, or source-data writes.
"""
from pathlib import Path
import csv
import hashlib
import io
import json
import platform
import shutil
import subprocess
import sys
import wave
import warnings

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parents[1]
DATA = BASE/'source_data/q1'
FINAL = BASE/'final'
DERIVED = BASE/'source_data/plot_values'
PREVIEW = BASE/'previews'
C = dict(text='#4C78A8', audio='#E28E2C', vision='#59A14F', shared='#8C6BB1',
         warning='#C96A62', neutral='#7A7A7A', ink='#2B2B2B', line='#DDE2E7', bg='#F5F7FA')
WIDTH = 6.5  # 165.1 mm: the font sizes below are final publication sizes.
RECORDS = []


def js(path):
    return json.loads((DATA/path).read_text('utf-8-sig'))


def rows(path):
    with (DATA/path).open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_sources():
    manifest = js('manifest.json')
    for entry in manifest['files']:
        path = DATA/entry['path']
        if digest(path) != entry['sha256']:
            raise ValueError(f"Input hash mismatch: {entry['path']}")
    return len(manifest['files'])


def setup():
    global FONT
    for path in (BASE/'assets/fonts').glob('*.otf'):
        font_manager.fontManager.addfont(str(path))
    FONT = font_manager.findfont('Noto Sans CJK SC', fallback_to_default=False)
    font_manager.findfont('STIXGeneral', fallback_to_default=False)
    plt.rcParams.update({
        'font.family': 'Noto Sans CJK SC', 'mathtext.fontset': 'stix',
        'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 10.5,
        'axes.titleweight': 'medium', 'axes.titlelocation': 'left', 'axes.titlepad': 10,
        'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 8.5,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .8,
        'axes.edgecolor': C['neutral'], 'text.color': C['ink'], 'axes.labelcolor': C['ink'],
        'xtick.color': C['ink'], 'ytick.color': C['ink'], 'grid.color': C['line'],
        'grid.linewidth': .55, 'legend.frameon': False, 'axes.unicode_minus': False,
        'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
        'lines.linewidth': 1.3, 'lines.markersize': 4, 'text.parse_math': False,
        'figure.constrained_layout.h_pad': .10, 'figure.constrained_layout.w_pad': .08,
        'figure.constrained_layout.hspace': .10, 'figure.constrained_layout.wspace': .10,
    })
    for directory in [FINAL, DERIVED, PREVIEW]:
        directory.mkdir(parents=True, exist_ok=True)


def panel(ax, letter, title):
    ax.set_title(f'{letter}  {title}', loc='left', fontsize=10.5, fontweight='medium')


def grid(ax, axis='y'):
    ax.set_axisbelow(True)
    ax.grid(axis=axis)


def legend(ax, **kwargs):
    return ax.legend(handlelength=1.6, columnspacing=1.0, **kwargs)


def save(fig, name, values, sources, note):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    outside = []
    texts = []
    hidden = set()
    for ax in fig.axes:
        for axis in [ax.xaxis, ax.yaxis]:
            lo, hi = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks()+axis.get_minor_ticks():
                if not ax.axison or not axis.get_visible() or not lo-1e-10 <= tick.get_loc() <= hi+1e-10:
                    hidden.update([tick.label1, tick.label2])
            if not ax.axison or not axis.get_visible():
                hidden.add(axis.get_offset_text())
    for item in fig.findobj(matplotlib.text.Text):
        if item in hidden or not item.get_visible() or not item.get_text().strip():
            continue
        box = item.get_window_extent(renderer)
        if box.width == 0 or box.height == 0:
            continue
        texts.append({'text': item.get_text(), 'size': item.get_fontsize(),
                      'bbox': [round(v, 2) for v in box.extents]})
        if box.x0 < -1 or box.y0 < -1 or box.x1 > fig.bbox.width+1 or box.y1 > fig.bbox.height+1:
            outside.append(item.get_text())
    if outside:
        raise ValueError(f'{name}: clipped text: {outside}')
    if min(t['size'] for t in texts) < 8:
        raise ValueError(f'{name}: font size below 8 pt')
    overlaps=[]
    for i,first in enumerate(texts):
        a=first['bbox']
        for second in texts[i+1:]:
            b=second['bbox']
            dx=min(a[2],b[2])-max(a[0],b[0])
            dy=min(a[3],b[3])-max(a[1],b[1])
            if dx>1 and dy>1:
                overlaps.append({'first':first['text'],'second':second['text'],'intersection':[round(dx,2),round(dy,2)]})
    filename = FINAL/f'{name}.png'
    fig.savefig(filename, dpi=600, facecolor='white')
    fig.savefig(PREVIEW/f'{name}.png', dpi=160, facecolor='white')
    plt.close(fig)
    payload = {'figure': name, 'sources': sources, 'note': note, 'values': values}
    (DERIVED/f'{name}.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2)+'\n', 'utf-8')
    with Image.open(filename) as im:
        dims, dpi = im.size, im.info.get('dpi')
        white = all(im.convert('RGB').getpixel(p) == (255,255,255) for p in [(0,0),(dims[0]-1,0),(0,dims[1]-1)])
    RECORDS.append({'name': name, 'pixels': dims, 'dpi': dpi, 'white_corners': white,
                    'sha256': digest(filename), 'font_min_pt': min(t['size'] for t in texts),
                    'source_files': sources, 'note': note, 'text_bounds': texts,'text_overlap_candidates':overlaps})
    print(f'Rendered {name}: {dims[0]} x {dims[1]}', flush=True)


def method():
    fig, ax = plt.subplots(figsize=(WIDTH, 4.65))
    fig.subplots_adjust(left=.025, right=.975, bottom=.025, top=.975)
    ax.set(xlim=(0,10), ylim=(0,7.0)); ax.axis('off')
    def box(x,y,w,h,title,body,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.03,rounding_size=.06',
                                   fc=C['bg'], ec=C['line'], lw=1))
        ax.plot([x+.15,x+w-.15],[y+h-.12]*2,color=color,lw=1.8)
        ax.text(x+w/2,y+h-.42,title,ha='center',va='center',color=color,fontsize=10,weight='medium')
        ax.text(x+w/2,y+(.22 if h<=1 else .40),body,ha='center',va='center',fontsize=9,linespacing=1.55)
    def arrow(start,end):
        ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=10,lw=.9,color=C['neutral']))
    for x,title,body,col in [(.12,'Text  文本','官方文本 → BERT\n768维',C['text']),
                              (3.44,'Audio  音频','16 kHz → openSMILE\n25维',C['audio']),
                              (6.76,'Vision  视觉','原生帧 → FaceMesh\n1404维',C['vision'])]:
        box(x,5.35,3.1,1.48,title,body,col)
        arrow((x+1.55,5.30),(x+1.55,4.92))
    box(.12,3.45,9.74,1.40,'共享时间基准与质量门控',
        '原帧 PTS / 音轨起点 → 共同呈现时间\n原文–ASR 有序匹配 · 词置信度 / VAD · 有效人脸观测',C['shared'])
    arrow((5,3.40),(5,3.02))
    box(.12,1.60,9.74,1.35,'0.50 s 窗口聚合',
        '文本：词段交叠加权     音频 / 视觉：有效观测均值\n同步保留各模态来源索引',C['shared'])
    arrow((5,1.55),(5,1.17))
    box(.12,.10,9.74,1.00,'标准化输出',
        '特征张量 + 时间掩码 + 三模态掩码 + 来源映射',C['shared'])
    save(fig,'01_method',{'dimensions':{'text':768,'audio':25,'vision':1404},'window_sec':.5},
         ['results/statistics.json','results/sample_181201990630/alignment.json'],
         'Mechanism diagram of the implemented Q1 feature and alignment pipeline; no predictive fusion or attention added.')


def coverage():
    stats = js('results/statistics.json'); n=stats['time_windows']
    fig, axes = plt.subplots(1,2,figsize=(WIDTH,3.0),layout='constrained',gridspec_kw={'width_ratios':[1.2,1]})
    mods=['text','audio','vision','audio_observed']; labels=['文本','有效语音','人脸几何','完整音频']
    values=[stats['valid_windows'][m] for m in mods]; pct=np.array(values)/n*100
    ax=axes[0]; ax.barh(range(4),[100]*4,color=C['bg'],height=.54)
    bars=ax.barh(range(4),pct,color=[C['text'],C['audio'],C['vision'],C['neutral']],height=.54)
    for i,(p,v) in enumerate(zip(pct,values)):
        ax.text(2,i,f'{v}/{n}  ·  {p:.2f}%',va='center',fontsize=8.5,color=C['ink'],
                bbox=dict(facecolor='white',alpha=.90,edgecolor='none',pad=1.5))
    ax.set(yticks=range(4),yticklabels=labels,xlim=(0,100),xlabel='真实窗口覆盖率 (%)',xticks=[0,50,100])
    ax.invert_yaxis(); panel(ax,'A','可用观测覆盖'); grid(ax,'x')
    ax=axes[1]; qs=[f'Q{i}' for i in range(7)]; counts=[stats['primary_quality_counts'].get(q,0) for q in qs]
    bars=ax.bar(qs,counts,color=[C['neutral'],C['neutral']]+[C['warning']]*5,width=.62)
    ax.bar_label(bars,padding=4,fontsize=8.5)
    ax.set(ylim=(0,62),ylabel='样本数 (总计100条)',yticks=[0,20,40,60]); panel(ax,'B','自动主质量候选'); grid(ax)
    save(fig,'02_coverage_quality',{'denominator':n,'modalities':mods,'valid':values,'quality':dict(zip(qs,counts))},
         ['results/statistics.json'],'Q codes retain the original automatic quality taxonomy; they are not manual ground truth.')


def diagnostics():
    rs=rows('results/automatic_diagnostics_100.csv')
    fig, axes=plt.subplots(2,1,figsize=(WIDTH,4.9),layout='constrained',sharex=True)
    ax=axes[0]
    for q,col,marker in [('Q0',C['text'],'o'),('Q1',C['neutral'],'^'),('Q2',C['warning'],'x'),('Q6',C['warning'],'s')]:
        group=[r for r in rs if r['quality_candidate']==q and r['text_comparison_eligible']=='True']
        ax.scatter([int(r['number']) for r in group],[float(r['match_ratio']) for r in group],s=20,color=col,marker=marker,label=f'{q} (n={len(group)})',linewidths=.8)
    for threshold in [.5,.8]:
        ax.axhline(threshold,color=C['neutral'],ls='--',lw=1)
        ax.text(101,threshold,f'{threshold:.2f}',va='center',ha='left',fontsize=8,color=C['neutral'])
    ax.set(xlim=(0,108),ylim=(-.07,1.30),yticks=[0,.5,.8,1],ylabel='有序词匹配率')
    panel(ax,'A','原文与 ASR 的内容对应'); legend(ax,ncol=4,loc='upper center'); grid(ax)
    ax=axes[1]; values=[float(r['face_valid_ratio']) for r in rs]
    ax.bar([int(r['number']) for r in rs],values,width=.8,color=C['vision'])
    missing=[int(r['number']) for r in rs if float(r['face_valid_ratio'])==0]
    ax.scatter(missing,[0]*len(missing),s=16,color=C['warning'],marker='x',label=f'无有效人脸帧：{len(missing)}条',zorder=5)
    ax.set(ylim=(-.06,1.25),xlabel='样本编号',ylabel='人脸有效帧比例',yticks=[0,.5,1],xticks=[1,20,40,60,80,100])
    panel(ax,'B','视觉观测覆盖'); legend(ax,loc='upper right'); grid(ax)
    save(fig,'03_automatic_diagnostics',rs,['results/automatic_diagnostics_100.csv'],
         'Text comparison uses eligible samples only. Missing face observations are marked, not interpreted as emotions.')


def extract_frame(key,index):
    dest=DERIVED/'frames'/f'{key}_{index}.png'; dest.parent.mkdir(parents=True,exist_ok=True)
    ffmpeg=shutil.which('ffmpeg')
    if not ffmpeg: raise RuntimeError('FFmpeg is required for original-frame extraction')
    proc=subprocess.run([ffmpeg,'-v','error','-i',str(DATA/f'data/raw/{key}.mp4'),
        '-vf',f'select=eq(n\\,{index})','-fps_mode','passthrough','-frames:v','1','-f','image2pipe','-vcodec','png','pipe:1'],
        capture_output=True,check=True)
    im=Image.open(io.BytesIO(proc.stdout)).convert('RGB'); im.save(dest)
    return im


def case(key,name,normal):
    meta=js(f'results/{key}/metadata.json'); align=js(f'results/{key}/alignment.json')
    quality=js(f'results/{key}/quality.json'); old=js(f'results/{name}_source.json')
    audit=next(x for x in js('evidence/asr_audit.json')['samples'] if x['sample_id']==meta['sample_id'])
    z=np.load(DATA/f'results/{key}/features.npz'); duration=meta['original']['duration_sec']
    with wave.open(str(DATA/f'native/{key}/audio_16k.wav'),'rb') as wav:
        rate=wav.getframerate(); sound=np.frombuffer(wav.readframes(wav.getnframes()),dtype='<i2')/32768
    fig=plt.figure(figsize=(WIDTH,7.0),layout='constrained')
    spec=fig.add_gridspec(5,1,height_ratios=[.65,1.1,1.25,.82,2.0])
    head=fig.add_subplot(spec[0]); head.axis('off')
    head.text(0,.96,'官方：'+meta['official_text'],va='top',fontsize=9)
    head.text(0,.55,'ASR：'+meta['asr_text'],va='top',fontsize=9,color=C['neutral'] if normal else C['warning'])
    qm=quality['metrics']; ratio=qm['official_match_ratio']; valid=int(z['native_vision_valid'].sum())
    head.text(0,.13,f"{quality['quality_flag']} 候选  ·  词匹配 {qm['ordered_matched_units']}/{qm['official_normalized_units']} = {ratio:.2f}  ·  人脸有效帧 {valid}/{len(z['native_vision_valid'])}",va='top',fontsize=8.5)
    axa=fig.add_subplot(spec[1]); stride=max(1,len(sound)//5000); ts=np.arange(len(sound))/rate
    axa.plot(ts[::stride],sound[::stride],color=C['audio'],lw=.7)
    for v in audit['vad_intervals']: axa.axvspan(v['start'],v['end'],color=C['audio'],alpha=.10)
    axa.set(ylabel='归一化幅值'); panel(axa,'A','音频波形与 VAD'); axa.tick_params(labelbottom=False)
    axb=fig.add_subplot(spec[2],sharex=axa); words=align['words'] if normal else audit['words']; intervals=[]
    for i,w in enumerate(words):
        start=w.get('start_sec') if normal else w.get('start'); end=w.get('end_sec') if normal else w.get('end')
        if start is None or end is None or end<=start: continue
        lane=i%3; color=C['text']
        axb.broken_barh([(start,end-start)],(lane,.40),facecolors=color,alpha=.65)
        axb.text((start+end)/2,lane+.46,w['word'].strip(),ha='center',va='bottom',fontsize=8.5)
        intervals.append({'word':w['word'].strip(),'start':start,'end':end})
    axb.set(ylim=(-.15,3.2),yticks=[]); axb.tick_params(labelbottom=False)
    panel(axb,'B','通过门控的官方词段' if normal else 'ASR 参照词段（未写入官方文本特征）')
    axc=fig.add_subplot(spec[3],sharex=axa)
    for j,mod in enumerate(['text','audio','vision']):
        for k,(l,u) in enumerate(z['time_index_us']/1e6):
            axc.add_patch(Rectangle((l,2-j),u-l,.60,facecolor=C[mod] if z[mod+'_mask'][k] else C['line'],edgecolor='white',lw=.6))
    axc.set(yticks=[2.3,1.3,.3],yticklabels=['Text','Audio','Vision'],ylim=(-.15,2.8),xlabel='呈现时间 (s)')
    panel(axc,'C','窗口掩码（灰色表示模态不可用）')
    for ax in [axa,axb,axc]:
        ax.set_xlim(0,duration)
        for time in np.arange(.5,duration,.5): ax.axvline(time,color=C['line'],lw=.55,zorder=0)
    framespec=spec[4].subgridspec(1,3,wspace=.06); frames=[]
    for j,frame in enumerate(old['frames']):
        index=frame['source_frame_index']; actual=frame['pts_sec']; ax=fig.add_subplot(framespec[j])
        ax.imshow(extract_frame(key,index)); ax.axis('off')
        if j==0: panel(ax,'D','原始视频帧')
        ax.text(.5,-.06,f'帧 {index} · PTS {actual:.2f} s',transform=ax.transAxes,ha='center',va='top',fontsize=8.5)
        frames.append({'source_frame_index':index,'pts_sec':actual})
    values={'sample_id':meta['sample_id'],'duration_sec':duration,'quality':quality,'words':intervals,
            'frames':frames,'time_index_us':z['time_index_us'].tolist(),
            'masks':{m:z[m+'_mask'].astype(int).tolist() for m in ['text','audio','vision']},
            'waveform_time_sec':ts[::stride].tolist(),'waveform_amplitude':sound[::stride].tolist()}
    z.close()
    save(fig,name,values,[f'results/{key}/{x}' for x in ['metadata.json','alignment.json','quality.json','features.npz']]+
         [f'data/raw/{key}.mp4',f'native/{key}/audio_16k.wav','evidence/asr_audit.json',f'results/{name}_source.json'],
         'Every video frame is extracted by its original frame index. Word boundaries and VAD remain automatic estimates.')


def text_experiments():
    metrics=rows('experiments/text/metrics.csv'); tokens=rows('experiments/text/token_cosines.csv')
    changes=rows('experiments/text/representation_changes.csv'); ids=js('experiments/text/summary.json')['changed_ids']
    # Both perturbations are textual, so use one semantic hue with different marks and line styles.
    styles=[('B',C['text'],'o','-'),('C',C['text'],'s','--')]
    fig,axes=plt.subplots(2,1,figsize=(WIDTH,4.5),layout='constrained',gridspec_kw={'height_ratios':[.8,1.2]})
    ax=axes[0]; counts=[int(r['changed_samples']) for r in metrics]
    bars=ax.barh(range(3),counts,color=[C['neutral'],C['text'],C['text']],height=.55)
    bars[2].set_hatch('///'); bars[2].set_edgecolor('white')
    ax.bar_label(bars,labels=[f'{v} / 100' for v in counts],padding=5,fontsize=8.5)
    ax.set(yticks=range(3),yticklabels=['A 原文','B 去身份注释','C 再去独立引号'],xlim=(0,5.1),xticks=range(5),xlabel='修改样本数')
    ax.invert_yaxis(); panel(ax,'A','文本预处理范围'); grid(ax,'x')
    ax=axes[1]; selected={v:[r for r in tokens if r['sample_id']==ids[0] and r['variant']==v] for v in 'BC'}
    for v,color,marker,ls in styles:
        ys=[float(r['cosine']) for r in selected[v]]
        ax.plot(range(len(ys)),ys,color=color,marker=marker,ls=ls,lw=1.8,label=f'{v} 对 A',mfc='white' if v=='C' else color)
        other=[float(r['cosine']) for r in selected['C' if v=='B' else 'B']]
        for j,y in enumerate(ys):
            ax.annotate(f'{y:.2f}',(j,y),xytext=(0,9 if y>other[j] else -15),textcoords='offset points',ha='center',fontsize=8.5)
    ax.axhline(1,color=C['neutral'],ls=':',lw=1)
    ax.set(xticks=range(len(selected['B'])),xticklabels=[r['text'] for r in selected['B']],ylim=(.72,1.06),ylabel='与原文词向量的余弦相似度')
    panel(ax,'B','Reagan 案例：四个共同正文词'); legend(ax,ncol=2,loc='upper center'); grid(ax)
    save(fig,'06_text_preprocessing_features',{'counts':counts,'token_comparison':selected},
         ['experiments/text/metrics.csv','experiments/text/token_cosines.csv','experiments/text/summary.json'],
         'A = original; B = identity annotations removed; C = B plus standalone quotation marks removed.')
    fig,axes=plt.subplots(2,1,figsize=(WIDTH,4.6),layout='constrained',sharex=True)
    xs=np.arange(4); plotted={}
    for v,color,marker,ls in styles:
        selected=[next(r for r in changes if r['sample_id']==sid and r['variant']==v) for sid in ids]; plotted[v]=selected
        for ax,key in zip(axes,['mean_token_cosine','relative_l2']):
            ys=[float(r[key]) for r in selected]; offset=-.17 if v=='B' else .17
            bars=ax.bar(xs+offset,ys,width=.30,color=color,label=f'{v} 对 A',alpha=1 if v=='B' else .5)
            if v=='C':
                for b in bars: b.set_hatch('///'); b.set_edgecolor('white')
            ax.bar_label(bars,labels=[f'{y:.2f}' for y in ys],padding=4,fontsize=8.5)
    axes[0].set(ylim=(0,1.48),yticks=[0,.5,1],ylabel='平均余弦相似度'); axes[0].axhline(1,color=C['neutral'],lw=1,ls=':')
    panel(axes[0],'A','共同正文 Token 的方向变化'); legend(axes[0],ncol=2,loc='upper center')
    axes[1].set(ylim=(0,.72),ylabel='向量相对 L2 变化量',xticks=xs,xticklabels=['S1','S2','S3','S4'],xlabel='受影响样本（与原图样本顺序一致）')
    panel(axes[1],'B','正文向量的相对变化')
    for ax in axes: grid(ax)
    save(fig,'07_text_preprocessing_sensitivity',{'sample_order':ids,'measurements':plotted},
         ['experiments/text/representation_changes.csv','experiments/text/summary.json'],
         'Only the four affected samples are shown; cosine and relative L2 keep independent axes. Zero means unchanged for L2.')


def typical_window():
    detail=js('experiments/typical_window/window_details.json'); focus=detail['windows'][detail['focus_window_index']]; key=detail['key']
    audio=[r for r in rows('experiments/typical_window/audio_observations.csv') if int(r['row_index']) in focus['audio_rows']]
    vision=[r for r in rows('experiments/typical_window/vision_observations.csv') if int(r['row_index']) in focus['vision_rows']]
    fig=plt.figure(figsize=(WIDTH,7.7),layout='constrained')
    spec=fig.add_gridspec(4,2,height_ratios=[.85,1.25,1.2,1.4])
    ax=fig.add_subplot(spec[0,:]); ax.axvspan(.5,1,color=C['shared'],alpha=.09)
    for i,w in enumerate(focus['text_words']):
        start,end=np.array(w['candidate_time_us'])/1e6; lane=1-i
        ax.broken_barh([(start,end-start)],(lane,.38),facecolors=C['text'],alpha=.75)
        ax.text((start+end)/2,lane+.43,f"{w['word']}  ·  交叠 {w['overlap_us']/1e6:.2f} s",ha='center',va='bottom',fontsize=8.5)
    ax.axvline(1,color=C['shared'],ls='--',lw=1)
    ax.set(xlim=(.4,1.45),ylim=(-.1,1.95),yticks=[],xticks=[.5,1,1.25],xlabel='呈现时间 (s)')
    panel(ax,'A','词段与窗口 [0.50, 1.00) 的交叠')
    fields=['Loudness_sma3','F0semitoneFrom27.5Hz_sma3nz','HNRdBACF_sma3nz']
    labels=['响度 (sone)','基频半音 (基准27.5 Hz)','HNR (dB)']
    sub=spec[1,:].subgridspec(1,3,wspace=.10)
    for i,(field,label) in enumerate(zip(fields,labels)):
        ax=fig.add_subplot(sub[i]); ys=[float(r[field]) for r in audio]; value=focus['audio_selected'][i]['value']
        ax.plot([float(r['time_sec']) for r in audio],ys,color=C['audio'],lw=1.3)
        ax.axhline(value,color=C['neutral'],ls='--',lw=1)
        ax.set(xlim=(.5,1),xticks=[.5,.75,1],xlabel='时间 (s)',ylabel=label)
        spread=max(ys)-min(ys)
        ax.set_ylim(min(ys)-.08*spread,max(ys)+.60*spread)
        ax.yaxis.set_major_locator(MaxNLocator(4)); grid(ax)
        ax.text(.04,.96,f'均值 {value:.2f}',transform=ax.transAxes,fontsize=8.5,va='top',
                bbox=dict(facecolor='white',edgecolor='none',pad=1))
        panel(ax,'B' if i==0 else '', '声学观测' if i==0 else '')
    ax=fig.add_subplot(spec[2,0]); times=[float(r['pts_sec']) for r in vision]
    for i,(coordinate,ls,marker) in enumerate(zip('xyz',['-','--',':'],['o','s','^'])):
        ys=[float(r[f'face_0_{coordinate}']) for r in vision]
        ax.plot(times,ys,color=C['vision'],ls=ls,marker=marker,ms=2.5,label=coordinate)
        ax.axhline(focus['vision_feature_first3'][i],color=C['neutral'],ls=ls,lw=.6,alpha=.75)
    ax.set(xlim=(.5,1),xticks=[.5,.75,1],xlabel='原帧 PTS (s)',ylabel='归一化坐标')
    panel(ax,'C','关键点 0 的三坐标'); legend(ax,ncol=3,loc='upper center',bbox_to_anchor=(.5,1.02)); ax.margins(y=.25); grid(ax)
    ax=fig.add_subplot(spec[2,1]); matrix=np.array([w['word_feature_first3'] for w in focus['text_words']]+[focus['text_feature_first3']])
    cmap=LinearSegmentedColormap.from_list('text_blue',['#F5F7FA',C['text']]); lo=min(0,float(matrix.min())); hi=float(matrix.max())
    ax.imshow(matrix,cmap=cmap,vmin=lo,vmax=hi,aspect='auto')
    for i in range(3):
        for j in range(3): ax.text(j,i,f'{matrix[i,j]:.3f}',ha='center',va='center',fontsize=9,color='white' if (matrix[i,j]-lo)/(hi-lo)>.65 else C['ink'])
    ax.set(xticks=[0,1,2],xticklabels=['d0','d1','d2'],yticks=[0,1,2],yticklabels=['goal','is','窗口'],xlabel='BERT 分量（显示3 / 768维）')
    ax.tick_params(length=0); panel(ax,'D','文本交叠加权结果')
    for spine in ax.spines.values(): spine.set_visible(False)
    sub=spec[3,:].subgridspec(1,3,wspace=.05); frames=[]
    for i,index in enumerate([15,19,29]):
        ax=fig.add_subplot(sub[i]); ax.imshow(extract_frame(key,index)); ax.axis('off')
        pts=next(float(r['pts_sec']) for r in vision if int(r['source_frame_index'])==index)
        if i==0: ax.set_title('参与聚合的原始帧',fontsize=9.5)
        ax.text(.5,-.07,f'帧 {index} · PTS {pts:.2f} s',transform=ax.transAxes,ha='center',va='top',fontsize=8.5)
        frames.append({'source_frame_index':index,'pts_sec':pts})
    save(fig,'08_typical_window_features',{'focus':focus,'audio':audio,'vision':vision,'frames':frames,'heatmap_range':[lo,hi]},
         ['experiments/typical_window/window_details.json','experiments/typical_window/audio_observations.csv',
          'experiments/typical_window/vision_observations.csv',f'data/raw/{key}.mp4'],
         'Only real measurements are plotted. Text weights are 5/9 and 4/9; 50 acoustic rows and 15 original frames contribute. Three decimal places distinguish small BERT components.')


def alignment():
    summary=rows('experiments/alignment/shift_summary.csv'); words=rows('experiments/alignment/shift_words.csv')
    parameters=rows('experiments/alignment/parameter_summary.csv')
    fig,axes=plt.subplots(1,2,figsize=(WIDTH,3.25),layout='constrained',gridspec_kw={'width_ratios':[1.3,1]})
    ax=axes[0]; ecdfs={}
    for r,ls in zip(summary,['-','--',':']):
        delta=float(r['shift_sec']); values=np.sort([float(w['max_residual_sec']) for w in words if w['status']=='matched' and float(w['shift_sec'])==delta])
        assert len(values)==int(r['valid_time_pairs'])
        ecdfs[str(delta)]=values.tolist()
        ax.step(values,100*np.arange(1,len(values)+1)/len(values),where='post',color=C['warning'],ls=ls,lw=1.6,label=f'{delta:g} s (n={len(values)})')
    ax.set_xscale('symlog',linthresh=.02,linscale=1)
    ax.set(ylim=(0,103),xlabel='最大端点平移残差 (s)',ylabel='累计比例 (%)',xticks=[0,.01,.1,1,10])
    ax.set_xticklabels(['0','0.01','0.1','1','10']); ax.set_xlim(0,max(max(v) for v in ecdfs.values())*1.08)
    ax.text(.03,.97,'0–0.02 s 线性；其后对数',transform=ax.transAxes,fontsize=8,va='top')
    panel(ax,'A','全分布平移残差'); legend(ax,loc='lower right'); grid(ax)
    ax=axes[1]; xs=np.arange(3); width=.34
    for offset,field,color,label in [(-width/2,'lost_words',C['warning'],'相对原解码丢失'),(width/2,'added_words',C['neutral'],'平移后新增')]:
        bars=ax.bar(xs+offset,[int(r[field]) for r in summary],width,color=color,label=label)
        ax.bar_label(bars,padding=4,fontsize=8.5)
    ax.set(xticks=xs,xticklabels=[r['shift_sec'] for r in summary],xlabel='输入前补静音 (s)',ylabel='规范化词数',ylim=(0,180))
    panel(ax,'B','解码词内容变化'); legend(ax,loc='upper right'); grid(ax)
    save(fig,'09_alignment_shift',{'summary':summary,'ecdf_max_residual_sec':ecdfs},
         ['experiments/alignment/shift_summary.csv','experiments/alignment/shift_words.csv'],
         'The complete residual distribution is shown, including the tail formerly beyond 0.25 s. Horizontal scale is linear to 0.02 s, logarithmic thereafter.')
    selected=[next(r for r in parameters if r['configuration']==name) for name in ['window_0p25','baseline','window_1p0']]
    fig,axes=plt.subplots(1,2,figsize=(WIDTH,3.0),layout='constrained'); xs=np.arange(3)
    ax=axes[0]; vals=[float(r['joint_coverage_percent']) for r in selected]
    bars=ax.bar(xs,vals,color=C['shared'],width=.55); ax.bar_label(bars,fmt='%.2f',padding=5,fontsize=8.5)
    ax.set(xticks=xs,xticklabels=['0.25','0.50','1.00'],xlabel='窗口宽度 (s)',ylabel='时长加权联合覆盖 (%)',ylim=(0,80))
    panel(ax,'A','有效窗口覆盖'); grid(ax)
    ax=axes[1]
    for mod,marker,label in [('audio','o','Audio'),('vision','s','Vision')]:
        vals=[float(r[mod+'_nrmse']) for r in selected]; count=int(selected[0][mod+'_nrmse_samples'])
        ax.plot(xs,vals,color=C[mod],marker=marker,label=f'{label} (n={count})',lw=1.8)
        for j,v in enumerate(vals): ax.annotate(f'{v:.2f}',(j,v),xytext=(0,7),textcoords='offset points',ha='center',fontsize=8.5)
    ax.set(xticks=xs,xticklabels=['0.25','0.50','1.00'],xlabel='窗口宽度 (s)',ylabel='归一化平滑损失',ylim=(0,1.14))
    panel(ax,'B','原生变化的保留代价'); legend(ax,loc='lower right'); grid(ax)
    save(fig,'10_alignment_window_tradeoff',selected,['experiments/alignment/parameter_summary.csv'],
         'Coverage is time-weighted. Audio and vision losses are measured against native observations, not prediction accuracy; no optimum is asserted.')
    curves=rows('experiments/alignment/typical_curves.csv')
    fig,axes=plt.subplots(2,3,figsize=(WIDTH,4.15),layout='constrained',sharex=True,sharey='row')
    for col,(config,width) in enumerate([('window_0p25',.25),('baseline',.5),('window_1p0',1)]):
        for row,(mod,label) in enumerate([('audio','响度 (sone)'),('vision','归一化唇点纵坐标差')]):
            ax=axes[row,col]; native=[r for r in curves if r['modality']==mod and r['kind']=='native']
            ax.scatter([float(r['time_sec']) for r in native],[float(r['value']) for r in native],s=4,color=C['neutral'],alpha=.55,rasterized=True)
            pooled=[r for r in curves if r['modality']==mod and r['kind']==config]
            for r in pooled: ax.hlines(float(r['value']),float(r['time_sec']),float(r['end_sec']),color=C[mod],lw=1.8)
            if col==0: ax.set_ylabel(label)
            if row==0: panel(ax,chr(65+col),f'{width:.2f} s 窗口')
            else: panel(ax,chr(68+col),f'{width:.2f} s 窗口'); ax.set_xlabel('呈现时间 (s)')
            ax.set(xlim=(0,4.5),xticks=[0,2,4]); grid(ax)
    fig.legend(handles=[Line2D([],[],color=C['audio'],lw=1.8,label='Audio 窗口均值'),
                        Line2D([],[],color=C['vision'],lw=1.8,label='Vision 窗口均值'),
                        Line2D([],[],color=C['neutral'],marker='o',ls='',ms=3,label='原生有效观测')],
               loc='outside lower center',ncol=3,fontsize=8.5)
    save(fig,'11_alignment_native_curves',curves,['experiments/alignment/typical_curves.csv'],
         'All three window widths use identical row-wise vertical scales and the same original sample. Horizontal segments are real window means.')


def finish(source_count,caught):
    report={'host':platform.node(),'platform':platform.platform(),'python':sys.executable,
            'python_version':sys.version,'numpy':np.__version__,'matplotlib':matplotlib.__version__,
            'font_path':FONT,'font_family':'Noto Sans CJK SC','math_font':'STIX',
            'width_mm':WIDTH*25.4,'source_files_verified':source_count,'figure_count':len(RECORDS),
            'warnings':[str(w.message) for w in caught],'figures':RECORDS,
            'script_sha256':digest(Path(__file__))}
    (BASE/'render_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n','utf-8')
    font=ImageFont.truetype(FONT,24)
    thumb_w,thumb_h=520,620
    sheet=Image.new('RGB',(3*thumb_w,4*thumb_h),'#F5F7FA'); painter=ImageDraw.Draw(sheet)
    for i,record in enumerate(RECORDS):
        x=(i%3)*thumb_w; y=(i//3)*thumb_h
        im=Image.open(PREVIEW/f"{record['name']}.png").convert('RGB'); im.thumbnail((thumb_w-24,thumb_h-62))
        sheet.paste(im,(x+(thumb_w-im.width)//2,y+42+(thumb_h-62-im.height)//2))
        painter.text((x+14,y+10),record['name'],fill=C['ink'],font=font)
    sheet.save(BASE/'Q1_figures_overview.png')


def main():
    setup(); count=check_sources()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        method(); coverage(); diagnostics()
        case('sample_181201990630','04_normal_correspondence',True)
        case('sample_841d2f0b2bb5','05_mismatch_case',False)
        text_experiments(); typical_window(); alignment()
        assert check_sources()==count
    finish(count,caught)
    print(f'Complete: {len(RECORDS)} figures, {count} unchanged inputs, {len(caught)} warnings.',flush=True)


if __name__=='__main__':
    main()
