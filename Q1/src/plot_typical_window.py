"""Draw the locked focus window using experiment exports and original video frames."""
from pathlib import Path
from platform_tools import media_tool
import argparse
import csv
import io
import json
import subprocess

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

BLUE='#235d82'; ORANGE='#b86b26'; GREEN='#337763'; GRAY='#e6e9ec'


def draw(root, experiment, output):
    root, experiment, output=map(Path,(root,experiment,output))
    output.mkdir(parents=True,exist_ok=True)
    detail=json.loads((experiment/'window_details.json').read_text('utf-8'))
    focus=detail['windows'][1];key=detail['key']
    audio=list(csv.DictReader((experiment/'audio_observations.csv').open(encoding='utf-8-sig')))
    vision=list(csv.DictReader((experiment/'vision_observations.csv').open(encoding='utf-8-sig')))
    plt.rcParams.update({'font.family':['SimSun','DejaVu Sans'],'axes.unicode_minus':False,
        'font.size':11.5,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,
        'savefig.facecolor':'white','text.parse_math':False})
    fig=plt.figure(figsize=(8,7.4))
    grid=fig.add_gridspec(4,6,height_ratios=[.8,1.2,1.3,1.15],hspace=.82,wspace=1.05,
                        top=.955,bottom=.075,left=.095,right=.985)
    ax=fig.add_subplot(grid[0,:]);ax.axvspan(.5,1.0,color=BLUE,alpha=.09)
    for i,w in enumerate(focus['text_words']):
        start,end=np.array(w['candidate_time_us'])/1e6
        ax.broken_barh([(start,end-start)],(1-i,.42),facecolors=BLUE,alpha=.75)
        ax.text((start+end)/2,1-i+.49,f"{w['word']} ({start:.2f}–{end:.2f})",ha='center',fontsize=10)
    ax.axvline(1,color=BLUE,ls='--',lw=1)
    ax.set(xlim=(.4,1.5),ylim=(-.25,2.05),yticks=[],xticks=[.5,1,1.5],xlabel='呈现时间 / s',
           title='(a) 候选词段；阴影为窗口 [0.5, 1.0)')
    fields=['Loudness_sma3','F0semitoneFrom27.5Hz_sma3nz','HNRdBACF_sma3nz']
    titles=['响度分量','基频半音分量','HNR分量']
    for c,(field,title) in enumerate(zip(fields,titles)):
        ax=fig.add_subplot(grid[1,c*2:c*2+2])
        rows=[r for r in audio if int(r['row_index']) in focus['audio_rows']]
        ax.plot([float(r['time_sec']) for r in rows],[float(r[field]) for r in rows],color=ORANGE,lw=1)
        value=focus['audio_selected'][c]['value']
        ax.axhline(value,color='#20272e',lw=.8,ls='--')
        ax.text(.03,.98,f'均值 {value:.4f}',transform=ax.transAxes,va='top',fontsize=10,
                bbox=dict(facecolor='white',alpha=.85,edgecolor='none',pad=1.5))
        ax.set(xlim=(.5,1),xticks=[.5,.75,1],xlabel='时间 / s',title=f'(b{c+1}) {title}')
        ax.tick_params(labelsize=9)
    ax=fig.add_subplot(grid[2,:3])
    rows=[r for r in vision if int(r['row_index']) in focus['vision_rows']]
    for c,(name,col) in enumerate(zip(['face_0_x','face_0_y','face_0_z'],[BLUE,ORANGE,GREEN])):
        ax.plot([float(r['pts_sec']) for r in rows],[float(r[name]) for r in rows],'.-',color=col,label='xyz'[c],lw=.8,ms=3)
        ax.axhline(focus['vision_feature_first3'][c],color=col,ls='--',lw=.6)
    ax.set(xlim=(.5,1),xticks=[.5,.75,1],xlabel='原帧 PTS / s',ylabel='归一化坐标',title='(c) 关键点0的三坐标')
    ax.legend(ncol=3,loc='upper right',fontsize=9,frameon=False)
    ax=fig.add_subplot(grid[2,3:])
    matrix=np.array([w['word_feature_first3'] for w in focus['text_words']]+[focus['text_feature_first3']])
    bound=float(np.max(np.abs(matrix)))
    ax.imshow(matrix,cmap='Blues',vmin=0,vmax=bound,aspect='auto')
    for i in range(3):
        for j in range(3):ax.text(j,i,f'{matrix[i,j]:.4f}',ha='center',va='center',fontsize=10,color='white' if matrix[i,j]>.55*bound else '#20272e')
    ax.set(xticks=[0,1,2],xticklabels=['d0','d1','d2'],yticks=[0,1,2],yticklabels=['goal','is','窗口'],title='(d) 文本向量前三维')
    ax.tick_params(length=0,labelsize=10)
    final_dir=root/('results' if (root/'results'/key).exists() else 'dataset/samples')/key
    metadata=json.loads((final_dir/'metadata.json').read_text('utf-8'))
    video=root/metadata['original']['video_path']
    frames=[]
    for col,index in enumerate([15,19,29]):
        proc=subprocess.run([str(media_tool('ffmpeg')),'-v','error','-i',str(video),'-vf',f'select=eq(n\\,{index})',
            '-fps_mode','passthrough','-frames:v','1','-f','image2pipe','-vcodec','png','pipe:1'],capture_output=True,check=True)
        img=Image.open(io.BytesIO(proc.stdout)).convert('RGB')
        ax=fig.add_subplot(grid[3,col*2:col*2+2]);ax.imshow(img);ax.axis('off')
        pts=next(float(r['pts_sec']) for r in vision if int(r['source_frame_index'])==index)
        ax.text(.5,-.09,f'原帧 {index}；PTS {pts:.6f} s',transform=ax.transAxes,ha='center',va='top',fontsize=10)
        if col==1:ax.set_title('(e) 参与聚合的15帧中选取3帧',fontsize=11.5,pad=5)
        frames.append(dict(source_frame_index=index,pts_sec=pts))
    for ext in ['png','pdf']:
        fig.savefig(output/f'08_typical_window_features.{ext}',dpi=240,bbox_inches='tight',pad_inches=.07)
    plt.close(fig)
    (experiment/'figure_sources.json').write_text(json.dumps(dict(sample_id=detail['sample_id'],focus_window_index=1,
        audio_fields=fields,text_dimensions=[0,1,2],vision_dimensions=[0,1,2],frames=frames,
        numerical_scaling='No numerical rescaling; heatmap uses a common color scale for displayed values',
        note='Dashed feature lines are saved window means; candidate times remain automatic estimates.'),ensure_ascii=False,indent=2)+'\n','utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--experiment',type=Path)
    p.add_argument('--output',type=Path)
    a=p.parse_args();draw(a.root,a.experiment or a.root/'experiments/typical_window',a.output or a.root/'paper/figures')
