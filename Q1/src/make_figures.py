"""Generate publication figures from the locked arrays and source media only."""
from pathlib import Path
from platform_tools import media_tool
import sys,json,csv,wave,subprocess,io,textwrap,re
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'paper'
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from PIL import Image
plt.rcParams.update({'font.family':'SimSun','axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'path','pdf.fonttype':42,'text.parse_math':False,'savefig.facecolor':'white'})
BLUE='#235d82';ORANGE='#b86b26';GREEN='#337763';GRAY='#e6e9ec';INK='#20272e'
def read(p):
 p=p.replace('data/','results/',1) if p.startswith('data/') else p
 return json.loads((ROOT/p).read_text('utf-8-sig'))
stats=read('data/statistics.json')
def save(fig,name):
 # Compensate for the exact tight-bounding-box scaling used by LaTeX:
 # at a 165 mm text width, Chinese vector annotations are 12 PDF points.
 chinese=[obj for obj in fig.findobj(match=matplotlib.text.Text) if re.search(r'[\u4e00-\u9fff]',obj.get_text())]
 for obj in chinese:obj.set_fontweight('normal');obj.set_fontsize(13.5)
 for _ in range(8):
  fig.canvas.draw();width=fig.get_tightbbox(fig.canvas.get_renderer()).width+.12
  desired=12*width/(16.5/2.54)
  if all(abs(obj.get_fontsize()-desired)<.002 for obj in chinese):break
  for obj in chinese:obj.set_fontsize(desired)
 for ext in ['png','pdf']:fig.savefig(OUT/'figures'/f'{name}.{ext}',dpi=240,bbox_inches='tight',pad_inches=.06,metadata={'Creator':'Q1 reproducible figures'} if ext=='pdf' else None)
 plt.close(fig)
def write(name,obj):(ROOT/'results'/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n','utf-8')
def csvout(name,rows):
 with (ROOT/'results'/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def method():
 fig,ax=plt.subplots(figsize=(7.5,4.4));ax.set(xlim=(0,10),ylim=(0,5.5));ax.axis('off')
 nodes=[(.2,3.95,9.6,1.2,'1  特征定义与提取','原始文本 / 16 kHz音轨 / 原生视频帧与真实PTS\nBERT 768维 · 声学25维 · 人脸几何1404维'),(.2,2.25,9.6,1.2,'2  时序对齐规则','共同呈现基准 → 文本对应检查与质量门控 → 0.5秒窗口\n文本交叠加权 · 音频与视觉有效观测均值'),(.2,.55,9.6,1.2,'3  标准化输出','特征张量 + 时间掩码 + 三模态掩码 + 来源索引\n100条样本NPZ / 文字与来源JSON / 全量汇总CSV')]
 for (x,y,w,h,title,body),col in zip(nodes,[BLUE,ORANGE,GREEN]):
  ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.04,rounding_size=.05',fc='#f5f7f8',ec=col,lw=1.1))
  ax.text(x+w/2,y+h-.24,title,ha='center',va='center',fontsize=12,fontweight='bold',color=col)
  ax.text(x+w/2,y+.43,body,ha='center',va='center',fontsize=10,linespacing=1.55,color=INK)
 for y in [3.95,2.25]:ax.add_patch(FancyArrowPatch((5,y-.06),(5,y-.47),arrowstyle='-|>',mutation_scale=15,color=INK,lw=1.2))
 ax.text(5,.12,'自动检测：ASR与原文词序差异；人脸有效帧与窗口掩码',ha='center',va='center',fontsize=9.2,color=INK)
 save(fig,'01_method')
 write('method_nodes.json',[dict(title=t,description=d) for x,y,w,h,t,d in nodes])

def coverage():
 fig,axs=plt.subplots(1,2,figsize=(7.5,3.3),gridspec_kw={'width_ratios':[1.08,1]},layout='constrained')
 names=['文本','有效语音','人脸几何','完整音频观测'];vals=[stats['valid_windows'][k] for k in ['text','audio','vision','audio_observed']]
 y=np.arange(4);axs[0].barh(y,[1627]*4,color=GRAY,height=.56);axs[0].barh(y,vals,color=[BLUE,ORANGE,GREEN,'#77848e'],height=.56)
 for j,v in enumerate(vals):axs[0].text(30,j,f'{v}/1627  ({v/1627:.1%})',va='center',color='white',fontsize=9)
 axs[0].set(yticks=y,yticklabels=names,xlim=(0,1670),xlabel='有效窗口数',title='(a) 真实窗口中的\n可用观测');axs[0].invert_yaxis()
 qs=[f'Q{i}' for i in range(7)];counts=[stats['primary_quality_counts'].get(q,0) for q in qs]
 axs[1].bar(qs,counts,color=[BLUE,BLUE,ORANGE,ORANGE,ORANGE,ORANGE,'#77848e'],width=.62)
 for i,n in enumerate(counts):axs[1].text(i,n+.8,str(n),ha='center',fontsize=9)
 axs[1].set(ylim=(0,60),ylabel='样本数（分母100）',title='(b) 自动主质量\n候选')
 save(fig,'02_coverage_quality');csvout('coverage_chart.csv',[dict(modality=n,valid=v,denominator=1627,proportion=v/1627) for n,v in zip(names,vals)])
 csvout('quality_chart.csv',[dict(quality=q,count=n,denominator=100) for q,n in zip(qs,counts)])

def automatic_diagnostics():
 rows=list(csv.DictReader((ROOT/'results/automatic_diagnostics_100.csv').open(encoding='utf-8-sig')))
 fig,axs=plt.subplots(2,1,figsize=(7.5,5.5),layout='constrained')
 for q,col,marker in [('Q0',BLUE,'o'),('Q1',GREEN,'^'),('Q2','#a14d49','x'),('Q6',ORANGE,'s')]:
  rs=[r for r in rows if r['quality_candidate']==q and r['text_comparison_eligible']=='True']
  axs[0].scatter([int(r['number']) for r in rs],[float(r['match_ratio']) for r in rs],s=22,color=col,marker=marker,label=f'{q} ({len(rs)})')
 for threshold in [.5,.8]:axs[0].axhline(threshold,color='#77848e',ls='--',lw=.8)
 axs[0].set(xlim=(0,101),ylim=(-.06,1.24),yticks=[0,.2,.4,.6,.8,1],ylabel='有序词匹配率',title='(a) 原文与ASR的内容对应指标')
 axs[0].legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,1),frameon=False,fontsize=9)
 axs[0].tick_params(labelbottom=False)
 vals=[float(r['face_valid_ratio']) for r in rows]
 axs[1].bar([int(r['number']) for r in rows],vals,width=.8,color=GREEN)
 axs[1].set(xlim=(0,101),ylim=(-.03,1.16),xlabel='样本编号',ylabel='人脸有效帧比例',title='(b) 各视频的人脸观测覆盖')
 axs[1].text(1,1.07,'有效帧20472/23241；10条视频无有效人脸帧',va='center',fontsize=10,color=INK)
 save(fig,'03_automatic_diagnostics')

def case(sid,name,normal):
 rows=list(csv.DictReader((ROOT/'results/summary_100.csv').open(encoding='utf-8-sig')));r=next(r for r in rows if r['sample_id']==sid);key=r['key']
 meta=read(f'results/{key}/metadata.json');a=read(f'results/{key}/alignment.json');z=np.load(ROOT/f'results/{key}/features.npz')
 ar=next(s for s in read('evidence/asr_audit.json')['samples'] if s['sample_id']==sid)
 wav=ROOT/'native'/key/'audio_16k.wav'
 with wave.open(str(wav),'rb') as w:rate=w.getframerate();waveform=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2')/32768
 d=float(r['duration_sec']);fig=plt.figure(figsize=(7.5,7.5));grid=fig.add_gridspec(5,3,height_ratios=[1.3,1.2,1.15,.95,1.48],hspace=.6,left=.095,right=.99,bottom=.09,top=.97)
 title=fig.add_subplot(grid[0,:]);title.axis('off')
 title.text(0,.94,f"样本 {sid}  |  {d:.3f} s  |  自动候选 {r['quality_candidate']}",fontsize=10.5,fontweight='bold',va='top')
 title.text(0,.66,'官方：'+meta['official_text'],fontsize=9.2,va='top')
 title.text(0,.38,'ASR：'+meta['asr_text'],fontsize=13.5,va='top')
 metrics=read(f'results/{key}/quality.json')['metrics']
 title.text(0,.10,f"有序词匹配率：{metrics['ordered_matched_units']}/{metrics['official_normalized_units']} = {metrics['official_match_ratio']:.2f}；有效人脸帧：{int(z['native_vision_valid'].sum())}/{len(z['native_vision_valid'])}",fontsize=9.2,va='top',color=GREEN if normal else '#a14d49')
 ax0=fig.add_subplot(grid[1,:]);stride=max(1,len(waveform)//3500);times=np.arange(len(waveform))/rate
 ax0.plot(times[::stride],waveform[::stride],color=ORANGE,lw=.45)
 for v in ar['vad_intervals']:ax0.axvspan(v['start'],v['end'],color=ORANGE,alpha=.12)
 ax0.set(ylabel='波形振幅',xlim=(0,d));ax0.tick_params(labelbottom=False);ax0.text(.01,.9,'淡色区域：自动VAD',transform=ax0.transAxes,fontsize=8)
 ax1=fig.add_subplot(grid[2,:],sharex=ax0)
 words=a['words'] if normal else ar['words']
 for i,w in enumerate(words):
  start=w.get('start_sec') if normal else w.get('start');end=w.get('end_sec') if normal else w.get('end')
  if start is None or end is None or end<=start:continue
  lane=i%3;ax1.broken_barh([(start,end-start)],(lane,.55),facecolors=BLUE if normal else '#bca97b',alpha=.8)
  ax1.text((start+end)/2,lane+.63,w['word'].strip(),fontsize=8,ha='center')
 ax1.set(ylim=(-.15,3.28),yticks=[],ylabel='官方词候选' if normal else 'ASR词参照');ax1.tick_params(labelbottom=False)
 ax2=fig.add_subplot(grid[3,:],sharex=ax0)
 for j,(mod,col) in enumerate([('text',BLUE),('audio',ORANGE),('vision',GREEN)]):
  for k,(l,u) in enumerate(z['time_index_us']/1e6):ax2.add_patch(Rectangle((l,2-j),(u-l),.66,fc=col if z[mod+'_mask'][k] else GRAY,ec='white',lw=.6))
 ax2.set(yticks=[2.33,1.33,.33],yticklabels=['T','A','V'],ylim=(-.1,2.85),xlabel='呈现时间 / s')
 ax2.text(1.0,1.04,'彩色=模态mask 1；灰色=模态mask 0',ha='right',transform=ax2.transAxes,fontsize=8)
 frames=[]
 for j,target in enumerate([.65,d*.5,d-.55]):
  pts=z['source_video_pts_us']/1e6;idx=int(np.argmin(abs(pts-target)));actual=float(pts[idx])
  ff=media_tool('ffmpeg');video=ROOT/meta['original']['video_path']
  proc=subprocess.run([str(ff),'-v','error','-i',str(video),'-vf',f'select=eq(n\\,{idx})','-fps_mode','passthrough','-frames:v','1','-f','image2pipe','-vcodec','png','pipe:1'],capture_output=True)
  if proc.returncode:raise RuntimeError(proc.stderr.decode('utf-8','replace'))
  img=Image.open(io.BytesIO(proc.stdout)).convert('RGB');frame_name=f'{name}_frame{j+1}.png';img.save(OUT/'figures'/frame_name)
  axi=fig.add_subplot(grid[4,j]);axi.imshow(img);axi.axis('off');axi.text(.5,-.05,f'原帧 {idx}\nPTS {actual:.3f} s',fontsize=8.5,ha='center',va='top',transform=axi.transAxes)
  k=min(int(actual/.5),len(z['time_mask'])-1);frames.append(dict(frame_file=frame_name,source_frame_index=idx,pts_sec=actual,window_index=k,window_sec=(z['time_index_us'][k]/1e6).tolist(),text_words=a['window_source_indices']['text_official_word_indices'][k],audio_rows=a['window_source_indices']['audio_native_feature_indices'][k],vision_rows=a['window_source_indices']['vision_native_feature_indices'][k]))
 for ax in [ax0,ax1,ax2]:
  for t in np.arange(0,d,.5):ax.axvline(t,color='#8d99a2',lw=.45,alpha=.3,zorder=0)
 save(fig,name)
 write(name+'_source.json',dict(sample_id=sid,key=key,duration_sec=d,source=meta['original']['video_path'],source_sha256=meta['source_sha256'],official_text=meta['official_text'],asr_text=meta['asr_text'],quality_candidate=r['quality_candidate'],frames=frames,word_intervals=words,note='视频帧来自原始材料，文本异常依据自动有序词匹配指标；所有绘制词边界仍是模型估计。'))
 csvout(name+'_waveform.csv',[dict(time_sec=float(times[i]),amplitude=float(waveform[i])) for i in range(0,len(waveform),stride)])
 csvout(name+'_windows.csv',[dict(window=k,start_sec=l/1e6,end_sec=u/1e6,time_mask=1,text_mask=int(z['text_mask'][k]),audio_mask=int(z['audio_mask'][k]),vision_mask=int(z['vision_mask'][k]),text_word_indices=json.dumps(a['window_source_indices']['text_official_word_indices'][k]),audio_row_indices=json.dumps(a['window_source_indices']['audio_native_feature_indices'][k]),source_frame_indices=json.dumps(a['window_source_indices']['vision_source_frame_indices'][k])) for k,(l,u) in enumerate(z['time_index_us'])])
 z.close()
def main():
 method();coverage();automatic_diagnostics()
 case('-UuX1xuaiiE$_$3','04_normal_correspondence',True)
 case('-iRBcNs9oI8$_$6','05_mismatch_case',False)
 print('Generated five automatic-detection figures and all chart/case source data.')
if __name__=='__main__':main()
