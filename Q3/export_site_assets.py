"""Export existing frozen outputs and real media for presentation; no model calls."""
from pathlib import Path
import json,csv,re,subprocess,shutil,zipfile
import numpy as np
from transformers import AutoTokenizer

source=Path('/home/yz/数学建模比赛/Q3/outputs_q3_final/attachment4_final')
out=source/'site_assets';out.mkdir(exist_ok=True)
rows=json.loads((source/'attachment4_results.json').read_text())['results']
with (source/'attachment4_windows.csv').open(encoding='utf-8-sig') as f:windows=list(csv.DictReader(f))
tok=AutoTokenizer.from_pretrained('/home/yz/数学建模比赛/why/models/bert-base-uncased',local_files_only=True,use_fast=True)
def call(args):return subprocess.check_output(args,stderr=subprocess.PIPE)
results=[]
fields=['id','raw_text','pred_class','pred_strength','p_negative','p_neutral','p_positive','main_modality','text_effect','audio_effect','vision_effect','text_effect_norm','audio_effect_norm','vision_effect_norm','text_effect_cls','audio_effect_cls','vision_effect_cls','key_window','effective_length','text_truncated','class_reg_sign_conflict','alignment_status','alignment_note','reg_key_text_fragment','cls_key_text_fragment','reg_expanded_word_display','cls_expanded_word_display','Comp_reg','Comp_cls','Suff_reg','Suff_cls','random_Comp_reg','random_Comp_cls','random_Suff_reg','random_Suff_cls','text_feature_reproduction_within_reference_atol']
for r in rows:
    sid=r['id'];dest=out/sid;dest.mkdir(exist_ok=True)
    video=Path(r['video_file']);shutil.copy2(video,dest/'video.mp4')
    probe=json.loads(call(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(video)]))
    vf=json.loads(call(['ffprobe','-v','error','-select_streams','v:0','-show_frames','-show_entries','frame=pts_time,best_effort_timestamp_time','-of','json',str(video)]))['frames']
    audioframes=json.loads(call(['ffprobe','-v','error','-select_streams','a:0','-show_frames','-show_entries','frame=best_effort_timestamp_time','-of','json',str(video)]))['frames']
    vstream=next(s for s in probe['streams'] if s['codec_type']=='video');astream=next(s for s in probe['streams'] if s['codec_type']=='audio')
    origin=float(probe['format'].get('start_time',0));duration=float(probe['format']['duration'])
    pts=np.array([float(f.get('pts_time',f['best_effort_timestamp_time']))-origin for f in vf])
    frames=[]
    for k,target in enumerate(np.linspace(float(pts[0]),float(pts[-1]),8)[1:-1]):
        index=int(np.argmin(abs(pts-target)));file=dest/f'frame-{k}.jpg'
        call(['ffmpeg','-v','error','-y','-i',str(video),'-vf',f"select='eq(n,{index})',scale=320:-2",'-vsync','0','-frames:v','1','-q:v','4',str(file)])
        frames.append({'src':f'assets/{sid}/{file.name}','time':float(pts[index]),'pts':float(pts[index]+origin),'index':index})
    pcm=np.frombuffer(call(['ffmpeg','-v','error','-i',str(video),'-map','0:a:0','-ac','1','-ar','8000','-f','f32le','pipe:1']),dtype='<f4')
    bins=np.array_split(pcm,640)
    wave={'min':[round(float(x.min()),5) if len(x) else 0 for x in bins],'max':[round(float(x.max()),5) if len(x) else 0 for x in bins],
          'rms':[round(float(np.sqrt(np.mean(x*x))),5) if len(x) else 0 for x in bins],
          'duration':len(pcm)/8000,'start':float(audioframes[0]['best_effort_timestamp_time'])-origin}
    encoded=tok(r['raw_text'],padding='max_length',truncation=True,max_length=50,return_offsets_mapping=True)
    samplewindows=[]
    for w in windows:
        if w['id']!=sid or w['valid_window']!='True':continue
        samplewindows.append({'start':int(w['window_start']),'end':int(w['window_end']),'positions':json.loads(w['effective_positions']),
          'reg':float(w['local_reg_effect']),'cls':float(w['local_cls_effect']),'maskedStrength':float(w['y_masked']),'maskedProbability':float(w['p_masked_c_star'])})
    groups=[]
    for match in re.finditer(r'\S+\s*',r['raw_text']):
        positions=[i for i,(a,b) in enumerate(encoded['offset_mapping']) if 1<=i<=r['effective_length'] and a<match.end() and b>match.start()]
        group={'text':match.group(),'start':match.start(),'end':match.end(),'positions':positions}
        for target in ['reg','cls']:
            scores=[np.mean([w[target] for w in samplewindows if p in w['positions']]) for p in positions]
            group[target]=float(np.mean(scores)) if scores and r['main_modality']=='Text' else None
        groups.append(group)
    for target in ['reg','cls']:
        total=sum(g[target] or 0 for g in groups)
        for g in groups:g[target+'Share']=(g[target]/total if total else 0) if g[target] is not None else None
    record={k:r[k] for k in fields}
    for target in ['reg','cls']:
        record[target+'Positions']=r[f'best_{target}_effective_positions'];record[target+'Start']=r[f'best_{target}_window_start'];record[target+'End']=r[f'best_{target}_window_end']
    record.update(groups=groups,windows=samplewindows,video=f'assets/{sid}/video.mp4',frames=frames,wave=wave,
         media={'duration':duration,'videoLastTime':float(pts[-1]),'width':vstream['width'],'height':vstream['height'],'fps':vstream['avg_frame_rate'],'sampleRate':astream['sample_rate'],'channels':astream['channels']},
         asrWer=r.get('blind_asr_wer'),asr=r.get('blind_asr'),mediaMappingStatus='unresolved' if r['media_mapping_required'] else 'not_requested',
         wordScoreMethod='Mean of covering window effects per token, averaged across tokens in each whitespace-delimited display word. Display shares normalized across visible content words. Not isolated-word deletion effects.')
    results.append(record);print('EXPORTED '+sid,flush=True)
(out/'data.json').write_text(json.dumps({'samples':results,'summary':{'count':20,'classCounts':{'Negative':7,'Neutral':5,'Positive':8},'modalityCounts':{'Text':17,'Audio':1,'Vision':2},'unresolved':3},'model':{'name':'M3','alpha':.75,'seed':42,'window':5,'stride':1},'displayOnly':True},ensure_ascii=False,separators=(',',':')),encoding='utf-8')
with zipfile.ZipFile(source/'site_assets.zip','w',zipfile.ZIP_DEFLATED) as z:
    for file in out.rglob('*'):
        if file.is_file():z.write(file,file.relative_to(out))
print('ASSETS_READY',flush=True)
