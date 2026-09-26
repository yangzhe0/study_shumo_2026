"""Attachment 1 only: blind ASR screening before any forced alignment."""
import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
from pathlib import Path
import json, re, subprocess, hashlib, argparse
import numpy as np
import pandas as pd
import torch, torchaudio, soundfile as sf
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

ROOT = Path('/home/yz/数学建模比赛')
MEDIA = ROOT/'题目/E题数据/附件1-数据集原始多模态样本/MOSEI数据集部分原始视频-100条'
OUT = ROOT/'Q3/outputs_q3_final/attachment1_mapping_check10'
MODEL = ROOT/'why/models/wav2vec2-base-960h'
WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")

def save(p, x):
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def run(args):
    return subprocess.check_output(args, stderr=subprocess.PIPE)

def norm(s):
    return [m.group().upper().replace('’', "'") for m in WORD.finditer(s)]

def distance(a, b):
    row = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(nxt[-1]+1, row[j]+1, row[j-1]+(x!=y)))
        row = nxt
    return row[-1]

def load_model():
    torch.set_num_threads(4)
    processor = Wav2Vec2Processor.from_pretrained(MODEL, local_files_only=True)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL, local_files_only=True).eval()
    model.requires_grad_(False)
    return processor, model

def screen():
    OUT.mkdir(exist_ok=True)
    old = json.loads((ROOT/'Q3/outputs_q3_final/attachment1_mapping_pilot/results.json').read_text())
    excluded = {r['id'] for r in old['results']}
    table = pd.read_excel(MEDIA/'label-100.xlsx', dtype={'video_id':str, 'clip_id':str})
    processor, model = load_model()
    records=[]
    if (OUT/'screening.json').exists():
        records=json.loads((OUT/'screening.json').read_text())['records']
    seen={x['id'] for x in records}
    for i, row in table.iterrows():
        sid=row.video_id+'$_$'+row.clip_id
        if sid in seen: continue
        raw=str(row.text)
        rec={'id':sid, 'source_excel_row':int(i)+2, 'raw_text':raw, 'forced_alignment_run':False}
        if sid in excluded:
            rec.update(screen_status='excluded_previous_pilot', reason='New selection excludes all three previous pilot clips')
        else:
            video=MEDIA/row.video_id/(row.clip_id+'.mp4')
            rec['source_video']=str(video)
            try:
                pcm=run(['ffmpeg','-v','error','-i',str(video),'-map','0:a:0','-ac','1','-ar','16000','-f','f32le','pipe:1'])
                signal=np.frombuffer(pcm,dtype='<f4').copy()
                with torch.inference_mode():
                    logits=model(**processor(signal,sampling_rate=16000,return_tensors='pt')).logits.log_softmax(-1)
                transcript=processor.batch_decode(logits.argmax(-1))[0]
                ref=norm(raw); hyp=norm(transcript)
                edits=distance(ref,hyp); wer=edits/max(1,len(ref))
                words=list(WORD.finditer(raw)); start=max(0,(len(words)-5)//2); chosen=ref[start:start+5]
                occurrences=[j for j in range(len(hyp)-len(chosen)+1) if hyp[j:j+len(chosen)]==chosen]
                rms=float(np.sqrt(np.mean(signal**2)))
                eligible=bool(len(chosen)==5 and wer<=.10 and len(occurrences)==1 and rms>1e-4 and not re.search(r'[\[\]^]',raw))
                rec.update(blind_asr=transcript,wer=wer,word_edits=edits,reference_word_count=len(ref),audio_duration=len(signal)/16000,audio_rms=rms,
                    demo_word_start=start,demo_word_end=start+5,demo_text=raw[words[start].start():words[min(start+4,len(words)-1)].end()],
                    demo_asr_occurrences=occurrences,screen_status='candidate' if eligible else 'skipped_unconfirmed',
                    reason='Low blind-ASR edit rate and exact unique five-word phrase' if eligible else 'Correspondence not clear enough for this pilot; no forced alignment')
                if eligible:
                    folder=OUT/(row.video_id+'_'+row.clip_id); folder.mkdir(exist_ok=True)
                    sf.write(folder/'original_audio_16k.wav',signal,16000,subtype='PCM_16')
                    np.save(folder/'emission.npy',logits.numpy())
                    rec['folder']=folder.name
            except Exception as e:
                rec.update(screen_status='skipped_error',reason=f'{type(e).__name__}: {e}')
        records.append(rec)
        save(OUT/'screening.json',{'method':'Blind greedy CTC ASR; no supplied transcript in recognition. Screening is not human listening.','excluded_previous_ids':sorted(excluded),'selection_rule':'Excel order; collect 15 candidates with WER <= 0.10 and exact unique middle-five-word phrase, then inspect transcript differences before selecting ten.','records':records})
        print(json.dumps(rec,ensure_ascii=False),flush=True)
        if sum(r['screen_status']=='candidate' for r in records)>=15: break
    print('SCREEN_COMPLETE',flush=True)

REVIEWS = {
    '-egA8-b7-3M$_$16':'Blind ASR matches all normalized transcript words exactly.',
    '-egA8-b7-3M$_$13':'Blind ASR matches all normalized transcript words exactly.',
    '-egA8-b7-3M$_$9':'Blind ASR matches all normalized transcript words exactly.',
    '-egA8-b7-3M$_$20':'Blind ASR matches all normalized transcript words exactly.',
    '-mqbVkbCndg$_$0':'Blind ASR matches all normalized transcript words exactly.',
    '-wMB_hJL-3o$_$7':'Blind ASR matches all normalized transcript words exactly.',
    '-egA8-b7-3M$_$17':'Only know/no homophone substitution in blind ASR; five-word demonstration phrase is exact.',
    '-egA8-b7-3M$_$18':'Only final with/WIP recognition difference; demonstration phrase is exact and away from final word.',
    '-THoVjtIkeU$_$2':'Blind ASR adds the filler/article A after THINK; all reference words occur in order and demonstration phrase is exact.',
    '-I_e4mIh0yE$_$1':'Blind ASR has a leading SHIP fragment before the full exact reference sentence; demonstration phrase lies inside exact sentence.',
}

def align():
    import sys
    sys.path.insert(0,str(ROOT/'Q3'))
    from mapping_failure_policy import guarded_alignment
    torch.set_num_threads(4)
    assert not (OUT/'results.json').exists(), 'Preserve completed run'
    screened=json.loads((OUT/'screening.json').read_text())['records']
    selected=[r for r in screened if r['id'] in REVIEWS]
    assert len(selected)==10 and all(r['screen_status']=='candidate' for r in selected)
    save(OUT/'selection.json', {'selected_before_forced_alignment':True,'reviews':REVIEWS,'independent_human_listening':False})
    proc=Wav2Vec2Processor.from_pretrained(MODEL,local_files_only=True)
    cfg=json.loads((MODEL/'config.json').read_text())
    stride=1; receptive=1
    for kernel,step in zip(cfg['conv_kernel'],cfg['conv_stride']):
        receptive+=(kernel-1)*stride; stride*=step
    vocab=proc.tokenizer.get_vocab(); blank=proc.tokenizer.pad_token_id
    results=[]
    for r in selected:
        folder=OUT/r['folder']; video=Path(r['source_video'])
        rec={k:r[k] for k in ['id','raw_text','source_video','blind_asr','wer','demo_text','demo_word_start','demo_word_end','folder']}
        rec.update(demo_window_rule='Middle five transcript words, fixed before forced alignment; tool demonstration only, not M3 evidence',independent_human_listening=False,independent_boundary_review_passed=False)
        try:
            probe=json.loads(run(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(video)]))
            vf=json.loads(run(['ffprobe','-v','error','-select_streams','v:0','-show_frames','-show_entries','frame=pts_time,best_effort_timestamp_time,pkt_duration_time','-of','json',str(video)]))['frames']
            af=json.loads(run(['ffprobe','-v','error','-select_streams','a:0','-show_frames','-show_entries','frame=pts_time,best_effort_timestamp_time,nb_samples','-of','json',str(video)]))['frames']
            vstream=next(s for s in probe['streams'] if s['codec_type']=='video')
            astream=next(s for s in probe['streams'] if s['codec_type']=='audio')
            origin=float(probe['format'].get('start_time',0))
            absolute_pts=np.array([float(f.get('pts_time',f.get('best_effort_timestamp_time'))) for f in vf])
            pts=absolute_pts-origin
            at=np.array([float(f.get('pts_time',f.get('best_effort_timestamp_time'))) for f in af])
            ad=np.array([int(f['nb_samples'])/int(astream['sample_rate']) for f in af])
            audio_origin=float(at[0]-origin)
            signal,sr=sf.read(folder/'original_audio_16k.wav',dtype='float32')
            audio_duration=len(signal)/sr
            gaps=at[1:]-(at[:-1]+ad[:-1])
            max_gap=float(np.max(np.abs(gaps))) if len(gaps) else 0.
            audio_end=float(at[-1]+ad[-1]-origin)
            timeline_ok=bool(np.all(np.diff(pts)>0) and max_gap<=.003 and abs((audio_end-audio_origin)-audio_duration)<=.025)
            def timestamp(t):
                return audio_origin+min(audio_duration,max(0,(int(t)*stride+(receptive-stride)/2)/sr))
            emission=torch.from_numpy(np.load(folder/'emission.npy'))
            greedy_ids=emission.argmax(-1)[0]
            greedy_scores=emission[0].exp().gather(1,greedy_ids[:,None])[:,0]
            gs=torchaudio.functional.merge_tokens(greedy_ids,greedy_scores,blank=blank)
            greedy_words=[]; current=[]
            def append_word():
                if current:
                    greedy_words.append({'word':''.join(proc.tokenizer.convert_ids_to_tokens(int(s.token)) for s in current),'start':timestamp(current[0].start),'end':timestamp(current[-1].end)})
                    current.clear()
            for span in gs:
                if proc.tokenizer.convert_ids_to_tokens(int(span.token))=='|': append_word()
                else: current.append(span)
            append_word()
            expected=norm(r['demo_text'])
            locations=[j for j in range(len(greedy_words)-4) if [w['word'] for w in greedy_words[j:j+5]]==expected]
            key_greedy=greedy_words[locations[0]:locations[0]+5] if len(locations)==1 else []
            max_key_pause=max((b['start']-a['end'] for a,b in zip(key_greedy,key_greedy[1:])),default=float('inf'))
            checks={'transcript_matches_speech':r['id'] in REVIEWS and r['wer']<=.10,
                    'effective_human_speech':bool(r['audio_rms']>1e-4 and len(greedy_words)>=5),
                    'no_blocking_long_silence':bool(max_key_pause<=1.0),
                    'language_correspondence_reliable':True,
                    'key_words_locatable':bool(len(locations)==1 and timeline_ok),
                    'evidence_note':REVIEWS[r['id']]+' Evidence is blind English ASR from original audio, not human listening. Key phrase has unique acoustic decoding; decoded-audio PTS continuity is checked.'}
            rec['prealignment_checks']=checks
            rec['prealignment_observations']={'greedy_word_timestamps':greedy_words,'key_max_interword_gap_seconds':max_key_pause if np.isfinite(max_key_pause) else None,'audio_pts_max_discontinuity_seconds':max_gap,'audio_pts_duration':audio_end-audio_origin,'pcm_duration':audio_duration}
            rec['time_reference']={'unit':'seconds from container format start_time','format_origin':origin,'audio_origin':audio_origin,'video_first_pts':float(absolute_pts[0]),'video_last_pts':float(absolute_pts[-1]),'video_time_base':vstream.get('time_base'),'reported_avg_frame_rate':vstream.get('avg_frame_rate'),'frame_rate_used_for_mapping':False,'ctc_stride_samples':stride,'ctc_receptive_field_samples':receptive,'decoded_audio_pts_continuous':timeline_ok}
            save(folder/'prealignment.json',rec)
            save(folder/'video_frame_pts.json',{'format_origin':origin,'frames':vf})
            def callback():
                word_matches=list(WORD.finditer(r['raw_text']))
                normalized='|'.join(norm(r['raw_text']))
                assert not set(normalized)-set(vocab)
                path,scores=torchaudio.functional.forced_align(emission,torch.tensor([[vocab[ch] for ch in normalized]],dtype=torch.int32),blank=blank)
                spans=torchaudio.functional.merge_tokens(path[0],scores[0].exp(),blank=blank)
                assert len(spans)==len(normalized)
                words=[]; cursor=0
                for match in word_matches:
                    length=len(match.group()); part=spans[cursor:cursor+length]; cursor+=length+1
                    words.append({'word':match.group(),'char_start':match.start(),'char_end':match.end(),'start':timestamp(part[0].start),'end':timestamp(part[-1].end),'mean_ctc_score':float(np.mean([float(s.score) for s in part]))})
                chosen=words[r['demo_word_start']:r['demo_word_end']]
                start=chosen[0]['start']; end=chosen[-1]['end']
                monotonic=all(w['start']<w['end'] for w in words) and all(a['end']<=b['start']+1e-8 for a,b in zip(words,words[1:]))
                within=all(audio_origin<=w['start']<w['end']<=audio_end+.025 for w in words)
                score=float(np.mean([w['mean_ctc_score'] for w in chosen]))
                boundary_delta=max(abs(a[k]-b[k]) for a,b in zip(chosen,key_greedy) for k in ['start','end'])
                keywords_timed=bool(len(chosen)==5 and score>=.50 and boundary_delta<=.20)
                detail={'word_timestamps':words,'key_score':score,'max_forced_vs_greedy_boundary_delta':boundary_delta,'monotonic':monotonic,'within_audio_support':within,'keywords_timed':keywords_timed}
                save(folder/'alignment_diagnostics.json',detail)
                frames=[]
                if monotonic and within and keywords_timed and timeline_ok:
                    available=np.flatnonzero((pts>=start)&(pts<=end))
                    assert len(available)>0, 'No actual video frame inside phrase'
                    for label,target in [('start',start),('mid',(start+end)/2),('end',end)]:
                        index=int(available[np.argmin(abs(pts[available]-target))])
                        frame=folder/(label+'.jpg')
                        command=['ffmpeg','-v','info','-copyts','-n','-i',str(video),'-map','0:v:0','-vf',f"select='eq(n,{index})',showinfo",'-vsync','0','-frames:v','1','-q:v','2',str(frame)]
                        job=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True,text=True)
                        times=[float(x) for x in re.findall(r'pts_time:([-+0-9.eE]+)',job.stderr)]
                        assert times and abs(times[0]-absolute_pts[index])<.0001, 'Extraction PTS verification failed'
                        assert frame.exists() and frame.stat().st_size>0
                        frames.append({'label':label,'file':r['folder']+'/'+frame.name,'frame_index':index,'absolute_pts':float(absolute_pts[index]),'time':float(pts[index]),'target_time':target,'ffmpeg_verified_pts':times[0]})
                    sf.write(folder/'key_audio.wav',signal[round((start-audio_origin)*sr):round((end-audio_origin)*sr)],sr,subtype='PCM_16')
                return {'checks':{'keywords_timed':keywords_timed,'monotonic':monotonic,'within_actual_media_support':within,'timeline_verified':bool(timeline_ok and len(frames)==3)},'word_timestamps':words,'audio_start':start,'audio_end':end,'frames':frames,'alignment_note':'Automatic text correspondence, forced alignment and decoded-media PTS checks passed. No independent listening/boundary review; estimated boundaries are partially reliable.','independent_boundary_review_passed':False}
            result=guarded_alignment(rec,checks,callback)
        except Exception as error:
            from mapping_failure_policy import unresolved
            result=unresolved(rec,[f'Processing exception: {type(error).__name__}: {error}'])
        save(folder/'alignment.json',result)
        results.append(result)
        print(json.dumps({k:result.get(k) for k in ['id','alignment_status','audio_start','audio_end','alignment_note']},ensure_ascii=False),flush=True)
    from collections import Counter
    counts=Counter(r['alignment_status'] for r in results)
    summary={'sample_count':10,'status_counts':{s:counts[s] for s in ['reliable','partially_reliable','unresolved']},'pipeline_completed_count':sum(r['alignment_status']!='unresolved' for r in results),'screened_count':len(screened),'excluded_previous_count':sum(r['screen_status']=='excluded_previous_pilot' for r in screened),'candidate_count':sum(r['screen_status']=='candidate' for r in screened),'asr_only_rejected_count':sum(r['screen_status'].startswith('skipped') for r in screened),'M3_run':False,'attachment2_read':False,'attachment4_read':False,'model_sha256':hashlib.sha256((MODEL/'model.safetensors').read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'results':results}
    save(OUT/'results.json',summary)
    print('ALIGNMENT_COMPLETE; STOP',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--phase',choices=['screen','align'],default='screen')
    args=parser.parse_args()
    screen() if args.phase=='screen' else align()
