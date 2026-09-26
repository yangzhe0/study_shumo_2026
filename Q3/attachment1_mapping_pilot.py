"""Three attachment1 clips only: exercise text/audio/PTS mapping; no sentiment model."""
import os
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
from pathlib import Path
import json,re,subprocess,hashlib
import numpy as np,pandas as pd,torch,torchaudio,soundfile as sf
from transformers import AutoTokenizer,Wav2Vec2Processor,Wav2Vec2ForCTC
from mapping_failure_policy import prealignment_gate, unresolved, POLICY_VERSION

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def command(args):return subprocess.check_output(args,text=True,stderr=subprocess.PIPE)
def distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        new=[i]
        for j,y in enumerate(b,1):new.append(min(new[-1]+1,row[j]+1,row[j-1]+(x!=y)))
        row=new
    return row[-1]
def main():
    root=Path('/home/yz/数学建模比赛');out=root/'Q3/outputs_q3_final/attachment1_mapping_pilot'
    assert not (out/'results.json').exists()
    final=root/'Q3/outputs_q3_final/m3_weighted_alpha075_seed42_final.pt';before=sha(final)
    media=root/'题目/E题数据/附件1-数据集原始多模态样本/MOSEI数据集部分原始视频-100条'
    data=pd.read_excel(next(media.rglob('*.xlsx')),dtype={'video_id':str,'clip_id':str})
    selected=data.iloc[np.random.default_rng(42).choice(len(data),3,replace=False)]
    models=root/'why/models'
    processor=Wav2Vec2Processor.from_pretrained(models/'wav2vec2-base-960h',local_files_only=True)
    acoustic=Wav2Vec2ForCTC.from_pretrained(models/'wav2vec2-base-960h',local_files_only=True).eval()
    acoustic.requires_grad_(False);torch.set_num_threads(4)
    tokenizer=AutoTokenizer.from_pretrained(models/'bert-base-uncased',local_files_only=True,use_fast=True)
    output=[]
    review_file=out/'prealignment_reviews.json'
    reviews=json.loads(review_file.read_text()) if review_file.exists() else {}
    for _,r in selected.iterrows():
        sid=r.video_id+'$_$'+r.clip_id;name=r.video_id+'_'+r.clip_id
        video=media/r.video_id/(r.clip_id+'.mp4');dest=out/name
        if dest.exists():assert not any(dest.iterdir()),'Refusing overwrite nonempty sample output'
        else:dest.mkdir()
        raw=str(r.text)
        # v2: correspondence must be checked BEFORE any forced alignment. Unknown fails closed.
        checks=reviews.get(sid,{})
        allowed,reasons=prealignment_gate(checks)
        if not allowed:
            encoded=tokenizer(raw,truncation=True,max_length=50,return_offsets_mapping=True,return_special_tokens_mask=True)
            positions=[i for i,s in enumerate(encoded['special_tokens_mask']) if not s]
            demo=positions[max(0,(len(positions)-5)//2):max(0,(len(positions)-5)//2)+5]
            record=unresolved(dict(id=sid,raw_text=raw,source_video=str(video),
                demo_window_start=demo[0],demo_window_end=demo[-1]+1,
                demo_tokens=tokenizer.convert_ids_to_tokens([encoded['input_ids'][i] for i in demo]),
                demo_text=raw[encoded['offset_mapping'][demo[0]][0]:encoded['offset_mapping'][demo[-1]][1]],
                demo_window_rule='tool demonstration only, NOT model evidence'),reasons)
            (dest/'alignment.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
            output.append(record)
            continue
        probe=json.loads(command(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(video)]))
        video_frames=json.loads(command(['ffprobe','-v','error','-select_streams','v:0','-show_frames','-show_entries','frame=best_effort_timestamp_time,pkt_duration_time','-of','json',str(video)]))['frames']
        audio_first=json.loads(command(['ffprobe','-v','error','-select_streams','a:0','-show_frames','-show_entries','frame=best_effort_timestamp_time','-of','json',str(video)]))['frames']
        assert audio_first and video_frames
        origin=float(probe['format'].get('start_time',0));duration=float(probe['format']['duration'])
        audio_origin=float(audio_first[0]['best_effort_timestamp_time'])-origin
        pts=np.array([float(f['best_effort_timestamp_time'])-origin for f in video_frames])
        assert np.all(np.diff(pts)>0)
        wav=dest/'original_audio_16k.wav'
        command(['ffmpeg','-v','error','-n','-i',str(video),'-map','0:a:0','-ac','1','-ar','16000','-c:a','pcm_s16le',str(wav)])
        signal,sr=sf.read(wav,dtype='float32');assert sr==16000
        words=list(re.finditer(r"[A-Za-z]+(?:['’][A-Za-z]+)*",raw))
        normalized='|'.join(m.group().replace('’',"'").upper() for m in words)
        vocab=processor.tokenizer.get_vocab();assert not set(normalized)-set(vocab)
        with torch.inference_mode():
            emission=acoustic(**processor(signal,sampling_rate=sr,return_tensors='pt')).logits.log_softmax(-1)
            greedy=processor.batch_decode(emission.argmax(-1))[0]
            path,scores=torchaudio.functional.forced_align(emission,torch.tensor([[vocab[ch] for ch in normalized]],dtype=torch.int32),blank=processor.tokenizer.pad_token_id)
            spans=torchaudio.functional.merge_tokens(path[0],scores[0].exp(),blank=processor.tokenizer.pad_token_id)
        assert len(spans)==len(normalized)
        stride=1;receptive=1
        for kernel,step in zip(acoustic.config.conv_kernel,acoustic.config.conv_stride):receptive+=(kernel-1)*stride;stride*=step
        def time(frame):return audio_origin+min(len(signal)/sr,max(0,(int(frame)*stride+(receptive-stride)/2)/sr))
        aligned=[];cursor=0
        for m in words:
            n=len(m.group());ss=spans[cursor:cursor+n];cursor+=n+1
            aligned.append(dict(word=m.group(),char_start=m.start(),char_end=m.end(),start_time=time(ss[0].start),end_time=time(ss[-1].end),mean_ctc_score=float(np.mean([float(t.score) for t in ss]))))
        ref=normalized.replace('|',' ').split();hyp=greedy.upper().split();wer=distance(ref,hyp)/len(ref)
        enc=tokenizer(raw,truncation=True,max_length=50,return_offsets_mapping=True,return_special_tokens_mask=True)
        pos=[i for i,special in enumerate(enc['special_tokens_mask']) if not special]
        window=pos[max(0,(len(pos)-5)//2):max(0,(len(pos)-5)//2)+5]
        start,end=window[0],window[-1]+1;offsets=enc['offset_mapping']
        a,z=offsets[start][0],offsets[end-1][1]
        chosen=[w for w in aligned if w['char_start']<z and w['char_end']>a]
        token_map=[]
        for t in window:
            ca,cz=offsets[t];hit=[w for w in aligned if w['char_start']<cz and w['char_end']>ca]
            token_map.append(dict(position=t,token=tokenizer.convert_ids_to_tokens(enc['input_ids'][t]),raw_fragment=raw[ca:cz],
                word_spans=hit,punctuation_only=not bool(re.search('[A-Za-z]',raw[ca:cz]))))
        covered=all(t['word_spans'] or t['punctuation_only'] for t in token_map)
        monotonic=all(w['start_time']<w['end_time'] for w in aligned) and all(x['end_time']<=y['start_time']+1e-9 for x,y in zip(aligned,aligned[1:]))
        bounds=all(-.001<=w['start_time']<w['end_time']<=duration+.05 for w in aligned)
        rms=float(np.sqrt(np.mean(signal**2)));mean_score=float(np.mean([w['mean_ctc_score'] for w in aligned]))
        # Conservative pilot screening, not calibrated reliability probabilities.
        passed=covered and monotonic and bounds and rms>1e-4 and wer<=.30 and mean_score>=.50
        status='partially_reliable' if passed else 'unresolved'
        note='自动核查通过，但未独立听审；词级时间是估计值，不标为人工确认的reliable。' if passed else '自动核查未通过；不把候选对齐时间作为已接受的演示区间，需人工检查。'
        estart=min(w['start_time'] for w in chosen) if passed else None
        eend=max(w['end_time'] for w in chosen) if passed else None
        frames=[]
        if passed:
            for label,target in zip(['start','mid','end'],[estart,(estart+eend)/2,eend]):
                index=int(np.argmin(abs(pts-target)));fp=dest/(label+'.jpg')
                command(['ffmpeg','-v','error','-n','-i',str(video),'-vf',f'select=eq(n\\,{index})','-frames:v','1','-q:v','2',str(fp)])
                assert fp.is_file() and fp.stat().st_size>0
                frames.append(dict(label=label,requested_time=target,actual_frame_time=float(pts[index]),frame_index=index,absolute_pts=float(pts[index]+origin),file=str(fp)))
            begin=max(0,int(round((estart-audio_origin)*sr)));finish=min(len(signal),int(round((eend-audio_origin)*sr)))
            sf.write(dest/'demo_interval.wav',signal[begin:finish],sr,subtype='PCM_16')
        record=dict(id=sid,source_video=str(video),video_sha256=sha(video),raw_text=raw,greedy_transcript=greedy,
            demo_window_start=start,demo_window_end=end,demo_tokens=[t['token'] for t in token_map],demo_text=raw[a:z],
            demo_window_rule='middle five valid WordPiece positions in first48 content tokens; fixed tool-demo window, NOT model evidence',
            token_word_mapping=token_map,word_alignment_candidates=aligned,evidence_audio_start=estart,evidence_audio_end=eend,
            alignment_status=status,alignment_note=note,frames=frames,quality=dict(wer=wer,mean_ctc_score=mean_score,keywords_covered=covered,
                monotonic=monotonic,within_duration=bounds,audio_rms=rms,independent_human_listening=False,language_detection='English CTC recognizer only; not independently detected'),
            time_reference=dict(format_origin=origin,audio_first_frame_offset=audio_origin,duration=duration,audio_duration=len(signal)/sr,ctc_stride_samples=stride,ctc_receptive_field_samples=receptive),
            method='local wav2vec2-base-960h CTC forced_align; character spans -> transcript words -> token character overlaps; ffprobe actual frame PTS')
        record.update(mapping_policy_version=POLICY_VERSION,prealignment_checks=checks,forced_alignment_run=True)
        if not passed:
            record['historical_alignment_attempt']={'word_alignment_candidates':aligned,'accepted':False}
            record=unresolved(record,[note],attempted=True)
        (dest/'alignment.json').write_text(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        output.append(record)
        print(json.dumps({k:v for k,v in record.items() if k not in ['token_word_mapping','word_alignment_candidates','frames']},ensure_ascii=False),flush=True)
    assert sha(final)==before
    result=dict(stage='attachment1 tooling pilot only',seed=42,sample_count=3,sentiment_model_run=False,train_or_valid_or_test_pkl_read=False,attachment4_read=False,
                final_checkpoint_sha256_before=before,final_checkpoint_sha256_after=sha(final),results=output,
                model_hash=sha(models/'wav2vec2-base-960h/model.safetensors'),script_sha256=sha(Path(__file__)))
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print('PILOT_COMPLETE; STOPPED',flush=True)

if __name__=='__main__':main()
