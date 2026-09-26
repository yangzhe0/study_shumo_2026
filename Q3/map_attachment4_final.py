"""Text anchors and conservative media mapping for frozen Attachment 4 results."""
import os
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
from pathlib import Path
import json,re,pickle,subprocess,hashlib,argparse
import numpy as np
import torch,torchaudio,soundfile as sf
from transformers import AutoTokenizer,AutoModel,Wav2Vec2Processor,Wav2Vec2ForCTC
from mapping_failure_policy import guarded_alignment,unresolved
from attachment1_check10 import WORD,norm,distance

ROOT=Path('/home/yz/数学建模比赛/Q3');OUT=ROOT/'outputs_q3_final/attachment4_final'
MODEL=Path('/home/yz/数学建模比赛/why/models/wav2vec2-base-960h')
def save(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def run(args):return subprocess.check_output(args,stderr=subprocess.PIPE)

class NumpyCompatUnpickler(pickle.Unpickler):
    """Read numpy2 numeric arrays in the existing numpy1 media environment."""
    def find_class(self,module,name):
        if module.startswith('numpy._core'):module=module.replace('numpy._core','numpy.core',1)
        return super().find_class(module,name)

def preflight():
    assert not (OUT/'mapping_preflight.json').exists()
    torch.set_num_threads(4)
    data=json.loads((OUT/'inference_results.json').read_text());rows=data['results']
    metadata={r['id']:r['text_bert'] for r in data['token_metadata']}
    tokpath=json.loads((ROOT/'outputs_q3_final/evidence_mapping_audit.json').read_text())['tokenizer_path']
    tok=AutoTokenizer.from_pretrained(tokpath,local_files_only=True,use_fast=True)
    bert=AutoModel.from_pretrained(tokpath,local_files_only=True,attn_implementation='eager').eval();bert.requires_grad_(False)
    token_audit=[]
    for r in rows:
        enc=tok(r['raw_text'],padding='max_length',truncation=True,max_length=50,return_offsets_mapping=True,return_special_tokens_mask=True)
        b=np.array(metadata[r['id']]);token_match=all(np.array_equal(enc[k],b[j]) for j,k in enumerate(['input_ids','attention_mask','token_type_ids']))
        with Path(r['feature_file']).open('rb') as f:s=NumpyCompatUnpickler(f).load()
        with torch.inference_mode():
            z=bert(input_ids=torch.tensor(b[None,0]),attention_mask=torch.tensor(b[None,1]),token_type_ids=torch.tensor(b[None,2])).last_hidden_state.numpy()[0]
        error=float(abs(z-s['text']).max());feature_match=bool(np.allclose(z,s['text'],atol=2e-5,rtol=0))
        # Frozen valid mapping checked token IDs on every row but reproduced BERT
        # vectors on only 20 examples. Exact token/offset correspondence is the
        # mapping gate; the extra numerical reproduction is a diagnostic, not a
        # new Attachment4-specific exclusion rule or a changed tolerance.
        ok=bool(token_match)
        r['text_mapping_status']='reliable' if ok else 'unresolved'
        r['text_feature_reproduction_max_abs_error']=error
        r['text_feature_reproduction_within_reference_atol']=feature_match
        tokens=tok.convert_ids_to_tokens(b[0].tolist())
        r['text_truncated']=len(tok(r['raw_text'],add_special_tokens=False,truncation=False)['input_ids'])>48
        for target in ['reg','cls']:
            positions=r[f'best_{target}_effective_positions']
            if ok:
                assert all(enc['attention_mask'][p] and not enc['special_tokens_mask'][p] for p in positions)
                a,z=enc['offset_mapping'][positions[0]][0],enc['offset_mapping'][positions[-1]][1]
                lo,hi=positions[0],positions[-1]+1
                while lo>1 and tokens[lo].startswith('##'):lo-=1
                while hi<len(tokens) and tokens[hi].startswith('##'):hi+=1
                r[f'{target}_key_text_fragment']=r['raw_text'][a:z]
                r[f'{target}_key_char_start']=a;r[f'{target}_key_char_end']=z
                r[f'{target}_key_tokens']=[tokens[p] for p in positions]
                r[f'{target}_expanded_word_display']=r['raw_text'][enc['offset_mapping'][lo][0]:enc['offset_mapping'][hi-1][1]]
                r[f'{target}_wordpiece_boundary_expanded_for_display']=lo!=positions[0] or hi!=positions[-1]+1
            else:
                for field in ['key_text_fragment','key_char_start','key_char_end','key_tokens','expanded_word_display']:r[f'{target}_{field}']=None
        r['key_text_fragment']=r['reg_key_text_fragment']
        r['media_mapping_required']=r['main_modality'] in ['Audio','Vision']
        r['mapping_scope']='audio_video_semantic_anchor' if r['media_mapping_required'] else 'text_token_only'
        r['feature_row_source_time_verified']=False if r['media_mapping_required'] else None
        r['mapping_basis']='reconstructed token-text-speech semantic anchor; original A/V feature extraction time is not independently verified' if r['media_mapping_required'] else 'exact raw-text token IDs and reconstructed character offsets; numerical feature reproduction is reported separately'
        token_audit.append({'id':r['id'],'token_channels_match':token_match,'feature_rows_match':feature_match,'max_abs_error':error})
    del bert
    processor=Wav2Vec2Processor.from_pretrained(MODEL,local_files_only=True)
    acoustic=Wav2Vec2ForCTC.from_pretrained(MODEL,local_files_only=True).eval();acoustic.requires_grad_(False)
    for r in rows:
        if not r['media_mapping_required']:continue
        folder=OUT/'media'/r['id'];folder.mkdir(parents=True,exist_ok=True)
        try:
            pcm=run(['ffmpeg','-v','error','-i',r['video_file'],'-map','0:a:0','-ac','1','-ar','16000','-f','f32le','pipe:1'])
            signal=np.frombuffer(pcm,dtype='<f4').copy()
            with torch.inference_mode():emission=acoustic(**processor(signal,sampling_rate=16000,return_tensors='pt')).logits.log_softmax(-1)
            transcript=processor.batch_decode(emission.argmax(-1))[0]
            ref=norm(r['raw_text']);hyp=norm(transcript)
            r['blind_asr']=transcript;r['blind_asr_wer']=distance(ref,hyp)/max(1,len(ref));r['audio_rms']=float(np.sqrt(np.mean(signal**2)))
            r['audio_pcm_duration']=len(signal)/16000
            r['prealignment_text_match']=bool(r['blind_asr_wer']<=.10 and r['text_mapping_status']=='reliable')
            r['source_video_sha256']=hashlib.sha256(Path(r['video_file']).read_bytes()).hexdigest()
            sf.write(folder/'original_audio_16k.wav',signal,16000,subtype='PCM_16');np.save(folder/'emission.npy',emission.numpy())
            print(json.dumps({k:r.get(k) for k in ['id','raw_text','reg_key_text_fragment','cls_key_text_fragment','blind_asr','blind_asr_wer','prealignment_text_match']},ensure_ascii=False),flush=True)
        except Exception as error:
            r['prealignment_text_match']=False;r['prealignment_error']=f'{type(error).__name__}: {error}'
    save(OUT/'mapping_preflight.json',{'results':rows,'token_audit':token_audit,'threshold_source':'unchanged Attachment1 check10 blind-ASR WER <= .10; exact unique key phrase required separately','forced_alignment_run':False})
    print('PREFLIGHT_COMPLETE',flush=True)

def media_map(r,processor):
    folder=OUT/'media'/r['id'];video=Path(r['video_file']);cfg=json.loads((MODEL/'config.json').read_text())
    stride=1;receptive=1
    for kernel,step in zip(cfg['conv_kernel'],cfg['conv_stride']):receptive+=(kernel-1)*stride;stride*=step
    probe=json.loads(run(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(video)]))
    vf=json.loads(run(['ffprobe','-v','error','-select_streams','v:0','-show_frames','-show_entries','frame=pts_time,best_effort_timestamp_time,pkt_duration_time','-of','json',str(video)]))['frames']
    af=json.loads(run(['ffprobe','-v','error','-select_streams','a:0','-show_frames','-show_entries','frame=pts_time,best_effort_timestamp_time,nb_samples','-of','json',str(video)]))['frames']
    astream=next(s for s in probe['streams'] if s['codec_type']=='audio');vstream=next(s for s in probe['streams'] if s['codec_type']=='video')
    origin=float(probe['format'].get('start_time',0));absolute_pts=np.array([float(f.get('pts_time',f.get('best_effort_timestamp_time'))) for f in vf]);pts=absolute_pts-origin
    at=np.array([float(f.get('pts_time',f.get('best_effort_timestamp_time'))) for f in af]);ad=np.array([int(f['nb_samples'])/int(astream['sample_rate']) for f in af])
    audio_origin=float(at[0]-origin);audio_end=float(at[-1]+ad[-1]-origin)
    signal,sr=sf.read(folder/'original_audio_16k.wav',dtype='float32');duration=len(signal)/sr
    gap=float(np.max(abs(at[1:]-(at[:-1]+ad[:-1])))) if len(at)>1 else 0.
    timeline_ok=bool(np.all(np.diff(pts)>0) and gap<=.003 and abs((audio_end-audio_origin)-duration)<=.025)
    def timestamp(t):return audio_origin+min(duration,max(0,(int(t)*stride+(receptive-stride)/2)/sr))
    emission=torch.from_numpy(np.load(folder/'emission.npy'));blank=processor.tokenizer.pad_token_id;vocab=processor.tokenizer.get_vocab()
    ids=emission.argmax(-1)[0];scores=emission[0].exp().gather(1,ids[:,None])[:,0]
    spans=torchaudio.functional.merge_tokens(ids,scores,blank=blank)
    greedy=[];current=[]
    def append_word():
        if current:
            greedy.append({'word':''.join(processor.tokenizer.convert_ids_to_tokens(int(s.token)) for s in current),'start':timestamp(current[0].start),'end':timestamp(current[-1].end)});current.clear()
    for span in spans:
        if processor.tokenizer.convert_ids_to_tokens(int(span.token))=='|':append_word()
        else:current.append(span)
    append_word()
    save(folder/'video_frame_pts.json',{'format_origin':origin,'frames':vf})
    word_matches=list(WORD.finditer(r['raw_text']));ref=norm(r['raw_text'])
    output={};cached_alignment=None
    for target in ['reg','cls']:
        ca,cz=r[f'{target}_key_char_start'],r[f'{target}_key_char_end']
        chosen_indices=[i for i,w in enumerate(word_matches) if ca is not None and w.start()<cz and w.end()>ca]
        phrase=[ref[i] for i in chosen_indices];count=len(phrase)
        locations=[j for j in range(len(greedy)-count+1) if count and [w['word'] for w in greedy[j:j+count]]==phrase]
        key_greedy=greedy[locations[0]:locations[0]+count] if len(locations)==1 else []
        max_pause=max((b['start']-a['end'] for a,b in zip(key_greedy,key_greedy[1:])),default=0 if key_greedy else float('inf'))
        checks={'transcript_matches_speech':r['prealignment_text_match'],'effective_human_speech':bool(r['audio_rms']>1e-4 and greedy),
                'no_blocking_long_silence':bool(max_pause<=1.0),'language_correspondence_reliable':bool(r['prealignment_text_match']),
                'key_words_locatable':bool(len(locations)==1 and timeline_ok),
                'evidence_note':f"Unprompted English ASR WER={r['blind_asr_wer']:.6f}; normalized key words={phrase}; exact occurrence count={len(locations)}. No human review of this Attachment4 sample."}
        sample={'id':r['id'],'target':target,'raw_text':r['raw_text'],'key_text_fragment':r[f'{target}_key_text_fragment'],'key_words':phrase,
                'prealignment_checks':checks,'time_reference':{'unit':'seconds from container format start_time','format_origin':origin,'audio_origin':audio_origin,'video_time_base':vstream.get('time_base'),'reported_avg_frame_rate':vstream.get('avg_frame_rate'),'frame_rate_used_for_mapping':False,'ctc_stride_samples':stride,'ctc_receptive_field_samples':receptive},
                'prealignment_observations':{'blind_asr':r['blind_asr'],'wer':r['blind_asr_wer'],'key_max_interword_gap':max_pause if np.isfinite(max_pause) else None,'audio_pts_max_discontinuity':gap,'timeline_ok':timeline_ok,'greedy_words':greedy},
                'mapping_basis':r['mapping_basis'],'feature_row_source_time_verified':False}
        target_folder=folder/target;target_folder.mkdir(exist_ok=True)
        save(target_folder/'prealignment.json',sample)
        def callback():
            nonlocal cached_alignment
            if cached_alignment is None:
                normalized='|'.join(ref);assert not set(normalized)-set(vocab)
                path,scores=torchaudio.functional.forced_align(emission,torch.tensor([[vocab[ch] for ch in normalized]],dtype=torch.int32),blank=blank)
                pieces=torchaudio.functional.merge_tokens(path[0],scores[0].exp(),blank=blank);assert len(pieces)==len(normalized)
                cached_alignment=[];cursor=0
                for w in word_matches:
                    length=len(w.group());part=pieces[cursor:cursor+length];cursor+=length+1
                    cached_alignment.append({'word':w.group(),'char_start':w.start(),'char_end':w.end(),'start':timestamp(part[0].start),'end':timestamp(part[-1].end),'mean_ctc_score':float(np.mean([float(s.score) for s in part]))})
            words=cached_alignment;chosen=[words[i] for i in chosen_indices];start=chosen[0]['start'];end=chosen[-1]['end']
            monotonic=all(w['start']<w['end'] for w in words) and all(a['end']<=b['start']+1e-8 for a,b in zip(words,words[1:]))
            within=all(audio_origin<=w['start']<w['end']<=audio_end+.025 for w in words)
            mean_score=float(np.mean([w['mean_ctc_score'] for w in chosen]));delta=max(abs(a[k]-b[k]) for a,b in zip(chosen,key_greedy) for k in ['start','end'])
            timed=bool(mean_score>=.5 and delta<=.20)
            save(target_folder/'diagnostics.json',{'word_timestamps':words,'key_score':mean_score,'forced_vs_greedy_max_boundary_delta':delta,'monotonic':monotonic,'within':within,'keywords_timed':timed})
            frames=[]
            if monotonic and within and timed and timeline_ok:
                available=np.flatnonzero((pts>=start)&(pts<=end));assert len(available)>0
                for label,t in [('start',start),('mid',(start+end)/2),('end',end)]:
                    index=int(available[np.argmin(abs(pts[available]-t))]);fp=target_folder/(label+'.jpg')
                    cmd=['ffmpeg','-v','info','-copyts','-n','-i',str(video),'-map','0:v:0','-vf',f"select='eq(n,{index})',showinfo",'-vsync','0','-frames:v','1','-q:v','2',str(fp)]
                    job=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True,text=True)
                    stamps=[float(s) for s in re.findall(r'pts_time:([-+0-9.eE]+)',job.stderr)]
                    assert stamps and abs(stamps[0]-absolute_pts[index])<.0001 and fp.stat().st_size>0
                    frames.append({'label':label,'file':str(fp),'relative_file':str(fp.relative_to(OUT)),'frame_index':index,'absolute_pts':float(absolute_pts[index]),'time':float(pts[index]),'ffmpeg_verified_pts':stamps[0]})
                sf.write(target_folder/'key_audio.wav',signal[round((start-audio_origin)*sr):round((end-audio_origin)*sr)],sr,subtype='PCM_16')
            return {'checks':{'keywords_timed':timed,'monotonic':monotonic,'within_actual_media_support':within,'timeline_verified':bool(timeline_ok and len(frames)==3)},
                    'audio_start':start,'audio_end':end,'word_timestamps':words,'frames':frames,'independent_boundary_review_passed':False,
                    'alignment_note':'Automatic correspondence/alignment/real-PTS checks passed; Attachment4 boundaries have not received independent listening review; semantic anchor does not verify original feature extraction times.'}
        output[target]=guarded_alignment(sample,checks,callback);save(target_folder/'alignment.json',output[target])
    return output

def finalize():
    import pandas as pd
    from collections import Counter
    assert not (OUT/'attachment4_results.csv').exists()
    torch.set_num_threads(4)
    pre=json.loads((OUT/'mapping_preflight.json').read_text());rows=pre['results']
    processor=Wav2Vec2Processor.from_pretrained(MODEL,local_files_only=True)
    mappings=[]
    for r in rows:
        if r['media_mapping_required']:
            try:
                if r.get('prealignment_error'):raise RuntimeError(r['prealignment_error'])
                mapped=media_map(r,processor)
            except Exception as error:
                mapped={t:unresolved({'id':r['id'],'target':t},[f'Media mapping exception: {type(error).__name__}: {error}']) for t in ['reg','cls']}
            mappings.append({'id':r['id'],'targets':mapped})
        else:
            mapped={t:{'alignment_status':r['text_mapping_status'],'alignment_note':'Verified text-token correspondence only; numerical BERT row reproduction is a separate diagnostic. Audio/video mapping not requested for Text-dominant samples.','audio_start':None,'audio_end':None,'frames':[],'forced_alignment_run':False} for t in ['reg','cls']}
        for target in ['reg','cls']:
            m=mapped[target];prefix='' if target=='reg' else 'cls_'
            for field in ['alignment_status','alignment_note','audio_start','audio_end','forced_alignment_run']:r[prefix+field]=m.get(field)
            frames=m.get('frames',[])
            if m['alignment_status']=='unresolved':assert m.get('audio_start') is None and m.get('audio_end') is None and not frames
            for label in ['start','mid','end']:
                f=next((f for f in frames if f['label']==label),{})
                r[prefix+'frame_'+label]=f.get('file');r[prefix+'frame_'+label+'_pts']=f.get('absolute_pts');r[prefix+'frame_'+label+'_index']=f.get('frame_index')
            r[prefix+'representative_frame']=r[prefix+'frame_mid']
        r['representative_case']=False
        print(json.dumps({k:r.get(k) for k in ['id','main_modality','alignment_status','audio_start','audio_end']},ensure_ascii=False),flush=True)
    # Case selection changes presentation only: prefer usable mapping, then dominance,
    # then local deletion effect, with id as deterministic tie breaker.
    cases=[]
    for modality in ['Text','Audio','Vision']:
        eligible=[r for r in rows if r['main_modality']==modality]
        if not eligible:
            cases.append({'main_modality':modality,'id':None,'reason':'No sample of this dominant modality; no forced substitute'})
            continue
        rank={'reliable':2,'partially_reliable':1,'unresolved':0}
        ordered=sorted(eligible,key=lambda r:(-rank.get(r['alignment_status'],0),-r[modality.lower()+'_effect_norm'],-r['best_reg_effect'],r['id']))
        chosen=ordered[0];chosen['representative_case']=True
        cases.append({'main_modality':modality,'id':chosen['id'],'alignment_status':chosen['alignment_status'],
                      'reason':'Prefer usable mapping, then largest normalized primary regression effect, then largest local regression deletion effect, then id. Selection does not change predictions/windows.',
                      'candidates':[{'id':r['id'],'alignment_status':r['alignment_status'],'primary_effect_norm':r[modality.lower()+'_effect_norm']} for r in ordered]})
    def csvframe(items):return pd.DataFrame([{k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list,tuple)) else v for k,v in r.items()} for r in items])
    csvframe(rows).to_csv(OUT/'attachment4_results.csv',index=False,encoding='utf-8-sig',mode='x')
    csvframe([r for r in rows if r['representative_case']]).to_csv(OUT/'attachment4_representative_cases.csv',index=False,encoding='utf-8-sig',mode='x')
    save(OUT/'attachment4_results.json',{'results':rows})
    save(OUT/'media_mapping_details.json',{'results':mappings})
    save(OUT/'representative_cases.json',{'cases':cases,'presentation_only':True,'paper_written':False})
    inference=json.loads((OUT/'inference_audit.json').read_text())
    protected=inference['hashes_before']
    after={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in protected};assert after==protected
    summary={'sample_count':len(rows),'predicted_class_counts':dict(Counter(r['pred_class'] for r in rows)),
             'main_modality_counts':dict(Counter(r['main_modality'] for r in rows)),
             'unresolved_count':sum(r['alignment_status']=='unresolved' for r in rows),
             'unresolved_any_reg_or_cls_count':sum(r['alignment_status']=='unresolved' or r['cls_alignment_status']=='unresolved' for r in rows),
             'media_mapping_required_count':sum(r['media_mapping_required'] for r in rows),
             'media_alignment_status_counts':dict(Counter(r['alignment_status'] for r in rows if r['media_mapping_required'])),
             'text_token_mapping_status_counts':dict(Counter(r['text_mapping_status'] for r in rows if not r['media_mapping_required'])),
             'status_scope_note':'Main alignment_status describes regression key window. For Text-dominant rows it describes text-token mapping only; audio/frame fields remain blank. Classification mapping retained independently with cls_ prefix.',
             'case_ids':{c['main_modality']:c['id'] for c in cases},'output_csv':str(OUT/'attachment4_results.csv'),
             'unchanged_frozen_hashes':after,'window_size':5,'stride':1,'alpha':.75,'seed':42,'model':'M3',
             'training':False,'preprocessing_refit':False,'test_read':False,'paper_written':False,
             'official_feature_row_time_mapping_verified':False,'alignment_thresholds_changed_on_attachment4':False,
             'class_reg_sign_conflict_ids':[r['id'] for r in rows if r['class_reg_sign_conflict']],
             'token_mapping_verified_count':sum(r['token_channels_match'] for r in pre['token_audit']),
             'text_feature_numerical_check_pass_count':sum(r['feature_rows_match'] for r in pre['token_audit']),
             'text_feature_numerical_check_flagged_ids':[r['id'] for r in pre['token_audit'] if not r['feature_rows_match']],
             'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    save(OUT/'summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)
    print('ATTACHMENT4_COMPLETE; STOP',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['preflight','finalize'],required=True)
    args=parser.parse_args();preflight() if args.phase=='preflight' else finalize()
