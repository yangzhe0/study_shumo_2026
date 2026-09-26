"""Read-only provenance audit for attachment4 05/13/14; no model/FA calls."""
from pathlib import Path
import hashlib,json,pickle,subprocess,shutil
import numpy as np
ROOT=Path(__file__).resolve().parent
FINAL=ROOT/'outputs_q3_final'
OUT=FINAL/'av_lineage_audit'
OUT.mkdir(exist_ok=True)
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
protected=[p for p in FINAL.rglob('*') if p.is_file() and OUT not in p.parents and p.suffix in {'.pt','.csv','.json','.npz','.npy','.md','.png','.svg'}]
before={str(p):digest(p) for p in protected}
source=json.loads((FINAL/'attachment4_final/attachment4_results.json').read_text())
rows=[r for r in source['results'] if r['id'] in {'05','13','14'}]
token_code="""import sys,json
from transformers import AutoTokenizer
t=AutoTokenizer.from_pretrained('/home/yz/数学建模比赛/why/models/bert-base-uncased',local_files_only=True,use_fast=True)
result={}
for r in json.load(sys.stdin):
 e=t(r['raw_text'],max_length=50,truncation=True,padding='max_length',return_offsets_mapping=True)
 full=t(r['raw_text'],add_special_tokens=True)
 result[r['id']]={**dict(e),'tokens':t.convert_ids_to_tokens(e['input_ids']),'word_ids':e.word_ids(),'untruncated_token_count':len(full['input_ids'])}
print(json.dumps(result))
"""
job=subprocess.run(['/home/yz/数学建模比赛/why/.venv/bin/python','-c',token_code],input=json.dumps(rows),text=True,capture_output=True,check=True)
encodings=json.loads(job.stdout)
result=[]
for r in rows:
    sid=r['id'];folder=OUT/sid;folder.mkdir(exist_ok=True)
    fp=Path(r['feature_file']);vp=Path(r['video_file'])
    before[str(fp)]=digest(fp);before[str(vp)]=digest(vp)
    assert before[str(vp)]==r['source_video_sha256']
    with fp.open('rb') as f:data=pickle.load(f)
    e=encodings[sid];b=np.asarray(data['text_bert'])
    reconstructed=np.array([e['input_ids'],e['attention_mask'],e['token_type_ids']])
    assert np.array_equal(b,reconstructed)
    assert str(data['raw_text'])==r['raw_text']
    L=int(b[1].sum())-2;s=int(r['best_reg_window_start']);end=int(r['best_reg_window_end'])
    assert (sid,s,end) in [('05',1,6),('13',2,7),('14',14,19)]
    tokens=[{'position':j,'token':e['tokens'][j],'token_id':e['input_ids'][j],'word_id':e['word_ids'][j],'char_start':e['offset_mapping'][j][0],'char_end':e['offset_mapping'][j][1],'text':r['raw_text'][slice(*e['offset_mapping'][j])]} for j in range(max(1,s),min(L+1,end))]
    av={}
    for name in ['audio','vision']:
        x=np.asarray(data[name]);pairs=[]
        for j in range(2,L+1):
            if e['tokens'][j].startswith('##'):
                pairs.append({'left':j-1,'right':j,'same_as_preceding_row':bool(np.array_equal(x[j-1],x[j])),'both_zero':bool(not x[j-1].any() and not x[j].any())})
        av[name]={'shape':list(x.shape),'dtype':str(x.dtype),'cls_zero':bool(not x[0].any()),'sep_zero':bool(not x[L+1].any()),'padding_all_zero':bool(not x[L+2:].any()),'nonzero_content_rows':int(np.any(x[1:L+1]!=0,axis=1).sum()),'wordpiece_duplicate_diagnostic':pairs}
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(vp)]))
    frames={}
    for mode,fields in [('v','frame=pts,best_effort_timestamp,pts_time,best_effort_timestamp_time,pkt_duration_time'),('a','frame=pts_time,best_effort_timestamp_time,nb_samples')]:
        frames[mode]=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams',mode+':0','-show_frames','-show_entries',fields,'-of','json',str(vp)]))['frames']
    save(folder/'media_streams.json',probe);save(folder/'video_pts.json',frames['v']);save(folder/'audio_pts.json',frames['a'])
    vt=np.array([float(f.get('pts_time',f.get('best_effort_timestamp_time'))) for f in frames['v']])
    at=np.array([float(f.get('pts_time',f.get('best_effort_timestamp_time'))) for f in frames['a']])
    ast=next(x for x in probe['streams'] if x['codec_type']=='audio');vst=next(x for x in probe['streams'] if x['codec_type']=='video')
    ad=np.array([int(f['nb_samples'])/int(ast['sample_rate']) for f in frames['a']])
    pre=json.loads((FINAL/f'attachment4_final/media/{sid}/reg/prealignment.json').read_text())
    record={'id':sid,'main_modality':r['main_modality'],'aligned_50_key_window':f'[{s},{end})','raw_text':r['raw_text'],'text_tokens':tokens,'text_fragment':r['raw_text'][tokens[0]['char_start']:tokens[-1]['char_end']],
        'token_id_channels_match':True,'effective_content_length':L,'sep_position':L+1,'padding_positions':list(range(L+2,50)),'text_truncated':e['untruncated_token_count']>50,
        'feature_file':str(fp),'video_file':str(vp),'feature_sha256':before[str(fp)],'video_sha256':before[str(vp)],'pkl_keys':list(data),'av_diagnostics':av,
        'feature_row_to_token':'not_confirmed','token_to_audio_time':'not_confirmed','audio_time_to_video_pts':'not_confirmed','video_pts_readable':True,
        'pts_checks':{'video_frames':len(vt),'video_pts_strictly_increasing':bool(np.all(np.diff(vt)>0)),'video_time_base':vst['time_base'],'video_first_pts_seconds':float(vt[0]),'audio_first_pts_seconds':float(at[0]),'audio_pts_max_discontinuity':float(np.max(abs(at[1:]-(at[:-1]+ad[:-1])))),'reported_avg_frame_rate':vst['avg_frame_rate'],'fps_used_to_map':False},
        'existing_asr_diagnostic':{'text':r['blind_asr'],'wer':r['blind_asr_wer'],'source':'existing attachment4 mapping_preflight.json; same video SHA256 rechecked','checks':pre['prealignment_checks'],'human_review_done':False},
        'semantic_anchor_available':True,'semantic_anchor_scope':'text token offsets only; not verified A/V feature semantics','media_time_anchor_available':False,'forced_alignment_run_this_audit':False,'audio_start':None,'audio_end':None,'representative_frame_path':None,'final_status':'unresolved',
        'status_reason':'No traceable original A/V extractor, word/token interval map, or generation manifest for supplied pkl. Existing transcript-match gate failed and no new listening confirmation exists. Readable media PTS alone cannot identify the critical source interval.'}
    assert record['text_fragment']==r['reg_key_text_fragment']
    save(folder/'sample_audit.json',record);save(folder/'tokenization.json',e);result.append(record)
sources={'run_comparison.py':ROOT/'run_comparison.py','infer_attachment4_final.py':ROOT/'infer_attachment4_final.py','map_attachment4_final.py':ROOT/'map_attachment4_final.py','why_pipeline.py':ROOT.parent/'why/pipeline.py','why_alignment.py':ROOT.parent/'why/alignment.py','why_GUIDE.md':ROOT.parent/'why/GUIDE.md','mmsa_single.py':ROOT.parent/'Q1/q1_final/reproduction/qyq/tools/MMSA-FET/src/MSA_FET/single.py','mmsa_bert.py':ROOT.parent/'Q1/q1_final/reproduction/qyq/tools/MMSA-FET/src/MSA_FET/extractors/text/bert.py'}
snap=OUT/'source_snapshots';snap.mkdir(exist_ok=True)
for name,p in sources.items():shutil.copyfile(p,snap/name)
after={path:digest(Path(path)) for path in before};assert after==before
save(OUT/'protected_hashes.json',{'files':before,'all_unchanged':True,'n':len(before)})
save(OUT/'source_manifest.json',{name:{'original_path':str(p),'sha256':digest(p)} for name,p in sources.items()})
save(OUT/'samples.json',result)
print(json.dumps([{'id':r['id'],'keys':r['pkl_keys'],'av':r['av_diagnostics'],'pts':r['pts_checks'],'status':r['final_status']} for r in result],ensure_ascii=False))
