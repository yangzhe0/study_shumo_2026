"""Recompute prediction/explanation, link raw evidence and verify Q3 outputs.

Run inside Q3. Frozen scientific sources remain unchanged.
The --rebuild-media option recomputes all localization stages from original video.
No original video or pretrained acoustic weight is copied into the deliverable.
"""
from pathlib import Path
import argparse,copy,csv,html,json,os,re,subprocess,sys,wave
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from runtime import media_map as m
import refine_anchors as refine

def command(args):
    subprocess.run([str(v) for v in args],check=True)

def replay_inference(out):
    from runtime import infer_features as task
    task.ROOT=ROOT;task.FINAL=ROOT/'outputs_q3_final';task.DATA=ROOT/'data/attachment4/aligned_50';task.OUT=out
    task.main()
    old=m.read(ROOT/'outputs_q3_final/attachment4_final/inference_results.json')['results']
    current=m.read(out/'inference_results.json')['results'];checked=0;delta=0.
    for a,b in zip(old,current):
        assert a['id']==b['id']
        for k,v in a.items():
            if k in ('feature_file','video_file'):continue
            if isinstance(v,float):
                delta=max(delta,abs(v-b[k]));assert abs(v-b[k])<2e-6,(a['id'],k)
            else:assert v==b[k],(a['id'],k)
            checked+=1
    m.save(out/'frozen_comparison.json',dict(rows=len(current),checked_fields=checked,max_numeric_error=delta))
    return current

def token_map(rows):
    import pickle,numpy as np
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(ROOT/'tokenizer',local_files_only=True,use_fast=True)
    result={}
    for r in rows:
        e=tokenizer(r['raw_text'],truncation=True,max_length=50,padding='max_length',return_offsets_mapping=True)
        s=pickle.loads((ROOT/'data/attachment4/aligned_50'/(r['id']+'.pkl')).read_bytes())
        assert np.array_equal([e['input_ids'],e['attention_mask'],e['token_type_ids']],s['text_bert'])
        result[r['id']]=e
    return result

def envelope(target,timeline,pts):
    import numpy as np
    r=copy.deepcopy(target)
    spans=[[r['audio_start'],r['audio_end']]]
    for c in r['candidates']:
        spans.extend([[v+timeline['audio_offset'] for v in c[k]] for k in ('interval','ctc_interval') if c.get(k)])
    a=min(v[0] for v in spans);b=max(v[1] for v in spans)
    r['estimated_interval_before_playback_envelope']=[r['audio_start'],r['audio_end']]
    r.update(audio_start=a,audio_end=b,playback_interval_rule='envelope_of_all_accepted_endpoint_estimates',frames=[])
    available=np.flatnonzero((pts>=a)&(pts<b));assert len(available)
    for name,t in [('start',a),('mid',(a+b)/2),('end',b)]:
        i=int(available[np.argmin(abs(pts[available]-t))])
        r['frames'].append(dict(position=name,index=i,pts=float(pts[i]),absolute_pts=float(pts[i]+timeline['origin'])))
    return r

def export_media(out,video,audio,timeline,target,sid,t):
    import numpy as np
    folder=out/'media'/sid;folder.mkdir(parents=True,exist_ok=True)
    lo=round((target['audio_start']-timeline['audio_offset'])*16000)
    hi=round((target['audio_end']-timeline['audio_offset'])*16000)
    assert 0<=lo<hi<=len(audio)
    pcm=np.rint(np.clip(audio[lo:hi],-1.,32767/32768)*32768).astype('<i2').tobytes()
    path=folder/(t+'.wav')
    with wave.open(str(path),'wb') as f:f.setnchannels(1);f.setsampwidth(2);f.setframerate(16000);f.writeframes(pcm)
    with wave.open(str(path),'rb') as f:assert f.getnframes()==hi-lo and f.readframes(hi-lo)==pcm
    target['audio_file']=str(path.relative_to(out));target['audio_sample_range']=[lo,hi]
    for frame in target['frames']:
        path=folder/(t+'_'+frame['position']+'.jpg')
        args=['ffmpeg','-v','info','-copyts','-n','-i',str(video),'-map','0:v:0','-vf',f"select='eq(n,{frame['index']})',showinfo",'-fps_mode','passthrough','-frames:v','1','-q:v','3',str(path)]
        log=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,check=True).stderr
        times=[float(v) for v in re.findall(r'pts_time:([-+0-9.eE]+)',log)]
        assert len(times)==1 and abs(times[0]-frame['absolute_pts'])<.0001
        frame.update(file=str(path.relative_to(out)),decoded_pts=times[0],sha256=m.sha(path))
    target['audio_sha256']=m.sha(out/target['audio_file'])

def build(out,evidence,rows):
    import numpy as np
    tokens=token_map(rows);media_entries={r['id']:r for r in m.read(evidence/'media_mapping.json')['results']}
    execution=m.read(evidence/'execution.json');media_root=ROOT.parent/execution['media_root']
    records=[];csvrows=[]
    for row in rows:
        sid=row['id'];e=media_entries[sid];tok=tokens[sid];targets={}
        assert m.sha(ROOT/'data/attachment4/aligned_50'/(sid+'.pkl'))==e['feature_sha256']
        audio=pts=timeline=None
        if row['main_modality']!='Text':audio,pts,timeline=m.decode_media(media_root/e['video_name'])
        flat={k:v for k,v in row.items() if k not in ('raw_text','feature_file','video_file')}
        flat['raw_text']=row['raw_text'];flat['evidence_card']='evidence.html#sample-'+sid
        for t in ('reg','cls'):
            pos=row[f'best_{t}_effective_positions'];a,b=tok['offset_mapping'][pos[0]][0],tok['offset_mapping'][pos[-1]][1]
            assert pos==e['targets'][t]['feature_positions']
            assert [a,b]==[e['targets'][t]['key_char_start'],e['targets'][t]['key_char_end']]
            exact=row['raw_text'][a:b];assert exact==e['targets'][t]['key_text']
            if row['main_modality']=='Text':
                target=dict(status='text_verified',key_text=exact,key_char_start=a,key_char_end=b,feature_positions=pos,
                    audio_start=None,audio_end=None,frames=[],audio_file=None,granularity='text',word_status='not_applicable')
            else:
                assert e['targets'][t]['status']=='phrase_verified',(sid,t,'required media target not localized')
                target=envelope(e['targets'][t],timeline,pts)
                export_media(out,media_root/e['video_name'],audio,timeline,target,sid,t)
            targets[t]=target
            for k in ('status','granularity','word_status','key_text','key_char_start','key_char_end','feature_positions','audio_start','audio_end','audio_file'):
                flat[f'{t}_{k}']=target.get(k)
            flat[f'{t}_frames']=target['frames']
            flat[f'{t}_recognition_variants']=target.get('recognition_variants',[])
            flat[f'{t}_word_uncertainty']=target.get('word_uncertainty',[])
            flat[f'{t}_start_observed_range']=target.get('start_observed_range')
            flat[f'{t}_end_observed_range']=target.get('end_observed_range')
        flat['mapping_basis']='exact token offsets' if row['main_modality']=='Text' else 'official aligned-position correspondence + reconstructed speech timing + actual video PTS'
        flat['original_av_pooling_times_recovered']=False
        records.append(dict(prediction={k:v for k,v in row.items() if k not in ('feature_file','video_file')},
            feature_sha256=e['feature_sha256'],video_name=e['video_name'],video_sha256=e['video_sha256'],targets=targets))
        csvrows.append(flat)
    m.save(out/'results.json',dict(results=records))
    fields=list(csvrows[0])
    with (out/'attachment4_predictions_explanations.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        w.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()} for row in csvrows)
    make_html(out,records)
    return records

def make_html(out,records):
    esc=html.escape;parts=['<!doctype html><meta charset="utf-8"><title>Q3 预测与证据</title><style>body{font:16px system-ui;max-width:1050px;margin:32px auto;line-height:1.6;color:#172b3a}article{border-top:2px solid #345;padding:24px 0}img{width:30%;vertical-align:top}table{border-collapse:collapse}td,th{padding:5px 18px;border:1px solid #ccd}mark{background:#ffe0a0}.note{color:#645631}audio{display:block;margin:10px 0}</style><h1>Q3 预测与关键证据</h1><p>同一个冻结 M3 模型输出预测、模态删除作用量与局部窗口。文本高亮严格对应模型选中位置；音频与帧用于语义回看，时间为重新估计，不代表原始特征提取器池化边界。分类窗口解释完整预测类别的概率，主要参考模态按强度删除作用量选择。</p>']
    windows=list(csv.DictReader((out/'inference/attachment4_windows.csv').open(encoding='utf-8-sig')))
    for e in records:
        r=e['prediction'];sid=r['id']
        parts.append(f'<article id="sample-{sid}"><h2>{sid} · {esc(r["main_modality"])}</h2><p>预测：{r["pred_class"]}；强度：{r["pred_strength"]:.6f}。附件4无真值标签，不报告准确率。</p><table><tr><th>模态</th><th>强度删除作用量</th><th>归一化占比</th><th>分类概率变化</th></tr>')
        for mod in ('text','audio','vision'):
            parts.append(f'<tr><td>{mod}</td><td>{r[mod+"_effect"]:.6f}</td><td>{r[mod+"_effect_norm"]:.2%}</td><td>{r[mod+"_effect_cls"]:.6f}</td></tr>')
        parts.append('</table><p>占比是删除模态后的相对变化量，不是正确率或因果贡献百分比。</p>')
        if r['vision_all_zero_content']:parts.append('<p class="note">本样本视觉有效内容为零；任何回看画面均不被解释为模型采用了某种表情。</p>')
        if r['class_reg_sign_conflict']:parts.append('<p class="note">分类与强度符号不一致：两个输出头独立，保留原始预测。</p>')
        for t,target in e['targets'].items():
            a,b=target['key_char_start'],target['key_char_end'];raw=r['raw_text']
            parts.append(f'<h3>{"强度" if t=="reg" else "分类"}关键证据</h3><p>{esc(raw[:a])}<mark>{esc(raw[a:b])}</mark>{esc(raw[b:])}</p><p>原始特征位置：{target["feature_positions"]}；删除该窗口作用量：{r["best_"+t+"_effect"]:.6f}；只保留该窗口的变化量：{r["Suff_"+t]:.6f}。</p>')
            ws=[w for w in windows if w['id']==sid and w['valid_window']=='True'];values=[float(w['local_'+t+'_effect']) for w in ws];mx=max(values,default=1) or 1
            bars=''.join(f'<rect x="{10+i*18}" y="{100-v/mx*90:.3f}" width="14" height="{v/mx*90:.3f}" fill="#226e9b"/>' for i,v in enumerate(values))
            parts.append(f'<svg role="img" aria-label="主要参考模态内所有有效窗口的删除作用量" viewBox="0 0 {max(200,len(values)*18+20)} 115">{bars}</svg><p>各柱按窗口起点排序；纵向高度为同一目标的窗口删除作用量，最高值 {mx:.6f}。</p>')
            if target['audio_file']:
                parts.append(f'<p>目标短语回放范围：{target["audio_start"]:.4f}–{target["audio_end"]:.4f} 秒。来源：{esc(e["video_name"])}</p><audio controls preload="none" src="{target["audio_file"]}"></audio>')
                parts.extend(f'<img src="{f["file"]}" alt="原视频第 {f["index"]} 帧，PTS {f["pts"]:.6f} 秒">' for f in target['frames'])
                if target['word_status']=='uncertain':parts.append('<p class="note">整段可定位；逐词精度存在不确定性。不得把整段定位通过解释为每个词的边界均已验证。</p>')
                if target.get('recognition_variants'):parts.append('<p class="note">原文与自动识别差异保留：'+esc(json.dumps(target['recognition_variants'],ensure_ascii=False))+'</p>')
                if target.get('start_observed_range'):parts.append('<p class="note">观测起点范围 '+esc(str(target['start_observed_range']))+'；终点范围 '+esc(str(target['end_observed_range']))+'。这些是方法间的观测范围，不是统计置信区间。</p>')
        parts.append('</article>')
    (out/'evidence.html').write_text(''.join(parts),encoding='utf-8')

def verify(out):
    import numpy as np
    execution=m.read(out/'execution.json');evidence=ROOT/execution['media_evidence'];refine.verify(evidence)
    records=m.read(out/'results.json')['results'];assert len(records)==20
    fresh=m.read(out/'inference/inference_results.json')['results'];tokens=token_map(fresh)
    table=list(csv.DictReader((out/'attachment4_predictions_explanations.csv').open(encoding='utf-8-sig')))
    assert len(table)==20;count=0;frames=0;media_targets=0
    media_root=ROOT.parent/m.read(evidence/'execution.json')['media_root']
    verified_media={e['id']:e for e in m.read(evidence/'media_mapping.json')['results']}
    windows=list(csv.DictReader((out/'inference/attachment4_windows.csv').open(encoding='utf-8-sig')))
    for row,e,new in zip(table,records,fresh):
        r=e['prediction'];assert r['id']==row['id']==new['id']
        assert r=={k:v for k,v in new.items() if k not in ('feature_file','video_file')}
        for k in ('pred_strength','p_negative','p_neutral','p_positive'):assert float(row[k])==r[k]
        for t,target in e['targets'].items():
            selected=max([w for w in windows if w['id']==r['id'] and w['valid_window']=='True'],key=lambda w:float(w['local_'+t+'_effect']))
            assert int(selected['window_start'])==r[f'best_{t}_window_start']
            assert json.loads(selected['effective_positions'])==target['feature_positions']
            assert abs(float(selected['local_'+t+'_effect'])-r['Comp_'+t])<=1e-6
            a,b=target['key_char_start'],target['key_char_end'];assert r['raw_text'][a:b]==target['key_text']==row[t+'_key_text']
            assert row[t+'_status']==target['status'];count+=1
            if r['main_modality']=='Text':assert target['status']=='text_verified' and not target['audio_file'];continue
            assert target['status']=='phrase_verified';media_targets+=1
            audio,pts,timeline=m.decode_media(media_root/e['video_name']);lo,hi=target['audio_sample_range']
            expected_target=envelope(verified_media[r['id']]['targets'][t],timeline,pts)
            assert target['audio_start']==expected_target['audio_start'] and target['audio_end']==expected_target['audio_end']
            assert [lo,hi]==[round((expected_target[k]-timeline['audio_offset'])*16000) for k in ('audio_start','audio_end')]
            assert 0<=lo<hi<=len(audio)
            for actual_frame,expected_frame in zip(target['frames'],expected_target['frames']):
                assert all(actual_frame[k]==v for k,v in expected_frame.items())
            assert len(target['frames'])==len(expected_target['frames'])==3
            for k in ('audio_start','audio_end'):assert float(row[t+'_'+k])==target[k]
            assert json.loads(row[t+'_frames'])==target['frames']
            expected=np.rint(np.clip(audio[lo:hi],-1.,32767/32768)*32768).astype('<i2').tobytes()
            with wave.open(str(out/target['audio_file']),'rb') as f:assert f.getframerate()==16000 and f.readframes(f.getnframes())==expected
            assert m.sha(out/target['audio_file'])==target['audio_sha256']
            for frame in target['frames']:
                assert pts[frame['index']]==frame['pts'] and target['audio_start']<=frame['pts']<target['audio_end']
                assert m.sha(out/frame['file'])==frame['sha256'];frames+=1
    page=(out/'evidence.html').read_text(encoding='utf-8')
    for path in re.findall(r'src="([^"]+)"',page):assert (out/path).is_file()
    assert len(re.findall(r'<article ',page))==20
    for rel,v in m.read(out/'sources.json').items():assert m.sha(ROOT/rel)==v,rel
    return dict(status='PASS',fresh_inference_rows=20,selected_windows_recomputed=40,text_spans_verified=count,
        required_media_targets=media_targets,raw_audio_clips_verified=media_targets,decoded_video_frames=frames,
        html_cards=20,official_feature_pooling_times_recovered=False,manual_timestamp_accuracy_measured=False,
        source_model_unchanged=True)

def run(args):
    out=args.output.resolve();assert out.is_relative_to(ROOT/'runs') and not out.exists();out.mkdir(parents=True)
    if args.rebuild_media:
        stages=[([ROOT/'run.py','media-map','--output',out/'whole'],out/'whole'),
                ([ROOT/'local_recheck.py','--input',out/'whole','--output',out/'local'],out/'local'),
                ([ROOT/'phrase_recheck.py','--input',out/'whole','--local-input',out/'local','--output',out/'phrase'],out/'phrase'),
                ([ROOT/'refine_anchors.py','--input',out/'phrase','--output',out/'refined'],out/'refined')]
        for argv,directory in stages:
            with (out/(directory.name+'.log')).open('w') as log:subprocess.run([sys.executable,'-B',*[str(v) for v in argv]],stdout=log,stderr=subprocess.STDOUT,check=True)
        evidence=out/'refined'
    else:evidence=args.media_evidence.resolve()
    assert evidence.is_relative_to(ROOT/'runs');refine.verify(evidence)
    m.save(out/'execution.json',dict(media_evidence=str(evidence.relative_to(ROOT)),media_rebuilt=args.rebuild_media,command=sys.argv))
    paths=[Path(__file__),ROOT/'runtime/infer_features.py',ROOT/'run_comparison.py',ROOT/'outputs_q3_final/m3_weighted_alpha075_seed42_final.pt',ROOT/'outputs_q3_final/preprocessing.npz']
    m.save(out/'sources.json',{str(path.relative_to(ROOT)):m.sha(path) for path in paths})
    rows=replay_inference(out/'inference');build(out,evidence,rows)
    report=verify(out);m.save(out/'verification.json',report);print(json.dumps(report,ensure_ascii=False))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--media-evidence',type=Path);ap.add_argument('--rebuild-media',action='store_true');ap.add_argument('--verify-only',action='store_true')
    args=ap.parse_args()
    if args.verify_only:print(verify(args.output.resolve()))
    else:run(args)
