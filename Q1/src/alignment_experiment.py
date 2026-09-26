"""Nine controlled configurations, independent metrics, cross-model diagnostics and shift pairing."""
from pathlib import Path
from copy import deepcopy
from collections import Counter, defaultdict
import argparse, csv, hashlib, json, re, sys, time, unicodedata
import numpy as np
import build_features as b
from alignment_shift_experiment import read, write, sha, now

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__import__('os').environ.get('Q1_ALIGNMENT_OUTPUT', ROOT/'experiments/alignment')).resolve()
CASE='-UuX1xuaiiE$_$3'

def rows(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig',newline='')))
def csvout(p,records,fields=None):
    records=list(records);p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if fields is None:fields=list(dict.fromkeys(k for r in records for k in r))
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records)
def stat(values,prefix=''):
    x=np.asarray(values,dtype=float);x=x[np.isfinite(x)]
    return {prefix+k:v for k,v in dict(n=len(x),mean=float(x.mean()) if len(x) else None,
        median=float(np.median(x)) if len(x) else None,p90=float(np.quantile(x,.9)) if len(x) else None,
        within_100ms=float(np.mean(x<=.1+1e-9)) if len(x) else None,
        within_200ms=float(np.mean(x<=.2+1e-9)) if len(x) else None).items()}
def configurations():
    base=read(ROOT/'config/pipeline.json');result=[('baseline',deepcopy(base))]
    for label,group,field,values in [('window',None,'window_sec',[.25,1.]),
            ('match','quality','official_match_normal',[.75,.85]),
            ('prob','alignment','min_word_probability',[.4,.6]),
            ('vad','alignment','min_vad_overlap_fraction',[.05,.2])]:
        for v in values:
            c=deepcopy(base);(c if group is None else c[group])[field]=v
            result.append((label+'_'+str(v).replace('.','p'),c))
    return result
def snapshot():
    files=[ROOT/'config/pipeline.json',ROOT/'config/asr.json',ROOT/'evidence/asr_audit.json',ROOT/'data/inventory_100.csv']
    files+=list((ROOT/'results').glob('*/features.npz'))
    for name in ['features.npz','words.json','metadata.json','audio_16k.wav']:files+=list((ROOT/'native').glob('*/'+name))
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)}
def protected_check():
    expected=read(OUT/'baseline_snapshot.json')
    actual=snapshot();assert actual==expected,'Protected baseline input/output changed'
    return len(actual)
def load_sample(r):
    key=r['key'];base=ROOT/'native'/key
    with np.load(base/'features.npz',allow_pickle=False) as z:raw={k:z[k] for k in z.files}
    with np.load(ROOT/'evidence/visual_quality'/f'{key}.npz',allow_pickle=False) as z:visual={k:z[k] for k in z.files}
    return read(base/'metadata.json'),read(base/'words.json'),raw,visual
def calculate(meta,words,raw,visual,audit,c):
    flags,reasons,metrics,pairs,owners,recognized,vad=b.diagnostics(words,audit,c)
    aligned=b.align_words(words,audit,flags,pairs,owners,recognized,vad,meta['source']['duration_sec'],c)
    a,m,lengths=b.assemble(meta,raw,aligned,vad,visual,c)
    stats=audit.get('audio_stats',{})
    if 'Q3' in flags or float(stats.get('peak',0))==0 or float(stats.get('clipped_fraction',0))>c['quality']['clip_fraction_max']:
        a['audio_mask'][:]=False;a['audio_feature'][:]=0;a['native_audio_speech_mask'][:]=False
        m['audio_native_feature_indices']=[[] for _ in m['audio_native_feature_indices']]
    b.validate_arrays(a)
    return a,m,aligned,flags,metrics
def distortion(native,pooled,indices):
    idx=np.array([j for group in indices for j in group],dtype=int)
    if not len(idx):return None
    win=np.concatenate([np.full(len(group),k,dtype=int) for k,group in enumerate(indices)])
    x=native[idx].astype(np.float64);var=x.var(axis=0);active=var>1e-12
    if not active.any():return None
    error=x-pooled[win].astype(np.float64)
    return float(np.sqrt(np.mean(error[:,active]**2/var[active])))
def comparable(words,audit,alignment):
    out=[]
    for original,w in zip(words,alignment):
        indices=w['asr_word_indices'];candidate=[audit['words'][j] for j in indices]
        ctc_valid=original.get('alignment_valid',bool(original.get('normalized')) and original['end_sec']>original['start_sec'])
        valid=bool(w['lexical_match_complete'] and candidate and ctc_valid and
                   all(0<=x['start']<x['end']<=audit['audio_stats']['duration_sec'] for x in candidate))
        if valid:
            s=min(x['start'] for x in candidate);e=max(x['end'] for x in candidate)
            ds=abs(s-original['start_sec']);de=abs(e-original['end_sec'])
        else:s=e=ds=de=None
        out.append(dict(word_index=w['word_index'],word=w['word'],lexically_comparable=valid,
            retained=w['alignment_valid'],rejection='|'.join(w['reasons']),
            asr_start=s,asr_end=e,ctc_start=original['start_sec'],ctc_end=original['end_sec'],
            asr_probability=min((x.get('probability',0) for x in candidate),default=None),
            start_disagreement_sec=ds,end_disagreement_sec=de,max_disagreement_sec=max(ds,de) if valid else None))
    return out

def parameters():
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'baseline_snapshot.json').exists():write(OUT/'baseline_snapshot.json',snapshot())
    protected_check();inventory=rows(ROOT/'results/summary_100.csv');configs=configurations()
    audits={r['sample_id']:r for r in read(ROOT/'evidence/asr_audit.json')['samples']}
    write(OUT/'protocol.json',dict(schema='q1-alignment-experiment/1.0',created_at=now(),samples=100,
        experiment_release='Q1-current-ASR-20260924',configurations={k:c for k,c in configs},
        coverage='sum actual durations of valid windows / sum actual presentation durations; joint uses mask intersection',
        distortion='sample-equal mean normalized RMSE; per-sample per-channel variance on represented native observations; variance<=1e-12 excluded',
        sparse='valid window with fewer than 10 acoustic observations or fewer than 3 valid face observations',
        independence='same input snapshots; one factor at a time; common retained words compared separately; no sentiment labels used',
        selection='descriptive sensitivity; preserve baseline absent stable multi-metric improvement; no claimed global optimum'))
    samples=[];windows=[];word_records=[];cross=[];case={};t0=time.perf_counter();baseline_equal=0
    for n,r in enumerate(inventory):
        sid=r['sample_id'];meta,words,raw,visual=load_sample(r);audit=audits[sid]
        normalized,_=b.normalized_face(raw['vision'],meta['source']['width'],meta['source']['height'],raw['vision_valid'])
        baseline=None
        for name,c in configs:
            a,m,aligned,flags,metrics=calculate(meta,words,raw,visual,audit,c)
            selected={w['word_index'] for w in aligned if w['alignment_valid']}
            comparisons=comparable(words,audit,aligned)
            if name=='baseline':
                baseline=selected
                with np.load(ROOT/'results'/r['key']/'features.npz',allow_pickle=False) as z:
                    for f in ['text_feature','audio_feature','vision_feature','text_mask','audio_mask','vision_mask','time_index_us','native_vision_valid']:
                        assert np.array_equal(a[f],z[f]),(sid,f)
                baseline_equal+=1
                cross.extend(dict(sample_id=sid,key=r['key'],quality=flags[0],**w) for w in comparisons)
            dt=np.diff(a['time_index_us'],axis=1).ravel()/1e6
            joint=a['text_mask']&a['audio_mask']&a['vision_mask']
            counts={mod:np.array([len(v) for v in m[f'{mod}_native_feature_indices']]) for mod in ['audio','vision']}
            record=dict(configuration=name,sample_id=sid,key=r['key'],quality=flags[0],duration_sec=float(dt.sum()),
                windows=len(dt),timed_words=len(selected),common_words=len(selected&baseline),
                added_words=len(selected-baseline),removed_words=len(baseline-selected),
                joint_sec=float(dt[joint].sum()),joint_windows=int(joint.sum()),
                audio_nrmse=distortion(raw['audio'],a['audio_feature'],m['audio_native_feature_indices']),
                vision_nrmse=distortion(normalized,a['vision_feature'],m['vision_native_feature_indices']))
            for mod in ['text','audio','vision']:record[mod+'_sec']=float(dt[a[mod+'_mask']].sum())
            samples.append(record)
            for k,interval in enumerate(a['time_index_us']):
                windows.append(dict(configuration=name,sample_id=sid,window=k,start_us=int(interval[0]),end_us=int(interval[1]),
                    text_valid=int(a['text_mask'][k]),audio_valid=int(a['audio_mask'][k]),vision_valid=int(a['vision_mask'][k]),
                    audio_count=int(counts['audio'][k]),vision_count=int(counts['vision'][k])))
            for w in comparisons:
                i=w['word_index'];word_records.append(dict(configuration=name,sample_id=sid,**w,
                    baseline_retained=i in baseline,common_retained=i in baseline and i in selected))
            if sid==CASE:
                case[name]=dict(arrays=a,mapping=m,aligned=aligned)
        print(f'parameters {n+1}/100 {sid}',flush=True) if (n+1)%20==0 else None
    csvout(OUT/'parameter_samples.csv',samples);csvout(OUT/'parameter_windows.csv',windows)
    csvout(OUT/'parameter_words.csv',word_records);csvout(OUT/'cross_model_words.csv',cross)
    summaries=[]
    for name,c in configs:
        sr=[x for x in samples if x['configuration']==name];wr=[x for x in windows if x['configuration']==name]
        word=[x for x in word_records if x['configuration']==name]
        dur=sum(x['duration_sec'] for x in sr)
        rec=dict(configuration=name,window_sec=c['window_sec'],match_threshold=c['quality']['official_match_normal'],
            word_probability=c['alignment']['min_word_probability'],vad_overlap=c['alignment']['min_vad_overlap_fraction'],
            samples=len(sr),windows=sum(x['windows'] for x in sr),timed_words=sum(x['timed_words'] for x in sr),
            common_words=sum(x['common_words'] for x in sr),added_words=sum(x['added_words'] for x in sr),removed_words=sum(x['removed_words'] for x in sr))
        for mod in ['text','audio','vision','joint']:rec[mod+'_coverage_percent']=100*sum(x[mod+'_sec'] for x in sr)/dur
        for mod,threshold in [('audio',10),('vision',3)]:
            values=[w[mod+'_count'] for w in wr if w[mod+'_valid']]
            losses=[x[mod+'_nrmse'] for x in sr if x[mod+'_nrmse'] is not None]
            rec[mod+'_observations_median']=float(np.median(values)) if values else None
            rec[mod+'_sparse_percent']=100*float(np.mean(np.array(values)<threshold)) if values else None
            rec[mod+'_nrmse']=float(np.mean(losses)) if losses else None
            rec[mod+'_nrmse_samples']=len(losses)
        for group,predicate in [('retained',lambda w:w['retained']),('common',lambda w:w['common_retained']),
                                ('added',lambda w:w['retained'] and not w['baseline_retained']),
                                ('removed',lambda w:w['baseline_retained'] and not w['retained'])]:
            vals=[w['max_disagreement_sec'] for w in word if predicate(w) and w['lexically_comparable']]
            rec.update(stat(vals,group+'_disagreement_'))
        summaries.append(rec)
    csvout(OUT/'parameter_summary.csv',summaries)
    groups=[]
    for q in sorted({w['quality'] for w in cross}):
        for retained in [True,False]:
            vals=[w['max_disagreement_sec'] for w in cross if w['quality']==q and w['retained']==retained and w['lexically_comparable']]
            groups.append(dict(quality=q,retained=retained,**stat(vals,'disagreement_')))
    csvout(OUT/'cross_model_groups.csv',groups)
    typical(case,inventory)
    write(OUT/'parameter_run.json',dict(status='passed',sample_count=100,configurations=9,
        baseline_exact_samples=baseline_equal,baseline_compared_arrays=baseline_equal*8,
        protected_files=protected_check(),elapsed_sec=time.perf_counter()-t0,completed_at=now(),implementation_sha256=sha(__file__)))

def typical(case,inventory):
    r=next(x for x in inventory if x['sample_id']==CASE);meta,words,raw,visual=load_sample(r)
    a=case['baseline']['arrays'];m=case['baseline']['mapping'];aligned=case['baseline']['aligned'];k=1
    lo,hi=a['time_index_us'][k];wi=m['text_official_word_indices'][k]
    weight=[max(0,min(hi,int(b.us(aligned[j]['end_sec'])))-max(lo,int(b.us(aligned[j]['start_sec'])))) for j in wi]
    weights=np.array(weight)/sum(weight);tc=raw['word_text'][wi,0]
    ai=m['audio_native_feature_indices'][k];vi=m['vision_native_feature_indices'][k]
    normalized,_=b.normalized_face(raw['vision'],meta['source']['width'],meta['source']['height'],raw['vision_valid'])
    check=dict(text_first=float(np.dot(weights,tc)),audio_first=float(raw['audio'][ai,0].mean()),vision_first=float(normalized[vi,0].mean()))
    for mod in ['text','audio','vision']:assert np.isclose(check[mod+'_first'],a[mod+'_feature'][k,0],atol=1e-6)
    payload=dict(sample_id=CASE,key=r['key'],window=k,start_us=int(lo),end_us=int(hi),
        result_file='results/'+r['key']+'/features.npz',native_file='native/'+r['key']+'/features.npz',
        text_words=[dict(index=j,word=aligned[j]['word'],start=aligned[j]['start_sec'],end=aligned[j]['end_sec'],
                        overlap_us=int(weight[p]),normalized_weight=float(weights[p]),first_component=float(tc[p])) for p,j in enumerate(wi)],
        audio_indices=ai,vision_indices=vi,frame_indices=m['vision_source_frame_indices'][k],
        feature_dimensions={'text':768,'audio':25,'vision':1404},masks={mod:int(a[mod+'_mask'][k]) for mod in ['text','audio','vision']},
        values={mod:a[mod+'_feature'][k,:3].tolist() for mod in ['text','audio','vision']},
        audio_feature_names=meta['audio_feature_names'][:3],aggregation_check=check,
        note='Vector components demonstrate exact storage and aggregation; they are not sentiment scores.')
    write(OUT/'typical_window.json',payload)
    csvout(OUT/'typical_window.csv',[dict(modality=mod,window=k,start_sec=lo/1e6,end_sec=hi/1e6,
        dimension=payload['feature_dimensions'][mod],mask=payload['masks'][mod],
        source_indices=json.dumps(wi if mod=='text' else ai if mod=='audio' else vi),
        first_value=payload['values'][mod][0],second_value=payload['values'][mod][1],third_value=payload['values'][mod][2],
        result_file=payload['result_file'],array_name=mod+'_feature') for mod in ['text','audio','vision']])
    points=[]
    for mod,ticks,values,valid in [('audio',raw['audio_timestamps'],raw['audio'][:,0],a['native_audio_speech_mask']),
                                 ('vision',raw['vision_timestamps'],normalized[:,13*3+1]-normalized[:,14*3+1],a['native_vision_valid'])]:
        for j in np.flatnonzero(valid):points.append(dict(modality=mod,kind='native',time_sec=float(ticks[j]),end_sec=None,value=float(values[j])))
        for name in ['window_0p25','baseline','window_1p0']:
            v=case[name]['arrays'];cur=v[mod+'_feature'];ys=cur[:,0] if mod=='audio' else cur[:,13*3+1]-cur[:,14*3+1]
            for j,(left,right) in enumerate(v['time_index_us']):
                if v[mod+'_mask'][j]:points.append(dict(modality=mod,kind=name,time_sec=left/1e6,end_sec=right/1e6,value=float(ys[j])))
    csvout(OUT/'typical_curves.csv',points)

def normalize(s):return re.sub(r'[^\w]','',unicodedata.normalize('NFKC',s).casefold()).replace('_','')
def pair_words(base,changed):
    a=[(i,normalize(w['word'])) for i,w in enumerate(base) if normalize(w['word'])]
    c=[(i,normalize(w['word'])) for i,w in enumerate(changed) if normalize(w['word'])]
    pairs=b.ordered_matches([v for _,v in a],[v for _,v in c])
    return [(a[i][0],c[j][0]) for i,j in pairs],a,c
def official_mapping(words,recognized):
    u=[];owners=[];v=[];vo=[]
    for w in words:
        x=b.units(w['normalized']) if w.get('normalized') else []
        u.extend(x);owners.extend([w['word_index']]*len(x))
    for i,w in enumerate(recognized):
        x=b.units(w['word']);v.extend(x);vo.extend([i]*len(x))
    pairs=dict(b.ordered_matches(u,v));mapping={}
    for w in words:
        needed=[j for j,k in enumerate(owners) if k==w['word_index']]
        if needed and all(j in pairs for j in needed):mapping[w['word_index']]=sorted({vo[pairs[j]] for j in needed})
    return mapping
def valid_time(w,duration):return np.isfinite([w['start'],w['end']]).all() and 0<=w['start']<w['end']<=duration+.04

def shifts():
    inventory=rows(ROOT/'results/summary_100.csv');sample_rows=[];word_rows=[];official=[]
    for r in inventory:
        sid=r['sample_id'];key=r['key'];base=read(OUT/'decodes'/f'{key}_0000.json');words=read(ROOT/'native'/key/'words.json')
        mapping=official_mapping(words,base['words'])
        for delta in [.25,.5,1.]:
            changed=read(OUT/'decodes'/f'{key}_{int(delta*1000):04d}.json')
            pairs,ba,ca=pair_words(base['words'],changed['words']);validpairs=[];mappingpairs=dict(pairs)
            for i,j in pairs:
                x=base['words'][i];y=changed['words'][j]
                if valid_time(x,base['transformed_samples']/16000) and valid_time(y,changed['transformed_samples']/16000):
                    rs=abs(y['start']-x['start']-delta);re_=abs(y['end']-x['end']-delta)
                    validpairs.append((rs,re_))
                    word_rows.append(dict(sample_id=sid,shift_sec=delta,status='matched',base_index=i,shifted_index=j,word=x['word'],
                        baseline_start=x['start'],baseline_end=x['end'],shifted_start=y['start'],shifted_end=y['end'],
                        start_residual_sec=rs,end_residual_sec=re_,max_residual_sec=max(rs,re_),
                        both_accepted=base['accepted'] and changed['accepted']))
                else:word_rows.append(dict(sample_id=sid,shift_sec=delta,status='invalid_time',base_index=i,shifted_index=j,word=x['word']))
            for label,ww,matched in [('lost',base['words'],{i for i,j in pairs}),('added',changed['words'],{j for i,j in pairs})]:
                for j,w in enumerate(ww):
                    if normalize(w['word']) and j not in matched:word_rows.append(dict(sample_id=sid,shift_sec=delta,status=label,
                        base_index=j if label=='lost' else None,shifted_index=j if label=='added' else None,word=w['word']))
            record=dict(sample_id=sid,key=key,quality=r['quality_candidate'],shift_sec=delta,baseline_status=base['status'],shifted_status=changed['status'],
                baseline_accepted=base['accepted'],shifted_accepted=changed['accepted'],baseline_words=len(ba),shifted_words=len(ca),
                matched_words=len(pairs),valid_time_pairs=len(validpairs),lost_words=len(ba)-len(pairs),added_words=len(ca)-len(pairs),
                retention=len(pairs)/len(ba) if ba else None,
                words_wholly_inside_inserted_silence=sum(0<=w['start']<w['end']<=delta for w in changed['words']))
            record.update(stat([s for s,e in validpairs],'start_'));record.update(stat([e for s,e in validpairs],'end_'))
            sample_rows.append(record)
            for wi,indices in mapping.items():
                if not all(i in mappingpairs for i in indices):continue
                before=[base['words'][i] for i in indices];after=[changed['words'][mappingpairs[i]] for i in indices]
                if not all(valid_time(w,base['transformed_samples']/16000) for w in before):continue
                if not all(valid_time(w,changed['transformed_samples']/16000) for w in after):continue
                rs=abs(min(w['start'] for w in after)-min(w['start'] for w in before)-delta)
                re_=abs(max(w['end'] for w in after)-max(w['end'] for w in before)-delta)
                official.append(dict(sample_id=sid,word_index=wi,shift_sec=delta,start_residual_sec=rs,end_residual_sec=re_,
                    max_residual_sec=max(rs,re_),both_accepted=base['accepted'] and changed['accepted']))
    csvout(OUT/'shift_samples.csv',sample_rows);csvout(OUT/'shift_words.csv',word_rows);csvout(OUT/'shift_official_words.csv',official)
    summaries=[]
    for delta in [.25,.5,1.]:
        ss=[r for r in sample_rows if r['shift_sec']==delta];ww=[w for w in word_rows if w['shift_sec']==delta and w['status']=='matched']
        rec=dict(shift_sec=delta,samples=len(ss),skipped_zero=sum(r['baseline_status']=='skipped_zero_audio' for r in ss),
            decode_errors=sum(r['baseline_status']=='error' or r['shifted_status']=='error' for r in ss),
            baseline_accepted=sum(r['baseline_accepted'] for r in ss),both_accepted=sum(r['baseline_accepted'] and r['shifted_accepted'] for r in ss),
            baseline_words=sum(r['baseline_words'] for r in ss),shifted_words=sum(r['shifted_words'] for r in ss),
            matched_words=sum(r['matched_words'] for r in ss),lost_words=sum(r['lost_words'] for r in ss),added_words=sum(r['added_words'] for r in ss),
            valid_time_pairs=len(ww),inserted_silence_words=sum(r['words_wholly_inside_inserted_silence'] for r in ss))
        rec['lexical_retention_percent']=100*rec['matched_words']/max(1,rec['baseline_words'])
        for endpoint in ['start','end','max']:rec.update(stat([w[endpoint+'_residual_sec'] for w in ww],endpoint+'_'))
        rec.update(stat([w['max_residual_sec'] for w in ww if w['both_accepted']],'accepted_max_'))
        summaries.append(rec)
    csvout(OUT/'shift_summary.csv',summaries)
    parameter_words=rows(OUT/'parameter_words.csv');shiftlookup=defaultdict(list)
    for w in official:shiftlookup[(w['sample_id'],w['word_index'])].append(w)
    updated=rows(OUT/'parameter_summary.csv')
    for rec in updated:
        keep=[w for w in parameter_words if w['configuration']==rec['configuration'] and w['retained']=='True']
        samples=[x for w in keep for x in shiftlookup[(w['sample_id'],int(w['word_index']))]]
        common=[x for w in keep if w['common_retained']=='True' for x in shiftlookup[(w['sample_id'],int(w['word_index']))]]
        rec.update(shift_possible_pairs=3*len(keep),shift_matched_pairs=len(samples),
            shift_pair_coverage_percent=100*len(samples)/max(1,3*len(keep)))
        rec.update(stat([x['max_residual_sec'] for x in samples],'shift_max_'))
        rec.update(stat([x['max_residual_sec'] for x in common],'common_shift_max_'))
    csvout(OUT/'parameter_summary.csv',updated)
    write(OUT/'shift_analysis.json',dict(status='passed',samples=100,pairs=300,raw_decode_files=400,
        lexical_pairing='Unicode NFKC casefold punctuation removal; deterministic ordered LCS; repeated words may remain ambiguous',
        metrics='residual of known input translation, not absolute word-boundary error',
        current_protected_files=protected_check(),completed_at=now()))

def main():
    sys.stdout.reconfigure(encoding='utf-8');p=argparse.ArgumentParser();p.add_argument('phase',choices=['parameters','shifts','protect'])
    args=p.parse_args()
    if args.phase=='parameters':parameters()
    elif args.phase=='shifts':shifts()
    else:print(json.dumps({'protected_files':protected_check(),'status':'passed'}))
if __name__=='__main__':main()
