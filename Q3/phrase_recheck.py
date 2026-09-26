"""Phrase/local-context verification, with uncertainty kept separate from location.

All thresholds come from the existing Q1/Q3 engineering defaults. This adds a
different acceptance unit (phrase/context), not a claim of word-level accuracy.
Context mode permits one explicitly recorded auxiliary-verb recognition variant;
it requires unchanged content words plus immediately adjacent reliable anchors.
Negation, content substitution, missing words and duplicate occurrences fail.
"""
from pathlib import Path
import argparse
import copy
import csv
import json
import os
import sys
import time
from collections import Counter

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from runtime import compat
from runtime import media_map as m
import local_recheck as local

# These are recognized variants, NOT semantic equivalents. The official target
# and the recognized alternative are always emitted separately in context mode.
AUXILIARIES=frozenset('CAN COULD MAY MIGHT WILL WOULD SHALL SHOULD'.split())
POLICY=dict(version='q3-phrase-context-v1',base=m.POLICY,
            phrase_probability_source='Q1 quality.asr_mean_word_probability',
            phrase_probability=.6,ctc_score=.5,boundary_seconds=.2,
            padding_seconds=[0.,.5,1.],
            exact_routes=['whole_clip','all_distinct_local_crops'],
            context_requires_both_immediate_neighbors=True,
            context_max_auxiliary_variants=1,context_min_content_anchors=2,
            context_min_anchor_letters=4,negation_never_ignored=True,
            accuracy_measured=False,original_feature_pooling_recovered=False)


def indexes(words,target):
    return [i for i,w in enumerate(words) if w['char_start']<target['key_char_end'] and w['char_end']>target['key_char_start']]


def phrase_candidate(official,idx,ctc,asr,vad,q1,config,duration):
    c=m.target_candidate(official,idx,ctc,asr,vad,q1,config,duration)
    c['word_confidence_passed']=c['checks'].get('word_probability',False)
    if c['interval'] is None:
        return c
    c['checks'].pop('word_probability',None)
    mean=sum(w['probability'] for w in c['words'])/len(c['words'])
    c['mean_word_probability']=mean
    c['checks']['phrase_mean_probability']=mean>=config['quality']['asr_mean_word_probability']
    c['checks']['ctc_endpoint_support']=min(ctc[idx[0]]['score'],ctc[idx[-1]]['score'])>=POLICY['ctc_score']
    c['reasons']=[r for r in c['reasons'] if r!='word_probability']
    c['reasons']=list(dict.fromkeys(c['reasons']+[k for k,v in c['checks'].items() if not v]))
    c['passed']=bool(c['checks']) and all(c['checks'].values()) and not c['reasons']
    c['word_confidence_passed']=bool(c['word_confidence_passed'] and all(ctc[i]['score']>=POLICY['ctc_score'] for i in idx))
    return c


def aggregate(candidates,timeline,pts,route,granularity='phrase'):
    r=m.final_target(candidates,timeline,pts)
    r['route']=route;r['granularity']=granularity
    if r['status']=='phrase_verified':
        if not all(c.get('word_confidence_passed',False) for c in candidates):r['word_status']='uncertain'
        if granularity=='context':
            import numpy as np
            # Conservative observed enclosing interval; no probability coverage
            # claim is made for this min/max range.
            spans=[c[k] for c in candidates for k in ('interval','ctc_interval')]
            a=min(x[0] for x in spans)+timeline['audio_offset']
            b=max(x[1] for x in spans)+timeline['audio_offset']
            available=np.flatnonzero((pts>=a)&(pts<b))
            if not len(available):
                r.update(status='unresolved',audio_start=None,audio_end=None,frames=[],reasons=['no_context_frame']);return r
            r.update(status='context_verified',word_status='uncertain',audio_start=a,audio_end=b)
            r['frames']=[]
            for name,t in [('start',a),('mid',(a+b)/2),('end',b)]:
                i=int(available[np.argmin(abs(pts[available]-t))])
                r['frames'].append(dict(position=name,index=i,pts=float(pts[i]),absolute_pts=float(pts[i]+timeline['origin'])))
    return r


def context_matches(reference,recognized):
    hits=[]
    for j in range(len(recognized)-len(reference)+1):
        differences=[];valid=True
        for k,(a,b) in enumerate(zip(reference,recognized[j:j+len(reference)])):
            if a==b:continue
            if k not in (0,len(reference)-1) and a in AUXILIARIES and b in AUXILIARIES:
                differences.append(dict(position=k,official=a,recognized=b))
            else:valid=False;break
        if valid and len(differences)<=POLICY['context_max_auxiliary_variants']:hits.append((j,differences))
    return hits


def context_candidate(official,idx,ctc,asr,vad,q1,config,duration):
    c=dict(passed=False,reasons=[],checks={},interval=None,ctc_interval=None,words=[],word_boundaries_consistent=False,
           word_confidence_passed=False,recognition_variants=[])
    if not asr['accepted']:
        c['reasons']=['asr_quality_rejected'];return c
    if idx[0]==0 or idx[-1]+1>=len(official):
        c['reasons']=['missing_external_context_anchor'];return c
    lo,hi=idx[0]-1,idx[-1]+1
    context_idx=list(range(lo,hi+1))
    reference=[official[i]['normalized'] for i in context_idx]
    hits=context_matches(reference,[w['normalized'] for w in asr['words']])
    c['context_occurrences']=len(hits)
    if len(hits)!=1:
        c['reasons']=['context_text_missing_or_ambiguous'];return c
    j,variants=hits[0];chosen=asr['words'][j:j+len(reference)]
    core=[i-lo for i in idx if len(official[i]['normalized'])>=POLICY['context_min_anchor_letters'] and official[i]['normalized'] not in AUXILIARIES]
    if len(core)<POLICY['context_min_content_anchors']:
        c['reasons']=['insufficient_distinctive_content_anchors'];return c
    anchors=[0,len(reference)-1]
    aligned=[ctc[i] for i in context_idx]
    outer_delta=max(abs(chosen[0]['start']-aligned[0]['start']),abs(chosen[-1]['end']-aligned[-1]['end']))
    anchor_delta=max(abs(chosen[i][k]-aligned[i][k]) for i in anchors for k in ('start','end'))
    core_delta=max(abs(chosen[i][k]-aligned[i][k]) for i in core for k in ('start','end'))
    conf=config['alignment']['min_word_probability']
    checks=dict(
        english=asr.get('language')=='en' and asr.get('language_probability',0)>=config['quality']['english_candidate'],
        anchor_asr_support=all(chosen[i]['probability']>=conf for i in anchors+core),
        external_anchor_ctc_support=all(aligned[i]['score']>=POLICY['ctc_score'] for i in anchors),
        content_ctc_support=sum(aligned[i]['score'] for i in core)/len(core)>=POLICY['ctc_score'],
        external_boundary_agreement=anchor_delta<=POLICY['boundary_seconds'],
        content_boundary_agreement=core_delta<=POLICY['boundary_seconds'],
        timestamps=all(0<=w['start']<w['end']<=duration and 0<=v['start']<v['end']<=duration for w,v in zip(chosen,aligned)),
        order=all(w['start']>=v['start'] and w['end']>=v['end'] for v,w in zip(chosen,chosen[1:])),
        inside_bracket=all(chosen[0]['end']<=w['start']<w['end']<=chosen[-1]['start'] for w in chosen[1:-1]),
        ctc_inside_bracket=all(aligned[0]['end']<=w['start']<w['end']<=aligned[-1]['start'] for w in aligned[1:-1]),
        vad_support=all(q1.overlap(chosen[i]['start'],chosen[i]['end'],vad)/max(chosen[i]['end']-chosen[i]['start'],1e-9)>=config['alignment']['min_vad_overlap_fraction'] for i in anchors+core),
        interword_gap=max([w['start']-v['end'] for v,w in zip(chosen,chosen[1:])]+[0.])<=m.POLICY['max_interword_gap_sec'],
    )
    c.update(checks=checks,passed=all(checks.values()),reasons=[k for k,v in checks.items() if not v],
        interval=[chosen[0]['start'],chosen[-1]['end']],ctc_interval=[aligned[0]['start'],aligned[-1]['end']],
        words=chosen,recognition_variants=variants,content_anchors=[reference[i] for i in core],
        external_anchors=[reference[0],reference[-1]],endpoint_delta=outer_delta,anchor_delta=anchor_delta,core_delta=core_delta,
        target_candidate_interval=[chosen[1]['start'],chosen[-2]['end']],
        original_target_precision_claimed=False)
    return c


def evaluate(e,target,ctc_runs,local_record,pts,q1,config):
    official=e['ctc_words'];idx=indexes(official,target);duration=e['timeline']['decoded_duration']
    # Compare all 3 ASR runs against all 3 independently recomputed acoustic
    # paths; no favorable single run is selected.
    exact=[phrase_candidate(official,idx,cr['words'],a,e['vad'],q1,config,duration) for a in e['asr_runs'] for cr in ctc_runs]
    full=aggregate(exact,e['timeline'],pts,'whole_phrase')
    alternatives={'whole_phrase':full}
    selected=full
    if full['status']!='phrase_verified' and local_record is not None:
        crops=[];seen=set();candidates=[]
        for crop in local_record['local']['crops']:
            key=(crop['plan']['start_sample'],crop['plan']['stop_sample'])
            if key in seen:continue
            seen.add(key);crops.append(list(key))
            local_official=[official[i] for i in crop['plan']['official_word_indexes']]
            li=crop['plan']['target_word_indexes']
            for a in crop['asr_runs']:
                c=phrase_candidate(local_official,li,crop['ctc_words'],a,crop['vad'],q1,config,duration)
                if c['interval'] is not None:
                    checks=[]
                    for cr in ctc_runs:
                        fw=[cr['words'][i] for i in idx]
                        checks.append(max(abs(c['interval'][0]-fw[0]['start']),abs(c['interval'][1]-fw[-1]['end']))<=POLICY['boundary_seconds']
                                      and sum(w['score'] for w in fw)/len(fw)>=POLICY['ctc_score']
                                      and min(fw[0]['score'],fw[-1]['score'])>=POLICY['ctc_score'])
                    c['checks']['all_full_acoustic_runs_agree']=all(checks)
                    if not all(checks):c['reasons'].append('all_full_acoustic_runs_agree')
                    c['passed']=all(c['checks'].values()) and not c['reasons']
                candidates.append(c)
        loc=aggregate(candidates,e['timeline'],pts,'local_phrase')
        loc['distinct_crop_samples']=crops
        alternatives['local_phrase']=loc
        if loc['status']=='phrase_verified':selected=loc
    if selected['status']!='phrase_verified':
        contexts=[context_candidate(official,idx,cr['words'],a,e['vad'],q1,config,duration) for a in e['asr_runs'] for cr in ctc_runs]
        context=aggregate(contexts,e['timeline'],pts,'bounded_context','context')
        alternatives['bounded_context']=context
        if context['status']=='context_verified':selected=context
    result=copy.deepcopy(selected)
    for k in ('key_text','key_char_start','key_char_end','expanded_text','feature_positions'):result[k]=target[k]
    if result['status']=='context_verified':
        result['context_text']=' '.join(w['word'] for w in official[idx[0]-1:idx[-1]+2])
    result['word_uncertainty']=[]
    if result['word_status']=='uncertain':
        result['word_uncertainty']=sorted(set(w['word'] for c in result['candidates'] for w in c.get('words',[]) if w['probability']<config['alignment']['min_word_probability']))
        result['recognition_variants']=[v for c in result['candidates'] for v in c.get('recognition_variants',[])]
    return result,alternatives


def frame_pts(video,origin):
    import numpy as np
    frames=json.loads(m.command(['ffprobe','-v','error','-select_streams','v:0','-show_frames','-show_entries',
                                'frame=pts_time,best_effort_timestamp_time','-of','json',str(video)]))['frames']
    return np.array([float(f.get('pts_time',f.get('best_effort_timestamp_time')))-origin for f in frames])


def export(output,entries):
    m.export_table(ROOT,output,entries)
    path=output/'attachment4_predictions_explanations_media.csv'
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);fields=reader.fieldnames;rows=list(reader)
    extras=[f'media_{t}_{k}' for t in m.TARGETS for k in ('granularity','context_text','word_uncertainty')]
    for row,e in zip(rows,entries):
        row['media_mapping_version']=POLICY['version']
        for t,r in e['targets'].items():
            for k in ('granularity','context_text'):row[f'media_{t}_{k}']=r.get(k,'')
            row[f'media_{t}_word_uncertainty']=';'.join(r.get('word_uncertainty',[]))
            row[f'media_{t}_note']='route='+r['route']+';'+('enclosing context only; exact target/word boundaries remain unverified' if r['status']=='context_verified' else 'phrase location checked; word-level uncertainty recorded' if r['status']=='phrase_verified' else ';'.join(r['reasons']))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields+extras);writer.writeheader();writer.writerows(rows)
    compact=[dict(id=e['id'],video_name=e['video_name'],video_sha256=e['video_sha256'],targets={t:{k:v for k,v in r.items() if k!='candidates'} for t,r in e['targets'].items()}) for e in entries]
    m.save(output/'media_index.json',dict(policy=POLICY,results=compact))


def run(source,local_source,output):
    import numpy as np
    import torch
    from transformers import Wav2Vec2Processor,Wav2Vec2ForCTC
    assert not output.exists()
    local.verify(local_source)
    assert (ROOT/m.read(local_source/'execution.json')['base_run']).resolve()==source
    output.mkdir(parents=True);started=time.monotonic()
    audit,q1,config=m.load_q1(ROOT)
    execution=m.read(source/'execution.json')
    media=(ROOT.parent/execution['media_root']).resolve()
    execution.update(command=sys.argv,base_run=os.path.relpath(source,ROOT),local_run=os.path.relpath(local_source,ROOT))
    m.save(output/'execution.json',execution);m.save(output/'policy.json',POLICY)
    sources=m.read(local_source/'sources.json')
    for p in [Path(__file__),local_source/'media_mapping.json']:
        sources[str(p.relative_to(ROOT.parent))]=dict(sha256=m.sha(p),bytes=p.stat().st_size)
    m.save(output/'sources.json',sources)
    torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42)
    processor=Wav2Vec2Processor.from_pretrained(ROOT.parent/'weights/wav2vec2',local_files_only=True)
    model=Wav2Vec2ForCTC.from_pretrained(ROOT.parent/'weights/wav2vec2',local_files_only=True).eval()
    model.requires_grad_(False)
    base=m.read(source/'media_mapping.json')['results'];entries=[]
    for e in base:
        audio,pts,timeline=m.decode_media(media/e['video_name']);assert timeline==e['timeline']
        acoustic=[]
        for pad in POLICY['padding_seconds']:
            signal=np.pad(audio,(round(pad*16000),round(pad*16000))) if pad else audio
            words,greedy=m.ctc_align(signal,e['ctc_words'],processor,model)
            for w in words:w['start']-=pad;w['end']-=pad
            acoustic.append(dict(padding=pad,words=words,greedy=greedy))
        local_records=m.read(local_source/(e['id']+'.json'))['rechecks']
        current=copy.deepcopy(e);details={}
        for t in m.TARGETS:
            r,alternatives=evaluate(e,e['targets'][t],acoustic,local_records.get(t),pts,q1,config)
            current['targets'][t]=r;details[t]=alternatives
        m.save(output/(e['id']+'.json'),dict(id=e['id'],ctc_runs=acoustic,alternatives=details))
        entries.append(current)
        print(json.dumps(dict(id=e['id'],status={t:r['status'] for t,r in current['targets'].items()},
            interval={t:[r['audio_start'],r['audio_end']] for t,r in current['targets'].items()})),flush=True)
    m.save(output/'media_mapping.json',dict(policy=POLICY,results=entries));export(output,entries)
    # Actual wrong-audio controls: align each official transcript to the next
    # sample's waveform and use that sample's blind ASR/VAD, not prompted ASR.
    negative=[]
    for i,original in enumerate(base):
        wrong=base[(i+1)%len(base)]
        audio,pts,timeline=m.decode_media(media/wrong['video_name'])
        try:
            words,greedy=m.ctc_align(audio,original['ctc_words'],processor,model)
        except RuntimeError as exc:
            # A long transcript cannot fit a short wrong recording. This is an
            # explicit structural rejection, not a successful acoustic test.
            if 'targets length is too long for CTC' not in str(exc):raise
            for t in m.TARGETS:
                negative.append(dict(official_id=original['id'],audio_id=wrong['id'],target=t,
                    status='unresolved',rejection='ctc_length_infeasible',detail=str(exc)))
            continue
        false=copy.deepcopy(original);false.update(ctc_words=words,asr_runs=wrong['asr_runs'],vad=wrong['vad'],timeline=timeline)
        for t in m.TARGETS:
            r,_=evaluate(false,original['targets'][t],[dict(padding=0.,words=words)],None,pts,q1,config)
            negative.append(dict(official_id=original['id'],audio_id=wrong['id'],target=t,status=r['status']))
    assert all(r['status']=='unresolved' for r in negative),negative
    infeasible=sum(r.get('rejection')=='ctc_length_infeasible' for r in negative)
    m.save(output/'wrong_audio_controls.json',dict(tested=len(negative),false_acceptances=0,
        acoustic_evaluated=len(negative)-infeasible,length_rejected=infeasible,results=negative))
    report=verify(output);report['elapsed_seconds']=time.monotonic()-started
    m.save(output/'verification.json',report);return report


def verify(output):
    audit,q1,config=m.load_q1(ROOT)
    execution=m.read(output/'execution.json');source=(ROOT/execution['base_run']).resolve();ls=(ROOT/execution['local_run']).resolve()
    assert source.is_relative_to(ROOT/'runs') and ls.is_relative_to(ROOT/'runs')
    base_check=local.verify(ls)
    assert (ROOT/m.read(ls/'execution.json')['base_run']).resolve()==source
    base=m.read(source/'media_mapping.json')['results'];mapping=m.read(output/'media_mapping.json');assert mapping['policy']==POLICY
    entries=mapping['results'];assert len(entries)==20
    media=(ROOT.parent/execution['media_root']).resolve();counts=Counter();required={}
    with (ROOT/'config/media_reference.csv').open(encoding='utf-8-sig',newline='') as f:frozen=list(csv.DictReader(f))
    with (output/'attachment4_predictions_explanations_media.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    assert len(rows)==20
    for old,e,row,ref in zip(base,entries,rows,frozen):
        assert old['id']==e['id']==row['id']==ref['id']
        assert all(row[k]==v for k,v in ref.items())
        assert all(e[k]==v for k,v in old.items() if k!='targets')
        rec=m.read(output/(e['id']+'.json'));records=m.read(ls/(e['id']+'.json'))['rechecks']
        assert [r['padding'] for r in rec['ctc_runs']]==POLICY['padding_seconds']
        pts=frame_pts(media/e['video_name'],e['timeline']['origin'])
        for t,r in e['targets'].items():
            recomputed,alternatives=evaluate(old,old['targets'][t],rec['ctc_runs'],records.get(t),pts,q1,config)
            assert r==recomputed and alternatives==rec['alternatives'][t],(e['id'],t)
            counts[r['status']]+=1
            for k in ('status','word_status','granularity'):assert row[f'media_{t}_{k}']==r[k]
            if r['status']!='unresolved':
                assert float(row[f'media_{t}_audio_start'])==r['audio_start']<r['audio_end']==float(row[f'media_{t}_audio_end'])
                for f in r['frames']:
                    assert f['pts']==pts[f['index']] and r['audio_start']<=f['pts']<r['audio_end']
                    assert float(row[f'media_{t}_frame_{f["position"]}_pts'])==f['pts']
                    assert int(row[f'media_{t}_frame_{f["position"]}_index'])==f['index']
            else:
                assert r['audio_start'] is None and r['audio_end'] is None and r['reasons'] and not r['frames']
                assert row[f'media_{t}_audio_start']==row[f'media_{t}_audio_end']==''
        if ref['main_modality']!='Text':required[e['id']]={t:dict(status=r['status'],granularity=r['granularity'],start=r['audio_start'],end=r['audio_end']) for t,r in e['targets'].items()}
    for rel,info in m.read(output/'sources.json').items():assert m.sha(ROOT.parent/rel)==info['sha256'],rel
    controls=m.read(output/'wrong_audio_controls.json')
    assert controls['tested']==40 and controls['false_acceptances']==0 and all(r['status']=='unresolved' for r in controls['results'])
    assert not any(p.suffix.lower() in ('.wav','.mp4','.jpg','.png','.npy','.pt','.bin') for p in output.rglob('*'))
    return dict(status='PASS',rows=20,targets=40,target_statuses=dict(counts),required_media=required,
        baseline_fields_unchanged=base_check['baseline_fields_unchanged'],frozen_reference_fields_checked=base_check['frozen_reference_fields_checked'],
        wrong_audio_controls=40,false_acceptances_in_controls=0,accuracy_measured=False,new_weights=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);parser.add_argument('--local-input',type=Path)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args();out=args.output.resolve();assert out.is_relative_to(ROOT/'runs')
    if args.verify_only:report=verify(out)
    else:
        source=args.input.resolve();ls=args.local_input.resolve();assert source.is_relative_to(ROOT/'runs') and ls.is_relative_to(ROOT/'runs')
        report=run(source,ls,out)
    print(json.dumps(report,ensure_ascii=False,indent=2))
