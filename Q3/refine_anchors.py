"""Refine verified enclosing contexts with blind local acoustic anchors.

Q1 Whisper provides independent text identification. Blind CTC and forced CTC
share weights and are explicitly NOT counted as independent models. Repeated
local CTC decoding checks that a reference transcript did not invent endpoints.
All observed boundary ranges and recognition disagreements remain in output.
"""
from pathlib import Path
import argparse,copy,sys
sys.dont_write_bytecode=True
import numpy as np
import torch
from transformers import Wav2Vec2Processor,Wav2Vec2ForCTC
from runtime import media_map as m
import phrase_recheck as p
from acoustic_probe import blind_words
ROOT=Path(__file__).resolve().parent
NEGATIONS=frozenset('NO NOT NEVER CANNOT CANT COULDNT DONT DOESNT DIDNT WONT WOULDNT SHOULDNT ISNT ARENT WASNT WERENT HASNT HAVENT HADNT MUSTNT NEEDNT AINT'.split())
POLICY=dict(version='q3-blind-local-anchors-v1',padding=[0.,.5,1.],min_score=.5,boundary_seconds=.2,
    requires_verified_enclosing_context=True,all_distinct_crops_required=True,
    independent_models=['Q1 Whisper','Q1 wav2vec2'],ctc_forced_and_greedy_independent=False,
    final_playback_rule='observed envelope of local target endpoints; not a confidence interval',
    official_transcript_never_overwritten=True)

def match_anchors(words,reference):
    # The first and last words plus every distinctive content word must have
    # exactly one order-preserving match. Never ignore a negation word.
    required=[i for i,w in enumerate(reference) if i in (0,len(reference)-1) or
              (len(w)>=4 and w not in p.AUXILIARIES) or w in NEGATIONS]
    paths=[[]]
    for k in required:
        paths=[path+[j] for path in paths for j,w in enumerate(words)
               if w['normalized']==reference[k] and (not path or j>path[-1])]
        if len(paths)>100:return None
    return list(zip(required,paths[0])) if len(paths)==1 else None

def evaluate(e,target,context,crops,acoustic,pts,config):
    if context['status']!='context_verified':return None
    candidates=[];observed=[];variations=[];checks=[];blind_transcripts=[]
    offset=e['timeline']['audio_offset']
    context_audio=[context['audio_start']-offset,context['audio_end']-offset]
    for ci,crop in enumerate(crops):
        plan=crop['plan'];li=plan['target_word_indexes']
        official=[e['ctc_words'][i] for i in plan['official_word_indexes']]
        ref=[official[i]['normalized'] for i in li]
        local_asr=[];asr_words=[]
        for asr in crop['asr_runs']:
            hits=p.context_matches(ref,[w['normalized'] for w in asr['words']])
            if not asr['accepted'] or len(hits)!=1:return None
            j,v=hits[0];chosen=asr['words'][j:j+len(ref)]
            if sum(w['probability'] for w in chosen)/len(chosen)<config['quality']['asr_mean_word_probability']:return None
            if min(chosen[0]['probability'],chosen[-1]['probability'])<config['alignment']['min_word_probability']:return None
            a,b=chosen[0]['start'],chosen[-1]['end']
            if not context_audio[0]<=a<b<=context_audio[1]:return None
            local_asr.append([a,b]);asr_words.append(chosen);observed.append([a,b]);variations.extend(v)
        if np.max(np.ptp(np.array(local_asr),axis=0))>POLICY['boundary_seconds']:return None
        for ac in acoustic[ci]:
            forced=[ac['forced'][i] for i in li]
            matched=match_anchors(ac['blind'],ref)
            if matched is None:return None
            f=[forced[k] for k,j in matched];g=[ac['blind'][j] for k,j in matched]
            blind_span=ac['blind'][matched[0][1]:matched[-1][1]+1]
            if [w['normalized'] for w in blind_span if w['normalized'] in NEGATIONS]!=[w for w in ref if w in NEGATIONS]:return None
            blind_transcripts.append(' '.join(w['word'] for w in blind_span))
            valid=dict(anchor_scores=min(w['score'] for w in f+g)>=POLICY['min_score'],
                forced_blind_agreement=max(abs(a[k]-b[k]) for a,b in zip(f,g) for k in ('start','end'))<=POLICY['boundary_seconds'],
                independent_anchor_intervals_overlap=all(min(aw[k]['end'],gw['end'])>max(aw[k]['start'],gw['start']) for aw in asr_words for (k,j),gw in zip(matched,g)),
                inside_context=context_audio[0]<=f[0]['start']<f[-1]['end']<=context_audio[1])
            checks.append(valid)
            if not all(valid.values()):return None
            span=[f[0]['start'],f[-1]['end']];observed.append(span)
            candidates.append(dict(passed=True,reasons=[],checks=valid,interval=span,ctc_interval=span,
                words=[],word_boundaries_consistent=False,word_confidence_passed=False))
    if not candidates:return None
    # Compare both complete estimators, not a favorable single crop/run.
    acoustic_spans=np.array([c['interval'] for c in candidates])
    if np.max(np.ptp(acoustic_spans,axis=0))>POLICY['boundary_seconds']:return None
    r=m.final_target(candidates,e['timeline'],pts)
    if r['status']!='phrase_verified':return None
    a=min(v[0] for v in observed)+offset;b=max(v[1] for v in observed)+offset
    available=np.flatnonzero((pts>=a)&(pts<b))
    if not len(available):return None
    r.update(audio_start=a,audio_end=b,route='verified_context_then_blind_local_anchors',granularity='phrase',
        word_status='uncertain',start_observed_range=[min(v[0] for v in observed)+offset,max(v[0] for v in observed)+offset],
        end_observed_range=[min(v[1] for v in observed)+offset,max(v[1] for v in observed)+offset],
        acoustic_endpoint_spread=np.ptp(acoustic_spans,axis=0).tolist(),
        enclosing_context=[context['audio_start'],context['audio_end']],recognition_variants=variations,
        original_feature_pooling_recovered=False,independent_timestamp_accuracy_measured=False,
        ctc_greedy_and_forced_share_weights=True,word_uncertainty=sorted(set(v['official'] for v in variations)|set(v['recognized'] for v in variations)))
    r['blind_local_transcripts']=blind_transcripts
    r['frames']=[]
    for label,t in [('start',a),('mid',(a+b)/2),('end',b)]:
        i=int(available[np.argmin(abs(pts[available]-t))])
        r['frames'].append(dict(position=label,index=i,pts=float(pts[i]),absolute_pts=float(pts[i]+e['timeline']['origin'])))
    for k in ('key_text','key_char_start','key_char_end','expanded_text','feature_positions'):r[k]=target[k]
    return r

def run(source,output):
    assert not output.exists();p.verify(source)
    output.mkdir(parents=True);_,q1,config=m.load_q1(ROOT)
    torch.set_num_threads(4);torch.manual_seed(42)
    execution=m.read(source/'execution.json');ls=ROOT/execution['local_run']
    media=ROOT.parent/execution['media_root']
    processor=Wav2Vec2Processor.from_pretrained(ROOT.parent/'weights/wav2vec2',local_files_only=True)
    model=Wav2Vec2ForCTC.from_pretrained(ROOT.parent/'weights/wav2vec2',local_files_only=True).eval()
    entries=m.read(source/'media_mapping.json')['results'];changed=[]
    sources=m.read(source/'sources.json')
    for path in (Path(__file__),ROOT/'acoustic_probe.py',source/'media_mapping.json'):
        sources[str(path.relative_to(ROOT.parent))]=dict(sha256=m.sha(path),bytes=path.stat().st_size)
    for e in entries:
        audio,pts,timeline=m.decode_media(media/e['video_name'])
        records=m.read(ls/(e['id']+'.json'))['rechecks'];detail={}
        for t,target in e['targets'].items():
            if target['status']!='context_verified':continue
            crops=[];seen=set()
            for c in records[t]['local']['crops']:
                key=(c['plan']['start_sample'],c['plan']['stop_sample'])
                if key not in seen:crops.append(c);seen.add(key)
            acoustic=[]
            for crop in crops:
                plan=crop['plan'];raw=audio[plan['start_sample']:plan['stop_sample']]
                official=[e['ctc_words'][i] for i in plan['official_word_indexes']];runs=[]
                for pad in POLICY['padding']:
                    signal=np.pad(raw,(round(pad*16000),round(pad*16000))) if pad else raw
                    forced,_=m.ctc_align(signal,official,processor,model);blind=blind_words(signal,processor,model)
                    for w in forced+blind:w['start']+=plan['start']-pad;w['end']+=plan['start']-pad
                    runs.append(dict(padding=pad,forced=forced,blind=blind))
                acoustic.append(runs)
            result=evaluate(e,target,target,crops,acoustic,pts,config)
            detail[t]=dict(acoustic=acoustic,result=result,crops=crops,context=target)
            if result is not None:e['targets'][t]=result;changed.append([e['id'],t])
        m.save(output/(e['id']+'.json'),detail)
    m.save(output/'execution.json',dict(execution,phrase_run=str(source.relative_to(ROOT))))
    m.save(output/'sources.json',sources);m.save(output/'policy.json',POLICY)
    m.save(output/'media_mapping.json',dict(policy=POLICY,results=entries));p.export(output,entries)
    report=verify(output);m.save(output/'verification.json',report);return report

def verify(output):
    _,_,config=m.load_q1(ROOT);ex=m.read(output/'execution.json');source=ROOT/ex['phrase_run'];p.verify(source)
    old=m.read(source/'media_mapping.json')['results'];current=m.read(output/'media_mapping.json')['results']
    media=ROOT.parent/ex['media_root'];changed=[]
    for a,b in zip(old,current):
        assert a['id']==b['id'];details=m.read(output/(a['id']+'.json'))
        pts=p.frame_pts(media/a['video_name'],a['timeline']['origin'])
        for t,r in b['targets'].items():
            if t not in details:assert r==a['targets'][t];continue
            d=details[t];expected=evaluate(a,a['targets'][t],d['context'],d['crops'],d['acoustic'],pts,config)
            assert expected==d['result']
            assert r==(expected if expected is not None else a['targets'][t])
            if expected is not None:changed.append(dict(id=a['id'],target=t,interval=[r['audio_start'],r['audio_end']],start_range=r['start_observed_range'],end_range=r['end_observed_range']))
    for rel,v in m.read(output/'sources.json').items():assert m.sha(ROOT.parent/rel)==v['sha256'],rel
    return dict(status='PASS',refined=changed,automatic_accuracy_not_measured=True,ctc_paths_not_independent=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--verify-only',action='store_true')
    args=ap.parse_args();out=args.output.resolve();assert out.is_relative_to(ROOT/'runs')
    print(verify(out) if args.verify_only else run(args.input.resolve(),out))
