"""Uniform local-context recheck; existing Q1 weights only, outputs in Q3_temp.

Keep the completed whole-clip run as immutable input. A local result is accepted
only if both predetermined context widths and all three padding runs pass the
same checks, including agreement with the original whole-clip CTC candidate.
No reference transcript is supplied to Whisper, no media/emissions are saved.
"""
from pathlib import Path
import argparse
from collections import Counter
import copy
import csv
import json
import os
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from runtime import compat
from runtime import media_map as m

LOCAL_POLICY = {
    'version': 'q3-media-local-context-v1',
    'context_seconds': [.5, 1.],
    'word_boundary_guard_seconds': .20,
    'padding_seconds': [0., .5, 1.],
    'base_policy': m.POLICY,
    'all_contexts_and_padding_runs_required': True,
    'whole_ctc_agreement_required': True,
    'acceptance_scope': m.POLICY['acceptance_scope'],
}


def crop_plan(e, target, width):
    """Bound a context by whole words, then add the fixed boundary guard."""
    words = e['ctc_words']
    a, b = target['key_char_start'], target['key_char_end']
    selected = [i for i,w in enumerate(words) if w['char_start']<b and w['char_end']>a]
    assert selected
    first, last = words[selected[0]]['start'], words[selected[-1]]['end']
    relevant = [i for i,w in enumerate(words) if w['start']<last+width and w['end']>first-width]
    lo, hi = min(relevant), max(relevant)+1
    guard = LOCAL_POLICY['word_boundary_guard_seconds']
    start = max(0, round((words[lo]['start']-guard)*16000))
    stop = min(round(e['timeline']['decoded_duration']*16000), round((words[hi-1]['end']+guard)*16000))
    assert stop>start
    return dict(context_seconds=width, start_sample=start, stop_sample=stop,
                start=start/16000, end=stop/16000, official_word_indexes=list(range(lo,hi)),
                target_word_indexes=[i-lo for i in selected], full_target_word_indexes=selected)


def restore_asr(run, offset):
    run = copy.deepcopy(run)
    # Detailed attempts retain crop/padded coordinates. Only the flattened words
    # used by the gate are restored to the decoded whole-clip audio coordinates.
    for w in run['words']:
        w['start'] += offset
        w['end'] += offset
    run['restored_crop_offset'] = offset
    return run


def evaluate_crop(e, target, crop, q1, config):
    official = [{k:w[k] for k in ('word','normalized','char_start','char_end')}
                for i in crop['plan']['official_word_indexes'] for w in [e['ctc_words'][i]]]
    indexes = crop['plan']['target_word_indexes']
    full = [e['ctc_words'][i] for i in crop['plan']['full_target_word_indexes']]
    candidates = []
    for run in crop['asr_runs']:
        c = m.target_candidate(official, indexes, crop['ctc_words'], run, crop['vad'], q1, config,
                               e['timeline']['decoded_duration'])
        if c['interval'] is not None:
            delta = max(abs(c['interval'][0]-full[0]['start']), abs(c['interval'][1]-full[-1]['end']))
            c['full_ctc_endpoint_delta'] = delta
            c['checks']['full_ctc_boundary_agreement'] = delta<=m.POLICY['boundary_tolerance_sec']
            c['checks']['full_ctc_mean_score'] = sum(w['score'] for w in full)/len(full)>=m.POLICY['min_ctc_mean_score']
            c['checks']['inside_crop'] = crop['plan']['start']<=c['interval'][0]<c['interval'][1]<=crop['plan']['end']
            c['reasons'] = list(dict.fromkeys(c['reasons']+[k for k,v in c['checks'].items() if not v]))
            c['passed'] = all(c['checks'].values()) and not c['reasons']
        candidates.append(c)
    return candidates


def local_target(e, target, audio, pts, asr, processor, ctc_model, audit, q1, config):
    from faster_whisper.vad import get_speech_timestamps, VadOptions
    crops=[]
    for width in LOCAL_POLICY['context_seconds']:
        plan=crop_plan(e,target,width)
        signal=audio[plan['start_sample']:plan['stop_sample']]
        official=[{k:e['ctc_words'][i][k] for k in ('word','normalized','char_start','char_end')}
                  for i in plan['official_word_indexes']]
        ctc,greedy=m.ctc_align(signal,official,processor,ctc_model)
        for w in ctc:
            w['start']+=plan['start'];w['end']+=plan['start']
        vad=[(int(s['start'])/16000,int(s['end'])/16000) for s in
             get_speech_timestamps(signal,VadOptions(**audit.VAD_PARAMETERS),sampling_rate=16000)]
        runs=[restore_asr(m.asr_run(signal,asr,audit,vad,pad),plan['start']) for pad in LOCAL_POLICY['padding_seconds']]
        crop=dict(plan=plan,ctc_words=ctc,ctc_transcript=greedy,
                  vad=[[a+plan['start'],b+plan['start']] for a,b in vad],asr_runs=runs)
        crop['candidates']=evaluate_crop(e,target,crop,q1,config)
        crops.append(crop)
    candidates=[c for crop in crops for c in crop['candidates']]
    result=m.final_target(candidates,e['timeline'],pts)
    for key in ('key_text','key_char_start','key_char_end','expanded_text','feature_positions'):
        result[key]=target[key]
    result['route']='local_context'
    return dict(crops=crops,result=result)


def export(root,output,entries):
    m.export_table(root,output,entries)
    path=output/'attachment4_predictions_explanations_media.csv'
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);fields=reader.fieldnames;rows=list(reader)
    for row,e in zip(rows,entries):
        row['media_mapping_version']=LOCAL_POLICY['version']
        for t in m.TARGETS:
            row[f'media_{t}_note']='route='+e['targets'][t]['route']+';'+row[f'media_{t}_note']
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    compact=[dict(id=e['id'],video_name=e['video_name'],video_sha256=e['video_sha256'],
                  targets={t:{k:v for k,v in r.items() if k not in ('candidates','whole_clip_reasons')} for t,r in e['targets'].items()}) for e in entries]
    m.save(output/'media_index.json',dict(policy=LOCAL_POLICY,results=compact))


def run(source,output):
    import numpy as np
    import torch
    import ctranslate2
    from faster_whisper import WhisperModel
    from transformers import Wav2Vec2Processor,Wav2Vec2ForCTC
    started=time.monotonic()
    assert not output.exists(),'Use new output path'
    # Validate all original records, model/source hashes and untouched Q3 before
    # consulting prior candidates. This command cannot silently use edited times.
    base_report=m.verify(ROOT,source)
    output.mkdir(parents=True)
    audit,q1,config=m.load_q1(ROOT)
    torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42);ctranslate2.set_random_seed(42)
    execution=m.read(source/'execution.json')
    media=(ROOT.parent/execution['media_root']).resolve()
    m.save(output/'execution.json',dict(execution,command=sys.argv,base_run=os.path.relpath(source,ROOT),base_verification=base_report))
    m.save(output/'policy.json',LOCAL_POLICY)
    dependencies=[Path(__file__),source/'media_mapping.json',source/'execution.json',source/'sources.json']
    hashes=m.read(source/'sources.json')
    hashes.update({str(p.relative_to(ROOT.parent)):dict(sha256=m.sha(p),bytes=p.stat().st_size) for p in dependencies})
    m.save(output/'sources.json',hashes)
    weights=ROOT.parent/'weights'
    asr=WhisperModel(str(weights/'asr'),device='cpu',compute_type='int8',cpu_threads=4,local_files_only=True)
    processor=Wav2Vec2Processor.from_pretrained(weights/'wav2vec2',local_files_only=True)
    ctc_model=Wav2Vec2ForCTC.from_pretrained(weights/'wav2vec2',local_files_only=True).eval()
    ctc_model.requires_grad_(False)
    entries=copy.deepcopy(m.read(source/'media_mapping.json')['results'])
    for e in entries:
        failed=[t for t in m.TARGETS if e['targets'][t]['status']!='phrase_verified']
        if failed:
            audio,pts,timeline=m.decode_media(media/e['video_name'])
            assert timeline==e['timeline']
        records={};cache={}
        for t in m.TARGETS:
            old=copy.deepcopy(e['targets'][t])
            if t not in failed:
                e['targets'][t]['route']='whole_clip';continue
            print('LOCAL '+e['id']+'/'+t,flush=True)
            key=(old['key_char_start'],old['key_char_end'])
            if key not in cache:
                cache[key]=local_target(e,old,audio,pts,asr,processor,ctc_model,audit,q1,config)
            local=copy.deepcopy(cache[key])
            # Identical audio regions may have different feature positions.
            for k in ('key_text','key_char_start','key_char_end','expanded_text','feature_positions'):
                local['result'][k]=old[k]
            records[t]=dict(whole_clip=old,local=local)
            result=copy.deepcopy(local['result'])
            result['whole_clip_reasons']=old['reasons']
            e['targets'][t]=result
            print(json.dumps(dict(id=e['id'],target=t,status=result['status'],reasons=result['reasons']),ensure_ascii=False),flush=True)
        m.save(output/(e['id']+'.json'),dict(id=e['id'],rechecks=records))
    m.save(output/'media_mapping.json',dict(policy=LOCAL_POLICY,results=entries))
    export(ROOT,output,entries)
    report=verify(output)
    report['elapsed_seconds']=time.monotonic()-started
    m.save(output/'verification.json',report)
    return report


def verify(output):
    import numpy as np
    audit,q1,config=m.load_q1(ROOT)
    execution=m.read(output/'execution.json')
    source=(ROOT/execution['base_run']).resolve()
    assert source.is_relative_to(ROOT/'runs')
    base_report=m.verify(ROOT,source)
    base=m.read(source/'media_mapping.json')['results']
    mapping=m.read(output/'media_mapping.json')
    assert mapping['policy']==LOCAL_POLICY
    entries=mapping['results'];assert len(entries)==20
    media=(ROOT.parent/execution['media_root']).resolve()
    counts=Counter();changes=[];required={}
    with (ROOT/'config/media_reference.csv').open(encoding='utf-8-sig',newline='') as f:
        frozen=list(csv.DictReader(f))
    with (output/'attachment4_predictions_explanations_media.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==20
    for e,old,ref,row in zip(entries,base,frozen,rows):
        assert e['id']==old['id']==ref['id']==row['id']
        assert all(row[k]==v for k,v in ref.items())
        assert all(e[k]==v for k,v in old.items() if k!='targets')
        record=m.read(output/(e['id']+'.json'))['rechecks']
        expected={t for t in m.TARGETS if old['targets'][t]['status']!='phrase_verified'}
        assert set(record)==expected
        frames=json.loads(m.command(['ffprobe','-v','error','-select_streams','v:0','-show_frames','-show_entries',
            'frame=pts_time,best_effort_timestamp_time','-of','json',str(media/e['video_name'])]))['frames']
        pts=np.array([float(f.get('pts_time',f.get('best_effort_timestamp_time')))-e['timeline']['origin'] for f in frames])
        for t in m.TARGETS:
            result=e['targets'][t]
            if t not in expected:
                assert result==dict(old['targets'][t],route='whole_clip')
            else:
                r=record[t];assert r['whole_clip']==old['targets'][t]
                crops=r['local']['crops'];assert len(crops)==2
                for width,crop in zip(LOCAL_POLICY['context_seconds'],crops):
                    assert crop['plan']==crop_plan(old,old['targets'][t],width)
                    assert [run['padding'] for run in crop['asr_runs']]==LOCAL_POLICY['padding_seconds']
                    assert all(run['restored_crop_offset']==crop['plan']['start'] for run in crop['asr_runs'])
                    assert evaluate_crop(e,old['targets'][t],crop,q1,config)==crop['candidates']
                final=m.final_target([c for crop in crops for c in crop['candidates']],e['timeline'],pts)
                assert all(result[k]==v for k,v in final.items())
                for k in ('key_text','key_char_start','key_char_end','expanded_text','feature_positions'):
                    assert result[k]==old['targets'][t][k]
                if result['status']=='phrase_verified':changes.append(e['id']+'/'+t)
            counts[result['status']]+=1
            assert row[f'media_{t}_status']==result['status']
            assert row[f'media_{t}_word_status']==result['word_status']
            for k in ('audio_start','audio_end'):
                assert (row[f'media_{t}_{k}']=='' if result[k] is None else float(row[f'media_{t}_{k}'])==result[k])
            if result['status']=='phrase_verified':
                assert len(result['frames'])==3
                for f in result['frames']:
                    assert float(row[f'media_{t}_frame_{f["position"]}_pts'])==f['pts']==pts[f['index']]
                    assert int(row[f'media_{t}_frame_{f["position"]}_index'])==f['index']
            else:
                assert not result['frames'] and result['reasons']
                assert all(row[f'media_{t}_frame_{p}_{k}']=='' for p in ('start','mid','end') for k in ('index','pts'))
        if ref['main_modality']!='Text':required[e['id']]={t:e['targets'][t]['status'] for t in m.TARGETS}
    for rel,info in m.read(output/'sources.json').items():assert m.sha(ROOT.parent/rel)==info['sha256'],rel
    assert not any(p.suffix.lower() in ('.wav','.mp4','.jpg','.png','.npy','.pt','.bin') for p in output.rglob('*'))
    return dict(status='PASS',rows=20,targets=40,baseline_fields_unchanged=base_report['baseline_fields_unchanged'],
                frozen_reference_fields_checked=base_report['frozen_reference_fields_checked'],target_statuses=dict(counts),
                newly_verified=changes,required_media=required,new_weights=False,accuracy_measured=False,
                output_bytes=sum(p.stat().st_size for p in output.rglob('*') if p.is_file()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args();output=args.output.resolve()
    assert output.is_relative_to(ROOT/'runs')
    if args.verify_only:
        report=verify(output)
    else:
        assert args.input is not None
        source=args.input.resolve();assert source.is_relative_to(ROOT/'runs')
        report=run(source,output)
    print(json.dumps(report,ensure_ascii=False,indent=2))
