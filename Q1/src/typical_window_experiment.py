"""Independently reconstruct one locked sample's nine multimodal windows.

No model inference, label-based selection, or production pooling functions.
Run: python src/typical_window_experiment.py --root .
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys

import numpy as np

SAMPLE_ID = '-UuX1xuaiiE$_$3'
KEY = 'sample_181201990630'
TOLERANCE = 1e-6
AUDIO_COMPONENTS = [0, 10, 13]


def read(path):
    return json.loads(Path(path).read_text('utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', 'utf-8')


def csvwrite(path, rows):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ticks(seconds):
    return np.rint(np.asarray(seconds)*1_000_000).astype(np.int64)


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def run(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    result_folder = root / ('results' if (root/'results'/KEY).exists() else 'dataset/samples') / KEY
    native_folder = root/'native'/KEY
    case_input = root/'experiments/typical_window/input'
    if not native_folder.exists():
        native_folder = case_input/'native'
    paths = {'final':result_folder/'features.npz', 'alignment':result_folder/'alignment.json',
             'quality':result_folder/'quality.json', 'metadata':result_folder/'metadata.json',
             'native':native_folder/'features.npz', 'native_metadata':native_folder/'metadata.json',
             'visual_quality':(root/'evidence/visual_quality'/f'{KEY}.npz'
                               if (root/'native'/KEY).exists() else case_input/'visual_quality.npz'),
             'asr':root/'evidence/asr_audit.json'}
    before = {name:sha(path) for name,path in paths.items()}
    meta, align, quality = [read(paths[k]) for k in ['metadata','alignment','quality']]
    native_meta = read(paths['native_metadata'])
    asr = next(s for s in read(paths['asr'])['samples'] if s['sample_id']==SAMPLE_ID)
    check(meta['sample_id']==align['sample_id']==SAMPLE_ID, 'Sample identity')
    with np.load(paths['final'],allow_pickle=False) as f:
        saved={k:f[k] for k in f.files}
    with np.load(paths['native'],allow_pickle=False) as f:
        raw={k:f[k] for k in f.files}
    with np.load(paths['visual_quality'],allow_pickle=False) as f:
        frame_quality={k:f[k] for k in f.files}
    duration=int(ticks(meta['duration']))
    starts=np.arange(0,duration,500_000,dtype=np.int64)
    windows=np.column_stack((starts,np.minimum(starts+500_000,duration)))
    check(np.array_equal(windows,saved['time_index_us']), 'Window boundaries')
    check(len(windows)==9, 'Expected nine real windows')
    words=align['words']
    check(np.array_equal(raw['text'],saved['text_token_feature']), 'Native and final token representations')
    word_vectors=np.stack([saved['text_token_feature'][saved['token_to_word']==j].mean(axis=0)
                           for j in range(len(words))])
    check(np.array_equal(word_vectors,raw['word_text']), 'Subword-to-word reconstruction')
    word_ticks=np.full((len(words),2),-1,dtype=np.int64)
    word_valid=np.array([w['alignment_valid'] for w in words],dtype=bool)
    for j,w in enumerate(words):
        if w['alignment_valid']:word_ticks[j]=ticks([w['start_sec'],w['end_sec']])
    check(np.array_equal(word_ticks,saved['official_word_time_us']), 'Word candidate times')
    check(np.array_equal(word_valid,saved['official_word_time_mask']), 'Word time masks')

    audio_ticks=ticks(raw['audio_timestamps'])
    vad_mask=np.zeros(len(audio_ticks),dtype=bool)
    for interval in asr['vad_intervals']:
        left,right=ticks([interval['start'],interval['end']])
        vad_mask |= (audio_ticks>=left)&(audio_ticks<right)
    audio_valid=vad_mask & np.isfinite(raw['audio']).all(axis=1)
    stats=asr['audio_stats']
    if 'Q3' in quality['quality_flags'] or stats['peak']==0 or stats['clipped_fraction']>.05:
        audio_valid[:]=False
    check(np.array_equal(audio_ticks,saved['native_audio_time_us']), 'Acoustic times')

    face=np.zeros_like(raw['vision'],dtype=np.float32)
    face_valid=np.zeros(len(face),dtype=bool)
    frame_ticks=ticks(raw['vision_timestamps'])
    source_indices=raw['vision_sample_indices'].astype(int)
    source=meta['original']
    for j,vector in enumerate(raw['vision']):
        points=vector.reshape(468,3).astype(np.float32).copy()
        points[:,1]*=source['height']/source['width']
        points-=points.mean(axis=0,keepdims=True)
        radius=np.sqrt(np.mean(np.sum(points[:,:2]**2,axis=1)))
        good=bool(raw['vision_valid'][j] and np.isfinite(points).all() and radius>1e-8
                  and frame_quality['image_quality_mask'][source_indices[j]])
        face_valid[j]=good
        if good:face[j]=(points/radius).reshape(-1)
    check(np.array_equal(face_valid,saved['native_vision_valid']), 'Independent valid face masks')
    check(np.array_equal(frame_ticks,saved['native_vision_time_us']), 'Visual times')
    check(np.array_equal(ticks(frame_quality['source_pts']),saved['source_video_pts_us']), 'Quality/source PTS')

    recomputed={m:np.zeros((len(windows),d),dtype=np.float32) for m,d in [('text',768),('audio',25),('vision',1404)]}
    masks={m:np.zeros(len(windows),dtype=bool) for m in recomputed}
    records=[];errors=[];source_mapping=align['window_source_indices']
    for k,(lo,hi) in enumerate(windows):
        overlap=np.maximum(0,np.minimum(hi,word_ticks[:,1])-np.maximum(lo,word_ticks[:,0]))
        ti=np.flatnonzero(word_valid & (overlap>0))
        ai=np.flatnonzero(audio_valid & (audio_ticks>=lo)&(audio_ticks<hi))
        vi=np.flatnonzero(face_valid & (frame_ticks>=lo)&(frame_ticks<hi))
        if len(ti):
            weights=overlap[ti].astype(np.float64)
            recomputed['text'][k]=(word_vectors[ti].astype(np.float64)*weights[:,None]).sum(axis=0)/weights.sum()
        if len(ai):recomputed['audio'][k]=raw['audio'][ai].mean(axis=0,dtype=np.float32)
        if len(vi):recomputed['vision'][k]=face[vi].mean(axis=0,dtype=np.float32)
        for m,idx,field in [('text',ti,'text_official_word_indices'),('audio',ai,'audio_native_feature_indices'),('vision',vi,'vision_native_feature_indices')]:
            masks[m][k]=len(idx)>0
            check(idx.tolist()==source_mapping[field][k], f'{m} source indices in window {k}')
        check(source_indices[vi].tolist()==source_mapping['vision_source_frame_indices'][k],f'Frame indices in window {k}')
        entries=[dict(word_index=int(j),word=words[j]['word'],candidate_time_us=word_ticks[j].tolist(),
                      overlap_us=int(overlap[j]),normalized_weight=float(overlap[j]/overlap[ti].sum()),
                      word_feature_first3=word_vectors[j,:3].astype(float).tolist()) for j in ti]
        record=dict(window_index=k,start_us=int(lo),end_us=int(hi),time_mask=True,
                    text_mask=bool(masks['text'][k]),audio_mask=bool(masks['audio'][k]),vision_mask=bool(masks['vision'][k]),
                    text_words=entries,text_overlap_sum_us=int(overlap[ti].sum()),
                    audio_rows=ai.tolist(),audio_center_us=audio_ticks[ai].tolist(),
                    vision_rows=vi.tolist(),source_frame_indices=source_indices[vi].tolist(),frame_pts_us=frame_ticks[vi].tolist(),
                    text_feature_first3=saved['text_feature'][k,:3].astype(float).tolist(),
                    audio_selected=[dict(index=j,name=native_meta['audio_feature_names'][j],value=float(saved['audio_feature'][k,j])) for j in AUDIO_COMPONENTS],
                    vision_feature_first3=saved['vision_feature'][k,:3].astype(float).tolist())
        records.append(record)
        errors.append(dict(window_index=k,**{m+'_max_abs_error':float(np.max(np.abs(recomputed[m][k].astype(float)-saved[m+'_feature'][k].astype(float)))) for m in recomputed}))
    check(np.all(saved['time_mask']), 'All nine positions are real windows')
    maximum={m:float(np.max(np.abs(recomputed[m].astype(float)-saved[m+'_feature'].astype(float)))) for m in recomputed}
    for m in recomputed:
        check(np.array_equal(masks[m],saved[m+'_mask']),f'{m} masks')
        check(maximum[m]<=TOLERANCE,f'{m} feature discrepancy: {maximum[m]}')
        check(np.all(recomputed[m][~masks[m]]==0),f'{m} missing rows must be zero')
    cross=[dict(window_index=r['window_index'],overlap_us=w['overlap_us'],normalized_weight=w['normalized_weight'])
           for r in records for w in r['text_words'] if w['word_index']==2]
    check([x['overlap_us'] for x in cross]==[160000,280000], 'Cross-window is weights')
    check(sum(x['overlap_us'] for x in cross)==word_ticks[2,1]-word_ticks[2,0], 'Cross-window duration conservation')
    check(not masks['text'][0] and masks['audio'][0] and masks['vision'][0], 'Real first window with text missing')
    check(all(sha(paths[name])==digest for name,digest in before.items()), 'Inputs unchanged')
    output.mkdir(parents=True,exist_ok=True)
    provenance={name:dict(path=path.relative_to(root).as_posix(),sha256=before[name]) for name,path in paths.items()}
    detail=dict(schema_version='q1-typical-window/1.0',sample_id=SAMPLE_ID,key=KEY,
                focus_window_index=1,time_unit='integer_microseconds',index_base=0,
                dimensions=dict(text=768,audio=25,vision=1404),input_files=provenance,
                windows=records,cross_window_word=dict(word='is',word_index=2,contributions=cross),
                note='Feature construction consistency; candidate word times are not independently annotated truth.')
    write(output/'window_details.json',detail)
    flat=[]
    for r in records:
        flat.append(dict(window_index=r['window_index'],start_sec=r['start_us']/1e6,end_sec=r['end_us']/1e6,
                         time_mask=1,text_mask=int(r['text_mask']),audio_mask=int(r['audio_mask']),vision_mask=int(r['vision_mask']),
                         text_word_indices=json.dumps([w['word_index'] for w in r['text_words']]),
                         text_overlap_us=json.dumps([w['overlap_us'] for w in r['text_words']]),
                         text_weights=json.dumps([w['normalized_weight'] for w in r['text_words']]),
                         audio_rows=json.dumps(r['audio_rows']),source_frames=json.dumps(r['source_frame_indices']),
                         text_first3=json.dumps(r['text_feature_first3']),
                         loudness=r['audio_selected'][0]['value'],f0_semitone=r['audio_selected'][1]['value'],hnr=r['audio_selected'][2]['value'],
                         vision_first3=json.dumps(r['vision_feature_first3'])))
    csvwrite(output/'windows_9.csv',flat);csvwrite(output/'errors_9.csv',errors)
    np.savez_compressed(output/'reconstructed_features.npz',**{m+'_feature':v for m,v in recomputed.items()},
                        **{m+'_mask':v for m,v in masks.items()},time_index_us=windows,time_mask=np.ones(9,dtype=bool))
    csvwrite(output/'audio_observations.csv',[dict(row_index=j,time_sec=audio_ticks[j]/1e6,valid=bool(audio_valid[j]),
        **{native_meta['audio_feature_names'][c]:float(raw['audio'][j,c]) for c in AUDIO_COMPONENTS}) for j in range(len(audio_ticks))])
    csvwrite(output/'vision_observations.csv',[dict(row_index=j,source_frame_index=int(source_indices[j]),pts_sec=frame_ticks[j]/1e6,
        valid=bool(face_valid[j]),face_0_x=float(face[j,0]),face_0_y=float(face[j,1]),face_0_z=float(face[j,2])) for j in range(len(face))])
    report=dict(status='passed',sample_id=SAMPLE_ID,windows_checked=9,feature_values_checked=9*(768+25+1404),
                maximum_absolute_error=maximum,absolute_tolerance=TOLERANCE,
                all_feature_components_checked=True,masks_and_source_indices_exact=True,word_mapping_exact=True,
                cross_window_duration_conserved=True,real_missing_window_checked=True,input_bytes_unchanged=True,
                dtype='float32 means and per-frame normalization; float64 text weighted accumulation then float32 storage',
                code_sha256=sha(__file__),evidence_scope='construction consistency, not word-boundary accuracy or sentiment performance')
    write(output/'verification.json',report)
    print(json.dumps(report,ensure_ascii=True,indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    run(args.root,args.output or args.root/'experiments/typical_window')
