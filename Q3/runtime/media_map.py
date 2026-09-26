"""Offline phrase-to-media mapping using the existing Q1 models and checks.

This module never trains, edits input features, or saves decoded media/emissions.
All times refer to the container presentation origin. Automatic agreement is not
ground-truth accuracy or recovery of the original feature pooling boundaries.
"""
from pathlib import Path
import csv
import hashlib
import json
import importlib.metadata
import os
import re
import subprocess
import sys
import time
from collections import Counter

PATTERN = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*|[0-9]+")
TARGETS = ('reg', 'cls')
POLICY = {
    'version': 'q3-media-local-v1',
    'boundary_tolerance_sec': .20,
    'min_ctc_mean_score': .50,
    'max_interword_gap_sec': 1.,
    'audio_pts_tolerance_sec': .003,
    'decoded_duration_tolerance_sec': .025,
    'padding_checks_sec': [.5, 1.],
    'threshold_source': 'Existing Q3 media .20/.50/1.0 criteria; word probability and VAD from Q1 pipeline.json',
    'acceptance_scope': 'Automatically cross-checked semantic phrase, not original feature pooling time or human-verified accuracy',
    'global_wer_is_diagnostic_only': True,
    'all_padding_runs_required': True,
    'new_models': False,
}


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def save(p, x):
    Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def command(args):
    return subprocess.check_output(args, stderr=subprocess.PIPE)


def lex(text):
    # Preserve exact character offsets; hyphens are word separators. Numerals are
    # explicit pronunciation hypotheses, never modifications of the official text.
    small = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split()
    tens = ['', '', 'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety']
    result = []
    for m in PATTERN.finditer(text):
        s = m.group().replace('’', "'").upper()
        if s.isdigit():
            n = int(s)
            if n >= 100:
                raise ValueError('Unsupported numeric pronunciation: ' + s)
            s = (small[n] if n < 20 else tens[n // 10] + (' ' + small[n % 10] if n % 10 else '')).upper()
        for word in s.split():
            result.append(dict(word=word, normalized=word.replace("'", ''), char_start=m.start(), char_end=m.end()))
    return result


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(nxt[-1]+1, row[j]+1, row[j-1]+(x != y)))
        row = nxt
    return row[-1]


def load_q1(root):
    project = root.parent
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                      MODELING_WEIGHTS=str(project/'weights'), PYTHONDONTWRITEBYTECODE='1')
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root/'q1_reuse/src'))
    import asr_audit
    import build_features
    return asr_audit, build_features, read(root/'q1_reuse/config/pipeline.json')


def decode_media(video):
    import numpy as np
    probe = json.loads(command(['ffprobe', '-v', 'error', '-show_format', '-show_streams', '-of', 'json', str(video)]))
    frames = {}
    for kind in ('a', 'v'):
        frames[kind] = json.loads(command(['ffprobe', '-v', 'error', '-select_streams', kind+':0', '-show_frames',
            '-show_entries', 'frame=pts_time,best_effort_timestamp_time,nb_samples,duration_time', '-of', 'json', str(video)]))['frames']
    origin = float(probe['format'].get('start_time', 0))
    def pts(frame):
        return float(frame.get('pts_time', frame.get('best_effort_timestamp_time')))
    vp = np.array([pts(f)-origin for f in frames['v']])
    ap = np.array([pts(f)-origin for f in frames['a']])
    rate = int(next(s for s in probe['streams'] if s['codec_type']=='audio')['sample_rate'])
    durations = np.array([int(f['nb_samples'])/rate for f in frames['a']])
    raw = command(['ffmpeg', '-v', 'error', '-i', str(video), '-map', '0:a:0', '-ac', '1', '-ar', '16000',
                   '-c:a', 'pcm_s16le', '-f', 's16le', 'pipe:1'])
    audio = np.frombuffer(raw, dtype='<i2').astype(np.float32)/32768
    duration = len(audio)/16000
    gap = float(np.max(abs(ap[1:]-ap[:-1]-durations[:-1]))) if len(ap)>1 else 0.
    decode_error = float(abs(ap[-1]+durations[-1]-ap[0]-duration))
    timeline = dict(origin=origin, audio_offset=float(ap[0]), decoded_duration=duration,
                    audio_pts_max_gap=gap, decoded_duration_error=decode_error,
                    video_pts_monotonic=bool(np.all(np.diff(vp)>0)), video_frames=len(vp),
                    frame_rate_used=False)
    timeline['passed'] = bool(len(vp) and timeline['video_pts_monotonic'] and gap<=POLICY['audio_pts_tolerance_sec']
                              and decode_error<=POLICY['decoded_duration_tolerance_sec'])
    return audio, vp, timeline


def ctc_align(audio, words, processor, model):
    import numpy as np
    import torch
    import torchaudio
    text = '|'.join(w['word'] for w in words)
    vocab = processor.tokenizer.get_vocab()
    ids = [vocab[c] for c in text]
    blank = processor.tokenizer.pad_token_id
    with torch.inference_mode():
        emission = model(**processor(audio, sampling_rate=16000, return_tensors='pt')).logits.log_softmax(-1)
        path, scores = torchaudio.functional.forced_align(emission, torch.tensor([ids], dtype=torch.int32), blank=blank)
        spans = torchaudio.functional.merge_tokens(path[0], scores[0].exp(), blank=blank)
    assert [s.token for s in spans] == ids
    stride = receptive = 1
    for k, s in zip(model.config.conv_kernel, model.config.conv_stride):
        receptive += (k-1)*stride
        stride *= s
    def stamp(i):
        return min(len(audio)/16000, max(0., (int(i)*stride+(receptive-stride)/2)/16000))
    result, cursor = [], 0
    for w in words:
        pieces = spans[cursor:cursor+len(w['word'])]
        cursor += len(w['word'])+1
        result.append(dict(w, start=stamp(pieces[0].start), end=stamp(pieces[-1].end),
                           score=float(np.mean([float(s.score) for s in pieces]))))
    return result, processor.batch_decode(emission.argmax(-1))[0]


def asr_run(audio, model, audit, vad, padding=0.):
    import numpy as np
    signal = np.pad(audio, (round(padding*16000), round(padding*16000))) if padding else audio
    accepted, attempts = audit.decode_checked(model, signal, sum(b-a for a,b in vad))
    # Retain every attempted transcript and quality decision; no selection based
    # on whether a target phrase happens to pass.
    result = dict(padding=padding, accepted=accepted is not None, attempts=attempts, words=[])
    if accepted is not None:
        result['text'] = accepted['asr_text']
        result['language'] = accepted['language']
        result['language_probability'] = accepted['language_probability']
        for segment in accepted['segments']:
            for w in segment['words']:
                for unit in lex(w['word']):
                    result['words'].append(dict(unit, start=w['start']-padding, end=w['end']-padding,
                                                probability=w['probability']))
    return result


def target_candidate(official, indexes, ctc, asr, vad, q1, config, duration):
    """Local gate: whole-transcript WER cannot veto a sound target phrase."""
    result = dict(passed=False, reasons=[], raw_interval=None, interval=None, words=[], checks={})
    if not asr['accepted']:
        result['reasons'] = ['asr_quality_rejected']; return result
    chosen = [official[i] for i in indexes]
    phrase = [w['normalized'] for w in chosen]
    recognized = [w['normalized'] for w in asr['words']]
    hits = [j for j in range(len(recognized)-len(phrase)+1) if recognized[j:j+len(phrase)] == phrase]
    pairs = dict(q1.ordered_matches([w['normalized'] for w in official], recognized))
    result['phrase_occurrences'] = len(hits)
    if len(hits)!=1 or any(pairs.get(i)!=hits[0]+k for k,i in enumerate(indexes)):
        result['reasons'] = ['target_text_missing_ambiguous_or_not_in_global_order']; return result
    selected = asr['words'][hits[0]:hits[0]+len(phrase)]
    result['raw_interval'] = [selected[0]['start'], selected[-1]['end']]
    corrected = []
    for w in selected:
        intersections = [(max(w['start'],a), min(w['end'],b)) for a,b in vad if min(w['end'],b)>max(w['start'],a)]
        if not intersections:
            result['reasons'] = ['target_word_without_vad_support']; return result
        a, b = intersections[0][0], intersections[-1][1]
        corrected.append(dict(w, raw_start=w['start'], raw_end=w['end'], start=a, end=b))
    aligned = [ctc[i] for i in indexes]
    endpoint_delta = max(abs(corrected[0]['start']-aligned[0]['start']), abs(corrected[-1]['end']-aligned[-1]['end']))
    word_delta = max(abs(w[k]-c[k]) for w,c in zip(corrected,aligned) for k in ('start','end'))
    config_align = config['alignment']
    checks = dict(
        english=asr.get('language')=='en' and asr.get('language_probability',0)>=config['quality']['english_candidate'],
        word_probability=min(w['probability'] for w in selected)>=config_align['min_word_probability'],
        vad_overlap=all(q1.overlap(w['start'],w['end'],vad)/max(w['end']-w['start'],1e-9)>=config_align['min_vad_overlap_fraction'] for w in selected),
        timestamps=all(0<=w['start']<w['end']<=duration and 0<=c['start']<c['end']<=duration for w,c in zip(corrected,aligned)),
        order=all(w['start']>=prev['start'] and w['end']>=prev['end'] for prev,w in zip(corrected,corrected[1:])),
        interword_gap=max([w['start']-prev['end'] for prev,w in zip(corrected,corrected[1:])]+[0.])<=POLICY['max_interword_gap_sec'],
        ctc_mean_score=sum(w['score'] for w in aligned)/len(aligned)>=POLICY['min_ctc_mean_score'],
        phrase_boundary_agreement=endpoint_delta<=POLICY['boundary_tolerance_sec'],
    )
    result.update(checks=checks, passed=all(checks.values()), reasons=[k for k,v in checks.items() if not v],
                  interval=[corrected[0]['start'],corrected[-1]['end']], words=corrected,
                  ctc_interval=[aligned[0]['start'],aligned[-1]['end']], ctc_mean_score=sum(w['score'] for w in aligned)/len(aligned),
                  endpoint_delta=endpoint_delta, word_delta=word_delta,
                  word_boundaries_consistent=word_delta<=POLICY['boundary_tolerance_sec'])
    return result


def final_target(candidates, timeline, pts):
    import numpy as np
    result = dict(status='unresolved', word_status='not_verified', audio_start=None, audio_end=None,
                  frames=[], reasons=[], candidates=candidates, feature_row_source_time_verified=False)
    if not timeline['passed']:
        result['reasons'].append('media_timeline_failed')
    for k,c in enumerate(candidates):
        if not c['passed']:
            result['reasons'].extend(f'run_{k}:{reason}' for reason in c['reasons'])
    if all(c['passed'] for c in candidates):
        base = candidates[0]['interval']
        drift = max(abs(c['interval'][j]-base[j]) for c in candidates for j in (0,1))
        result['stability_max_drift'] = drift
        if drift>POLICY['boundary_tolerance_sec']:
            result['reasons'].append('boundary_unstable')
    if result['reasons']:
        return result
    a,b = candidates[0]['interval']
    a += timeline['audio_offset']; b += timeline['audio_offset']
    available = np.flatnonzero((pts>=a)&(pts<b))
    if not len(available):
        result['reasons'].append('no_actual_video_frame_inside_phrase'); return result
    frames = []
    for name,t in [('start',a),('mid',(a+b)/2),('end',b)]:
        i = int(available[np.argmin(abs(pts[available]-t))])
        frames.append(dict(position=name,index=i,pts=float(pts[i]),absolute_pts=float(pts[i]+timeline['origin'])))
    all_words = all(c['word_boundaries_consistent'] for c in candidates)
    if all_words:
        base_words = candidates[0]['words']
        all_words = all(abs(w[k]-v[k])<=POLICY['boundary_tolerance_sec'] for c in candidates for w,v in zip(c['words'],base_words) for k in ('start','end'))
    result.update(status='phrase_verified', word_status='consistent' if all_words else 'uncertain',
                  audio_start=a,audio_end=b,frames=frames)
    return result


def run(root, output, media_root):
    import numpy as np
    import pickle
    import torch
    from transformers import AutoTokenizer, Wav2Vec2Processor, Wav2Vec2ForCTC
    from faster_whisper import WhisperModel
    from faster_whisper.vad import get_speech_timestamps, VadOptions
    root,output,media_root = Path(root),Path(output),Path(media_root)
    if output.exists():
        raise ValueError('Use a new output directory')
    output.mkdir(parents=True)
    audit,q1,config = load_q1(root)
    save(output/'policy.json',dict(POLICY,q1_alignment=config['alignment'],q1_vad=audit.VAD_PARAMETERS))
    dependencies=[root/'q1_reuse'/f for f in ['src/asr_audit.py','src/build_features.py','src/platform_tools.py','src/ctc_transcript.py','config/asr.json','config/pipeline.json']]
    dependencies += [Path(__file__),root/'run.py',root/'config/media_reference.csv']
    weights=root.parent/'weights'
    dependencies += [p for name in ('asr','wav2vec2') for p in (weights/name).rglob('*') if p.is_file() and '.cache' not in p.parts]
    save(output/'sources.json',{str(p.relative_to(root.parent)):dict(sha256=sha(p),bytes=p.stat().st_size) for p in dependencies})
    torch.set_num_threads(4)
    import ctranslate2
    ctranslate2.set_random_seed(42)
    torch.manual_seed(42)
    np.random.seed(42)
    save(output/'execution.json',dict(seed=42,media_root=os.path.relpath(media_root,root.parent),
        versions={k:importlib.metadata.version(k) for k in ['torch','torchaudio','numpy','transformers','faster-whisper','ctranslate2']},
        command=sys.argv,python=sys.executable))
    asr = WhisperModel(str(weights/'asr'), device='cpu', compute_type='int8', cpu_threads=4, local_files_only=True)
    processor = Wav2Vec2Processor.from_pretrained(weights/'wav2vec2',local_files_only=True)
    ctc_model = Wav2Vec2ForCTC.from_pretrained(weights/'wav2vec2',local_files_only=True).eval()
    ctc_model.requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(root/'tokenizer',local_files_only=True,use_fast=True)
    rows=read(root/'outputs_q3_final/attachment4_final/attachment4_results.json')['results']
    hashes=read(root/'outputs_q3_final/attachment4_final/inference_audit.json')['feature_hashes']
    results=[]
    started=time.monotonic()
    for row in rows:
        sid=row['id'];print('START '+sid,flush=True)
        feature=root/'data/attachment4/aligned_50'/f'{sid}.pkl'
        assert sha(feature)==hashes[feature.name]
        record=pickle.loads(feature.read_bytes())
        assert record['raw_text']==row['raw_text']
        tokens=tokenizer(row['raw_text'],max_length=50,truncation=True,padding='max_length',return_offsets_mapping=True)
        assert np.array_equal([tokens['input_ids'],tokens['attention_mask'],tokens['token_type_ids']],record['text_bert'])
        for target in TARGETS:
            pos=row[f'best_{target}_effective_positions']
            a,b=tokens['offset_mapping'][pos[0]][0],tokens['offset_mapping'][pos[-1]][1]
            assert [a,b]==[row[f'{target}_key_char_start'],row[f'{target}_key_char_end']]
            assert row['raw_text'][a:b]==row[f'{target}_key_text_fragment']
        video=media_root/f'{sid}.mp4'
        audio,pts,timeline=decode_media(video)
        official=lex(row['raw_text'])
        ctc,greedy=ctc_align(audio,official,processor,ctc_model)
        vad=[(int(s['start'])/16000,int(s['end'])/16000) for s in get_speech_timestamps(audio,VadOptions(**audit.VAD_PARAMETERS),sampling_rate=16000)]
        runs=[asr_run(audio,asr,audit,vad,padding) for padding in [0.]+POLICY['padding_checks_sec']]
        entry=dict(id=sid,video_name=video.name,video_sha256=sha(video),feature_sha256=sha(feature),timeline=timeline,
                   vad=vad,ctc_words=ctc,ctc_transcript=greedy,asr_runs=runs,targets={},token_verified=True,
                   audio_rms=float(np.sqrt(np.mean(audio**2))), scope=POLICY['acceptance_scope'])
        ow=[w['normalized'] for w in official]
        entry['global_wer_diagnostic']=edit_distance(ow,[w['normalized'] for w in lex(runs[0].get('text',''))])/max(1,len(ow))
        for target in TARGETS:
            a,b=row[f'{target}_key_char_start'],row[f'{target}_key_char_end']
            indexes=[i for i,w in enumerate(official) if w['char_start']<b and w['char_end']>a]
            if not indexes:
                raise ValueError(f'{sid}/{target}: no spoken target')
            candidates=[target_candidate(official,indexes,ctc,r,vad,q1,config,len(audio)/16000) for r in runs]
            result=final_target(candidates,timeline,pts)
            result.update(key_text=row[f'{target}_key_text_fragment'],key_char_start=a,key_char_end=b,
                          expanded_text=row['raw_text'][official[indexes[0]]['char_start']:official[indexes[-1]]['char_end']],
                          feature_positions=row[f'best_{target}_effective_positions'])
            entry['targets'][target]=result
        save(output/(sid+'.json'),entry)
        results.append(entry)
        print(json.dumps({'id':sid,'status':{t:entry['targets'][t]['status'] for t in TARGETS},
                          'reasons':{t:entry['targets'][t]['reasons'] for t in TARGETS}},ensure_ascii=False),flush=True)
    save(output/'media_mapping.json',{'policy':POLICY,'results':results})
    compact=[]
    for e in results:
        compact.append(dict(id=e['id'],video_name=e['video_name'],video_sha256=e['video_sha256'],
            targets={t:{k:v for k,v in r.items() if k!='candidates'} for t,r in e['targets'].items()}))
    save(output/'media_index.json',dict(policy=POLICY,results=compact))
    export_table(root,output,results)
    report=verify(root,output)
    report['elapsed_seconds']=time.monotonic()-started
    save(output/'verification.json',report)
    return report


def export_table(root,output,results):
    with (root/'config/media_reference.csv').open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);fields=list(reader.fieldnames);rows=list(reader)
    # Baseline columns are preserved byte-for-value. Explicit media_* fields
    # avoid confusing the historical text status with new media verification.
    extra=['media_mapping_version','media_mapping_scope']
    for t in TARGETS:
        extra += [f'media_{t}_{k}' for k in ('status','word_status','audio_start','audio_end','frame_start_index','frame_start_pts','frame_mid_index','frame_mid_pts','frame_end_index','frame_end_pts','note')]
    by_id={r['id']:r for r in results}
    for row in rows:
        row.update(media_mapping_version=POLICY['version'],media_mapping_scope=POLICY['acceptance_scope'])
        for t in TARGETS:
            r=by_id[row['id']]['targets'][t]
            for k in ('status','word_status','audio_start','audio_end'):
                row[f'media_{t}_{k}']=r[k]
            row[f'media_{t}_note']=';'.join(r['reasons']) or 'automatic phrase check passed; original feature pooling boundaries not recovered'
            for frame in r['frames']:
                for k in ('index','pts'):
                    row[f'media_{t}_frame_{frame["position"]}_{k}']=frame[k]
    with (output/'attachment4_predictions_explanations_media.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields+extra);writer.writeheader();writer.writerows(rows)


def verify(root,output):
    import numpy as np
    root,output=Path(root),Path(output)
    _,q1,config=load_q1(root)
    with (root/'config/media_reference.csv').open(encoding='utf-8-sig',newline='') as f:
        baseline=list(csv.DictReader(f))
    with (output/'attachment4_predictions_explanations_media.csv').open(encoding='utf-8-sig',newline='') as f:
        current=list(csv.DictReader(f))
    mapping=read(output/'media_mapping.json')
    assert mapping['policy']==POLICY
    execution=read(output/'execution.json')
    media_root=(root.parent/execution['media_root']).resolve()
    assert len(baseline)==len(current)==len(mapping['results'])==20
    assert [r['id'] for r in current]==[f'{i:02d}' for i in range(1,21)]
    count=0;statuses=Counter();required={}
    for old,new,evidence in zip(baseline,current,mapping['results']):
        assert old['id']==new['id']==evidence['id']
        video=media_root/evidence['video_name']
        assert sha(video)==evidence['video_sha256']
        assert sha(root/'data/attachment4/aligned_50'/f'{old["id"]}.pkl')==evidence['feature_sha256']
        probe=json.loads(command(['ffprobe','-v','error','-select_streams','v:0','-show_frames',
            '-show_entries','frame=pts_time,best_effort_timestamp_time','-of','json',str(video)]))['frames']
        pts=np.array([float(f.get('pts_time',f.get('best_effort_timestamp_time')))-evidence['timeline']['origin'] for f in probe])
        official=lex(old['raw_text'])
        for k,v in old.items():
            assert new[k]==v,(old['id'],k);count+=1
        for t in TARGETS:
            r=evidence['targets'][t];status=r['status'];statuses[status]+=1
            a,b=int(old[f'{t}_key_char_start']),int(old[f'{t}_key_char_end'])
            indexes=[i for i,w in enumerate(official) if w['char_start']<b and w['char_end']>a]
            recomputed=[target_candidate(official,indexes,evidence['ctc_words'],run,evidence['vad'],q1,config,
                         evidence['timeline']['decoded_duration']) for run in evidence['asr_runs']]
            assert recomputed==r['candidates'],(old['id'],t,'candidate recalculation')
            final=final_target(recomputed,evidence['timeline'],pts)
            assert all(r[k]==v for k,v in final.items()),(old['id'],t,'status/frame recalculation')
            assert new[f'media_{t}_status']==status
            assert evidence['token_verified'] and r['key_text']==old[f'{t}_key_text_fragment']
            if status=='phrase_verified':
                assert not r['reasons'] and evidence['timeline']['passed']
                assert all(c['passed'] and all(c['checks'].values()) for c in r['candidates'])
                assert r['stability_max_drift']<=POLICY['boundary_tolerance_sec']
                assert float(new[f'media_{t}_audio_start'])==r['audio_start']<r['audio_end']==float(new[f'media_{t}_audio_end'])
                assert len(r['frames'])==3 and all(r['audio_start']<=f['pts']<r['audio_end'] for f in r['frames'])
                for frame in r['frames']:
                    assert int(new[f'media_{t}_frame_{frame["position"]}_index'])==frame['index']
                    assert float(new[f'media_{t}_frame_{frame["position"]}_pts'])==frame['pts']
            else:
                assert r['reasons'] and r['audio_start'] is None and not r['frames']
                assert new[f'media_{t}_audio_start']==new[f'media_{t}_audio_end']==''
                assert all(new[f'media_{t}_frame_{pos}_{key}']=='' for pos in ('start','mid','end') for key in ('index','pts'))
        if old['main_modality']!='Text':
            required[old['id']]={t:evidence['targets'][t]['status'] for t in TARGETS}
    isolation=read(root/'source_manifest.json')
    actual={rel:root/rel for rel in isolation['files']}
    assert all(p.is_file() for p in actual.values()),'Packaged source missing'
    assert all(sha(actual[k])==v['sha256'] for k,v in isolation['files'].items()),'Packaged source changed'
    for rel,info in read(output/'sources.json').items():
        assert sha(root.parent/rel)==info['sha256'],rel
    assert not any(p.suffix.lower() in ('.wav','.mp4','.jpg','.png','.npy','.pt','.bin') for p in output.rglob('*'))
    return dict(status='PASS',rows=20,targets=40,baseline_fields_unchanged=count,frozen_reference_fields_checked=0,packaged_sources_verified=len(actual),
                target_statuses=dict(statuses),required_media=required,output_bytes=sum(p.stat().st_size for p in output.rglob('*') if p.is_file()),
                accuracy_measured=False,new_weights=False)
