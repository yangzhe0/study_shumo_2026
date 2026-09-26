"""Decode real zero-padded audio with a frozen deterministic protocol. Resume by input signature."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
import argparse, hashlib, importlib.metadata, json, os, sys, time, wave
import numpy as np
from platform_tools import model_dir

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/alignment'
SHIFTS = [0.0, 0.25, 0.5, 1.0]

def read(p): return json.loads(Path(p).read_text('utf-8-sig'))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p, obj):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
    os.replace(tmp,p)
def now(): return datetime.now(timezone.utc).isoformat()

def protocol():
    source=read(ROOT/'config/asr.json')
    options=deepcopy(source['primary'])
    options.update(temperature=0.0,best_of=1,vad_filter=False)
    return dict(schema='q1-time-shift/1.0',shifts_sec=SHIFTS,sample_rate=16000,
        model_revision=source['model_revision'],model_sha256=sha(model_dir('asr')/'model.bin'),
        options=options,vad=source['vad'],guard=source['guard'],device='cpu',compute_type='int8',
        cpu_threads_per_worker=4,workers=2,
        pairing='fresh unshifted decode versus fresh shifted decode; no reuse of historical ASR as control',
        eligibility='decode every nonzero WAV; preserve zero-audio status and all failed/rejected attempts',
        scoring='raw lexical pairing and accepted-pair subset both reported; never hide dropped words',
        software={n:importlib.metadata.version(n) for n in ['numpy','faster-whisper','ctranslate2','onnxruntime']})

def run_sample(row, model, config, output):
    from faster_whisper.vad import VadOptions,get_speech_timestamps
    import asr_audit
    key=row['key']; p=ROOT/'native'/key/'audio_16k.wav'
    with wave.open(str(p),'rb') as w:
        assert (w.getframerate(),w.getnchannels(),w.getsampwidth())==(16000,1,2)
        pcm=w.readframes(w.getnframes())
    raw=np.frombuffer(pcm,dtype='<i2'); audio=raw.astype(np.float32)/32768.0
    result=[]
    for delta in SHIFTS:
        path=output/'decodes'/f'{key}_{int(delta*1000):04d}.json'
        signature=dict(sample_id=row['sample_id'],audio_sha256=sha(p),shift_sec=delta,protocol=config)
        if path.exists():
            cached=read(path)
            if cached['signature']!=signature: raise ValueError('Stale decode cache: '+str(path))
            result.append(cached); continue
        t=time.perf_counter(); pad=int(round(delta*16000))
        changed=np.concatenate([np.zeros(pad,dtype=np.float32),audio])
        transformed_pcm=np.concatenate([np.zeros(pad,dtype='<i2'),raw])
        assert np.array_equal(changed[pad:],audio) and np.all(changed[:pad]==0)
        rec=dict(signature=signature,key=key,started_at=now(),input_samples=len(audio),
                 transformed_samples=len(changed),transformed_pcm_sha256=hashlib.sha256(transformed_pcm.tobytes()).hexdigest(),
                 implementation_sha256=sha(__file__),words=[],segments=[],language=None)
        if not np.any(audio):
            rec.update(status='skipped_zero_audio',accepted=False,vad_intervals=[],speech_sec=0)
        else:
            try:
                spans=get_speech_timestamps(changed,VadOptions(**config['vad']),sampling_rate=16000)
                speech=sum(s['end']-s['start'] for s in spans)/16000
                generated, info=model.transcribe(changed,**config['options'])
                segments=[dict(id=s.id,start=float(s.start),end=float(s.end),text=s.text,
                    avg_logprob=float(s.avg_logprob),compression_ratio=float(s.compression_ratio),
                    no_speech_prob=float(s.no_speech_prob),temperature=float(s.temperature),
                    words=[dict(word=w.word,start=float(w.start),end=float(w.end),probability=float(w.probability))
                           for w in (s.words or [])]) for s in generated]
                guard=asr_audit.assess_attempt(segments,len(changed)/16000,speech)
                rec.update(status='completed',accepted=guard['accepted'],quality=guard,
                    segments=segments,words=[w for s in segments for w in s['words']],
                    text=''.join(s['text'] for s in segments).strip(),language=info.language,
                    language_probability=float(info.language_probability),vad_intervals=spans,speech_sec=speech)
            except Exception as e:
                rec.update(status='error',accepted=False,error=repr(e))
        rec.update(elapsed_sec=round(time.perf_counter()-t,5),completed_at=now())
        write(path,rec); result.append(rec)
    return dict(sample_id=row['sample_id'],key=key,statuses=[r['status'] for r in result],
                accepted=[r['accepted'] for r in result],elapsed_sec=sum(r['elapsed_sec'] for r in result))

def main():
    import csv
    p=argparse.ArgumentParser();p.add_argument('--limit',type=int);p.add_argument('--output',type=Path,default=OUT)
    args=p.parse_args();sys.stdout.reconfigure(encoding='utf-8');output=args.output.resolve()
    rows=list(csv.DictReader((ROOT/'results/summary_100.csv').open(encoding='utf-8-sig')))
    config=protocol();write(output/'shift_protocol.json',config)
    from faster_whisper import WhisperModel
    model=WhisperModel(str(model_dir('asr')),device='cpu',compute_type='int8',cpu_threads=4,num_workers=2,local_files_only=True)
    selected=rows[:args.limit] if args.limit else rows
    logs=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(run_sample,r,model,config,output) for r in selected]
        for f in as_completed(futures):
            logs.append(f.result());print(json.dumps(dict(completed=len(logs),total=len(selected),**logs[-1]),ensure_ascii=False),flush=True)
    logs.sort(key=lambda x:[r['key'] for r in rows].index(x['key']))
    write(output/'shift_run.json',dict(samples=len(selected),variants=4,completed_at=now(),rows=logs))

if __name__=='__main__':main()
