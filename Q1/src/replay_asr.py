"""Re-execute the saved experiment protocol (99 original + 1 corrected clip).

This is explicitly a historical protocol replay, not the newer all-clip ASR
policy. No recognized words or times from the reference are used as inputs.
"""
from pathlib import Path
from copy import deepcopy
from dataclasses import asdict
import argparse, json, os, sys

# Runtime backend choices may be supplied before launch. They are recorded in
# the output, never silently assumed to reproduce another platform's binaries.
import asr_audit as a

def legacy_decode(model, audio, speech_duration):
    generated,info=model.transcribe(audio,**a.ASR_PARAMETERS)
    segments=[dict(id=s.id,start=float(s.start),end=float(s.end),text=s.text,
        avg_logprob=float(s.avg_logprob),no_speech_prob=float(s.no_speech_prob),
        compression_ratio=float(s.compression_ratio),temperature=float(s.temperature),
        words=[dict(word=w.word,start=float(w.start),end=float(w.end),probability=float(w.probability)) for w in (s.words or [])]) for s in generated]
    result=dict(name='historical_single_decode',parameters=deepcopy(a.ASR_PARAMETERS),segments=segments,
        asr_text=''.join(s['text'] for s in segments).strip(),language=info.language,
        language_probability=float(info.language_probability),all_language_probs={k:float(v) for k,v in info.all_language_probs or []},
        effective_options=asdict(info.transcription_options),
        quality=dict(accepted=True,policy='original batch had no retry/quality rejection; replay only'))
    return result,[result]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native-dir',type=Path,default=a.ROOT/'native')
    p.add_argument('--output',type=Path,default=a.ROOT/'recomputed_evidence/asr_replay.json')
    p.add_argument('--limit',type=int,default=100)
    args=p.parse_args()
    protocol=json.loads((a.ROOT/'config/asr_replay.json').read_text('utf-8'))
    from faster_whisper import WhisperModel
    model=WhisperModel(str(a.MODEL_DIR),device='cpu',compute_type='int8',cpu_threads=4,num_workers=1,local_files_only=True)
    current=a.decode_checked
    report=dict(schema_version='q1-asr-protocol-replay/1.0',model=a.prepare_model(False),
        protocol=protocol,created_at=a.utc_now(),implementation_sha256=a.sha256(Path(__file__)),
        backend={k:os.environ.get(k) for k in ['CT2_USE_MKL','CT2_FORCE_CPU_ISA','MKL_CBWR']},samples=[])
    for folder,source in a.inventory(args.native_dir.resolve())[:args.limit]:
        params=protocol['sample_overrides'].get(source['sample_id'],protocol['original_parameters'])
        a.ASR_PARAMETERS=deepcopy(params['asr']);a.VAD_PARAMETERS=deepcopy(params['vad'])
        corrected=source['sample_id'] in protocol['sample_overrides']
        if corrected:
            a.RETRY_PARAMETERS=deepcopy(params['retry_asr']);a.QUALITY_GUARD=deepcopy(params['quality_guard'])
        a.decode_checked=current if corrected else legacy_decode
        record=a.process(model,folder,source)
        record['replay_policy']='corrected_with_guard' if corrected else 'original_single_decode'
        report['samples'].append(record)
        report['completed_at']=a.utc_now()
        a.write_json(args.output,report)
        print(json.dumps(dict(completed=len(report['samples']),sample_id=source['sample_id'],status=record['status']),ensure_ascii=False),flush=True)
    if any(r['status']!='completed' for r in report['samples']):
        raise SystemExit('Historical replay has unsuccessful records; inspect output')

if __name__=='__main__':main()
