"""Independently recompute report metrics and exercise timestamp/coverage failure cases."""
from pathlib import Path
import argparse, csv, hashlib, json, sys, wave
import numpy as np

ROOT=Path(__file__).resolve().parents[1];OUT=Path(__import__('os').environ.get('Q1_ALIGNMENT_OUTPUT', ROOT/'experiments/alignment')).resolve()
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def rows(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def equal(a,b):assert abs(float(a)-float(b))<1e-10,(a,b)
def residual_check(w):
    delta=float(w['shift_sec'])
    start=abs(float(w['shifted_start'])-float(w['baseline_start'])-delta)
    end=abs(float(w['shifted_end'])-float(w['baseline_end'])-delta)
    equal(start,w['start_residual_sec']);equal(end,w['end_residual_sec']);equal(max(start,end),w['max_residual_sec'])
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tables-only',action='store_true',help='Recompute stored diagnostics without external native PCM; never reports PCM verification.')
    args=parser.parse_args()
    sys.stdout.reconfigure(encoding='utf-8');inventory=rows(ROOT/('results' if (ROOT/'results').is_dir() else 'data')/'summary_100.csv');ids={r['sample_id'] for r in inventory}
    expected=read(OUT/'baseline_snapshot.json')
    if not args.tables_only:assert all(sha(ROOT/p)==h for p,h in expected.items())
    decode_files=list((OUT/'decodes').glob('*.json'));assert len(decode_files)==400
    status={};pcm_checks=0
    # Compact delivery uses historical folder keys; records carry stable sample IDs.
    records={(d['signature']['sample_id'],d['signature']['shift_sec']):d for d in map(read,decode_files)}
    assert len(records)==400
    for r in inventory:
        if not args.tables_only:
            with wave.open(str(ROOT/'native'/r['key']/'audio_16k.wav'),'rb') as w:pcm=w.readframes(w.getnframes())
        for delta in [0,.25,.5,1]:
            d=records[(r['sample_id'],delta)]
            assert d['signature']['sample_id']==r['sample_id'] and d['signature']['shift_sec']==delta
            if not args.tables_only:
                transformed=b'\0\0'*round(delta*16000)+pcm
                assert hashlib.sha256(transformed).hexdigest()==d['transformed_pcm_sha256']
                assert d['transformed_samples']==len(transformed)//2
                pcm_checks+=1
            status[d['status']]=status.get(d['status'],0)+1
    sw=rows(OUT/'shift_words.csv');ss=rows(OUT/'shift_samples.csv');summaries=rows(OUT/'shift_summary.csv')
    assert len(ss)==300 and {r['sample_id'] for r in ss}==ids
    assert len({(r['sample_id'],float(r['shift_sec'])) for r in ss})==300
    matched=[r for r in sw if r['status']=='matched']
    for w in matched:
        residual_check(w)
        for side,delta,index in [('baseline',0,'base_index'),('shifted',float(w['shift_sec']),'shifted_index')]:
            original=records[(w['sample_id'],delta)]['words'][int(w[index])]
            equal(original['start'],w[side+'_start']);equal(original['end'],w[side+'_end'])
    for s in summaries:
        subset=[x for x in matched if float(x['shift_sec'])==float(s['shift_sec'])]
        rr=[x for x in ss if float(x['shift_sec'])==float(s['shift_sec'])]
        assert len(subset)==int(s['valid_time_pairs'])
        for endpoint in ['start','end','max']:
            vals=np.array([float(x[endpoint+'_residual_sec']) for x in subset])
            for key,v in [('mean',np.mean(vals)),('median',np.median(vals)),('p90',np.quantile(vals,.9)),
                          ('within_100ms',np.mean(vals<=.1+1e-9)),('within_200ms',np.mean(vals<=.2+1e-9))]:
                equal(v,s[endpoint+'_'+key])
        for field in ['baseline_words','shifted_words','matched_words','lost_words','added_words']:
            assert sum(int(x[field]) for x in rr)==int(s[field])
        assert int(s['baseline_words'])-int(s['matched_words'])==int(s['lost_words'])
        assert int(s['shifted_words'])-int(s['matched_words'])==int(s['added_words'])
        equal(100*int(s['matched_words'])/int(s['baseline_words']),s['lexical_retention_percent'])
    parameters=rows(OUT/'parameter_summary.csv');samples=rows(OUT/'parameter_samples.csv');windows=rows(OUT/'parameter_windows.csv')
    assert len(parameters)==9 and len(samples)==900
    for p in parameters:
        sub=[r for r in samples if r['configuration']==p['configuration']]
        win=[r for r in windows if r['configuration']==p['configuration']]
        assert {r['sample_id'] for r in sub}==ids
        assert len(win)==int(p['windows'])==sum(int(r['windows']) for r in sub)
        duration=sum((int(w['end_us'])-int(w['start_us']))/1e6 for w in win)
        for mod in ['text','audio','vision','joint']:
            required=['text','audio','vision'] if mod=='joint' else [mod]
            covered=sum((int(w['end_us'])-int(w['start_us']))/1e6 for w in win
                        if all(int(w[m+'_valid']) for m in required))
            equal(100*covered/duration,p[mod+'_coverage_percent'])
        for mod in ['audio','vision']:
            loss=[float(r[mod+'_nrmse']) for r in sub if r[mod+'_nrmse']]
            equal(np.mean(loss),p[mod+'_nrmse'])
    base=next(p for p in parameters if p['configuration']=='baseline')
    assert int(base['timed_words'])==1395 and int(base['windows'])==1627
    cross=rows(OUT/'cross_model_words.csv');ret=[r for r in cross if r['retained']=='True']
    assert len(cross)==1932 and len(ret)==1395
    for r in cross:
        if r['lexically_comparable']=='True':
            equal(abs(float(r['asr_start'])-float(r['ctc_start'])),r['start_disagreement_sec'])
            equal(abs(float(r['asr_end'])-float(r['ctc_end'])),r['end_disagreement_sec'])
            equal(max(float(r['start_disagreement_sec']),float(r['end_disagreement_sec'])),r['max_disagreement_sec'])
    # A synthetic exact translation has zero residual; a corrupted saved result must fail.
    test=dict(shift_sec=.5,baseline_start=1,baseline_end=2,shifted_start=1.5,shifted_end=2.5,
              start_residual_sec=0,end_residual_sec=0,max_residual_sec=0)
    residual_check(test);test['shifted_start']=1.6
    caught=False
    try:residual_check(test)
    except AssertionError:caught=True
    assert caught
    report=dict(status='passed',scope='stored diagnostics only' if args.tables_only else 'full input and diagnostics',
        protected_files_unchanged=None if args.tables_only else len(expected),decode_records=400,pcm_transform_hashes_verified=pcm_checks,
        statuses=status,shift_sample_pairs=300,matched_timestamp_pairs=len(matched),parameter_configs=9,
        parameter_sample_rows=900,cross_model_positions=len(cross),retained_cross_model_positions=len(ret),
        independently_recomputed=['known-shift residuals','lexical coverage and lost/added counts','time-weighted modality coverage',
                                  'sample-equal mean of stored per-sample normalized losses','CTC/ASR endpoint differences'],
        exact_shift_fixture_passed=True,corrupted_residual_rejected=True,
        verified_artifact_sha256={p.relative_to(OUT).as_posix():sha(p) for p in sorted(OUT.glob('*.csv'))})
    if not args.tables_only:(OUT/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n','utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
