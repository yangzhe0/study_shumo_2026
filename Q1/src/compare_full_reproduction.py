"""Compare a raw rerun with retained Q1 outputs, reporting every discrepancy."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse, json, csv, hashlib
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def compare(output,reference=ROOT/'results',report_path=None):
    output=Path(output).resolve();reference=Path(reference).resolve()
    report_path=Path(report_path) if report_path else output/'full_comparison.json'
    rows=list(csv.DictReader((ROOT/'results/summary_100.csv').open(encoding='utf-8-sig')))
    records=[];totals=Counter();ref_totals=Counter();field_counts=defaultdict(Counter)
    input_hashes={'reference':{},'actual':{}}
    # These tolerances diagnose floating-point differences; they do not excuse
    # changed masks, word times, source identities, or categorical decisions.
    for row in rows:
        key=row['key'];ref=reference/key;new=output/key
        if not (new/'features.npz').is_file():
            records.append(dict(key=key,missing=True));continue
        a=np.load(ref/'features.npz');b=np.load(new/'features.npz')
        rec=dict(key=key,sample_id=row['sample_id'],fields={})
        rec['additional_arrays']=sorted(set(b.files)-set(a.files))
        for role,folder in [('reference',ref),('actual',new)]:
            for filename in ['features.npz','metadata.json']:
                with (folder/filename).open('rb') as f:
                    input_hashes[role][f'{key}/{filename}']=hashlib.file_digest(f,'sha256').hexdigest()
        ma=json.loads((ref/'metadata.json').read_text('utf-8'));mb=json.loads((new/'metadata.json').read_text('utf-8'))
        rec['identities_equal']=all(ma[k]==mb[k] for k in ['sample_id','official_text','label','duration','source_sha256','tokens'])
        rec['quality_equal']=ma['quality_flags']==mb['quality_flags']
        rec['reference_quality']=ma['quality_flags'];rec['actual_quality']=mb['quality_flags']
        for name in a.files:
            if name not in b.files:
                rec['fields'][name]=dict(missing=True,shape_equal=False,dtype_equal=False,exact=False)
                continue
            x,y=a[name],b[name]
            equal=x.dtype==y.dtype and np.array_equal(x,y)
            f=dict(shape_equal=x.shape==y.shape,dtype_equal=x.dtype==y.dtype,exact=equal)
            if x.shape==y.shape:
                if x.dtype.kind=='f':
                    diff=np.abs(x.astype(float)-y.astype(float))
                    f.update(max_abs=float(diff.max()) if diff.size else 0,
                        relative_l2=float(np.linalg.norm(diff)/max(np.linalg.norm(x.astype(float)),1e-12)),
                        close=bool(np.allclose(x,y,rtol=2e-5,atol=2e-5)))
                else:f['changed_elements']=int(np.count_nonzero(x!=y))
            rec['fields'][name]=f
            field_counts[name]['exact_samples']+=equal
            field_counts[name]['close_samples']+=f.get('close',equal)
            field_counts[name]['shape_equal_samples']+=f['shape_equal']
        for name in ['time_mask','text_mask','audio_mask','vision_mask','official_word_time_mask','native_vision_valid']:
            totals[name]+=int(b[name].sum());ref_totals[name]+=int(a[name].sum())
        records.append(rec)
    report=dict(schema='q1-full-comparison/1.1',reference=str(reference),actual=str(output),input_sha256=input_hashes,
        samples=len(records),arrays_compared=sum(len(r.get('fields',{})) for r in records),
        identities_equal=all(r.get('identities_equal',False) for r in records),
        quality_equal_samples=sum(r.get('quality_equal',False) for r in records),
        all_arrays_exact=all(all(f['exact'] for f in r.get('fields',{}).values()) and not r.get('missing') for r in records),
        all_discrete_arrays_exact=all(all(f['exact'] for f in r.get('fields',{}).values() if 'relative_l2' not in f) and not r.get('missing') for r in records),
        reference_totals=dict(ref_totals),actual_totals=dict(totals),fields={k:dict(v) for k,v in field_counts.items()},records=records)
    report['status']='exact_match' if report['all_arrays_exact'] and report['identities_equal'] and report['quality_equal_samples']==len(rows) else 'differences_detected'
    report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2),'utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ['records','fields','input_sha256']},ensure_ascii=False,indent=2))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path)
    p.add_argument('--reference',type=Path,default=ROOT/'results');p.add_argument('--report',type=Path)
    p.add_argument('--require-exact',action='store_true');args=p.parse_args()
    report=compare(args.output,args.reference,args.report)
    if args.require_exact and report['status']!='exact_match':raise SystemExit(2)
