"""Independently recompute sensitivity metrics from saved common-token vectors."""
from pathlib import Path
import csv,json
import numpy as np
from run_experiment import OUT,write_json

def main():
    records=json.loads((OUT/'text_variants_and_mapping.json').read_text('utf-8'))
    rows=list(csv.DictReader((OUT/'representation_changes.csv').open(encoding='utf-8-sig')))
    arrays=np.load(OUT/'common_token_vectors.npz'); max_error=0
    for i,r in enumerate(records):
        a=arrays[f's{i}_A'].astype('float64')
        for v in 'ABC':
            b=arrays[f's{i}_{v}'].astype('float64')
            metric=next(x for x in rows if x['sample_id']==r['sample_id'] and x['variant']==v)
            sims=np.sum(a*b,axis=1)/(np.sqrt(np.sum(a*a,axis=1))*np.sqrt(np.sum(b*b,axis=1)))
            expected=[sims.mean(),sims.min(),np.sqrt(np.sum((b-a)**2)/np.sum(a*a))]
            actual=[float(metric[k]) for k in ['mean_token_cosine','min_token_cosine','relative_l2']]
            max_error=max(max_error,max(abs(x-y) for x,y in zip(expected,actual)))
            t=r['variants'][v]
            assert len(t['text'])==len(t['char_to_raw'])
            assert all(c==r['raw_text'][p] or (c==' ' and r['raw_text'][p].isspace()) for c,p in zip(t['text'],t['char_to_raw']))
            assert t['char_to_raw']==sorted(set(t['char_to_raw']))
            assert a.shape==b.shape and np.isfinite(b).all()
            if not t['edits']: assert np.array_equal(a,b)
    assert max_error<1e-12
    checks=dict(scope='attachment_1_only',input_rows=len(records),variant_rows=len(rows),
                metric_recalculation_max_error=max_error,character_maps_verified=True,
                all_common_token_matrices_have_matching_shapes=True,unchanged_inputs_have_identical_vectors=True,
                finite_vectors=True,prediction_performance_evaluated=False)
    write_json(OUT/'verification.json',checks); print(json.dumps(checks,indent=2))

if __name__=='__main__': main()
