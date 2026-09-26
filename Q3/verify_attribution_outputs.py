"""Independent output-only checks; no model imports or raw split access."""
from pathlib import Path
import itertools,json,ast
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs_q3_final/attribution_crosscheck'
checks={}
for split,n in [('valid',728),('attachment4',20)]:
    attr=pd.read_csv(OUT/f'{split}_attribution.csv',dtype={'id':str}).set_index('id')
    coal=pd.read_csv(OUT/f'{split}_coalitions.csv',dtype={'id':str})
    windows=pd.read_csv(OUT/f'{split}_ig_windows.csv',dtype={'id':str})
    assert len(attr)==n and attr.index.is_unique
    for sid,g in coal.groupby('id'):
        assert sorted(g.subset_mask)==list(range(8)) and g.fixed_class.nunique()==1
        g=g.set_index('subset_mask')
        for target,col in [('reg','reg'),('cls','fixed_class_probability')]:
            # Independent permutation average, rather than subset factorial weights.
            value=np.zeros(3)
            for order in itertools.permutations(range(3)):
                mask=0
                for m in order:
                    after=mask|(1<<m)
                    value[m]+=(g.loc[after,col]-g.loc[mask,col])/6
                    mask=after
            np.testing.assert_allclose(value,attr.loc[sid,[f'phi_{target}_{m}' for m in 'TAV']].to_numpy(float),rtol=0,atol=1e-12)
    for (sid,target),g in windows.groupby(['id','target']):
        best=g.sort_values('start').loc[lambda x:x.ig_score==x.ig_score.max()].iloc[0]
        r=attr.loc[sid]
        assert r[f'ig_{target}_key_window']==f'[{best.start},{best.end})'
        chosen=set(ast.literal_eval(best.effective_positions))
        assert chosen==set(ast.literal_eval(r[f'ig_{target}_positions']))
        # Union of all candidates is the effective content-position domain.
        domain=set().union(*(set(ast.literal_eval(x)) for x in g.effective_positions))
        start,end=map(int,r[f'occlusion_{target}_key_window'][1:-1].split(','))
        old=set(range(start,end))&domain
        expected=len(chosen&old)/len(chosen|old)
        assert abs(expected-r[f'{target}_window_iou'])<1e-12
    assert len(windows.groupby(['id','target']))==2*n
    checks[split]={'n':n,'permutation_shapley':'passed','best_windows_and_effective_iou':'passed'}
oldpath=ROOT/'attachment4_final/attachment4_results.csv'
if not oldpath.exists():oldpath=ROOT/'outputs_q3_final/attachment4_final/attachment4_results.csv'
old=pd.read_csv(oldpath,dtype=str,keep_default_na=False)
new=pd.read_csv(OUT/'attachment4_results_enhanced.csv',dtype=str,keep_default_na=False)
pd.testing.assert_frame_equal(old,new[old.columns])
unresolved=new[new.alignment_status=='unresolved']
assert set(unresolved.id)=={'05','13','14'}
for col in ['audio_start','audio_end','representative_frame','frame_start','frame_mid','frame_end']:
    assert unresolved[col].eq('').all(),col
checks['original_attachment4_columns_preserved']=len(old.columns)
checks['unresolved_ids']=unresolved.id.tolist()
checks['status']='passed'
(OUT/'verification.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(checks,ensure_ascii=False))
