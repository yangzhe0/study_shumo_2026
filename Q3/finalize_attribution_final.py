"""Resume export of completed attributions; no model calls or dataset loading."""
from pathlib import Path
import json,math,subprocess,pickle
import numpy as np
import pandas as pd
import run_comparison as base

def tokenize_existing(final):
    # Separate original environment already used by the evidence mapping pipeline.
    py='/home/yz/数学建模比赛/why/.venv/bin/python'
    code="""import json,sys,pickle
import numpy as np
from transformers import AutoTokenizer
t=AutoTokenizer.from_pretrained('/home/yz/数学建模比赛/why/models/bert-base-uncased',local_files_only=True,use_fast=True)
rows=json.load(open(sys.argv[1]))['results'];result={}
for r in rows:
 e=t(r['raw_text'],truncation=True,max_length=50,padding='max_length',return_offsets_mapping=True)
 result[r['id']]={'ids':e['input_ids'],'offsets':e['offset_mapping'],'tokens':t.convert_ids_to_tokens(e['input_ids'])}
print(json.dumps(result,ensure_ascii=False))
"""
    source=final/'attachment4_final/attachment4_results.json'
    tokens=json.loads(subprocess.check_output([py,'-c',code,str(source)]))
    # Feature pickles use NumPy 2; read in the model environment, not tokenizer env.
    for row in json.loads(source.read_text())['results']:
        with open(row['feature_file'],'rb') as handle:feature=pickle.load(handle)
        assert np.array_equal(tokens[row['id']]['ids'],feature['text_bert'][0])
    return tokens

def finish(root,out):
    final=root/'outputs_q3_final'
    tokens=tokenize_existing(final)
    original=pd.read_csv(final/'attachment4_final/attachment4_results.csv',dtype=str,keep_default_na=False)
    extra=pd.read_csv(out/'attachment4_attribution.csv',dtype={'id':str}).drop(columns=['pred_class','pred_strength'])
    enriched=original.merge(extra,on='id',how='left',validate='one_to_one')
    pos=pd.read_csv(out/'attachment4_ig_positions.csv',dtype={'id':str})
    source=json.loads((final/'attachment4_final/attachment4_results.json').read_text())['results']
    # Verify tokenizer IDs against saved mapping preflight, never reopen raw splits.
    enriched['ig_top_tokens']='';enriched['occlusion_text_span']=''
    for m in ['T','A','V']:enriched['shapley_phi_'+m]=enriched['phi_reg_'+m]
    for i,r in enriched.iterrows():
        if r['main_modality']!='Text' or r['alignment_status']!='reliable':continue
        e=tokens[r['id']];p=pos[(pos.id==r['id'])&(pos.target=='reg')].sort_values(['ig_mean_abs','position'],ascending=[False,True]);k=max(1,math.ceil(len(p)*.2));items=[]
        for w in p.head(k).itertuples():
            a,b=e['offsets'][w.position];assert b>a
            items.append({'position':w.position,'token':e['tokens'][w.position],'text':r.raw_text[a:b],'char_start':a,'char_end':b,'score':w.ig_mean_abs})
        enriched.at[i,'ig_top_tokens']=json.dumps(items,ensure_ascii=False);enriched.at[i,'occlusion_text_span']=r.reg_key_text_fragment
    for col in original.columns:assert enriched[col].astype(str).tolist()==original[col].astype(str).tolist(),col
    assert enriched.loc[enriched.alignment_status=='unresolved','audio_start'].eq('').all()
    enriched.to_csv(out/'attachment4_results_enhanced.csv',index=False)
    # Recover pre-run hashes and validated reader metadata from successful smoke
    # audit. It covered all pre-existing frozen outputs before the full run.
    audit=json.loads((final/'attribution_smoke/audit.json').read_text())
    for path,digest in audit['protected_files'].items():assert base.digest(Path(path))==digest,path
    def summarize(g):
        return {'n':len(g),'main_agreement':float(g.main_agreement.mean()),'top2_order_agreement':float(g.top2_order_agreement.mean()),'top2_set_agreement':float(g.top2_set_agreement.mean()),'mean_spearman':float(g.spearman.mean()) if g.spearman.notna().any() else None,**{t:{'mean_iou':float(g[t+'_window_iou'].mean()),'median_iou':float(g[t+'_window_iou'].median()),'iou_ge_05':float((g[t+'_window_iou']>=.5).mean()),'exact_match':float(g[t+'_exact_match'].mean()),'convergence_flagged':int((~g['ig_'+t+'_convergence_ok']).sum()),'max_abs_completeness_residual':float(g['ig_'+t+'_completeness_residual'].abs().max())} for t in ['reg','cls']}}
    summary={}
    for split,n in [('valid',728),('attachment4',20)]:
        frame=pd.read_csv(out/f'{split}_attribution.csv',dtype={'id':str});assert len(frame)==n and frame.id.nunique()==n
        coal=pd.read_csv(out/f'{split}_coalitions.csv',dtype={'id':str});assert len(coal)==n*8
        assert coal.groupby('id').subset_mask.nunique().eq(8).all()
        assert frame.reg_efficiency_residual.abs().max()<1e-10 and frame.cls_efficiency_residual.abs().max()<1e-10
        for task in ['reg','cls']:
            frame[~frame[f'ig_{task}_convergence_ok']].to_csv(out/f'{split}_ig_{task}_numerical_flags.csv',index=False)
        summary[split]={'overall':summarize(frame),'by_existing_main':{m:summarize(g) for m,g in frame.groupby('existing_ablation_main_modality')}}
    audit.update(summary=summary,smoke=False,old_files_hashes_unchanged=True,export_recovery='Full 748 attributions completed; only token export resumed in existing why/.venv environment after missing transformers in q3 environment. No inference recomputed.',parameter_tensor_check_scope='smoke run tensor check passed; full run protected checkpoint/config/output hashes rechecked after export',new_files=[p.name for p in out.glob('*') if p.is_file()])
    (out/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__':
    root=Path(__file__).resolve().parent;finish(root,root/'outputs_q3_final/attribution_crosscheck')
