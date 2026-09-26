"""Valid-only conditional local Comp/Suff with matched random controls."""
import os
os.environ['PYTHONDONTWRITEBYTECODE']='1'
from pathlib import Path
import json,pickle
import numpy as np
import pandas as pd
import torch
import run_comparison as base

def main():
    root=Path(__file__).resolve().parent;out=root/'outputs_q3_final'
    targets=['evidence_faithfulness_valid.csv','evidence_faithfulness_valid_summary.json','evidence_faithfulness_valid_examples.md']
    assert all(not (out/n).exists() for n in targets),'Refusing overwrite'
    protected=['m3_weighted_alpha075_seed42_final.pt','preprocessing.npz','model_config.json','local_evidence_valid.csv','modality_ablation_valid.csv']
    hashes={n:base.digest(out/n) for n in protected}
    meta=json.loads((out/'model_config.json').read_text())
    assert hashes[protected[0]]==meta['checkpoint_original_sha256']
    assert hashes['preprocessing.npz']==meta['preprocessing']['sha256']
    ck=torch.load(out/protected[0],map_location='cpu',weights_only=True);cfg=ck['config']
    assert ck['model']=='M3' and ck['seed']==42 and cfg['class_weight_alpha']==.75
    assert base.digest(cfg['data'])==meta['data_sha256']
    source_hashes=json.loads((root/'outputs_alpha_search/search_config.json').read_text())['source_hashes']
    assert base.digest(root/'run_comparison.py')==source_hashes['run_comparison.py']
    evidence=pd.read_csv(out/'local_evidence_valid.csv')
    saved=pd.read_csv(out/'modality_ablation_valid.csv')
    with open(cfg['data'],'rb') as f:data=pickle.load(f)
    xs,lengths,y,c,ids,content=base.extract_split(data['valid']);del data
    assert len(ids)==728 and evidence.id.tolist()==saved.id.tolist()==ids
    with np.load(out/'preprocessing.npz') as norm:
        for name,x in zip(base.MODALITIES,xs):
            zero=np.all(x==0,axis=-1)
            np.subtract(x,norm[name+'_mean'],out=x);np.divide(x,norm[name+'_std'],out=x)
            x[zero|~content]=0
            assert np.isfinite(x).all()
    names=['Text','Audio','Vision'];classes=['Negative','Neutral','Positive']
    primary=np.array([names.index(m) for m in evidence.main_modality])
    rng=np.random.default_rng(42)
    plans=[]
    for i,r in evidence.iterrows():
        length=int(lengths[i]);windows={}
        for s in range(46):
            effective=tuple(range(max(1,s),min(length+1,s+5)))
            if effective and effective not in windows:windows[effective]=(s,s+5)
        keys={t:tuple(json.loads(r['best_'+t+'_effective_positions'])) for t in ['reg','cls']}
        for t,key in keys.items():
            assert key and all(1<=p<=length for p in key)
            start=int(r['best_'+t+'_window_start']);end=int(r['best_'+t+'_window_end'])
            assert key==tuple(range(max(1,start),min(length+1,end)))
        alternatives={t:[k for k in windows if len(k)==len(keys[t]) and k!=keys[t]] for t in keys}
        # Share a random window only when its effective length matches both tasks.
        common=[k for k in alternatives['reg'] if k in alternatives['cls']]
        if common:
            chosen=common[int(rng.integers(len(common)))];randoms=dict(reg=chosen,cls=chosen)
        else:
            randoms={t:(a[int(rng.integers(len(a)))] if a else None) for t,a in alternatives.items()}
        for t,key in randoms.items():
            if key is not None:assert key!=keys[t] and len(key)==len(keys[t])
        plans.append(dict(keys=keys,randoms=randoms,windows=windows,alternatives=alternatives))
    assert torch.cuda.is_available();torch.set_num_threads(cfg['threads']);base.seed_all(42)
    model=base.Candidate('M3',cfg).cuda();model.load_state_dict(ck['state_dict']);model.requires_grad_(False);model.eval()
    tensors=[torch.from_numpy(x).cuda() for x in xs];ln=torch.from_numpy(lengths)
    def infer(task=None,random=False,keep=False):
        indices=list(range(728)) if task is None else [i for i,p in enumerate(plans) if (p['randoms'] if random else p['keys'])[task] is not None]
        rr=np.full(728,np.nan);pp=np.full((728,3),np.nan)
        with torch.no_grad():
            for b in range(0,len(indices),32):
                idx=indices[b:b+32];ix=torch.tensor(idx,device='cuda');batch=[x.index_select(0,ix) for x in tensors]
                if task is not None:
                    for j,i in enumerate(idx):
                        key=(plans[i]['randoms'] if random else plans[i]['keys'])[task]
                        positions=torch.tensor([p-1 for p in key],device='cuda')
                        original=batch[primary[i]][j].clone()
                        if keep:
                            batch[primary[i]][j,:int(lengths[i])]=0
                            batch[primary[i]][j,positions]=original[positions]
                        else:batch[primary[i]][j,positions]=0
                        # Assert the intervention changed only the intended content positions.
                        expected=original.clone()
                        if keep:
                            expected[:int(lengths[i])]=0;expected[positions]=original[positions]
                        else:expected[positions]=0
                        assert torch.equal(batch[primary[i]][j],expected)
                        for m in range(3):
                            if m!=primary[i]:assert torch.equal(batch[m][j],tensors[m][i])
                logits,reg,_=model(batch,ln[ix.cpu()])
                rr[idx]=reg.cpu().numpy();pp[idx]=logits.softmax(1).cpu().numpy()
        return rr,pp
    full_y,full_p=infer();pred=full_p.argmax(1);ix=np.arange(728);pstar=full_p[ix,pred]
    assert np.array_equal(pred,saved.pred_class)
    assert np.allclose(full_y,saved.pred_reg,atol=1e-7,rtol=0)
    assert np.allclose(full_p,saved[['p_full_negative','p_full_neutral','p_full_positive']],atol=1e-7,rtol=0)
    scenario={}
    for random in [False,True]:
        for task in ['reg','cls']:
            for keep in [False,True]:
                name=('random_' if random else '')+task+('_only' if keep else '_without')
                scenario[name]=infer(task,random,keep)
    results=[]
    for i,r in evidence.iterrows():
        plan=plans[i]
        z=dict(id=ids[i],main_modality=r.main_modality,true_class=int(c[i]),true_reg=float(y[i]),
               pred_class=int(pred[i]),pred_class_name=classes[pred[i]],pred_reg=float(full_y[i]),p_full_c_star=float(pstar[i]),
               any_modality_all_zero=bool(r.any_modality_all_zero),main_modality_all_zero=bool(r.main_modality_all_zero))
        same=plan['randoms']['reg'] is not None and plan['randoms']['reg']==plan['randoms']['cls']
        z['random_window_shared']=same
        for edge,index in [('start',0),('end',1)]:z['random_window_'+edge]=plan['windows'][plan['randoms']['reg']][index] if same else None
        for task in ['reg','cls']:
            for edge in ['start','end']:z['best_'+task+'_window_'+edge]=int(r['best_'+task+'_window_'+edge])
            z['best_'+task+'_effective_positions']=json.dumps(plan['keys'][task])
            rand=plan['randoms'][task]
            z['random_'+task+'_available']=rand is not None
            z['random_'+task+'_unavailable_reason']='' if rand is not None else 'no distinct legal window with identical effective length'
            z['random_'+task+'_candidate_count']=len(plan['alternatives'][task])
            z['random_'+task+'_effective_positions']=json.dumps(rand) if rand is not None else None
            for edge,index in [('start',0),('end',1)]:z['random_'+task+'_window_'+edge]=plan['windows'][rand][index] if rand is not None else None
            for random in [False,True]:
                prefix='random_' if random else ''
                for measure,mode in [('Comp','without'),('Suff','only')]:
                    rr,pp=scenario[prefix+task+'_'+mode]
                    yr=float(rr[i]);pc=float(pp[i,pred[i]])
                    z[prefix+task+'_y_'+mode+'_R']=yr
                    z[prefix+task+'_p_'+mode+'_R_c_star']=pc
                    z[prefix+measure+'_'+task]=abs((full_y[i]-yr) if task=='reg' else (pstar[i]-pc))
        results.append(z)
    df=pd.DataFrame(results)
    assert np.allclose(df.Comp_reg,evidence.best_reg_effect,atol=1e-6,rtol=0)
    assert np.allclose(df.Comp_cls,evidence.best_cls_effect,atol=1e-6,rtol=0)
    assert all(torch.equal(v.cpu(),ck['state_dict'][k]) for k,v in model.state_dict().items())
    after={n:base.digest(out/n) for n in protected};assert hashes==after
    metrics=[m+'_'+t for t in ['reg','cls'] for m in ['Comp','Suff']]
    def statistics(values):
        a=np.asarray(values,dtype=float);a=a[np.isfinite(a)]
        return dict(n=len(a),mean=float(a.mean()) if len(a) else None,median=float(np.median(a)) if len(a) else None,std=float(a.std(ddof=1)) if len(a)>1 else None)
    def summarize(frame):
        output=dict(n=len(frame),metrics={},paired={})
        for m in metrics:
            output['metrics'][m]=statistics(frame[m]);output['metrics']['random_'+m]=statistics(frame['random_'+m])
            paired=frame[frame['random_'+m].notna()]
            difference=(paired[m]-paired['random_'+m]).to_numpy()
            favorable=difference if m.startswith('Comp') else -difference
            n=len(paired)
            output['paired'][m]=dict(n=n,unavailable=len(frame)-n,key=statistics(paired[m]),random=statistics(paired['random_'+m]),
                strict_better_count=int((favorable>0).sum()),strict_better_fraction=float((favorable>0).mean()) if n else None,
                ties_within_1e6=int((abs(difference)<=1e-6).sum()),better_by_more_than_1e6=int((favorable>1e-6).sum()),
                mean_key_minus_random=float(difference.mean()) if n else None)
        return output
    example_idx=np.random.default_rng(42).choice(728,10,replace=False)
    # JSON roundtrip through pandas converts missing random controls to null.
    examples=json.loads(df.iloc[example_idx].to_json(orient='records',double_precision=15))
    summary=dict(n_valid=728,model_checkpoint=str(out/protected[0]),seed_random_windows=42,seed_random_examples=42,
        definition='absolute full-versus-intervened differences; reg and cls evidence validated separately; c_star fixed to full predicted class',
        sufficiency_scope='conditional on the other two modalities remaining complete; main modality retains only the key window',
        random_policy='original 5-position stride-1 candidate windows, deduplicated by effective content positions; equal effective length to respective key; distinct effective mask; shared random if legal for both tasks else separate; no alternative => null',
        common_random_columns='random_window_start/end populated only when shared; otherwise use random_reg_window_* and random_cls_window_*',
        indexing='zero-based original aligned_50 half-open; padding/CLS/SEP excluded from interventions',
        std_definition='sample std ddof=1',overall=summarize(df),by_main_modality={m:summarize(df[df.main_modality==m]) for m in names},
        checks=dict(n_728=True,full_predictions_match=True,comp_matches_existing_local_max_within_1e6=True,
            parameters_unchanged=True,protected_hashes_unchanged=True,standardization_refitted=False,training=False,test_read=False,attachment4_read=False,
            random_effective_length_matched=True,random_effective_mask_distinct=True,nonprimary_modalities_unchanged=True,padding_used_as_evidence=False),
        hashes_before=hashes,hashes_after=after,random_examples=examples,
        interpretation_limits=['Intervention sensitivity / faithfulness, not strict causal effects.',
            'Comp key windows were selected by maximizing the same deletion effect; larger Comp is partly guaranteed by selection, not an independent validation.',
            'Sufficiency is conditional on complete other modalities; a small difference does not prove this window alone explains the whole prediction.',
            'One fixed random control per task/sample; do not describe the result as exhaustive random-window performance.'])
    text=['# 局部证据faithfulness：随机10例','',
          '坐标为原始aligned_50零基、左闭右开区间。窗口仅作用于main_modality有效内容位置，其余两个模态保持完整。分类概率始终针对Full类别。',
          'Comp是删除窗口的绝对变化，Suff是主要模态仅保留窗口的绝对变化。随机对照匹配有效遮挡长度，找不到合法不同窗口时明确记为不可用。',
          '本报告衡量干预敏感性，不称为严格因果效应；Comp有局部最大值选择偏差，Suff是额外的保留验证。','']
    for r in examples:
        text += [f"## {r['id']}",'',f"主要模态：{r['main_modality']}；Full分类：{r['pred_class_name']}；Full回归：{r['pred_reg']:.6f}；Full该类概率：{r['p_full_c_star']:.6f}。",'']
        for task,label in [('reg','回归'),('cls','分类')]:
            text += [f"{label}关键窗口：[{r['best_'+task+'_window_start']},{r['best_'+task+'_window_end']})；有效位置：{r['best_'+task+'_effective_positions']}。"]
            val='y' if task=='reg' else 'p';suffix='' if task=='reg' else '_c_star'
            text += [f"删除后{'回归' if task=='reg' else '概率'}：{r[task+'_'+val+'_without_R'+suffix]:.6f}；仅保留后：{r[task+'_'+val+'_only_R'+suffix]:.6f}；Comp={r['Comp_'+task]:.6f}，Suff={r['Suff_'+task]:.6f}。"]
            if r['random_'+task+'_available']:
                text += [f"随机对照窗口：[{int(r['random_'+task+'_window_start'])},{int(r['random_'+task+'_window_end'])})；有效位置：{r['random_'+task+'_effective_positions']}。删除后：{r['random_'+task+'_'+val+'_without_R'+suffix]:.6f}；仅保留后：{r['random_'+task+'_'+val+'_only_R'+suffix]:.6f}；随机Comp={r['random_Comp_'+task]:.6f}，随机Suff={r['random_Suff_'+task]:.6f}。"]
            else:text+=['随机对照不可用：没有同等有效长度且遮挡位置不同的合法窗口。']
            text+=['']
    df.to_csv(out/targets[0],index=False,mode='x')
    with (out/targets[1]).open('x',encoding='utf-8') as f:json.dump(summary,f,ensure_ascii=False,indent=2,allow_nan=False)
    with (out/targets[2]).open('x',encoding='utf-8') as f:f.write('\n'.join(text))
    print(json.dumps({k:v for k,v in summary.items() if k not in ['random_examples','hashes_before','hashes_after']},ensure_ascii=False),flush=True)
    print('COMPLETE; STOPPED',flush=True)

if __name__=='__main__':main()
