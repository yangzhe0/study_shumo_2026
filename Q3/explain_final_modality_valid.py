"""Four forward passes per valid sample; frozen final predictor, no training."""
import os
os.environ['PYTHONDONTWRITEBYTECODE']='1'
from pathlib import Path
import json
import pickle
import numpy as np
import pandas as pd
import torch
import run_comparison as base
from torch.utils.data import DataLoader,TensorDataset
from sklearn.metrics import accuracy_score,f1_score,mean_absolute_error

def main():
    root=Path(__file__).resolve().parent
    out=root/'outputs_q3_final'
    cp=out/'m3_weighted_alpha075_seed42_final.pt'
    config_path=out/'model_config.json'
    norm_path=out/'preprocessing.npz'
    csv_path=out/'modality_ablation_valid.csv'
    summary_path=out/'modality_ablation_valid_summary.json'
    assert not csv_path.exists() and not summary_path.exists(), 'Refusing to overwrite prior results'
    hashes={str(p):base.digest(p) for p in [cp,config_path,norm_path]}
    manifest=json.loads(config_path.read_text())
    assert hashes[str(cp)]==manifest['checkpoint_original_sha256']
    assert hashes[str(norm_path)]==manifest['preprocessing']['sha256']
    ck=torch.load(cp,map_location='cpu',weights_only=True)
    cfg=ck['config']
    assert ck['model']=='M3' and ck['seed']==42 and cfg['class_weight_alpha']==0.75
    training_sources=json.loads((root/'outputs_alpha_search/search_config.json').read_text())
    assert base.digest(root/'run_comparison.py')==training_sources['source_hashes']['run_comparison.py']
    assert base.digest(cfg['data'])==manifest['data_sha256']
    # Pickle materializes its dictionary; only valid is selected/used. No test evaluation.
    with open(cfg['data'],'rb') as f: all_data=pickle.load(f)
    xs,lengths,y,c,ids,content=base.extract_split(all_data['valid'])
    del all_data
    assert len(ids)==728 and len(set(ids))==728
    with np.load(norm_path) as norm:
        for name,x in zip(base.MODALITIES,xs):
            zero=np.all(x==0,axis=-1)
            np.subtract(x,norm[name+'_mean'],out=x)
            np.divide(x,norm[name+'_std'],out=x)
            x[zero|~content]=0
            assert np.isfinite(x).all()
    zero_samples=[np.all(x==0,axis=(1,2)) for x in xs]
    dataset=TensorDataset(*[torch.from_numpy(x) for x in xs],torch.from_numpy(lengths))
    loader=DataLoader(dataset,batch_size=cfg['batch_size'],shuffle=False,num_workers=0)
    assert torch.cuda.is_available()
    torch.set_num_threads(cfg['threads'])
    base.seed_all(42)
    model=base.Candidate('M3',cfg).cuda()
    model.load_state_dict(ck['state_dict'])
    model.requires_grad_(False);model.eval()
    names=['Text','Audio','Vision'];classes=['Negative','Neutral','Positive']
    passes=['full','without_text','without_audio','without_vision']
    collected={p:dict(reg=[],prob=[]) for p in passes}
    forward_batches=0
    with torch.no_grad():
        for *batch,ln in loader:
            batch=[x.cuda() for x in batch]
            mask=torch.arange(batch[0].shape[1],device='cuda')[None,:]<ln.cuda()[:,None]
            for idx,pass_name in enumerate(passes):
                if idx==0: inputs=batch
                else:
                    inputs=list(batch)
                    inputs[idx-1]=batch[idx-1].clone()
                    inputs[idx-1][mask]=0
                    assert torch.equal(inputs[idx-1][~mask],batch[idx-1][~mask])
                    for j in range(3):
                        if j!=idx-1: assert inputs[j] is batch[j]
                # Entire M3 forward, including projections, GRUs, Experts and Router.
                logits,reg,_=model(inputs,ln)
                forward_batches+=1
                collected[pass_name]['reg'].append(reg.cpu().numpy())
                collected[pass_name]['prob'].append(logits.softmax(1).cpu().numpy())
    for values in collected.values():
        for key in values: values[key]=np.concatenate(values[key])
        assert np.isfinite(values['reg']).all() and np.isfinite(values['prob']).all()
    full=collected['full'];pred=full['prob'].argmax(1)
    old=pd.read_csv(Path(manifest['checkpoint_original_path']).parent/'valid_predictions.csv')
    assert old.id.tolist()==ids
    assert np.array_equal(old.pred_class.to_numpy(),pred)
    assert np.allclose(old.pred_strength,full['reg'],atol=1e-7,rtol=0)
    assert np.allclose(old[['p_negative','p_neutral','p_positive']],full['prob'],atol=1e-7,rtol=0)
    metrics=dict(accuracy=float(accuracy_score(c,pred)),macro_f1=float(f1_score(c,pred,average='macro')),
                 mae=float(mean_absolute_error(y,full['reg'])),pearson=float(np.corrcoef(y,full['reg'])[0,1]))
    for key,value in metrics.items(): assert np.isclose(value,manifest['valid_metrics'][key],atol=1e-7,rtol=0)
    row=np.arange(len(ids))
    # Use float64 for differences/normalization after the original float32 forward outputs.
    reg_effect=np.stack([np.abs(full['reg'].astype(float)-collected[p]['reg'].astype(float)) for p in passes[1:]],axis=1)
    cls_effect=np.stack([np.abs(full['prob'][row,pred].astype(float)-collected[p]['prob'][row,pred].astype(float)) for p in passes[1:]],axis=1)
    raw_sum=reg_effect.sum(1)
    norm_effect=reg_effect/(raw_sum[:,None]+1e-8)
    main=np.argmax(reg_effect,axis=1)
    ties=(reg_effect==reg_effect.max(1,keepdims=True)).sum(1)>1
    main_names=np.array(names)[main]
    result=dict(id=ids,true_class=c,true_class_name=np.array(classes)[c],true_reg=y,
                pred_class=pred,pred_class_name=np.array(classes)[pred],pred_reg=full['reg'],
                y_full=full['reg'],p_full_c_star=full['prob'][row,pred],main_modality=main_names,
                sum_C=raw_sum+1e-8,total_effect_reg=raw_sum,main_modality_tied=ties,
                negligible_total_effect=raw_sum<=1e-8)
    for j,name in enumerate(base.MODALITIES):
        result[name+'_effect_reg']=reg_effect[:,j]
        result[name+'_effect_norm']=norm_effect[:,j]
        result[name+'_effect_cls']=cls_effect[:,j]
        ab=collected['without_'+name]
        result['y_without_'+name]=ab['reg']
        result['p_without_'+name+'_c_star']=ab['prob'][row,pred]
        result[name+'_signed_change_reg']=full['reg'].astype(float)-ab['reg'].astype(float)
        result[name+'_signed_change_cls']=full['prob'][row,pred].astype(float)-ab['prob'][row,pred].astype(float)
        assert np.array_equal(full['reg'][zero_samples[j]],ab['reg'][zero_samples[j]])
        assert np.array_equal(full['prob'][zero_samples[j]],ab['prob'][zero_samples[j]])
    for p in passes:
        values=collected[p]
        result[p+'_pred_class']=values['prob'].argmax(1)
        for j,cls in enumerate(classes):result['p_'+p+'_'+cls.lower()]=values['prob'][:,j]
    unchanged=all(torch.equal(v.cpu(),ck['state_dict'][k]) for k,v in model.state_dict().items())
    assert unchanged
    assert all(base.digest(Path(p))==sha for p,sha in hashes.items())
    assert np.allclose(norm_effect.sum(1),raw_sum/(raw_sum+1e-8),atol=1e-14,rtol=0)
    selected=np.random.default_rng(42).choice(len(ids),5,replace=False)
    examples=[]
    for i in selected:
        e=dict(id=ids[i],true_class=classes[c[i]],true_reg=float(y[i]),predictions={},
               regression_effects=dict(zip(names,map(float,reg_effect[i]))),normalized_effects=dict(zip(names,map(float,norm_effect[i]))),
               classification_effects=dict(zip(names,map(float,cls_effect[i]))),main_modality=str(main_names[i]))
        for p in passes:
            values=collected[p]
            e['predictions'][p]=dict(pred_class=classes[values['prob'][i].argmax()],pred_reg=float(values['reg'][i]),probabilities=values['prob'][i].tolist())
        examples.append(e)
    summary=dict(model='M3',seed=42,class_weight_alpha=0.75,n_valid=len(ids),checkpoint_path=str(cp),
        hashes_before=hashes,hashes_after={p:base.digest(Path(p)) for p in hashes},
        inference_passes_per_sample=4,forward_batches=forward_batches,class_order=classes,full_valid_metrics=metrics,
        regression_definition='C_m=abs(y_full-y_without_m); normalized=C_m/(sum(C)+1e-8)',
        classification_definition='abs(p_full[c_star]-p_without_m[c_star]); c_star=argmax(p_full), fixed for all interventions',
        ablation_space='post-standardization model input; zero valid content positions only; padding and lengths unchanged',
        main_modality_definition='argmax of raw regression effects; never Router weights',
        tie_rule='exact ties use Text, Audio, Vision order; CSV explicitly marks ties',
        zero_effect_note='No renormalization override: when all effects zero, normalized effects stay zero',
        modalities={name:dict(mean_normalized_regression_effect=float(norm_effect[:,j].mean()),
             mean_absolute_regression_effect=float(reg_effect[:,j].mean()),main_count=int((main==j).sum()),main_fraction=float((main==j).mean()),
             mean_absolute_classification_effect=float(cls_effect[:,j].mean()),classification_flip_count=int((collected[passes[j+1]]['prob'].argmax(1)!=pred).sum()),
             originally_zero_samples=int(zero_samples[j].sum())) for j,name in enumerate(names)},
        checks=dict(n_valid_728=True,full_predictions_match_saved=True,model_parameters_unchanged=unchanged,
             frozen_files_hashes_unchanged=True,preprocessing_refitted=False,all_zero_modality_invariance=True,
             normalization_sum_min=float(norm_effect.sum(1).min()),normalization_sum_max=float(norm_effect.sum(1).max()),
             normalization_max_deviation_from_one=float(np.abs(norm_effect.sum(1)-1).max()),
             normalized_sum_approximately_one=bool(np.allclose(norm_effect.sum(1),1,atol=1e-6,rtol=0)),
             tied_main_count=int(ties.sum()),zero_total_count=int((raw_sum==0).sum()),negligible_total_count=int((raw_sum<=1e-8).sum()),
             test_evaluated=False,attachment4_accessed=False,training_performed=False,local_explanations_performed=False),
        random_example_seed=42,random_examples=examples)
    pd.DataFrame(result).to_csv(csv_path,index=False,mode='x')
    with summary_path.open('x',encoding='utf-8') as f:json.dump(summary,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(summary,ensure_ascii=False),flush=True)
    print('COMPLETE; STOPPED')

if __name__=='__main__':main()
