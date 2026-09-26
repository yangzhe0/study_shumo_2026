"""Frozen M3 valid-only sliding occlusion, original aligned_50 coordinates."""
import os
os.environ['PYTHONDONTWRITEBYTECODE']='1'
from pathlib import Path
import json,pickle
import numpy as np
import pandas as pd
import torch
import run_comparison as base

def main():
    root=Path(__file__).resolve().parent; out=root/'outputs_q3_final'
    files={n:out/n for n in ['m3_weighted_alpha075_seed42_final.pt','preprocessing.npz','model_config.json','modality_ablation_valid.csv']}
    before={n:base.digest(p) for n,p in files.items()}
    targets=['local_evidence_valid.csv','local_evidence_windows_valid.csv','local_evidence_valid_summary.json','local_evidence_valid_examples.md']
    assert all(not (out/n).exists() for n in targets),'Refusing overwrite'
    meta=json.loads(files['model_config.json'].read_text())
    assert before['m3_weighted_alpha075_seed42_final.pt']==meta['checkpoint_original_sha256']
    assert before['preprocessing.npz']==meta['preprocessing']['sha256']
    ck=torch.load(files['m3_weighted_alpha075_seed42_final.pt'],map_location='cpu',weights_only=True)
    cfg=ck['config']; assert ck['model']=='M3' and ck['seed']==42 and cfg['class_weight_alpha']==.75
    sources=json.loads((root/'outputs_alpha_search/search_config.json').read_text())
    assert base.digest(root/'run_comparison.py')==sources['source_hashes']['run_comparison.py']
    assert base.digest(cfg['data'])==meta['data_sha256']
    with open(cfg['data'],'rb') as f:data=pickle.load(f)
    s=data['valid']
    original_zero={m:np.all(np.asarray(s[m])==0,axis=(1,2)) for m in base.MODALITIES}
    xs,lengths,y,c,ids,content=base.extract_split(s)
    del data,s
    assert len(ids)==728
    source=pd.read_csv(files['modality_ablation_valid.csv'])
    assert source.id.tolist()==ids
    assert np.array_equal(source.true_class,c) and np.allclose(source.true_reg,y,atol=1e-7)
    names=['Text','Audio','Vision']; classes=['Negative','Neutral','Positive']
    assert source.main_modality.isin(names).all()
    primary=np.array([names.index(m) for m in source.main_modality])
    zero_content=[np.all(x==0,axis=(1,2)) for x in xs]
    with np.load(files['preprocessing.npz']) as norm:
        for m,x in zip(base.MODALITIES,xs):
            zero=np.all(x==0,axis=-1)
            np.subtract(x,norm[m+'_mean'],out=x);np.divide(x,norm[m+'_std'],out=x)
            x[zero|~content]=0
            assert np.isfinite(x).all()
    assert torch.cuda.is_available()
    torch.set_num_threads(cfg['threads']);base.seed_all(42)
    model=base.Candidate('M3',cfg).cuda();model.load_state_dict(ck['state_dict'])
    model.requires_grad_(False);model.eval()
    tensors=[torch.from_numpy(x).cuda() for x in xs]
    ln=torch.from_numpy(lengths)
    full_y=[];full_p=[]
    with torch.no_grad():
        for b in range(0,len(ids),32):
            logits,reg,_=model([x[b:b+32] for x in tensors],ln[b:b+32])
            full_y.extend(reg.cpu().numpy());full_p.extend(logits.softmax(1).cpu().numpy())
    full_y=np.array(full_y,dtype=float);full_p=np.array(full_p,dtype=float);pred=full_p.argmax(1)
    assert np.array_equal(source.pred_class,pred)
    assert np.allclose(source.pred_reg,full_y,atol=1e-7,rtol=0)
    assert np.allclose(source[['p_full_negative','p_full_neutral','p_full_positive']],full_p,atol=1e-7,rtol=0)
    # Original positions 1..length are content; processed index = original index - 1.
    valid50=(np.arange(50)[None,:]>=1)&(np.arange(50)[None,:]<=lengths[:,None])
    assert np.array_equal(valid50[:,1:49],content)
    tasks=[];window_rows=[]
    for i in range(len(ids)):
        for start in range(46):
            effective=np.flatnonzero(valid50[i,start:start+5])+start
            r=dict(id=ids[i],sample_index=i,main_modality=names[primary[i]],window_start=start,window_end=start+5,
                   valid_window=bool(len(effective)),effective_positions=json.dumps(effective.tolist()),effective_count=len(effective),
                   y_full=full_y[i],p_full_c_star=full_p[i,pred[i]])
            window_rows.append(r)
            if len(effective):tasks.append((len(window_rows)-1,i,int(effective[0])-1,int(effective[-1])))
            else:r.update(y_masked=full_y[i],p_masked_c_star=full_p[i,pred[i]],masked_pred_class=int(pred[i]),
                          local_reg_effect=0.,local_cls_effect=0.,inference_run=False)
    print('WINDOW_PLAN '+json.dumps(dict(samples=728,nominal_windows=728*46,valid_windows=len(tasks))),flush=True)
    with torch.no_grad():
        for b in range(0,len(tasks),32):
            chunk=tasks[b:b+32];indices=torch.tensor([t[1] for t in chunk],device='cuda')
            batch=[x.index_select(0,indices) for x in tensors]
            for j,(_,i,lo,hi) in enumerate(chunk):
                assert 0<=lo<hi<=lengths[i]
                batch[primary[i]][j,lo:hi]=0
            logits,reg,_=model(batch,ln[indices.cpu()])
            pp=logits.softmax(1).cpu().numpy().astype(float);rr=reg.cpu().numpy().astype(float)
            for j,(row_index,i,lo,hi) in enumerate(chunk):
                r=window_rows[row_index]
                r.update(y_masked=float(rr[j]),p_masked_c_star=float(pp[j,pred[i]]),masked_pred_class=int(pp[j].argmax()),
                         local_reg_effect=abs(full_y[i]-rr[j]),local_cls_effect=abs(full_p[i,pred[i]]-pp[j,pred[i]]),inference_run=True)
            if b%3200==0:print(f'WINDOW_PROGRESS {min(b+32,len(tasks))}/{len(tasks)}',flush=True)
    results=[]
    for i in range(len(ids)):
        windows=window_rows[i*46:(i+1)*46];eligible=[r for r in windows if r['valid_window']]
        # Exact ties resolved by earliest nominal start. Padding-only windows are excluded.
        best_reg=max(eligible,key=lambda r:r['local_reg_effect'])
        best_cls=max(eligible,key=lambda r:r['local_cls_effect'])
        ir=[None]*50;ic=[None]*50;coverage=[0]*50
        for t in np.flatnonzero(valid50[i]):
            cover=[r for r in eligible if r['window_start']<=t<r['window_end']]
            coverage[t]=len(cover)
            ir[t]=float(np.mean([r['local_reg_effect'] for r in cover]))
            ic[t]=float(np.mean([r['local_cls_effect'] for r in cover]))
        r=dict(id=ids[i],true_class=int(c[i]),true_reg=float(y[i]),pred_class=int(pred[i]),pred_class_name=classes[pred[i]],pred_reg=full_y[i],
               main_modality=names[primary[i]],effective_length=int(lengths[i]),valid_content_positions=json.dumps(np.flatnonzero(valid50[i]).tolist()),
               position_importance_reg=json.dumps(ir),position_importance_cls=json.dumps(ic),position_window_coverage=json.dumps(coverage),
               main_modality_all_zero=bool(zero_content[primary[i]][i]),
               any_modality_all_zero=bool(any(z[i] for z in zero_content)))
        for j,m in enumerate(base.MODALITIES):
            r[m+'_all_zero_raw']=bool(original_zero[m][i]);r[m+'_all_zero_content']=bool(zero_content[j][i])
        for target,best in [('reg',best_reg),('cls',best_cls)]:
            effective=json.loads(best['effective_positions'])
            assert effective and all(valid50[i,t] for t in effective)
            r.update({f'best_{target}_window_start':best['window_start'],f'best_{target}_window_end':best['window_end'],
                      f'best_{target}_effect':best['local_'+target+'_effect'],f'best_{target}_effective_positions':best['effective_positions'],
                      f'best_{target}_effective_start':effective[0],f'best_{target}_effective_end':effective[-1]+1,
                      f'best_{target}_masked_pred_reg':best['y_masked'],f'best_{target}_masked_pred_class':best['masked_pred_class'],
                      f'best_{target}_p_full_c_star':best['p_full_c_star'],f'best_{target}_p_masked_c_star':best['p_masked_c_star'],
                      f'best_{target}_exact_tie_count':int(sum(w['local_'+target+'_effect']==best['local_'+target+'_effect'] for w in eligible))})
        results.append(r)
    assert all(torch.equal(v.cpu(),ck['state_dict'][k]) for k,v in model.state_dict().items())
    after={n:base.digest(p) for n,p in files.items()};assert before==after
    selected=np.random.default_rng(42).choice(728,10,replace=False)
    examples=[results[i] for i in selected]
    summary=dict(model_checkpoint=str(files['m3_weighted_alpha075_seed42_final.pt']),n_valid=728,window_size=5,stride=1,
        indexing='original aligned_50 zero-based, half-open [start,end); effective positions exclude CLS/SEP/padding; processed index = original index - 1',
        window_count=728*46,evaluated_valid_windows=len(tasks),padding_or_special_only_windows=728*46-len(tasks),
        position_importance='mean effect of all valid windows covering each effective content position; non-content positions null',
        tie_rule='earliest nominal window start among exact maximum effects',
        original_all_zero_raw_counts={m:int(original_zero[m].sum()) for m in base.MODALITIES},
        all_zero_content_counts={m:int(zero_content[j].sum()) for j,m in enumerate(base.MODALITIES)},
        main_modality_all_zero_count=sum(r['main_modality_all_zero'] for r in results),
        main_modality_counts={n:int((primary==j).sum()) for j,n in enumerate(names)},
        mean_best_reg_effect=float(np.mean([r['best_reg_effect'] for r in results])),mean_best_cls_effect=float(np.mean([r['best_cls_effect'] for r in results])),
        hashes_before=before,hashes_after=after,random_seed=42,random_examples=examples,
        checks=dict(n_valid_728=True,full_matches_saved=True,weights_unchanged=True,standardization_refitted=False,
                    test_read=False,attachment4_read=False,training_run=False,padding_selected_as_evidence=False,
                    router_used_as_evidence=False,comprehensiveness_run=False,sufficiency_run=False))
    pd.DataFrame(results).to_csv(out/targets[0],index=False,mode='x')
    pd.DataFrame(window_rows).to_csv(out/targets[1],index=False,mode='x')
    with (out/targets[2]).open('x',encoding='utf-8') as f:json.dump(summary,f,ensure_ascii=False,indent=2,allow_nan=False)
    text=['# 最终M3：valid局部窗口遮挡的随机10例','',
          '窗口为原始aligned_50的零基、左闭右开区间；实际遮挡仅含有效内容位置，排除CLS/SEP/padding。位置不是秒数，也不是已映射的原始词或关键帧。',
          '“最重要”指本样本主要模态的候选窗口中，对相应预测造成的绝对变化最大。分类与回归各自排序，未合成总分。随机种子42。','']
    for r in examples:
        text += [f"## {r['id']}",'',f"主要模态：{r['main_modality']}；完整预测：{r['pred_class_name']}，回归值{r['pred_reg']:.6f}。",
          f"回归最佳窗口：[{r['best_reg_window_start']},{r['best_reg_window_end']})；实际有效位置{r['best_reg_effective_positions']}。遮挡前{r['pred_reg']:.6f} → 遮挡后{r['best_reg_masked_pred_reg']:.6f}；绝对变化{r['best_reg_effect']:.6f}。",
          f"分类最佳窗口：[{r['best_cls_window_start']},{r['best_cls_window_end']})；实际有效位置{r['best_cls_effective_positions']}。固定Full预测类别{r['pred_class_name']}的概率：{r['best_cls_p_full_c_star']:.6f} → {r['best_cls_p_masked_c_star']:.6f}；绝对变化{r['best_cls_effect']:.6f}。",
          f"原本存在全零模态：{r['any_modality_all_zero']}；主要模态全零：{r['main_modality_all_zero']}。",'']
    with (out/targets[3]).open('x',encoding='utf-8') as f:f.write('\n'.join(text))
    print(json.dumps({k:v for k,v in summary.items() if k not in ['random_examples','hashes_before','hashes_after']},ensure_ascii=False),flush=True)
    for r in examples:print('EXAMPLE '+json.dumps({k:v for k,v in r.items() if not k.startswith('position_')},ensure_ascii=False),flush=True)
    print('COMPLETE; STOPPED',flush=True)

if __name__=='__main__':main()
