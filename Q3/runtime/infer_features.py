"""Frozen Attachment 4 inference. Never opens Attachment 2, trains, or fits preprocessing."""
import os
os.environ['PYTHONDONTWRITEBYTECODE']='1'
from pathlib import Path
import json,pickle
import numpy as np
import pandas as pd
import torch
import run_comparison as base
from runtime.compat import configure
configure()

ROOT=Path(__file__).resolve().parents[1]
FINAL=ROOT/'outputs_q3_final'
OUT=FINAL/'attachment4_final'
DATA=ROOT/'data/attachment4/aligned_50'
NAMES=['Text','Audio','Vision']; CLASSES=['Negative','Neutral','Positive']
EXPECTED='4a89a9b28feedf73bb382eb2de8461761f5892ee011cf16c993feb4e45a6d24e'

def save(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def main():
    OUT.mkdir(exist_ok=True)
    assert not (OUT/'inference_results.json').exists(), 'Do not overwrite completed inference'
    paths=[FINAL/'m3_weighted_alpha075_seed42_final.pt',FINAL/'preprocessing.npz',FINAL/'model_config.json',ROOT/'run_comparison.py',ROOT/'local_evidence_final_valid.py',ROOT/'faithfulness_final_valid.py']
    hashes={str(p):base.digest(p) for p in paths}
    meta=json.loads(paths[2].read_text())
    assert hashes[str(paths[0])]==EXPECTED==meta['checkpoint_original_sha256']
    assert hashes[str(paths[1])]==meta['preprocessing']['sha256']
    sources=json.loads((ROOT/'outputs_alpha_search/search_config.json').read_text())['source_hashes']
    assert hashes[str(paths[3])]==sources['run_comparison.py']
    ck=torch.load(paths[0],map_location='cpu',weights_only=True); cfg=ck['config']
    assert ck['model']=='M3' and ck['seed']==42 and cfg['class_weight_alpha']==.75
    files=sorted(DATA.glob('*.pkl')); records=[]
    assert len(files)==20
    for path in files:
        with path.open('rb') as f:s=pickle.load(f)
        assert isinstance(s,dict) and str(s['id'])==path.stem
        # Raw videos are not inputs to feature-space inference or intervention.
        records.append(s)
    ids=[str(s['id']) for s in records]; n=len(ids)
    assert len(set(ids))==n
    b=np.stack([s['text_bert'] for s in records])
    assert b.shape==(n,3,50) and np.isin(b[:,1],[0,1]).all()
    mask=b[:,1].astype(bool)
    assert not np.any(np.diff(mask.astype(int),axis=1)>0)
    lengths=mask.sum(1).astype(np.int64)-2
    assert np.all(lengths>=1) and np.all(lengths<=48)
    assert np.all(b[:,0,0]==101) and np.all(b[np.arange(n),0,lengths+1]==102)
    content=np.arange(48)[None,:]<lengths[:,None]
    xs=[]; zero_content=[]; raw_zero=[]
    for name,dim in zip(base.MODALITIES,base.DIMS):
        raw=np.stack([s[name] for s in records])
        assert raw.shape==(n,50,dim) and np.isfinite(raw).all()
        raw_zero.append(np.all(raw==0,axis=(1,2)))
        x=raw[:,1:49,:].astype(np.float32,copy=True);x[~content]=0
        zero_content.append(np.all(x==0,axis=(1,2)));xs.append(x)
    with np.load(paths[1]) as norm:
        for name,x in zip(base.MODALITIES,xs):
            zero=np.all(x==0,axis=-1)
            np.subtract(x,norm[name+'_mean'],out=x)
            np.divide(x,norm[name+'_std'],out=x)
            x[zero|~content]=0
            assert np.isfinite(x).all()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(cfg['threads']);base.seed_all(42)
    model=base.Candidate('M3',cfg).to(device);model.load_state_dict(ck['state_dict'])
    model.requires_grad_(False);model.eval()
    tensors=[torch.from_numpy(x).to(device) for x in xs];ln=torch.from_numpy(lengths)
    def forward(batch,lens):
        with torch.inference_mode():
            logits,reg,_=model(batch,lens)
            return reg.cpu().numpy().astype(float),logits.softmax(1).cpu().numpy().astype(float)
    passes={}
    for m in [-1,0,1,2]:
        batch=[t.clone() for t in tensors]
        if m>=0:batch[m][torch.from_numpy(content).to(device)]=0
        passes[m]=forward(batch,ln)
    full_y,full_p=passes[-1];pred=full_p.argmax(1);pstar=full_p[np.arange(n),pred]
    reg_effect=np.stack([abs(full_y-passes[m][0]) for m in range(3)],axis=1)
    cls_effect=np.stack([abs(pstar-passes[m][1][np.arange(n),pred]) for m in range(3)],axis=1)
    norm_effect=reg_effect/(reg_effect.sum(1,keepdims=True)+1e-8)
    primary=reg_effect.argmax(1)
    for m in range(3):
        assert np.array_equal(full_y[zero_content[m]],passes[m][0][zero_content[m]])
        assert np.array_equal(full_p[zero_content[m]],passes[m][1][zero_content[m]])
    rows=[]
    for i,s in enumerate(records):
        r={'id':ids[i],'raw_text':str(s['raw_text']),'feature_file':str(files[i]),'video_file':str(DATA/'videos'/(ids[i]+'.mp4')),
           'pred_class':CLASSES[pred[i]],'pred_class_index':int(pred[i]),'pred_strength':float(full_y[i]),
           'p_negative':float(full_p[i,0]),'p_neutral':float(full_p[i,1]),'p_positive':float(full_p[i,2]),
           'p_full_c_star':float(pstar[i]),'main_modality':NAMES[primary[i]],'effective_length':int(lengths[i]),
           'main_modality_tied':bool((reg_effect[i]==reg_effect[i].max()).sum()>1),'total_effect_reg':float(reg_effect[i].sum()),
           'negligible_total_effect':bool(reg_effect[i].sum()<=1e-8),'main_modality_all_zero':bool(zero_content[primary[i]][i]),
           'class_reg_sign_conflict':bool((pred[i]==0 and full_y[i]>0) or (pred[i]==2 and full_y[i]<0)),
           'has_ground_truth':False}
        for m,name in enumerate(base.MODALITIES):
            r.update({name+'_effect':float(reg_effect[i,m]),name+'_effect_norm':float(norm_effect[i,m]),name+'_effect_cls':float(cls_effect[i,m]),
                      'y_without_'+name:float(passes[m][0][i]),'p_without_'+name+'_c_star':float(passes[m][1][i,pred[i]]),
                      name+'_all_zero_raw':bool(raw_zero[m][i]),name+'_all_zero_content':bool(zero_content[m][i])})
        rows.append(r)
    valid50=(np.arange(50)[None,:]>=1)&(np.arange(50)[None,:]<=lengths[:,None])
    assert np.array_equal(valid50[:,1:49],content)
    windows=[];tasks=[]
    for i in range(n):
        for start in range(46):
            effective=np.flatnonzero(valid50[i,start:start+5])+start
            w={'id':ids[i],'sample_index':i,'window_start':start,'window_end':start+5,'effective_positions':effective.tolist(),
               'effective_count':len(effective),'valid_window':bool(len(effective))}
            windows.append(w)
            if len(effective):tasks.append((len(windows)-1,i,int(effective[0])-1,int(effective[-1])))
            else:w.update(y_masked=float(full_y[i]),p_masked_c_star=float(pstar[i]),masked_pred_class=int(pred[i]),local_reg_effect=0.,local_cls_effect=0.)
    for bstart in range(0,len(tasks),32):
        chunk=tasks[bstart:bstart+32];ix=torch.tensor([t[1] for t in chunk],device=device)
        batch=[x.index_select(0,ix) for x in tensors]
        for j,(_,i,lo,hi) in enumerate(chunk):
            assert 0<=lo<hi<=lengths[i]
            batch[primary[i]][j,lo:hi]=0
        rr,pp=forward(batch,ln[ix.cpu()])
        for j,(widx,i,lo,hi) in enumerate(chunk):
            windows[widx].update(y_masked=float(rr[j]),p_masked_c_star=float(pp[j,pred[i]]),masked_pred_class=int(pp[j].argmax()),local_reg_effect=float(abs(full_y[i]-rr[j])),local_cls_effect=float(abs(pstar[i]-pp[j,pred[i]])))
    for i,r in enumerate(rows):
        eligible=[w for w in windows[i*46:(i+1)*46] if w['valid_window']]
        for task in ['reg','cls']:
            best=max(eligible,key=lambda w:w['local_'+task+'_effect'])
            r.update({f'best_{task}_window_start':best['window_start'],f'best_{task}_window_end':best['window_end'],
                      f'best_{task}_effective_positions':best['effective_positions'],f'best_{task}_effect':best['local_'+task+'_effect'],
                      f'best_{task}_exact_tie_count':sum(w['local_'+task+'_effect']==best['local_'+task+'_effect'] for w in eligible),
                      f'best_{task}_masked_pred_strength':best['y_masked'],f'best_{task}_masked_pred_class':CLASSES[best['masked_pred_class']]})
        r.update(key_window_target='regression',key_window_start=r['best_reg_window_start'],key_window_end=r['best_reg_window_end'],
                 key_window=f"[{r['best_reg_window_start']},{r['best_reg_window_end']})",key_effective_positions=r['best_reg_effective_positions'])
    # Frozen conditional Comp/Suff and matched random controls; same plan as valid.
    rng=np.random.default_rng(42);plans=[]
    for i,r in enumerate(rows):
        unique={}
        for start in range(46):
            effective=tuple(range(max(1,start),min(int(lengths[i])+1,start+5)))
            if effective and effective not in unique:unique[effective]=(start,start+5)
        keys={t:tuple(r[f'best_{t}_effective_positions']) for t in ['reg','cls']}
        alternatives={t:[k for k in unique if len(k)==len(keys[t]) and k!=keys[t]] for t in keys}
        common=[k for k in alternatives['reg'] if k in alternatives['cls']]
        if common:
            chosen=common[int(rng.integers(len(common)))];randoms={'reg':chosen,'cls':chosen}
        else:randoms={t:(a[int(rng.integers(len(a)))] if a else None) for t,a in alternatives.items()}
        plans.append({'keys':keys,'randoms':randoms,'windows':unique})
    for task in ['reg','cls']:
        for random in [False,True]:
            prefix='random_' if random else ''
            indices=[i for i,p in enumerate(plans) if p['randoms' if random else 'keys'][task] is not None]
            for i,r in enumerate(rows):
                if random:
                    key=plans[i]['randoms'][task]
                    r[f'random_{task}_effective_positions']=list(key) if key is not None else None
                    r[f'random_{task}_available']=key is not None
            for keep in [False,True]:
                for i in range(n):rows[i][prefix+('Suff_' if keep else 'Comp_')+task]=None
                for start in range(0,len(indices),32):
                    idx=indices[start:start+32];ix=torch.tensor(idx,device=device);batch=[x.index_select(0,ix) for x in tensors]
                    for j,i in enumerate(idx):
                        key=plans[i]['randoms' if random else 'keys'][task]
                        positions=torch.tensor([p-1 for p in key],device=device);original=batch[primary[i]][j].clone()
                        if keep:
                            batch[primary[i]][j,:int(lengths[i])]=0
                            batch[primary[i]][j,positions]=original[positions]
                        else:batch[primary[i]][j,positions]=0
                        for m in range(3):
                            if m!=primary[i]:assert torch.equal(batch[m][j],tensors[m][i])
                        assert torch.equal(batch[primary[i]][j,int(lengths[i]):],original[int(lengths[i]):])
                    rr,pp=forward(batch,ln[ix.cpu()])
                    for j,i in enumerate(idx):
                        value=abs(full_y[i]-rr[j]) if task=='reg' else abs(pstar[i]-pp[j,pred[i]])
                        rows[i][prefix+('Suff_' if keep else 'Comp_')+task]=float(value)
    for r in rows:
        assert abs(r['Comp_reg']-r['best_reg_effect'])<=1e-6
        assert abs(r['Comp_cls']-r['best_cls_effect'])<=1e-6
    assert all(torch.equal(v.cpu(),ck['state_dict'][k]) for k,v in model.state_dict().items())
    after={str(p):base.digest(p) for p in paths};assert hashes==after
    assert np.allclose(norm_effect.sum(1),reg_effect.sum(1)/(reg_effect.sum(1)+1e-8),atol=1e-14,rtol=0)
    def csvframe(items):
        return pd.DataFrame([{k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list,tuple)) else v for k,v in r.items()} for r in items])
    csvframe(rows).to_csv(OUT/'attachment4_predictions_feature_evidence.csv',index=False,encoding='utf-8-sig',mode='x')
    csvframe(windows).to_csv(OUT/'attachment4_windows.csv',index=False,encoding='utf-8-sig',mode='x')
    save(OUT/'inference_results.json',{'results':rows,'token_metadata':[{'id':ids[i],'text_bert':b[i].tolist()} for i in range(n)]})
    audit={'n':n,'model':'M3','alpha':.75,'seed':42,'window_size':5,'stride':1,'window_indexing':'original aligned50 zero-based half-open; exclude CLS/SEP/PAD; model index = source index-1',
           'class_counts':{c:sum(r['pred_class']==c for r in rows) for c in CLASSES},'main_modality_counts':{m:sum(r['main_modality']==m for r in rows) for m in NAMES},
           'main_modality_rule':'argmax abs(y_full-y_without_m); ties Text/Audio/Vision order; Router recomputed in every complete forward',
           'effect_norm_rule':'C_m/(sum(C)+1e-8)','window_tie_rule':'earliest nominal start','faithfulness_rule':'conditional on two other modalities remaining complete; reg/cls separate; random seed42/equal effective length/distinct effective mask',
           'training':False,'preprocessing_refit':False,'attachment2_read':False,'test_read':False,'model_parameters_unchanged':True,'hashes_before':hashes,'hashes_after':after,
           'feature_hashes':{p.name:base.digest(p) for p in files},'script_sha256':base.digest(Path(__file__)),'labels_used':False,'class_reg_sign_conflict_count':sum(r['class_reg_sign_conflict'] for r in rows)}
    save(OUT/'inference_audit.json',audit)
    print(json.dumps(audit,ensure_ascii=False),flush=True)
    print('INFERENCE_COMPLETE',flush=True)

if __name__=='__main__':main()
