"""Add exact modality Shapley and conditional IG to the frozen Q3 pipeline.

Imports the original Candidate/normalization logic; never trains or overwrites.
Classification Shapley uses fixed Full class probability; IG uses its logit.
50-point Gauss-Legendre integration over [0,1]; IG_pos=mean(abs(IG),feature).
Primary modality and old occlusion windows remain the original LOMO choices.
"""
import os
os.environ['PYTHONDONTWRITEBYTECODE']='1'
from pathlib import Path
import argparse,json,pickle,math,hashlib
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
import run_comparison as base
from runtime.compat import configure
configure()
from read_valid_only import read_valid

NAMES=['Text','Audio','Vision'];SHORT=['T','A','V'];EPS=1e-8
EXPECTED='4a89a9b28feedf73bb382eb2de8461761f5892ee011cf16c993feb4e45a6d24e'
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def rank(x):return np.argsort(-np.asarray(x),kind='stable').tolist()
def windows(length):return [(s,s+5,list(range(max(1,s),min(length+1,s+5)))) for s in range(46) if max(1,s)<min(length+1,s+5)]
def overlap(a,b):
    a,b=set(a),set(b);return len(a&b),len(a&b)/len(a|b)

def baseline(x,kind):
    if kind!='standardized_zero':raise ValueError('Only standardized_zero audited in this run; train mean must be explicitly added and audited separately')
    return torch.zeros_like(x)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='outputs_q3_final/attribution_crosscheck');ap.add_argument('--baseline',default='standardized_zero',choices=['standardized_zero']);ap.add_argument('--n-steps',type=int,default=50);ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    root=Path(__file__).resolve().parents[1];final=root/'outputs_q3_final';out=root/args.output
    assert not out.exists(),'Refusing to overwrite any earlier run'
    cp=final/'m3_weighted_alpha075_seed42_final.pt';meta=json.loads((final/'model_config.json').read_text())
    protected=[p for p in final.rglob('*') if p.is_file()]+[root/n for n in ['run_comparison.py','local_evidence_final_valid.py','faithfulness_final_valid.py','infer_attachment4_final.py']]
    before={str(p):base.digest(p) for p in protected}
    assert before[str(cp)]==EXPECTED==meta['checkpoint_original_sha256']
    assert before[str(root/'run_comparison.py')]=='170192759ace604368a41d1bb8edda563173113dceae024ab5cd0a39a2315056'
    ck=torch.load(cp,map_location='cpu',weights_only=True);cfg=ck['config']
    assert ck['model']=='M3' and ck['seed']==42 and cfg['class_weight_alpha']==.75
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    base.seed_all(42);torch.set_num_threads(4)
    model=base.Candidate('M3',cfg).to(device);model.load_state_dict(ck['state_dict']);model.requires_grad_(False);model.eval()
    out.mkdir(parents=True)
    saved_valid=pd.read_csv(final/'modality_ablation_valid.csv');old_local=pd.read_csv(final/'local_evidence_valid.csv')
    from runtime.support import aligned_data
    s,read_audit=read_valid(aligned_data());xs,ln,ys,cs,ids,content=base.extract_split(s)
    assert ids==saved_valid.id.tolist()==old_local.id.tolist()
    assert np.array_equal(cs,saved_valid.true_class) and np.allclose(ys,saved_valid.true_reg,atol=1e-7)
    data_a4=json.loads((final/'attachment4_final/attachment4_results.json').read_text())['results']
    records=[]
    for r in data_a4:
        p=root/'data/attachment4/aligned_50'/(str(r['id'])+'.pkl');records.append(pickle.load(p.open('rb')))
    bs=np.stack([r['text_bert'] for r in records]);a4len=bs[:,1].sum(1).astype(int)-2
    a4content=np.arange(48)[None,:]<a4len[:,None]
    a4xs=[np.stack([r[m] for r in records])[:,1:49].astype(np.float32) for m in base.MODALITIES]
    for x in a4xs:x[~a4content]=0
    sets={'valid':(xs,ln,ids,content),'attachment4':(a4xs,a4len,[str(r['id']) for r in records],a4content)}
    with np.load(final/'preprocessing.npz') as norm:
        for xx,lengths,_,mask in sets.values():
            for name,x in zip(base.MODALITIES,xx):
                z=np.all(x==0,axis=-1);np.subtract(x,norm[name+'_mean'],out=x);np.divide(x,norm[name+'_std'],out=x);x[z|~mask]=0
    audits={};all_results={}
    # Analytic Shapley sanity checks on additive and pure 3-way games.
    def exact(game):
        phi=np.zeros((len(game),3))
        for m in range(3):
            for subset in range(8):
                if subset&(1<<m):continue
                size=subset.bit_count();w=math.factorial(size)*math.factorial(2-size)/6
                phi[:,m]+=w*(game[:,subset|(1<<m)]-game[:,subset])
        return phi
    additive=np.array([[2+sum([1,-2,3][m] for m in range(3) if subset&(1<<m)) for subset in range(8)]])
    assert np.allclose(exact(additive),[[1,-2,3]])
    pure=np.zeros((1,8));pure[0,7]=3;assert np.allclose(exact(pure),[[1,1,1]])
    nodes,weights=np.polynomial.legendre.leggauss(args.n_steps);nodes=(nodes+1)/2;weights=weights/2
    for split,(xx,lengths,splitids,mask) in sets.items():
        indices=[i for i in range(len(splitids)) if not args.smoke or (split=='attachment4' and splitids[i] in ['16','13','14']) or (split=='valid' and i==0)]
        xx=[x[indices] for x in xx];lengths=lengths[indices];splitids=[splitids[i] for i in indices]
        tensors=[torch.from_numpy(x).to(device) for x in xx];lens=torch.tensor(lengths,dtype=torch.long)
        n=len(splitids);subreg=np.zeros((n,8));subprob=np.zeros((n,8,3));sublogit=np.zeros((n,8,3))
        for subset in range(8):
            with torch.no_grad():
                for lo in range(0,n,32):
                    batch=[x[lo:lo+32] if subset&(1<<m) else baseline(x[lo:lo+32],args.baseline) for m,x in enumerate(tensors)]
                    logits,y,_=model(batch,lens[lo:lo+32]);subreg[lo:lo+32,subset]=y.cpu().numpy();subprob[lo:lo+32,subset]=logits.softmax(1).cpu().numpy();sublogit[lo:lo+32,subset]=logits.cpu().numpy()
        pred=subprob[:,7].argmax(1);targetprob=subprob[np.arange(n)[:,None],np.arange(8)[None,:],pred[:,None]]
        phir=exact(subreg);phic=exact(targetprob)
        assert np.max(abs(phir.sum(1)-(subreg[:,7]-subreg[:,0])))<1e-10
        assert np.max(abs(phic.sum(1)-(targetprob[:,7]-targetprob[:,0])))<1e-10
        # Harsanyi interaction dividends support interaction discussion without
        # mislabelling signed Shapley values as separate interaction scores.
        dividends=subreg.copy()
        for subset in range(1,8):
            proper=[t for t in range(subset) if t&subset==t]
            dividends[:,subset]=subreg[:,subset]-dividends[:,proper].sum(1)
        output=[];position_records=[];window_records=[];coalitions=[]
        for i,sid in enumerate(splitids):
            old=saved_valid.iloc[indices[i]].to_dict() if split=='valid' else data_a4[indices[i]]
            local=old_local.iloc[indices[i]].to_dict() if split=='valid' else old
            refy=old['pred_reg'] if split=='valid' else old['pred_strength'];refclass=int(old['pred_class']) if split=='valid' else ['Negative','Neutral','Positive'].index(old['pred_class'])
            assert abs(subreg[i,7]-refy)<2e-6 and pred[i]==refclass
            effects=np.array([abs(subreg[i,7]-subreg[i,7^(1<<m)]) for m in range(3)])
            refeffects=np.array([old[m.lower()+('_effect_reg' if split=='valid' else '_effect')] for m in NAMES])
            assert np.allclose(effects,refeffects,atol=2e-6,rtol=0)
            primary=NAMES.index(old['main_modality']);assert effects.argmax()==primary
            order_a=rank(refeffects);order_s=rank(abs(phir[i]));corr=spearmanr(refeffects,abs(phir[i])).statistic
            r={'id':sid,'pred_class':NAMES[0] if False else ['Negative','Neutral','Positive'][pred[i]],'pred_strength':float(refy),'existing_ablation_main_modality':old['main_modality'],'shapley_main_modality':NAMES[order_s[0]],'main_agreement':order_a[0]==order_s[0],'top2_order_agreement':order_a[:2]==order_s[:2],'top2_set_agreement':set(order_a[:2])==set(order_s[:2]),'spearman':float(corr) if np.isfinite(corr) else None,'shapley_tied':bool((abs(phir[i])==max(abs(phir[i]))).sum()>1),'shapley_zero_total':bool(abs(phir[i]).sum()<=EPS),'f_reg_empty':subreg[i,0],'f_reg_full':subreg[i,7],'f_cls_empty':targetprob[i,0],'f_cls_full':targetprob[i,7],'reg_efficiency_residual':float(phir[i].sum()-subreg[i,7]+subreg[i,0]),'cls_efficiency_residual':float(phic[i].sum()-targetprob[i,7]+targetprob[i,0])}
            for m,short in enumerate(SHORT):
                r.update({f'phi_reg_{short}':phir[i,m],f'abs_phi_reg_{short}':abs(phir[i,m]),f'shapley_share_{short}':abs(phir[i,m])/(abs(phir[i]).sum()+EPS),f'phi_cls_{short}':phic[i,m],f'existing_ablation_{short}':refeffects[m]})
            for code,label in [(3,'TA'),(5,'TV'),(6,'AV'),(7,'TAV')]:r['interaction_dividend_reg_'+label]=dividends[i,code]
            for subset in range(8):coalitions.append({'id':sid,'subset_mask':subset,'subset':''.join(SHORT[m] for m in range(3) if subset&(1<<m)) or '{}','reg':subreg[i,subset],'fixed_class':int(pred[i]),'fixed_class_probability':targetprob[i,subset],'fixed_class_logit':sublogit[i,subset,pred[i]]})
            real=[t[i:i+1] for t in tensors];delta=real[primary];length=int(lengths[i]);ww=windows(length)
            attrs={t:torch.zeros_like(delta) for t in ['reg','cls']}
            # cuDNN RNN backward is unavailable in eval; disable only its backend,
            # leave model.eval(), dropout, weights and all input lengths unchanged.
            with torch.backends.cudnn.flags(enabled=False):
                for lo in range(0,args.n_steps,10):
                    aa=torch.as_tensor(nodes[lo:lo+10],dtype=delta.dtype,device=device)[:,None,None]
                    weight=torch.as_tensor(weights[lo:lo+10],dtype=delta.dtype,device=device)[:,None,None]
                    z=(aa*delta).detach().requires_grad_(True);batch=[x.expand(len(aa),-1,-1) for x in real];batch[primary]=z
                    logits,y,_=model(batch,lens[i:i+1].repeat(len(aa)))
                    gr=torch.autograd.grad(y.sum(),z,retain_graph=True)[0]
                    gc=torch.autograd.grad(logits[:,pred[i]].sum(),z)[0]
                    attrs['reg']+=(gr*weight).sum(0,keepdim=True);attrs['cls']+=(gc*weight).sum(0,keepdim=True)
                with torch.no_grad():
                    logits_full,y_full,_=model(real,lens[i:i+1]);bb=list(real);bb[primary]=baseline(delta,args.baseline);logits_base,y_base,_=model(bb,lens[i:i+1])
                    assert abs(y_full.item()-subreg[i,7])<2e-6
            for task in ['reg','cls']:
                attr=delta*attrs[task];assert torch.isfinite(attr).all()
                pos=attr.abs().mean(-1).detach().cpu().numpy()[0,:length] # mean abs features, internal ranking only
                signed=attr.sum(-1).detach().cpu().numpy()[0,:length]
                scores=[float(pos[np.array(p)-1].mean()) for _,_,p in ww];best=int(np.argmax(scores));start,end,positions=ww[best]
                os_,oe=int(local[f'best_{task}_window_start']),int(local[f'best_{task}_window_end'])
                op=list(range(max(1,os_),min(length+1,oe)));inter,iou=overlap(positions,op);ni,nomiou=overlap(range(start,end),range(os_,oe))
                targetdiff=(y_full-y_base).item() if task=='reg' else (logits_full[0,pred[i]]-logits_base[0,pred[i]]).item()
                residual=float(attr.sum().item()-targetdiff)
                r.update({f'ig_{task}_key_window':f'[{start},{end})',f'ig_{task}_positions':positions,f'occlusion_{task}_key_window':f'[{os_},{oe})',f'{task}_exact_match':start==os_ and end==oe,f'{task}_effective_exact_match':positions==op,f'{task}_overlap_length':inter,f'{task}_window_iou':iou,f'{task}_nominal_overlap_length':ni,f'{task}_nominal_iou':nomiou,f'ig_{task}_signed_sum':float(attr.sum()),f'ig_{task}_endpoint_difference':targetdiff,f'ig_{task}_completeness_residual':residual,f'ig_{task}_convergence_ok':abs(residual)<=1e-3+0.01*abs(targetdiff)})
                for j,v in enumerate(pos):position_records.append({'id':sid,'main_modality':NAMES[primary],'target':task,'position':j+1,'ig_mean_abs':float(v),'ig_signed_sum':float(signed[j])})
                for (ws,we,p),score in zip(ww,scores):window_records.append({'id':sid,'target':task,'start':ws,'end':we,'effective_positions':p,'ig_score':score})
            r['ig_key_window']=r['ig_reg_key_window'];r['occlusion_key_window']=r['occlusion_reg_key_window'];r['window_iou']=r['reg_window_iou'];output.append(r)
            if (i+1)%25==0 or i==n-1:print(f'{split} {i+1}/{n}',flush=True)
        frame=pd.DataFrame(output);frame.to_csv(out/f'{split}_attribution.csv',index=False)
        pd.DataFrame(position_records).to_csv(out/f'{split}_ig_positions.csv',index=False)
        pd.DataFrame(window_records).to_csv(out/f'{split}_ig_windows.csv',index=False)
        pd.DataFrame(coalitions).to_csv(out/f'{split}_coalitions.csv',index=False)
        frame[~frame.main_agreement].to_csv(out/f'{split}_modality_disagreements.csv',index=False)
        def summary(g):
            return {'n':len(g),'main_agreement':float(g.main_agreement.mean()),'top2_order_agreement':float(g.top2_order_agreement.mean()),'top2_set_agreement':float(g.top2_set_agreement.mean()),'mean_spearman':float(g.spearman.mean()) if g.spearman.notna().any() else None,**{t:{'mean_iou':float(g[t+'_window_iou'].mean()),'median_iou':float(g[t+'_window_iou'].median()),'iou_ge_05':float((g[t+'_window_iou']>=.5).mean()),'exact_match':float(g[t+'_exact_match'].mean()),'convergence_flagged':int((~g['ig_'+t+'_convergence_ok']).sum()),'max_abs_completeness_residual':float(g['ig_'+t+'_completeness_residual'].abs().max())} for t in ['reg','cls']}}
        audits[split]={'overall':summary(frame),'by_existing_main':{m:summary(g) for m,g in frame.groupby('existing_ablation_main_modality')}}
        all_results[split]=output
    if not args.smoke:
        from runtime.support import tokenize_existing
        token_map=tokenize_existing(final)
        rawcsv=pd.read_csv(final/'attachment4_final/attachment4_results.csv',dtype=str,keep_default_na=False)
        enrich=pd.DataFrame(all_results['attachment4']);enrich=enrich.drop(columns=['pred_class','pred_strength'])
        enriched=rawcsv.merge(enrich,on='id',how='left',validate='one_to_one')
        for m in SHORT:enriched['shapley_phi_'+m]=enriched['phi_reg_'+m]
        posdf=pd.read_csv(out/'attachment4_ig_positions.csv',dtype={'id':str})
        enriched['ig_top_tokens']='';enriched['occlusion_text_span']=''
        for i,r in enriched.iterrows():
            if r['main_modality']!='Text' or r['alignment_status']!='reliable':continue
            enc=token_map[r['id']]
            rec=records[i];assert np.array_equal(enc['ids'],rec['text_bert'][0])
            pp=posdf[(posdf.id==r['id'])&(posdf.target=='reg')].sort_values(['ig_mean_abs','position'],ascending=[False,True]);k=max(1,math.ceil(len(pp)*.2));items=[]
            for p in pp.head(k).itertuples():
                a,b=enc['offsets'][p.position];items.append({'position':p.position,'token':enc['tokens'][p.position],'text':r['raw_text'][a:b],'char_start':a,'char_end':b,'score':p.ig_mean_abs})
            enriched.at[i,'ig_top_tokens']=json.dumps(items,ensure_ascii=False);enriched.at[i,'occlusion_text_span']=r['reg_key_text_fragment']
        for col in rawcsv.columns:assert enriched[col].astype(str).tolist()==rawcsv[col].astype(str).tolist(),col
        enriched.to_csv(out/'attachment4_results_enhanced.csv',index=False)
    after={str(p):base.digest(p) for p in protected};assert before==after
    assert all(torch.equal(v.cpu(),ck['state_dict'][k]) for k,v in model.state_dict().items())
    audit={'checkpoint':str(cp),'checkpoint_sha256':EXPECTED,'baseline':args.baseline,'subsets':8,'n_steps':args.n_steps,'integration':'50-node Gauss-Legendre quadrature on [0,1]','aggregation':'mean(abs(IG), feature)','classification_shapley_target':'Full class probability','classification_ig_target':'Full class logit; compared to existing probability occlusion, targets differ','window_metric':'primary IoU on effective content position sets; nominal interval metrics also saved','reader':read_audit,'model_eval':True,'parameter_gradients':False,'training':False,'old_files_hashes_unchanged':before==after,'protected_files':before,'summary':audits,'smoke':args.smoke,'unresolved_ids':['05','13','14']}
    save(out/'audit.json',audit);print(json.dumps(audits,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
