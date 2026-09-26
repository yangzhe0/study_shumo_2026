"""Q2 input, masking, and training support functions for the frozen local model."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse, hashlib, json, pickle, random, shutil, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import BertModel
import input_contract as base

P=Path(__file__).resolve().parents[1]

def write(p,x):
    q=p.with_suffix(p.suffix+'.tmp'); q.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n'); q.replace(p)

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def spans(content,cfg):
    masks=[]; details=[]
    for pos in cfg['positions']:
        for frac in cfg['lengths']:
            mask=np.zeros_like(content); starts=[]; widths=[]
            for i,row in enumerate(content):
                active=np.flatnonzero(row); length=max(1,int(np.ceil(len(active)*frac)))
                offset={'start':0,'middle':(len(active)-length)//2,'end':len(active)-length}[pos]
                take=active[offset:offset+length]; mask[i,take]=True; starts.append(int(take[0])); widths.append(length)
            masks.append(mask); details.append({'position':pos,'fraction':frac,'start':starts,'width':widths})
    return np.stack(masks),details

def token_view(raw,mask):
    ids,att,typ,_=base.validated_text_bert(raw,'token_view')
    ids=ids.copy(); ids[mask]=100
    return ids,att.copy(),typ.copy()

def normalize(raw,mean,std):
    return np.clip((raw-mean)/std,-8,8).astype(np.float32)

class Model(nn.Module):
    """Independent visible-position pooling; no reconstruction or learned gate."""
    def __init__(self,variant):
        super().__init__(); self.variant=variant
        self.proj=nn.ModuleList([nn.Sequential(nn.LayerNorm(d),nn.Linear(d,64),nn.GELU()) for d in [768,74,35]])
        self.head=nn.Sequential(nn.LayerNorm(198),nn.Linear(198,64),nn.GELU(),nn.Dropout(.3))
        self.cls=nn.Linear(64,3); self.reg=nn.Linear(64,1)
    def forward(self,text,audio,vision,content,missing,unknown):
        pooled=[]; coverage=[]; zero_rates=[]
        for k,x in enumerate([text,audio,vision]):
            visible=content & ~missing[:,:,k]
            h=self.proj[k](x)*visible.unsqueeze(-1)
            count=visible.sum(1).clamp_min(1)
            pooled.append(h.sum(1)/count.unsqueeze(-1))
            coverage.append(visible.sum(1)/content.sum(1).clamp_min(1))
            zero_rates.append((unknown[:,:,k]&visible).sum(1)/count)
        z=torch.cat(pooled+[torch.stack(coverage,-1),torch.stack(zero_rates,-1)],-1)
        h=self.head(z)
        return self.cls(h),3*self.reg(h).squeeze(-1).tanh(),None

def metrics(y,r,p,s):
    pred=p.argmax(-1); cm=np.bincount(y*3+pred,minlength=9).reshape(3,3)
    recall=np.diag(cm)/np.maximum(cm.sum(1),1)
    f1=2*np.diag(cm)/np.maximum(cm.sum(0)+cm.sum(1),1)
    return {'accuracy':float(np.mean(pred==y)),'macro_f1':float(f1.mean()),'mae':float(np.abs(r-s).mean()),
            'pearson':float(np.corrcoef(r,s)[0,1]) if np.std(s)>0 and np.std(r)>0 else None,
            'class_recall':recall.tolist(),'class_support':cm.sum(1).tolist(),'confusion_matrix':cm.tolist(),'n':len(y)}

def make_scenarios(cfg):
    return [{'name':'clean','modalities':'','view':0,'position':'clean','fraction':0}]+[
        {'name':f'{mods}_{pos}_{frac:g}','modalities':mods,'view':1+i*len(cfg['lengths'])+j,'position':pos,'fraction':frac}
        for mods in cfg['modality_sets'] for i,pos in enumerate(cfg['positions']) for j,frac in enumerate(cfg['lengths'])]

class Inputs:
    def __init__(self,batch,split,stats,out,cfg,bert):
        self.ids,self.y,self.r=base.labels(batch,split)
        _,att,_,self.content=base.validated_text_bert(batch['text_bert'],split)
        self.masks,details=spans(self.content,cfg)
        write(out/f'{split}_spans.json',details)
        self.av=[]; unknown=[]
        for name in ['audio','vision']:
            raw=np.asarray(batch[name],dtype=np.float32)
            assert np.isfinite(raw).all()
            unknown.append(np.all(raw==0,-1)&self.content)
            mean,std=stats[name]; value=normalize(raw,mean,std)
            value[~self.content]=0; self.av.append(value)
        tids=np.asarray(batch['text_bert'])[:,0,:]
        self.unknown=np.stack([(tids==100)&self.content,*unknown],-1)
        np.savez_compressed(out/f'{split}_states.npz',sample_ids=np.array(self.ids),padding=att==0,
                            content=self.content,special=(att!=0)&~self.content,unknown=self.unknown,artificial_spans=self.masks,
                            labels=self.y,strength=self.r)
        shape=(10,len(self.ids),50,768)
        file=out/f'{split}_bert_views.npy'
        if cfg.get('cache_from'):
            previous=Path(cfg['cache_from']); meta=json.loads((previous/f'{split}_cache.json').read_text())
            assert meta['complete'] and meta['shape']==list(shape)
            assert base.digest(previous/file.name)==meta['sha256']
            os.link(previous/file.name,file)
            self.text=np.load(file,mmap_mode='r'); self.cfg=cfg
            write(out/f'{split}_cache.json',meta|{'reused_from':str(previous)})
            print('REUSED VERIFIED CACHE',split,flush=True); return
        self.text=np.lib.format.open_memmap(file,mode='w+',dtype=np.float16,shape=shape)
        for view in range(10):
            mask=np.zeros_like(self.content) if view==0 else self.masks[view-1]
            ids,attention,types=token_view(batch['text_bert'],mask)
            for start in range(0,len(ids),cfg['bert_batch']):
                sl=slice(start,start+cfg['bert_batch'])
                with torch.inference_mode():
                    h=bert(input_ids=torch.tensor(ids[sl],device=cfg['device']),attention_mask=torch.tensor(attention[sl],device=cfg['device']),
                           token_type_ids=torch.tensor(types[sl],device=cfg['device'])).last_hidden_state.cpu().numpy()
                h[~self.content[sl]|mask[sl]]=0
                self.text[view,sl]=h.astype(np.float16)
            self.text.flush(); print('CACHE',split,view+1,'/10',flush=True)
        write(out/f'{split}_cache.json',{'sha256':base.digest(file),'shape':shape,'dtype':'float16','complete':True})
        self.cfg=cfg
    def get(self,idx,scenario_indices,scenarios):
        # Build from masks after token encoding. Unknown under an artificial gap is not exposed.
        n=len(idx); missing=np.zeros((n,50,3),bool); views=np.zeros(n,np.int64)
        for j,sindex in enumerate(scenario_indices):
            sc=scenarios[int(sindex)]
            if sc['view']:
                for k,m in enumerate('TAV'):
                    if m in sc['modalities']: missing[j,:,k]=self.masks[sc['view']-1,idx[j]]
                if 'T' in sc['modalities']:views[j]=sc['view']
        text=np.asarray(self.text[views,idx],dtype=np.float32)
        av=[x[idx].copy() for x in self.av]
        for k in range(2):av[k][missing[:,:,k+1]]=0
        unknown=self.unknown[idx]&~missing
        return [torch.as_tensor(x,device=self.cfg['device']) for x in [text,*av,self.content[idx],missing,unknown]]

@torch.inference_mode()
def evaluate(model,data,scenarios,cfg):
    model.eval(); rows=[]; probs=[]; strengths=[]; gates=[]
    for si,sc in enumerate(scenarios):
        pp=[]; ss=[]; loss=0.; gw=np.zeros(3); gn=0; entropy=0.; extreme=0
        for start in range(0,len(data.y),cfg['eval_batch']):
            idx=np.arange(start,min(start+cfg['eval_batch'],len(data.y)))
            x=data.get(idx,np.full(len(idx),si),scenarios)
            logit,r,w=model(*x); y=torch.tensor(data.y[idx],device=cfg['device']); target=torch.tensor(data.r[idx],device=cfg['device'])
            loss+=float(F.cross_entropy(logit,y,reduction='sum')+F.smooth_l1_loss(r,target,reduction='sum')*cfg['regression_weight'])
            pp.append(logit.softmax(-1).cpu().numpy()); ss.append(r.cpu().numpy())
            if w is not None:
                gw+=(w*x[3].unsqueeze(-1)).sum((0,1)).cpu().numpy(); gn+=int(x[3].sum())
                entropy+=float((-(w*w.clamp_min(1e-9).log()).sum(-1)*x[3]).sum()); extreme+=int(((w.max(-1).values>.95)&x[3]).sum())
        p=np.concatenate(pp); r=np.concatenate(ss); row=metrics(data.y,data.r,p,r)
        row.update(scenario=sc['name'],objective=loss/len(data.y)); rows.append(row); probs.append(p); strengths.append(r)
        if gn:gates.append({'mean_weights':(gw/gn).tolist(),'entropy':entropy/gn,'fraction_max_over_095':extreme/gn})
    selection=.5*rows[0]['objective']+.5*np.mean([r['objective'] for r in rows[1:]])
    return float(selection),rows,np.stack(probs),np.stack(strengths),gates

def train(out,train,valid,scenarios,cfg):
    results={}
    for seed in cfg['seeds']:
        rng=np.random.default_rng(seed); orders=[]; schedules=[]
        for epoch in range(cfg['epochs']):
            orders.append(rng.permutation(len(train.y)))
            s=rng.integers(1,len(scenarios),len(train.y)); s[rng.random(len(s))<cfg['clean_probability']]=0; schedules.append(s)
        np.savez_compressed(out/f'schedule_{seed}.npz',orders=np.stack(orders),scenarios=np.stack(schedules))
        for variant in cfg['variants']:
            run=out/f'{variant}_{seed}'; run.mkdir(); seed_all(seed); model=Model(variant).to(cfg['device'])
            torch.save(model.state_dict(),run/'initial.pt')
            opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
            history=[]; best=float('inf'); chosen=0
            for epoch in range(cfg['epochs']):
                seed_all(seed*100+epoch); model.train(); total=0.
                order=orders[epoch]
                for start in range(0,len(order),cfg['batch']):
                    idx=order[start:start+cfg['batch']]; x=train.get(idx,np.zeros(len(idx),dtype=np.int64) if variant=='clean' else schedules[epoch][idx],scenarios)
                    logits,r,_=model(*x); y=torch.tensor(train.y[idx],device=cfg['device']); target=torch.tensor(train.r[idx],device=cfg['device'])
                    loss=F.cross_entropy(logits,y)+F.smooth_l1_loss(r,target)*cfg['regression_weight']
                    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); total+=float(loss.detach())*len(idx)
                selection,rows,p,r,gates=evaluate(model,valid,scenarios,cfg)
                history.append({'epoch':epoch+1,'train_objective':total/len(order),'selection':selection,'scenarios':rows,'gate_mean':gates})
                write(run/'history.json',history)
                np.savez_compressed(run/f'valid_epoch_{epoch+1:02}.npz',probabilities=p,strength=r)
                checkpoint={'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch+1,'variant':variant,'seed':seed}
                torch.save(checkpoint,run/'last.pt')
                if selection<best:
                    best=selection; chosen=epoch; torch.save(checkpoint,run/'best.pt')
                write(out/'status.json',{'stage':'training','run':run.name,'epoch':epoch+1,'updated_utc':datetime.now(timezone.utc).isoformat()})
                print('EPOCH',run.name,epoch+1,'clean',round(rows[0]['accuracy'],4),'missing',round(np.mean([x['accuracy'] for x in rows[1:]]),4),'selection',round(selection,5),flush=True)
            model.load_state_dict(torch.load(run/'best.pt',weights_only=True)['model'])
            _,rows,p,r,_=evaluate(model,valid,scenarios,cfg)
            saved=np.load(run/f'valid_epoch_{chosen+1:02}.npz')
            assert np.array_equal(p,saved['probabilities']) and np.array_equal(r,saved['strength'])
            result={'selected_epoch':chosen+1,'selection':best,'scenarios':rows,'checkpoint_replay_exact':True,
                    'trainable_parameters':sum(x.numel() for x in model.parameters())}
            write(run/'result.json',result); results[run.name]=result; write(out/'results.json',results)
    return results

def selftest(cfg):
    assert normalize(np.zeros((2,3),np.float32),np.ones(3,np.float64),np.ones(3,np.float64)).dtype==np.float32
    content=np.zeros((2,50),bool);content[0,1:11]=1;content[1,1:3]=1
    masks,details=spans(content,cfg); assert not (masks&~content).any()
    raw=np.zeros((2,3,50),np.int64);raw[:,0,0]=101
    for i,n in enumerate([12,4]):raw[i,1,:n]=1;raw[i,0,1:n-1]=17;raw[i,0,n-1]=102
    ids,att,typ=token_view(raw,masks[0]); assert np.all(ids[masks[0]]==100); assert np.array_equal(att,raw[:,1]); assert np.all(raw[:,0][masks[0]]==17)
    models=[]
    for variant in cfg['variants']:seed_all(2026);models.append(Model(variant))
    for key,value in models[0].state_dict().items():assert all(torch.equal(value,m.state_dict()[key]) for m in models[1:])
    x=[torch.randn(2,50,d) for d in [768,74,35]]+[torch.tensor(content),torch.zeros(2,50,3,dtype=torch.bool),torch.zeros(2,50,3,dtype=torch.bool)]
    for m in models:
        m.eval(); a=m(*x); z=[v.clone() for v in x]
        for k in range(3):z[k][~x[3]]=10000
        b=m(*z);assert torch.equal(a[0],b[0]) and torch.equal(a[1],b[1]); assert torch.isfinite(a[0]).all()
    # Arbitrary values in hidden positions must not affect any output.
    hidden=[v.clone() for v in x]; hidden[4][:,2:4,:]=True
    changed=[v.clone() for v in hidden]
    for k in range(3):changed[k][:,2:4]=9999
    for m in models:
        a=m(*hidden); b=m(*changed); assert torch.equal(a[0],b[0]) and torch.equal(a[1],b[1])
        hidden_all=[v.clone() for v in hidden];hidden_all[4][:]=True
        assert all(torch.isfinite(v).all() for v in m(*hidden_all)[:2])
    return {'missing_value_invariance':True,'all_missing_finite':True,'mask_contiguous_content_only':True,'tokens_masked_before_encoding':True,'padding_invariance':True,'shared_initialization':True,'normalization_float32':True}
