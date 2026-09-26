"""Attachment 1 only: frozen BERT sensitivity to explicitly scoped text edits."""
from pathlib import Path
import argparse, csv, hashlib, json, re, sys
import numpy as np
import torch
import transformers
from transformers import AutoTokenizer, AutoModel

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reproduced_text'
from platform_tools import model_dir

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')

def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def note_spans(raw):
    return [(m.start(),m.end()) for m in re.finditer(r'\[President Ronald Reagan:\]',raw)]

def clean(raw, variant):
    chars=list(raw); mapping=list(range(len(raw))); edits=[]
    if variant!='A':
        for a,b in reversed(note_spans(raw)):
            edits.append(dict(kind='identity_note',start=a,end=b,text=raw[a:b]))
            del chars[a:b]; del mapping[a:b]
    if variant=='C':
        for pattern in [r'^\s*["“”]\s+',r'\s+["“”]\s*$']:
            while (m:=re.search(pattern,''.join(chars))):
                pos=next(i for i in range(m.start(),m.end()) if chars[i] in '"“”')
                a=mapping[pos]; edits.append(dict(kind='detached_boundary_quote',start=a,end=a+1,text=raw[a]))
                del chars[pos]; del mapping[pos]
    if edits:
        kept=[]; maps=[]
        for c,p in zip(chars,mapping):
            if c.isspace():
                if kept and kept[-1]!=' ': kept.append(' '); maps.append(p)
            else: kept.append(c); maps.append(p)
        if kept and kept[-1]==' ': kept.pop(); maps.pop()
        chars,mapping=kept,maps
    return dict(text=''.join(chars),char_to_raw=mapping,edits=sorted(edits,key=lambda x:x['start']))

def lexical_keys(raw, record, encoded):
    keys={}; notes=note_spans(raw)
    for j,((a,b),tid) in enumerate(zip(encoded['offset_mapping'],encoded['input_ids'])):
        if a==b or not any(c.isalnum() for c in record['text'][a:b]): continue
        original=record['char_to_raw'][a:b]; lo,hi=min(original),max(original)+1
        if any(lo<y and hi>x for x,y in notes): continue
        key=(lo,hi,int(tid)); assert key not in keys; keys[key]=j
    return keys

def cosine(a,b):
    a=np.asarray(a,dtype=np.float64); b=np.asarray(b,dtype=np.float64)
    return np.sum(a*b,axis=-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1))

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--root',type=Path,default=ROOT)
    args=parser.parse_args(); root=args.root.resolve(); OUT.mkdir(parents=True,exist_ok=True)
    source=root/'data/inventory_100.csv'; modeldir=model_dir('bert')
    # Read only sample identifiers and text; labels are not model inputs or outcomes here.
    samples=[{k:r[k] for k in ['sample_id','video_id','text']} for r in csv.DictReader(source.open(encoding='utf-8-sig'))]
    assert len(samples)==100 and len({r['sample_id'] for r in samples})==100
    tokenizer=AutoTokenizer.from_pretrained(modeldir,local_files_only=True,use_fast=True)
    torch.set_num_threads(4); torch.manual_seed(20260925)
    model=AutoModel.from_pretrained(modeldir,local_files_only=True,attn_implementation='eager').eval()
    records=[]; texts=[]
    for s in samples:
        variants={v:clean(s['text'],v) for v in 'ABC'}
        records.append(dict(sample_id=s['sample_id'],raw_text=s['text'],variants=variants))
        texts.extend(r['text'] for r in variants.values())
    texts=list(dict.fromkeys(texts)); encs={t:tokenizer(t,return_offsets_mapping=True,truncation=False) for t in texts}
    assert max(len(e['input_ids']) for e in encs.values())<=512
    states={}
    with torch.inference_mode():
        for start in range(0,len(texts),8):
            batch=texts[start:start+8]
            inputs=tokenizer(batch,padding=True,return_tensors='pt',truncation=False)
            hidden=model(**inputs).last_hidden_state.cpu().numpy()
            for t,h in zip(batch,hidden): states[t]=h[:len(encs[t]['input_ids'])].copy()
    rows=[]; tokenrows=[]; vectors={}
    for idx,record in enumerate(records):
        raw=record['raw_text']; base=record['variants']['A']; akeys=lexical_keys(raw,base,encs[raw]); keys=list(akeys)
        avec=states[raw][[akeys[k] for k in keys]]
        for v,r in record['variants'].items():
            e=encs[r['text']]; bkeys=lexical_keys(raw,r,e); assert set(keys)==set(bkeys)
            bvec=states[r['text']][[bkeys[k] for k in keys]]
            sims=cosine(avec,bvec); relative=float(np.linalg.norm(bvec.astype('float64')-avec)/np.linalg.norm(avec.astype('float64')))
            row=dict(sample_id=record['sample_id'],variant=v,changed=r['text']!=raw,
                     tokens=len(e['input_ids']),removed_tokens=len(encs[raw]['input_ids'])-len(e['input_ids']),
                     common_tokens=len(keys),mapped_tokens=len(bkeys),mean_token_cosine=float(sims.mean()),
                     min_token_cosine=float(sims.min()),relative_l2=relative,
                     cls_cosine=float(cosine(states[raw][0],states[r['text']][0])))
            rows.append(row); vectors[f's{idx}_{v}']=bvec
            for k,c in zip(keys,sims):
                tokenrows.append(dict(sample_id=record['sample_id'],variant=v,raw_start=k[0],raw_end=k[1],
                                      token_id=k[2],text=raw[k[0]:k[1]],cosine=float(c)))
    metrics=[]
    for v in 'ABC':
        selected=[r for r in rows if r['variant']==v]; affected=[r for r in selected if r['changed']]
        metrics.append(dict(variant=v,samples=100,changed_samples=len(affected),changed_percent=len(affected),
                            total_tokens=sum(r['tokens'] for r in selected),removed_tokens=sum(r['removed_tokens'] for r in selected),
                            mapped_tokens=sum(r['mapped_tokens'] for r in selected),common_tokens=sum(r['common_tokens'] for r in selected),
                            mapping_percent=100.0,
                            affected_mean_cosine=float(np.mean([r['mean_token_cosine'] for r in affected])) if affected else '',
                            affected_mean_relative_l2=float(np.mean([r['relative_l2'] for r in affected])) if affected else ''))
    protocol=dict(scope='attachment_1_only',sample_count=100,input_path=source.relative_to(root).as_posix(),input_sha256=sha(source),
                  model='bert-base-uncased',model_files_sha256={p.name:sha(p) for p in modeldir.iterdir() if p.is_file()},
                  variants={'A':'原文','B':'仅去[President Ronald Reagan:]身份注释','C':'B并去首尾空白分隔的独立双引号'},
                  encoder='frozen eval; last hidden layer; 768 dimensions; attention mask; no truncation',
                  maximum_tokens_including_special=max(len(e['input_ids']) for e in encs.values()),
                  comparison='Pair common alphanumeric WordPieces by original character span and token ID, excluding identity spans and pure punctuation. Average token cosines within each sample. Relative L2 is Frobenius norm of change divided by norm of raw common-token matrix.',
                  labels_used=False,prediction_model_trained=False,time_alignment_rerun=False,
                  software={'python':sys.version,'torch':torch.__version__,'transformers':transformers.__version__,'numpy':np.__version__})
    write_json(OUT/'protocol.json',protocol); write_json(OUT/'text_variants_and_mapping.json',records)
    write_csv(OUT/'representation_changes.csv',rows); write_csv(OUT/'token_cosines.csv',tokenrows); write_csv(OUT/'metrics.csv',metrics)
    write_json(OUT/'summary.json',dict(scope='attachment_1_only',n=100,metrics=metrics,changed_ids=[r['sample_id'] for r in rows if r['variant']=='C' and r['changed']]))
    np.savez_compressed(OUT/'common_token_vectors.npz',**vectors)
    print(json.dumps(metrics,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
