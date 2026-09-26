"""Q2 aligned inference preprocessing and CSV helpers; support module only."""
import csv, hashlib, json, os, pickle, shutil, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import numpy as np
import torch
from transformers import BertModel
from audit_attachment3_interface import numeric
from e_model.data.static_pickle import inspect_pickle
from input_contract import digest, labels, validated_text_bert
from run_baseline import Model, normalize, metrics

ROOT = Path(__file__).resolve().parents[1]
LABEL = ('Negative', 'Neutral', 'Positive')


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def load_attachment3(paths, expected):
    assert len(paths) == len(expected) == 30
    rows = []
    for path, record in zip(paths, expected):
        assert path.stem[-2:] == record['id'] and digest(path) == record['sha256']
        tree = inspect_pickle(path)
        item = tree.get('test', tree)
        assert set(item) == {'text_bert', 'audio', 'vision'}
        rows.append((path.stem, {k: numeric(path, item[k]) for k in item}))
    return [x[0] for x in rows], {
        k: np.concatenate([x[1][k] for x in rows], axis=0)
        for k in ['text_bert', 'audio', 'vision']
    }


@torch.inference_mode()
def encode(bert, raw, content, known_missing, device, batch_size):
    ids, attention, types, _ = validated_text_bert(raw, 'inference')
    result = np.empty((len(ids), 50, 768), dtype=np.float16)
    for start in range(0, len(ids), batch_size):
        sl = slice(start, min(start + batch_size, len(ids)))
        hidden = bert(input_ids=torch.as_tensor(ids[sl], device=device),
                      attention_mask=torch.as_tensor(attention[sl], device=device),
                      token_type_ids=torch.as_tensor(types[sl], device=device)).last_hidden_state.cpu().numpy()
        hidden[~content[sl] | known_missing[sl, :, 0]] = 0
        result[sl] = hidden.astype(np.float16)
    return result


def prepare(raw, stats, bert, device, bert_batch, attachment3=False):
    token = np.asarray(raw['text_bert'])
    ids, _, _, content = validated_text_bert(token, 'inference')
    av_raw = []
    for name, dim in [('audio', 74), ('vision', 35)]:
        x = np.asarray(raw[name], dtype=np.float32)
        assert x.shape == (len(ids), 50, dim) and np.isfinite(x).all()
        av_raw.append(x)
    unknown = np.stack([(ids == 100) & content,
                        np.all(av_raw[0] == 0, axis=-1) & content,
                        np.all(av_raw[1] == 0, axis=-1) & content], axis=-1)
    missing = np.zeros_like(unknown)
    if attachment3:
        common = unknown.all(-1)
        # A3 exposes aligned [UNK] + A/V zero sentinel. An extra vision zero stays unknown.
        assert np.array_equal(unknown[:, :, 0], unknown[:, :, 1])
        assert np.array_equal(unknown[:, :, 0], common)
        missing[:] = common[:, :, None]
    text = encode(bert, token, content, missing, device, bert_batch)
    av = []
    for i, name in enumerate(['audio', 'vision']):
        value = normalize(av_raw[i], stats[name + '_mean'], stats[name + '_std'])
        value[~content | missing[:, :, i + 1]] = 0
        av.append(value)
    unknown &= ~missing
    return text, av[0], av[1], content, missing, unknown


@torch.inference_mode()
def predict(models, prepared, device, batch_size):
    n = len(prepared[0]); probabilities=[]; strengths=[]; by_seed=[]
    for model in models:
        pp=[]; ss=[]
        for start in range(0, n, batch_size):
            sl=slice(start, min(start+batch_size,n))
            x=[torch.as_tensor(a[sl].astype(np.float32) if i < 3 else a[sl],device=device)
               for i,a in enumerate(prepared)]
            logit, strength, _ = model(*x)
            pp.append(logit.softmax(-1).cpu().numpy()); ss.append(strength.cpu().numpy())
        p=np.concatenate(pp); s=np.concatenate(ss)
        probabilities.append(p); strengths.append(s); by_seed.append((p,s))
    return np.mean(probabilities,axis=0),np.mean(strengths,axis=0),by_seed


def csv_predictions(path, ids, p, s, truth=None):
    assert len(ids)==len(set(ids))==len(p)==len(s)
    columns=['id','pred_polarity','pred_intensity','prob_negative','prob_neutral','prob_positive']
    if truth is not None:columns+=['true_polarity','true_intensity']
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader()
        for i,name in enumerate(ids):
            row={'id':name,'pred_polarity':LABEL[int(p[i].argmax())],
                 'pred_intensity':float(s[i]),'prob_negative':float(p[i,0]),
                 'prob_neutral':float(p[i,1]),'prob_positive':float(p[i,2])}
            if truth is not None:
                row['true_polarity']=LABEL[int(truth[0][i])]
                row['true_intensity']=float(truth[1][i])
            w.writerow(row)
