"""Inspect blind CTC word anchors in fixed local crops using existing weights."""
from pathlib import Path
import sys,json
sys.dont_write_bytecode=True
import numpy as np
import torch,torchaudio
from transformers import Wav2Vec2Processor,Wav2Vec2ForCTC
from runtime import media_map as m
root=Path(__file__).resolve().parent

def blind_words(signal,processor,model):
    with torch.inference_mode():
        logits=model(**processor(signal,sampling_rate=16000,return_tensors='pt')).logits
        lp=logits.log_softmax(-1);ids=lp.argmax(-1)[0]
        scores=lp[0].exp().gather(1,ids[:,None])[:,0]
        spans=torchaudio.functional.merge_tokens(ids,scores,blank=processor.tokenizer.pad_token_id)
    stride=receptive=1
    for k,s in zip(model.config.conv_kernel,model.config.conv_stride):receptive+=(k-1)*stride;stride*=s
    def ts(i):return min(len(signal)/16000,max(0.,(int(i)*stride+(receptive-stride)/2)/16000))
    words=[];parts=[]
    def flush():
        if not parts:return
        text=''.join(processor.tokenizer.convert_ids_to_tokens(int(s.token)) for s in parts)
        words.append(dict(word=text,normalized=text.replace("'",''),start=ts(parts[0].start),end=ts(parts[-1].end),score=float(np.mean([float(s.score) for s in parts]))))
        parts.clear()
    for s in spans:
        if processor.tokenizer.convert_ids_to_tokens(int(s.token))=='|':flush()
        else:parts.append(s)
    flush()
    return words

def main():
    m.load_q1(root);torch.set_num_threads(4);torch.manual_seed(42)
    processor=Wav2Vec2Processor.from_pretrained(root.parent/'weights/wav2vec2',local_files_only=True)
    model=Wav2Vec2ForCTC.from_pretrained(root.parent/'weights/wav2vec2',local_files_only=True).eval()
    execution=m.read(root/'runs/full_02/execution.json');media=root.parent/execution['media_root']
    audio,pts,timeline=m.decode_media(media/'13.mp4')
    crops=m.read(root/'runs/local_01/13.json')['rechecks']['cls']['local']['crops']
    result=[]
    for crop in crops:
        plan=crop['plan'];raw=audio[plan['start_sample']:plan['stop_sample']]
        for pad in [0.,.5,1.]:
            signal=np.pad(raw,(round(pad*16000),round(pad*16000))) if pad else raw
            words=blind_words(signal,processor,model)
            for w in words:w['start']+=plan['start']-pad;w['end']+=plan['start']-pad
            result.append(dict(plan=plan,padding=pad,words=words))
    m.save(root/'runs/acoustic_probe_13.json',result)
    print(json.dumps(result))
if __name__=='__main__':main()
