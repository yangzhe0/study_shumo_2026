"""Inspect valid metadata and validate 20 text mappings; no M3 inference/training."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
from pathlib import Path
import json,pickle,hashlib
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer,AutoModel

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    root=Path('/home/yz/数学建模比赛/Q3');out=root/'outputs_q3_final'
    tokdir=Path('/home/yz/数学建模比赛/yz/.cache/bert-base-uncased')
    outputs=['evidence_mapping_audit.md','evidence_mapping_audit.json','text_mapping_examples_valid.json']
    assert all(not (out/n).exists() for n in outputs)
    protected=[out/n for n in ['m3_weighted_alpha075_seed42_final.pt','model_config.json','preprocessing.npz','local_evidence_valid.csv','evidence_faithfulness_valid.csv']]
    before={str(p):sha(p) for p in protected}
    data_path=Path('/home/yz/数学建模比赛/题目/E题数据/附件2-数据集特征文件/aligned_50.pkl')
    with data_path.open('rb') as f:data=pickle.load(f)
    s=data['valid'];del data
    fields={k:dict(type=type(v).__name__,shape=list(np.asarray(v).shape),dtype=str(np.asarray(v).dtype)) for k,v in s.items()}
    local=pd.read_csv(out/'local_evidence_valid.csv');faith=pd.read_csv(out/'evidence_faithfulness_valid.csv')
    ids=list(s['id']);assert len(ids)==728 and local.id.tolist()==faith.id.tolist()==ids
    assert np.array_equal(local.best_reg_window_start,faith.best_reg_window_start)
    assert np.array_equal(local.best_cls_window_start,faith.best_cls_window_start)
    tok=AutoTokenizer.from_pretrained(tokdir,local_files_only=True,use_fast=True)
    enc=tok(s['raw_text'].tolist(),padding='max_length',truncation=True,max_length=50,return_offsets_mapping=True,return_special_tokens_mask=True)
    b=np.asarray(s['text_bert'])
    match={key:int(np.all(np.asarray(enc[key])==b[:,j,:],axis=1).sum()) for j,key in enumerate(['input_ids','attention_mask','token_type_ids'])}
    assert all(n==728 for n in match.values())
    mask=b[:,1,:].astype(bool)
    assert not np.any(np.diff(mask.astype(int),axis=1)>0)
    assert np.all(b[:,0,0]==101) and np.all(b[np.arange(728),0,mask.sum(1)-1]==102)
    lengths=mask.sum(1)-2
    untruncated=tok(s['raw_text'].tolist(),add_special_tokens=False,truncation=False)['input_ids']
    truncated=[ids[i] for i,t in enumerate(untruncated) if len(t)>48]
    selected=np.random.default_rng(42).choice(np.flatnonzero(local.main_modality.to_numpy()=='Text'),20,replace=False)
    torch.set_num_threads(4)
    model=AutoModel.from_pretrained(tokdir,local_files_only=True,attn_implementation='eager')
    model.eval();model.requires_grad_(False)
    examples=[]
    with torch.no_grad():
        for i in selected:
            inp=torch.tensor(b[i:i+1])
            output=model(input_ids=inp[:,0],attention_mask=inp[:,1],token_type_ids=inp[:,2]).last_hidden_state.numpy()[0]
            target=s['text'][i]
            delta=np.abs(output-target)
            # This validates all 50 rows without shifting positions, not shape alone.
            verified=bool(np.allclose(output,target,atol=2e-5,rtol=0))
            assert verified,(ids[i],float(delta.max()))
            tokens=tok.convert_ids_to_tokens(b[i,0].tolist())
            valid=np.flatnonzero(mask[i]&~np.asarray(enc['special_tokens_mask'][i],dtype=bool))
            raw=str(s['raw_text'][i]);offsets=enc['offset_mapping'][i]
            item=dict(id=ids[i],raw_text=raw,main_modality='Text',
                effective_tokens=[dict(position=int(t),id=int(b[i,0,t]),token=tokens[t],char_start=int(offsets[t][0]),char_end=int(offsets[t][1])) for t in valid],
                all_token_ids_match=True,feature_row_reproduction=dict(all_50_rows_pass=True,atol=2e-5,rtol=0,max_abs_error=float(delta.max()),mean_abs_error=float(delta.mean())),
                text_truncated=len(untruncated[i])>48,windows={})
            for task in ['reg','cls']:
                start=int(local.iloc[i]['best_'+task+'_window_start']);end=int(local.iloc[i]['best_'+task+'_window_end'])
                pos=[int(t) for t in valid if start<=t<end]
                assert pos==json.loads(local.iloc[i]['best_'+task+'_effective_positions'])
                selected_tokens=[tokens[t] for t in pos]
                a=offsets[pos[0]][0];z=offsets[pos[-1]][1]
                # Expanded text is display context only, never changes the selected intervention.
                lo=pos[0];hi=pos[-1]+1
                while lo>1 and tokens[lo].startswith('##'):lo-=1
                while hi<len(tokens) and tokens[hi].startswith('##'):hi+=1
                expanded=raw[offsets[lo][0]:offsets[hi-1][1]]
                item['windows'][task]=dict(start=start,end=end,effective_positions=pos,tokens=selected_tokens,
                    wordpiece_readable=tok.convert_tokens_to_string(selected_tokens),raw_char_start=int(a),raw_char_end=int(z),
                    exact_raw_fragment=raw[a:z],begins_inside_wordpiece=tokens[pos[0]].startswith('##'),
                    ends_inside_wordpiece=hi>pos[-1]+1,expanded_word_display=expanded,
                    expanded_display_is_not_the_intervention_window=True)
            examples.append(item)
    after={str(p):sha(p) for p in protected};assert before==after
    audit=dict(valid_n=728,fields=fields,tokenizer_path=str(tokdir),tokenizer_class=type(tok).__name__,vocab_size=tok.vocab_size,
        tokenizer_and_bert_hashes={p.name:sha(p) for p in tokdir.iterdir() if p.is_file()},
        retokenization_matches=match,special_ids=dict(CLS=101,SEP=102,PAD=0),
        all_token_type_ids_zero=bool(np.all(b[:,2]==0)),content_lengths=dict(min=int(lengths.min()),max=int(lengths.max())),
        truncated_sample_count=len(truncated),truncated_ids=truncated,selected_text_ids=[e['id'] for e in examples],
        feature_validation_n=20,feature_max_abs_error=max(e['feature_row_reproduction']['max_abs_error'] for e in examples),
        numeric_tolerance_atol=2e-5,numeric_tolerance_rtol=0,
        official_timestamp_fields=[],text_feature_position_conclusion='empirically reproduced corresponding BERT hidden-state rows on 20 selected valid samples; shape alone is insufficient; no original extraction manifest in pickle',
        timestamps_conclusion='aligned特征本身不存在官方时间戳映射字段',
        protected_hashes_before=before,protected_hashes_after=after,
        checks=dict(training=False,final_model_inference=False,final_model_changed=False,test_entry_accessed=False,attachment4_accessed=False,forced_alignment_executed=False,media_timestamps_fabricated=False))
    lines=['# 问题3：aligned_50关键位置回溯映射审计','',
        '本阶段只检查附件2 valid（728条）及已有局部证据/faithfulness结果。没有训练，没有运行最终M3，没有修改模型或标准化参数；没有访问test条目或附件4。仅为确认特征行对应关系，使用既有本地BERT做20个样本的只读特征复算。','',
        '## 1. 结论','',
        '- Text：728条raw_text重新编码后，三个text_bert通道逐位置完全一致；20个Text主要模态样本的text全部50行与相同token位置的BERT最后一层表示数值吻合，因此这20个样本可可靠回到token及原文字符片段。',
        '- 不能只凭text和text_bert都有50个位置就认定两者对应。本次结论有token重编码及BERT数值复算支持，但pkl没有记录原始提取脚本、模型版本或官方映射声明；未对其余708条text向量逐行复算。',
        '- **aligned特征本身不存在官方时间戳映射字段。** Audio/Vision第t行对应原音视频哪一段时间，不能由本pkl直接确认。',
        '- 不使用position/50×视频总时长。后续forced alignment建立的是我们估计的文本—语音时间桥梁，不能自动证明它就是官方Audio/Vision特征提取时使用的时间映射。','',
        '## 2. valid实际字段','', '| 字段 | shape | dtype | 用途/限制 |','|---|---|---|---|']
    descriptions={'id':'样本身份；不能由字符串本身推出时间','raw_text':'原始文本，可重新分词','text':'BERT文本表示；不含显式时间列','text_bert':'三个整数通道，含token与mask','audio':'74维音频特征；无字段级时间说明','vision':'35维视觉特征；无字段级时间说明','classification_labels':'真实三分类标签','regression_labels':'真实强度标签'}
    for k,v in fields.items():lines.append(f"| {k} | {v['shape']} | {v['dtype']} | {descriptions[k]} |")
    lines+=['', '仅有上述8个字段，没有独立length、timestamp、segment interval、word timestamp、frame timestamp、PTS、offset或原视频路径字段。id不是经核验的时间戳。audio/vision虽为数值矩阵，但没有列级元数据，不能擅自把某列解释为时间。','',
        '## 3. text_bert存储和有效位置','',
        '`text_bert[i,0,:]`是input_ids；`text_bert[i,1,:]`是attention_mask；`text_bert[i,2,:]`是token_type_ids。本批token_type_ids全为0。',
        'CLS=101、SEP=102、PAD=0。mask是连续前缀的1及后续0。mask=1还包括CLS/SEP；实际文本证据必须同时排除特殊token。有效内容位置为原50坐标的1..L，L=mask.sum()-2；模型预处理后的内容位置j对应原位置j+1。',
        f'valid内容长度范围为{lengths.min()}..{lengths.max()}。按未截断token计数，有{len(truncated)}条文本超过48个内容token；被截断的原文尾部没有进入模型，不能把关键窗口映射到尾部。',
        'padding不能由text向量是否为零判断：BERT可能给padding位置产生非零向量，必须使用mask。','',
        '## 4. 文本映射的验证证据','',
        f'本地tokenizer：`{tokdir}`，{type(tok).__name__}，vocab_size={tok.vocab_size}，do_lower_case=True。本阶段未下载新模型。',
        '以padding=max_length、truncation=True、max_length=50重新编码所有raw_text：input_ids、attention_mask、token_type_ids各自均为728/728条、36400/36400位置匹配。',
        f'从main_modality=Text的样本中以种子42随机选20条，使用本地bert-base-uncased的eval模式及no_grad重算last_hidden_state，逐行对照保存的text[50,768]。20/20通过，最大绝对误差为{audit["feature_max_abs_error"]:.9g}，检查容差atol=2e-5、rtol=0。',
        '这是对位置关系的数值复核，不是训练，也没有重新提取或覆盖模型输入。BERT向量是上下文表示：能定位到token行，不代表该行只包含这个词自身的信息。','',
        '## 5. Text关键窗口如何回原文','',
        '1. 使用原始50位置的[start,end)，与有效内容位置取交集。',
        '2. 取对应token ID，经已验证的tokenizer还原WordPiece。',
        '3. 用同一次完整raw_text编码的offset_mapping取原文字符范围；原文大小写、标点优先以字符切片为准，不把lowercase解码文本冒充原文。',
        '4. 如果窗口从##子词中间开始或结束，只报告实际字符范围，并明确标记。为便于阅读可另外展示补全后的整词，但不能悄悄扩大原干预窗口。',
        '5. 回归和分类窗口分别映射，不强行合并。',
        'Fast tokenizer提供字符/token/word对应接口；这是我们重编码生成的offset，原始pkl未直接保存它。[Hugging Face tokenizer文档](https://huggingface.co/docs/transformers/main_classes/tokenizer)。','',
        '## 6. Audio时间区间：可以做什么，不能确认什么','',
        '直接确认：audio有50行，与输入的统一位置坐标兼容。不能直接确认：每一行聚合了哪一段声学帧、是否按词对齐、WordPiece拆分如何复制/聚合特征、首尾位置如何填充。仅凭aligned文件名、shape或Text位置核验不足以证明这些细节。',
        '方案A（后续建立）：先以id核实同源原视频/音频及片段边界，再用完整raw_text与音频做forced alignment，得到词或音素起止时间。必须确认转录与实际语音相符，保留无法对齐、停顿、缺词及置信度/人工复核记录。本阶段没有核验728条原媒体的可用性，也没有执行强制对齐。',
        '方案B（后续建立）：若raw_text不吻合语音，先转写，再显式对齐转写词与raw_text字符/token，记录增删替换，不能把两份转录的词号直接等同。BERT有效token及字符offset用于跨文本匹配，本身不能产生秒数。',
        '方案C（有条件）：若取得官方提取脚本/缓存，确认audio[t]按同一词/子词时间聚合，则可把窗口的token→词→词级时间区间连起来。否则只能称“重建的语义时间锚点”，不能称“原audio特征行的已验证来源时间”。WordPiece共享词级时间时保留同一词区间；没有音素证据时不把词时长均分给子词。',
        '对窗口覆盖多个词，优先保存各词区间列表；可另给最早起点至最晚终点的包络，但说明包络可能含停顿。若用切片音频，对原视频需加经核实的片段起始偏移，不能由id后缀猜测。',
        'Forced alignment需要音频和转录，并估计对齐时间；不是本数据已附带的官方时间。[Montreal Forced Aligner说明](https://montreal-forced-aligner.readthedocs.io/en/v3.4.0/user_guide/index.html)。','',
        '## 7. Vision如何回到视频帧','',
        '先满足与Audio相同的token→词→时间链条，再读取同源视频真实帧时间戳（例如ffprobe的逐帧信息），选取落入证据时间区间的帧，或按明确规则展示最接近区间中点的帧，记录frame index、实际PTS、time_base及时间单位。不要用帧号/假定fps替代真实PTS，尤其可变帧率视频。',
        '用于展示的中点帧是我们选的代表帧，不代表它一定是原vision[t]特征的来源帧；还需官方视觉采样、聚合和对齐流程才能核实。原本视觉全零的样本应显示不可用或未知，不能伪称存在有效视觉证据。',
        'ffprobe支持输出流及逐帧信息，供后续读取真实媒体时间使用；本阶段未运行视频帧映射。[FFprobe文档](https://ffmpeg.org/ffprobe.html)。','',
        '## 8. 官方数据直接支持与我们自行建立的方法','',
        '| 关系 | 证据状态 |','|---|---|',
        '| id、raw_text、三模态数组、标签、text_bert数值 | 官方提供的pkl直接存在 |',
        '| token通道含义与raw_text→token位置 | 本次全valid重编码逐位置验证；不是pkl内的文字声明 |',
        '| text[t]→token[t] | 20条样本BERT数值复算支持；未仅凭shape推断 |',
        '| token→原文字符offset/可读片段 | 我们用匹配tokenizer重建，并核对token ID |',
        '| audio[t]/vision[t]→真实秒数/PTS | 当前不能确认，pkl没有映射字段 |',
        '| forced alignment词时间、转写匹配 | 后续自行估计，需媒体和质量验证 |',
        '| 时间区间→真实帧PTS | 后续读取原视频建立；代表帧选择是自定展示规则 |',
        '| 新词级时间→原始aligned A/V特征来源 | 仍需官方生成流程或独立验证；不能自动等同 |','',
        '## 9. 20个Text样本的人工检查','',
        '每例包括完整raw_text、有效token（附原始位置）、回归与分类窗口、WordPiece组合及精确原文字符片段。所有窗口均为零基、左闭右开。', '']
    for j,e in enumerate(examples,1):
        lines += [f'### {j}. {e["id"]}','', '**raw_text：**', '', e['raw_text'],'','**有效token序列（位置:token）：**','',
            '`'+' '.join(f'{t["position"]}:{t["token"]}' for t in e['effective_tokens'])+'`','']
        for task,label in [('reg','回归'),('cls','分类')]:
            w=e['windows'][task]
            lines += [f'**{label}关键窗口：[{w["start"]},{w["end"]})**；实际有效位置：{w["effective_positions"]}。',
                '- 对应token：`'+' '.join(w['tokens'])+'`',
                '- WordPiece合成：'+json.dumps(w['wordpiece_readable'],ensure_ascii=False),
                f'- 精确原文片段（字符[{w["raw_char_start"]},{w["raw_char_end"]})）：'+json.dumps(w['exact_raw_fragment'],ensure_ascii=False),
                f'- 是否从子词中间开始/结束：{w["begins_inside_wordpiece"]}/{w["ends_inside_wordpiece"]}。']
            if w['begins_inside_wordpiece'] or w['ends_inside_wordpiece']:lines+=['- 仅供阅读的整词补全（不是原干预范围）：'+json.dumps(w['expanded_word_display'],ensure_ascii=False)]
            lines+=['']
        lines += [f'原文是否被48内容token上限截断：{e["text_truncated"]}；text行复算最大误差：{e["feature_row_reproduction"]["max_abs_error"]:.9g}。','']
    lines += ['## 10. 本阶段停止点','',
        '已完成字段审计、728条token核验、20条text位置数值验证与原文示例。没有训练或修改最终模型，没有读取test/附件4，没有执行forced alignment或大规模媒体处理。Audio/Vision真实时间与来源帧仍未确认，等待下一步明确授权和来源资料。','']
    with (out/outputs[0]).open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    with (out/outputs[1]).open('x',encoding='utf-8') as f:json.dump(audit,f,ensure_ascii=False,indent=2,allow_nan=False)
    with (out/outputs[2]).open('x',encoding='utf-8') as f:json.dump(examples,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in audit.items() if k not in ['tokenizer_and_bert_hashes','protected_hashes_before','protected_hashes_after','truncated_ids']},ensure_ascii=False))
    for e in examples[:3]:print(json.dumps(dict(id=e['id'],raw_text=e['raw_text'],windows=e['windows']),ensure_ascii=False))

if __name__=='__main__':main()
