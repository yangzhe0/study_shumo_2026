"""Select 10 valid candidates and report missing original media honestly."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
from pathlib import Path
import json,pickle,hashlib
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    root=Path('/home/yz/数学建模比赛');out=root/'Q3/outputs_q3_final'
    names=['evidence_mapping_small_validation.csv','evidence_mapping_small_validation.md','evidence_mapping_small_selected_ids.json']
    assert all(not (out/n).exists() for n in names),'Refusing overwrite'
    protected=[out/n for n in ['m3_weighted_alpha075_seed42_final.pt','preprocessing.npz','model_config.json','local_evidence_valid.csv','evidence_mapping_audit.md']]
    before={str(p):sha(p) for p in protected}
    evidence=pd.read_csv(out/'local_evidence_valid.csv')
    media=root/'题目/E题数据/附件1-数据集原始多模态样本'
    media_files=list(media.rglob('*.mp4'))
    lookup={p.parent.name+'$_$'+p.stem:p for p in media_files}
    valid_ids=set(evidence.id)
    assert len(valid_ids&set(lookup))==0,'Media available: use alignment workflow instead'
    with (root/'题目/E题数据/附件2-数据集特征文件/aligned_50.pkl').open('rb') as f:data=pickle.load(f)
    valid=data['valid'];del data
    ids=list(valid['id']);assert evidence.id.tolist()==ids
    tokpath=root/'yz/.cache/bert-base-uncased'
    tok=AutoTokenizer.from_pretrained(tokpath,local_files_only=True,use_fast=True)
    rng=np.random.default_rng(42);rows=[];counts={};excluded={}
    for modality in ['Audio','Vision']:
        candidates=[];reasons={}
        for i,r in evidence[evidence.main_modality==modality].sort_values('id').iterrows():
            raw=str(valid['raw_text'][i])
            encoded=tok(raw,max_length=50,padding='max_length',truncation=True,return_offsets_mapping=True,return_special_tokens_mask=True)
            b=valid['text_bert'][i]
            if not all(np.array_equal(encoded[k],b[j]) for j,k in enumerate(['input_ids','attention_mask','token_type_ids'])):
                reasons[r.id]='token mismatch';continue
            if len(tok(raw,add_special_tokens=False,truncation=False)['input_ids'])>48:
                reasons[r.id]='raw_text exceeds model content length';continue
            if np.all(np.asarray(valid[modality.lower()][i])==0):
                reasons[r.id]='primary modality entirely zero';continue
            start=int(r.best_reg_window_start);end=int(r.best_reg_window_end)
            pos=[t for t in range(start,end) if b[1,t] and not encoded['special_tokens_mask'][t]]
            if len(pos)!=5:
                reasons[r.id]='prefer complete five-content-position window';continue
            tokens=tok.convert_ids_to_tokens(b[0].tolist())
            if any(tokens[t]=='[UNK]' for t in pos):
                reasons[r.id]='unknown token in key';continue
            a=encoded['offset_mapping'][pos[0]][0];z=encoded['offset_mapping'][pos[-1]][1]
            candidates.append(dict(id=r.id,main_modality=modality,raw_text=raw,key_window_start=start,key_window_end=end,
                best_cls_window_start=int(r.best_cls_window_start),best_cls_window_end=int(r.best_cls_window_end),
                key_tokens=json.dumps([tokens[t] for t in pos],ensure_ascii=False),key_token_positions=json.dumps(pos),
                key_token_ids=json.dumps([int(b[0,t]) for t in pos]),key_text_fragment=raw[a:z],key_wordpiece_readable=tok.convert_tokens_to_string([tokens[t] for t in pos]),
                key_char_start=int(a),key_char_end=int(z),token_offset_mapping=json.dumps([encoded['offset_mapping'][t] for t in pos]),
                evidence_audio_start=None,evidence_audio_end=None,video_frame_start=None,video_frame_mid=None,video_frame_end=None,
                frame_time_start=None,frame_time_mid=None,frame_time_end=None,
                alignment_status='unresolved',alignment_note='原始媒体未找到，尚不能验证；未执行forced alignment，时间及代表帧为空。这不表示实际语音已被判定为不匹配。',
                validation_status='blocked_missing_media',media_path=None,forced_alignment_run=False,
                transcript_audio_match='not_assessed',alignment_success='not_run',keywords_timed=False,
                monotonicity='not_assessed',within_duration='not_assessed',silence_or_language_check='not_assessed',
                word_timestamps=json.dumps([]),token_ids_verified=True,primary_all_zero=False))
        counts[modality]=len(candidates);excluded[modality]=reasons
        assert len(candidates)>=5
        chosen=rng.choice(len(candidates),5,replace=False)
        rows.extend(candidates[int(j)] for j in chosen)
    assert len(rows)==10 and len({r['id'] for r in rows})==10
    assert before=={str(p):sha(p) for p in protected}
    selection=dict(seed=42,ids=[r['id'] for r in rows],by_modality={m:[r['id'] for r in rows if r['main_modality']==m] for m in ['Audio','Vision']},
        status='selected_candidates; audio/video validation blocked by missing source media',
        selection_method='sort eligible sample IDs; numpy default_rng(42), sample5 Audio then5 Vision without replacement; no replacements based on results',
        eligible_counts=counts,exclusions=excluded,selection_limits='media availability preference cannot be met: no matching valid media found',
        searched_original_media_directory=str(media),original_media_file_count=len(media_files),valid_media_id_overlap=0,
        additional_filename_checks=['why/outputs','参考','E题项目/outputs'],additional_matched_valid_media=0,
        local_alignment_resources=dict(ffmpeg='/usr/bin/ffmpeg',ffprobe='/usr/bin/ffprobe',existing_ctc_model=str(root/'why/models/wav2vec2-base-960h'),alignment_not_executed=True),
        protected_hashes_before=before,protected_hashes_after={str(p):sha(p) for p in protected},
        test_read=False,attachment4_read=False,training=False,model_changed=False,media_processed=0)
    pd.DataFrame(rows).to_csv(out/names[0],index=False,mode='x')
    with (out/names[2]).open('x',encoding='utf-8') as f:json.dump(selection,f,ensure_ascii=False,indent=2,allow_nan=False)
    text=['# 小规模Audio / Vision证据映射验证：候选已固定，原媒体缺失','',
        '**状态：未完成音视频时间对齐验证。** 已固定5条Audio和5条Vision valid候选，并完成token→原文核验；因对应原媒体尚未找到，未进行forced alignment，未生成时间戳、音频片段或代表帧。不能将本报告描述为10条成功映射案例。','',
        '## 原媒体检索结果','',
        f'附件1原媒体目录：`{media}`，列出100个MP4文件，以父目录video_id和文件名clip_id匹配。它们与附件2 valid的728个样本ID交集为0，Audio/Vision候选各自匹配数也为0。',
        '还检查了why/outputs、参考和E题项目/outputs中的媒体文件名，未找到匹配valid样本。未打开不匹配媒体，也未读取test或附件4。文件可能在其他目录或使用不同命名；当前结果不能证明服务器任何位置都不存在这些文件。',
        '需要补充valid原始视频/音频目录；若文件名与id不同，需要id→文件路径对应表。若仅有整段视频而不是样本片段，还需要经过核实的样本起止边界。不能用附件1不相干视频或附件4替代。','',
        '## 固定样本选择','',
        f'随机种子42。从按id排序的合格池中依次抽取Audio5条、Vision5条；合格池数量Audio={counts["Audio"]}、Vision={counts["Vision"]}。优先未超过48内容token上限、关键窗口有完整5个有效位置、关键token无UNK、主要模态不全零。由于没有对应媒体，“原媒体可找到”条件目前无法满足，以下均为候选而非成功案例。',
        '已保存evidence_mapping_small_selected_ids.json。后续不因对齐结果差而悄悄替换这10条。','',
        '## 对齐可信度说明','',
        'CSV依照指定枚举记alignment_status=unresolved，同时用validation_status=blocked_missing_media明确原因：尚不能建立可信时间映射。并没有实际测得文本语音不一致。文本一致性、单调性、是否超时、是否无声/非英语均为not_assessed；alignment为not_run。缺失时间用空值，不用0秒代替。','',
        '## 10条候选案例','']
    for j,r in enumerate(rows,1):
        text += [f"### {j}. {r['id']}",'',f"主要模态：{r['main_modality']}",f"原文：{r['raw_text']}",
                 f"模型关键窗口：[{r['key_window_start']},{r['key_window_end']})（原50位置、零基、左闭右开）",
                 f"关键token：{r['key_tokens']}",f"关键原文：{json.dumps(r['key_text_fragment'],ensure_ascii=False)}",
                 f"原文字符范围：[{r['key_char_start']},{r['key_char_end']})",
                 '重建语音时间：不可用，未生成时间戳。']
        if r['main_modality']=='Vision':text+=['代表帧时间与图像：不可用，未提取帧。']
        text+=['对齐可信度：unresolved（原媒体缺失，尚未验证）。',
               '说明：token ID逐位置核对通过；主要模态不全零、关键窗口没有padding。但没有同源媒体，无法判断实际语音是否与原文一致，也不能输出每词start/end。','']
    text+=['## 后续可复核方法（未执行）','',
        '拿到对应媒体后，仅对这10条抽取音频。记录文件哈希、媒体时长、音视频流起始偏移；在raw_text和真实语音一致的前提下执行词级forced alignment。把原文字符范围与对齐词关联，保留词级起止时间及质量记录。WordPiece可共享其所属词的区间，但不按子词数量均分词时长。',
        '对齐质量需同时检查实际/识别语音与原文、关键词覆盖、单调性、时长边界、无声/语言情况；缺少关键证据或明显不符时保留空时间。工具输出时间本身不是可靠性的证明。',
        'Vision仅在词级时间足够可信时，从真实逐帧PTS选择区间起点、中点、终点附近帧，保存实际帧时间与图像。称“基于文本锚点重新建立的近似对应视觉证据”，不称官方Vision第t行的精确来源帧。','',
        '## 边界','',
        '1. Text位置→token→原文是当前已验证的字段对应/数值复核关系；此次10条也重新验证了token编码和原文字符范围。',
        '2. Audio/Vision位置→真实时间不是官方pkl直接提供的映射。',
        '3. 拟采用链条：aligned位置→对应文本token→原视频词级forced alignment→重建时间区间。',
        '4. 这是后续自行建立、可复核的近似映射，不能证明原始特征生成时采用了同一时间划分。',
        '5. 文本与实际语音不一致或缺少原媒体时，不强制输出时间。本阶段未伪造时间戳。',
        '6. 没有训练、修改最终checkpoint、处理test/附件4或批量处理valid媒体。实际媒体处理数量为0。','']
    with (out/names[1]).open('x',encoding='utf-8') as f:f.write('\n'.join(text))
    print(json.dumps(dict(selected_ids=selection['by_modality'],eligible_counts=counts,media_processed=0,status=selection['status']),ensure_ascii=False,indent=2))
    print(pd.DataFrame(rows)[['id','main_modality','key_window_start','key_window_end','key_text_fragment']].to_string(index=False))

if __name__=='__main__':main()
