"""Render audit from saved evidence only; does not perform model inference."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs_q3_final/av_lineage_audit'
rows=json.loads((OUT/'samples.json').read_text(encoding='utf-8'))
search=json.loads((OUT/'search_evidence.json').read_text(encoding='utf-8'))
hashes=json.loads((OUT/'protected_hashes.json').read_text(encoding='utf-8'))
lines=['# 附件4：05、13、14 特征位置—原始媒体证据链审计','',
'本次第一优先级是证据核验，不是让结果看起来更完整。宁可保留 unresolved，也不作未经证实的映射。','',
'## 1. 明确结论','',
'对“所提供 Audio/Vision 第 j 行严格对应文本第 j 个 token 的发音时间区间”这一命题，三条均为 **not_confirmed**。已有零填充和子词复制的结构线索，但没有找到能与这三份原始 pkl 建立来源关系的生成脚本、运行配置、提取清单或词/帧时间边界。not_confirmed 表示证据不足，不表示已证明数据错位。',
'',
'| 核查层级 | 结论 | 含义 |','|---|---|---|',
'| raw_text → text_bert token/字符 | confirmed | 三通道逐位置重建一致；字符offset重建成功 |',
'| A/V行的特殊位置、子词重复等结构 | partially_confirmed | 观察到符合token组织的结构，但不能据此证明原始时间来源 |',
'| 原A/V行 → 同位置token发音区间 | not_confirmed | 核心来源链未证实 |',
'| token → 经核验的音频区间 | not_confirmed | 既有自动转写门禁未通过；没有新的人工听审 |',
'| 原视频PTS可读取 | confirmed | 重新读取逐帧PTS，三个视频均单调递增 |',
'| 关键音频区间 → 代表视频帧 | not_confirmed | 缺少已核验关键时间区间，因此不选关键帧 |','',
'## 2. 搜索范围与证据限制','',
f"对服务器 `/home/yz/数学建模比赛` 工作树检查了 {search['files_examined']} 个代码/说明文件，关键词命中 {len(search['matches'])} 个文件。覆盖 Q3、why、Q1、Q2及题目目录中可搜索的脚本、notebook和文本说明。完整文件清单、命中行、哈希及排除目录见 `search_evidence.json`。",
'搜索未进入 .git 历史、temp、backups、模型/缓存、node_modules、指定虚拟环境等目录；超过5MB的单个文本文件记入排除清单。结论仅针对已检查材料，不宣称原始生成程序在任何地方都不存在。另搜索了本地工作区及桌面比赛项目中的代码/说明，未发现这三份pkl的独立生成程序。',
'本次只反序列化附件4对齐版本的05/13/14.pkl；未打开附件2数据集、未读取test样本或test结果。读取历史代码不等于运行其中的数据加载或训练函数。','',
'## 3. 关键代码与来源判断','',
'以下路径相对于 `/home/yz/数学建模比赛`，行号对应本轮只读快照；原路径与SHA256见 `source_manifest.json`。','',
'| 代码/函数 | 证据位置 | 能证明什么 | 不能证明什么 |','|---|---|---|---|',
'| Q3/run_comparison.py，extract_split | 50–80行，重点58–70 | mask.sum()-2定义内容长度；三模态统一取1:49并清零内容以外行 | 这是消费端约定，不是生成端按词时间聚合的证据 |',
'| Q3/infer_attachment4_final.py，main | 36–55行 | 直接读取提供的pkl，并沿用上述裁剪方式 | 没有生成词时间或重建原A/V来源 |',
'| Q3/map_attachment4_final.py，preflight/media_map | 33行；84行；94–174行 | 重建token；WER≤0.10门禁；有音视频PTS/词时间估计逻辑 | 后建的文本语音锚点不能反证官方A/V提取时间 |',
'| why/pipeline.py，_process_sample | 291–312行 | np.linspace(0,T,51)及pool_intervals产生50个等时长箱，保存映射与时间戳 | 数据源为附件1；不是当前附件4原pkl的来源 |',
'| why/GUIDE.md | 79–87行 | 明确本站输出50×25音频、50×1458视觉；提供特征为50×74、50×35，两套流程不同 | 不允许套用本站等时长箱规则 |',
'| Q1/.../MSA_FET/single.py，_aligned_extract_single | 238–281行 | 确有word start/end、searchsorted、区间均值及word_ids复制、None填零的算法 | 没有生成05/13/14.pkl的执行记录或来源清单，不能视作其实际生成逻辑 |',
'| Q1/.../MSA_FET/extractors/text/bert.py，get_word_ids | 60–68行 | 该库按空格分词，再生成子词word_ids | 无法证明当前附件4使用同版本同规则；29行max_length=50代码还是注释 |','',
'只读代码快照：[M3预处理](source_snapshots/run_comparison.py)、[附件4读取](source_snapshots/infer_attachment4_final.py)、[既有映射](source_snapshots/map_attachment4_final.py)、[why生成流程](source_snapshots/why_pipeline.py)、[候选MMSA聚合](source_snapshots/mmsa_single.py)、[候选MMSA分词](source_snapshots/mmsa_bert.py)。','',
'### CLS、SEP、padding、截断与池化','',
'三份pkl只有 raw_text、audio、vision、id、text、text_bert 六个字段，没有timestamp、frame_index、segment boundary、word alignment或生成来源字段。audio均为[50,74]，vision均为[50,35]。本轮不为任何匿名特征列赋予时间含义。',
'重建tokenizer为既有bert-base-uncased；padding=max_length、truncation=True、max_length=50。三条input_ids、attention_mask、token_type_ids均逐位置相等；三条原文均未超过48个内容token。CLS在0，SEP在L+1，其后为padding；A/V这些位置均为零。模型处理位置k对应原始位置k+1，关键窗口仍使用原始零基半开区间。',
'05的子词对(9,10)，14的(8,9)、(11,12)、(12,13)、(25,26)，Audio及Vision相邻特征行均精确相等且非全零。这与“同词子词复制”相容，但重复数值也可来自其他处理，不能证明其聚合区间。13没有##子词；其Vision内容行全部为零，不能把零解释为某种具体表情。',
'当前M3读取阶段只有裁剪、mask及已有标准化，没有在此处创建原媒体时间对齐。原pkl生成过程中是否使用插值、何种池化、WordPiece重复及截断规则，仍无直接来源证据。候选库中发现相应算法，只能作为候选解释。','',
'## 4. 三条逐样本结果','',
'下表中的原文片段来自“同索引的已核验文本token”，不是已证明的Audio/Vision特征语义来源。','',
'| ID | 主导模态 | aligned_50窗口 | 同位置原文片段 | 特征行→token | token→音频时间 | 关键音频时间→视频PTS | 代表帧 | 最终状态 |','|---|---|---|---|---|---|---|---|---|']
for r in rows:
    lines.append(f"| {r['id']} | {r['main_modality']} | `{r['aligned_50_key_window']}` | {r['text_fragment']} | not_confirmed | not_confirmed | not_confirmed | 留空 | unresolved |")
for r in rows:
    a=r['existing_asr_diagnostic'];p=r['pts_checks']
    lines += ['',f"### ID {r['id']}",'',f"raw_text：{r['raw_text']}",'',
        f"有效内容长度L={r['effective_content_length']}；SEP位置={r['sep_position']}；原文未截断。关键窗口为 `{r['aligned_50_key_window']}`，不是秒数或帧编号。",'',
        '| 原始位置 | token | 字符区间 | 原文字符 |','|---|---|---|---|']
    for t in r['text_tokens']:lines.append(f"| {t['position']} | `{t['token']}` | [{t['char_start']},{t['char_end']}) | {t['text']} |")
    lines += ['',f"既有盲ASR：{a['text']}",f"既有WER={a['wer']:.6f}，未通过原门槛0.10；本次按视频SHA256确认仍是同一媒体，没有重跑ASR或降低门槛。",'',
        'WER不是事实真值，专名、缩写、口语变体及识别错误都会影响它；当前应称“文本语音一致性未确认”，不能直接称“明显不匹配”。本次没有人工听审，也没有把现有ASR的词边界作为新的可靠时间。',
        f"关键词可定位的旧自动检查：{a['checks']['key_words_locatable']}。即使为True，也只代表在旧解码中找到关键词，不能代替全文核对和特征来源证明。",'',
        f"本次读取真实视频PTS共{p['video_frames']}帧，time_base={p['video_time_base']}，PTS严格递增；音频与视频首个PTS分别为{p['audio_first_pts_seconds']}、{p['video_first_pts_seconds']}秒，音频最大连续性误差约{p['audio_pts_max_discontinuity']:.9f}秒。媒体报告avg_frame_rate={p['reported_avg_frame_rate']}，该值仅记录，没有用于换算帧号或时间。",'',
        '状态理由：原A/V行的来源链缺失，且文本语音一致性未重新确认；因此音频区间、代表帧路径继续为空。可读PTS本身不提供关键区间。',
        f"逐条证据：[{r['id']}/sample_audit.json]({r['id']}/sample_audit.json)、[token及offset]({r['id']}/tokenization.json)、[真实视频PTS]({r['id']}/video_pts.json)。"]
lines += ['', '## 5. 辅助字段与未执行步骤','',
'三条均新增审计侧车字段：semantic_anchor_available=true（仅同位置文本token/字符可解析），media_time_anchor_available=false，video_pts_readable=true，forced_alignment_run_this_audit=false。这些字段仅在本轮审计JSON中，不覆盖原CSV。',
'本轮未执行forced alignment、未生成词级时间、未挑选代表帧。理由是严格行→token来源未证实，且原转写一致性门禁未通过、没有新增确认。第4步允许建立辅助语义时间锚点，但并不要求绕过前置核对；不为补全结果强行执行。',
'> 如果以后建立文本语义时间锚点：这只是“文本语义锚点对应的媒体时间”，不能证明该时间段就是模型 Audio/Vision 特征行的原始来源。',
'原模型映射状态保留unresolved；本次没有任何样本升级为partially_reliable或reliable。','',
'## 6. 补齐证据需要的材料','',
'严格特征来源链需要：生成这三份pkl的原始脚本及准确版本/配置，关联源视频哈希的运行清单，音频/视觉原始采样时间，词级对齐区间，token/WordPiece到词的映射，以及聚合、复制、padding、截断规则；必要时应能用缓存数值复核原行。仅取得一个“类似”的开源提取器不够。',
'辅助语义锚点需要：先听审三条原视频，区分ASR识别错误与真实文本差异；文本一致才用未修改raw_text对齐，并复核词边界。之后按真实PTS取帧。即使这些辅助步骤成功，第一段来源关系仍未补齐时也不升级原模型证据状态。','',
'## 7. 未改动与交付清单','',
f"冻结checkpoint及已有结果共{hashes['n']}个受保护文件在本轮检查前后SHA256完全一致（含这三条原pkl/mp4，详见protected_hashes.json）。未训练、未加载M3做前向、未重新计算Shapley/IG、未改变LOMO/滑窗/Comp/Suff及原图表。",
'checkpoint：`/home/yz/数学建模比赛/Q3/outputs_q3_final/m3_weighted_alpha075_seed42_final.pt`。',
'新增脚本：audit_av_lineage_search.py、audit_av_lineage_samples.py、build_av_lineage_report.py。新增目录：outputs_q3_final/av_lineage_audit，含本报告、samples.json、search_evidence.json、source_manifest.json、protected_hashes.json、代码只读快照和三个样本的token/PTS/审计JSON。旧文件均不覆盖。','',
'**总判断：目前尚未形成“特征位置 → 原文词语 → 音频时间 → 视频帧”的完整证据链；05、13、14全部继续保留 unresolved。**']
(OUT/'aligned_50_media_lineage_audit.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('report written; three unresolved; no fabricated time or frames')
