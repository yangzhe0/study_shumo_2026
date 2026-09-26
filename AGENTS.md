# 项目必读与强制操作约定

所有 AI 在本目录及子目录执行操作前必须读取本文件。本文件是唯一当前工程说明、运行约定和任务状态入口；用户指定的根目录 `requirement.md` 是唯一环境依赖与可复制命令入口。迁移去向只记在根目录 `temp.md`。

## 文件与说明管理（强制）

- 环境依赖仅维护根目录 `requirement.md`，这是用户指定的例外，不再另建sh、requirements.txt或environment目录。
- 禁止在任意子目录新增 README、说明、总结、审查报告、workboard、计划等说明类 Markdown，也不允许换成其他文件名继续散落。新增操作说明、结论和待办直接更新本文件对应部分。
- 不再为每次工具运行建立说明文档。计算输出用 JSON、CSV、日志等实际产物；不得把说明文章改后缀为JSON来绕过本规则。
- 实验快照中的历史文档保持原始内容，不视为当前入口；论文正文、直接参与生成论文的写作源、字体/第三方许可证与来源文件保留其用途，不作为项目操作说明。写作仍归 `latex/`，不在代码目录新建论文副本。
- 闲置内容移动到 `/home/yz/temp/`，禁止直接永久删除。唯一迁移记录为 `temp.md`，记录原路径和新路径。不得再新增迁移报告或清单文档。
- 当前整理覆盖公共顶层、Q1、Q2；Q3的代码、正在核验的证据及现有文档暂不重排。全项目后续新增文件遵守上述规则。
- 修改文件位置前检查运行时引用、生成程序和当前完整性清单；修复有效引用并验证。历史实验配置、快照与输入哈希不能为清理而改写。

## 目录职责

|目录/文件|用途|
|---|---|
|`Q1/`、`Q2/`、`Q3/`|各问代码、配置、正式结果和必要实验依据|
|`latex/`|三问共用论文；每问一个section，图片在figures/Q1、Q2、Q3|
|`题目/`、`数论坛/`|官方题面、原附件与反馈，只读原始数据|
|`weights/`|公共预训练模型、来源记录与哈希|
|`requirement.md`|唯一环境依赖文件，包含激活、完整版本与安装代码框|
|`复核报告/`|既有核验产物暂存；目前保留，后续可按temp.md记录移出。不得继续在里面新增说明文档|
|`AGENTS.md`、`temp.md`|唯一工程说明及唯一迁移去向记录|

顶层旧`picture/`为历史候选图，已移入temp；Q1/Q3内部正在使用的图源不属于该目录。原why/yz保留于`/home/yz/temp/Q3_作者原始材料_20260926/`，不能用它们作为当前运行依赖。

## 公共环境与依赖

在项目根目录按 `requirement.md` 的“当前服务器”代码框激活MS。安装与激活命令、Conda构建和Python包版本都在该文件内，不依赖独立脚本或requirements文件。

- Q1/Q2/Q3共用 `/home/yz/.conda/envs/MS`，不新建环境，不恢复旧venv路径。公共权重从同级weights读取。
- 现有MS无需重装；新机安装段仅用于MS不存在时。安装成功不等于各问复验通过。
- 新依赖先核对版本约束，使用MS的 `python -m pip` 安装，并同步 `requirement.md` 内的清单、验证受影响问题。
- Q3现有历史说明暂未改动；其中旧激活脚本、requirements路径以本文件和 `requirement.md` 为准。实际代码入口不依赖已归档的激活脚本。
- `requirement.md`、公共模型来源和哈希纳入版本管理；`.env`、密钥、本机环境和缓存ignore。

## Q1入口及状态

用户确认（2026-09-26，仅适用于Q1）：后续结果、文稿与交付验收统一以服务器当前正式版本及其环境、参数和特征为准。版本间的历史差异不再列为当前问题或反复提示，也不要求服务器结果回归早期本机版本；仍如实记录实际执行的服务器复验范围。Q2/Q3沿用各自既有约定。

```bash
python Q1/run.py verify
python Q1/run.py reproduce --output /home/yz/temp/q1_aggregate_new
python Q1/run.py full-reproduce --output /home/yz/temp/q1_full_new
python Q1/run.py text-experiment
python Q1/run.py alignment-experiment --output /home/yz/temp/q1_alignment_new
python Q1/run.py typical-experiment --output /home/yz/temp/q1_typical_new
python Q1/run.py figures
python Q1/run.py paper
```

`reproduce`从锁定输入重聚合，要求数组及dtype完全一致；`full-reproduce`从100条原视频重新提取、审计和按历史协议运行ASR，再严格比较。MS锁定重聚合已通过；两次服务器原视频推理的最终2,800数组相同。Q1以服务器当前正式版本为基准。证据在`复核报告/Q1_MS_20260926/`。

输入在`Q1/data/`，锁定原生特征和审计在`native/`、`evidence/`，100条最终特征与映射在`results/`，参数在`config/`。绘图源在`authoring/picture/src/`，不是项目顶层picture。字体许可证与SOURCE记录保留。`paper/source/`的Markdown是程序读取的论文源，不能按README删除；共享论文仍在latex。

Q1新LaTeX合并接口在`Q1/paper/latex/merge/q1.tex`及`q1_bibitems.tex`，合并时保持唯一参考文献表；共享旧主稿是否已接入须现场核对，不能由Q1独立编译通过推断。论文与图的生成不会替代实验运行。旧`package_team_handoff.py`是作者交接包入口，不是三问最终竞赛包，不应直接当最终封包命令。

## Q2入口及封包状态

正式模型为冻结三种子LocalFusion；附件2/3均用aligned版，正文最多48个WordPiece，50是位置数而非秒数。train拟合模型与标准化，valid选轮；不得据已经看过的test或无标签附件3反选模型。附件3共同哨兵是规则识别，不能当成官方逐位置真值。

```bash
python Q2/model/scripts/run_local_fusion.py --selftest
python Q2/model/scripts/prepare_training_cache.py --check-only
python Q2/model/scripts/predict_submission.py --attachment3-aligned-dir '题目/E题数据/附件3-模态缺失特征样本/对齐版本' --bert-dir weights/bert --output /home/yz/temp/q2_attachment3_new.csv
```

从头训练先运行`prepare_training_cache.py`（不带check-only），再运行`run_local_fusion.py --variant full --seed 2026`，种子2027、2028同理。用`Q2_CACHE_DIR`指定新缓存目录、`Q2_RUN_ROOT`指定新训练父目录，禁止覆盖历史。缺失缓存约3.2GB，不放入提交包。

2026-09-26封包前复验已经审阅：BERT缓存重建、728条valid×64场景×3冻结模型回放、三个种子各25轮从头训练、附件3全部30条推理完成。重训选轮仍为5/6/4，各种子及集成全部场景分类结果相同；完整Accuracy 0.649725、macro-F1 0.618163，63缺失条件平均Accuracy 0.624564。重训集成概率最大差2.64e-5、强度最大差7.47e-5，参数与浮点输出非逐元素复现，不得写成字节相同。

复验数据在`复核报告/Q2_MS_20260926/full_replay_20260926T054950Z/`，以`artifact_review.json`、`training_comparison.json`及`frozen_valid_comparison.json`为证据。正式模型仍取`Q2/model/docs/final_freeze.json`指定的历史权重；正式30条预测为`Q2/model/outputs/final_delivery/20260925T143008492352Z/attachment3_predictions.csv`，SHA256为`168f19d3370ed3e97176656bcb04d76dfb5ec4342bbecc71500b427569d076de`。

Q2可以进入封包；最终压缩包尚未验收。旧环境、BERT缓存与完整重训目录不进入包。题面四项有证据，但不能声称attention独立收益或附件3准确率。Q2/Q2为正式入口使用的支撑模块，暂不为目录好看改写冻结导入链。

## Q3媒体定位重核（2026-09-26）

迁移报告已在服务器 `复核报告/Q3_归档迁移_20260926/README.md`，属于已有历史记录；原材料现位于 `/home/yz/temp/Q3_作者原始材料_20260926/`。本次按用户要求重新读取现场题面、代码和原始样本，未以旧报告的 unresolved 结论代替运行。新的操作与判断只记录在本入口，不新增说明类文档。

使用当前MS和公共weights，实际重跑附件4的05、13、14：不读附件2、不重训或重新选模、不改预测、官方特征或最终CSV。采用Q1现用Whisper配置识别真实音轨，重算CTC候选词时间，解码真实视频PTS，并对所有三条统一做前后各补0.5秒/1.0秒静音的稳定性检查。没有为让三条通过而修改模型或放宽阈值。新建的强制对齐结果仅是诊断候选；获得一条强制路径本身不代表对应正确。

现场题面表1说明aligned三模态具有相互对应的序列位置；附件4沿用同一时序组织。三条token三路编号与官方输入完全相同，BERT重算最大绝对误差分别为4.77e-6、5.72e-6、7.63e-6。因此可在明确题面位置对应假设的前提下，构建“特征位置→原文词语→重新估计的音频时间→实际视频PTS”的语义回看映射；缺少原始提取器的时间表，不等于永远无法重建语义回看时间。但该重建不能声称恢复了官方音视频特征原始池化边界。

|样本/目标|关键文本（必要时扩展到整词）|Whisper估计区间/s|CTC估计区间/s|本轮结论|
|---|---|---|---|---|
|05 强度/极性|Hi, my name is|0.760–2.380|1.2625–2.3625|起点差0.5025s。VAD起点1.282s，波形也在该处明显起振，支持进一步听审CTC起点；不直接采用Whisper起点|
|13 强度|example, I could take|0.100–1.200|0.1825–1.2425|基础交叉核验通过，但补静音后can/could识别变化，保留文本稳定性待核|
|13 极性|I can find a relationship|4.340–5.600|4.6825–5.6625|起点差0.3425s，CTC部分词分数低，需听审|
|14 强度|Limited and the former Executive|2.400–4.100|2.5425–4.2425|整段端点差≤0.1425s，逐词边界差达0.4225s（and起点）；整段回看候选可用，逐词精度未确认|
|14 极性|Toronto's York University|8.300–9.560|8.3825–9.6025|基础交叉核验和静音扰动检查均支持；原窗口是“'s York University.”，为发音回看扩到Toronto's整词，不能把整个词都称为模型选中的位置|

两个基础交叉核验通过不等于六个目标全部完成。当前只有14极性同时满足本轮交叉核验和扰动检查；仍未人工听审。13的vision有效内容行全部为零，不能据提取到的视频帧推断模型使用了某个具体表情。05、14也只提供对应时段的回看帧，不能单凭画面命名35维视觉特征的物理含义。三条正式旧状态暂未覆盖；后续听审确认估计时间及方法说明后，再将新映射接入正式运行入口和解释CSV。

全部新计算保存在 `复核报告/Q3_媒体定位重核_20260926/`：`media_anchor_candidates.json`为当前候选与状态；`fresh_audit.json`为新识别；`crosscheck.json`为两方法时间比较；`boundary_stability.json`保留全部扰动结果；`official_task_evidence.json`保存题面相关原文及哈希；`text_row_verification.json`为BERT复算。各编号子目录保存音频、CTC排放/对齐、解码PTS、候选短音频及真实帧图。`boundary_diagnostics.png`与`frame_contact.png`是已查看的诊断图，不是最终论文图。`q3_verify_MS_after.log`记录结束时正式工程验证通过：247个内容文件、182个冻结来源文件保持，20条预测类别/强度/概率一致。首次用已归档激活脚本的失败日志也保留；随后已按requirement.md激活MS完成验证。

复跑使用本目录五个Python脚本；它们是本次研究审计的来源记录，输出固定在自身目录且部分步骤拒绝覆盖。需要重新完整运行时，将五个脚本放入新的同级核验目录，按inspect_and_asr、crosscheck_alignment、boundary_stability、verify_text_and_timeline、plot_diagnostics顺序用MS运行，不覆盖当前证据。后续如把它们改为正式通用入口，应增加明确的输入/输出参数并复验。

## 共同待办和核验要求

- 已完成：Q2 MS训练/推理复验审阅；公共权重路径统一。
- 待完成：Q3本身剩余核验、三问论文最终合并、真正生成上传包并检查匿名/路径/缺件/总附件≤50MB。
- 原数据、历史结果保留；新实验用独立目录。必须区分运行成功、统计相同、数值容差符合、逐元素相同，不得放宽检查或替换输入冒充复现通过。
- 历史说明归档去向查根目录`temp.md`；需要其中细节时读取归档，不将其复制回各层目录。

## Q1/Q2最终代码复验（2026-09-26）

按本轮分工仅复核Q1/Q2，未改算法、代码、冻结模型、正式结果或依赖。现场环境为`/home/yz/.conda/envs/MS`，未发现名为MSP的环境；`python -m pip check`通过。扫描51个运行代码/配置文件，未发现Windows盘符、旧用户目录、旧venv或归档目录的硬编码依赖；静态扫描与现场运行不替代最终压缩包异地解压验收。用户指定的根目录`两台机器协同台账.md`仅回填Q1/Q2最终状态，Q3交由另一方维护。

本轮计算输出在`复核报告/Q1_Q2_最终代码复验_20260926T120000Z/`，实际执行时间以`integrity_paths.json`和`q2_comparison.json`中的UTC字段为准；目录后缀仅为批次标识。`execution.json`记录六项命令、退出码和耗时，对应日志均保留。

- **Q1：本轮完整性与锁定输入重聚合通过。** `verify`核验1705个工程文件、19个公共权重文件及100条来源；`reproduce`约26.13秒完成，100条样本的2600个正式数组dtype和逐元素完全一致，另重建校验200个派生数组；padding、质量指标、诊断表、对齐映射和独立重算的帧掩码通过。具体见`q1_aggregate/reproduction_check.json`。本轮没有再次运行100条原视频的`full-reproduce`；既有MS两次原视频运行证据保留，后续按服务器当前正式版本验收。
- **Q2：本轮自检、资源校验与正式模型30条推理通过。** `--selftest`四项检查通过；`prepare_training_cache.py --check-only`通过（仅校验输入资源，不代表重建缓存）；58项完整性哈希全部通过，11项上一轮复验来源哈希保持一致，两份历史比较报告哈希匹配审阅记录。30条ID/类别与正式CSV一致；强度最大绝对差`2.288818359375e-5`，概率最大绝对差`7.212162017822266e-6`。本轮CSV与上一轮MS CSV逐字节相同，SHA256为`b154c3c8c011c47b24fa6985a5cf348fb7c67f56d2f534a8e36c4ac81a244268`，没有替换正式CSV。历史728条valid CSV指标重新计算得Accuracy `0.6497252747252747`、macro-F1 `0.6181630161082367`。本轮未再训练或重做valid模型前向，训练与64场景回放沿用已核对哈希的既有证据。

Q2既有报告需区分两种比较：重训模型各种子及集成分类一致；冻结历史模型在MS回放时，种子2028在全部64场景中有1项分类变化，三种子集成的46592项分类仍全部一致（`frozen_valid_comparison.json`）。不得把“重训分类一致”扩写成“每个冻结单模型回放都完全一致”。本轮未发现新的运行阻塞；最终上传包仍待生成和独立验收。

## Q1/Q2交付文稿与代码对齐（2026-09-26）

当前共享论文入口为`latex/main.tex`，直接读取`latex/sections/q1.tex`、`q2.tex`、`q3.tex`。Q1/Q2本轮以该入口为核对对象，未改模型、预测结果或历史实验。`Q1/paper/latex/merge/`及`latex/main_q1_checked.tex`是既有独立/引用检查入口，未同步本轮共享正文修订，不能替代当前共享稿。本轮不验收Q3内容。

- 数值：自动核对257项全部通过，覆盖Q1的100行样本表、3组平移表、9组参数的对应表行，Q2性能/消融表、13组缺失因素、8组多段对照、30行附件3结果、分组误差、遮挡量、参数规模及图件来源。主要准确率与正式结果显示精度一致：Q2完整valid为64.97%，缺失平均62.46%，test为66.85%；附件3无标签，不报告其准确率。机器间已记录的微小浮点变化不用于改写正式表格。
- Q1修订：已核对环境说明与锁定重聚合复验范围，后续统一采用服务器当前正式版本；三处固定“第4.3节”改为交叉引用；四处手写文献号改为对应文献键，BERT复用共享条目，其他三个来源通过`latex/q1_bibitems.tex`加入现有唯一文献表；删除未接入附录的空指向，改为实际实验路径和根目录入口。
- Q1图件：共享论文的9张旧图与当前核验图源不一致，已在核对源数据与渲染哈希后同步`Q1/authoring/picture/final/`版本；旧图移至`/home/yz/temp/Q1_共享论文旧图_20260926T085100Z/`，每个去向见`temp.md`。未重生成或改变正式数据。
- Q2修订：跨模态公式补全query/key/value/output线性层偏置；三路均缺失时加权value为零，但output层偏置仍存在，正文已按代码修正。末段明确50总位置、正文最多48个WordPiece。Q2全部15张图及数据来源通过；历史绘图清单中模型源码哈希对应路径迁移前版本，已匹配该历史版本并验证LocalFusion类AST与当前一致，没有改写历史清单。
- 旧`latex/README.md`中“Q1/Q3仍为空入口”的状态已取消，该既有文件只指向本入口，不再维护独立操作说明。

核对程序及实际产物在`复核报告/Q1_Q2_文稿核对_20260926/`：`check_paper.py`、`paper_checks.json`、`paper_checks_initial.json`、`figure_sync.json`与编译日志。初检记录保留了9张Q1旧图和1项Q2历史源码哈希不一致，最终检查分别通过图件同步与历史源码/结构核验解决，没有放宽数值检查。当前属于文稿与证据对齐，不代表摘要、整体结构、匿名性、总页数或最终上传包已验收。

## Q3文档与代码对齐复核（2026-09-26）

按用户分工核查共享`latex/sections/q3.tex`，12张表的数值/配置口径和12张引用图已对照正式Q3；247项数值重算与1496项分类/回归最大影响窗口检查通过。最终Accuracy 63.46%、Macro-F1 61.61%、MAE 0.6025、Pearson 0.6363与冻结结果一致；均值、样本标准差、最大值、验证集/附件4和712/710配对分母未混用。典型局部图的柱高为覆盖窗口影响均值，选窗为单窗口最大影响，二者已在图注区分。现有主PDF的Q3核心数值也与源稿一致。

证据在`复核报告/Q3_document_alignment_20260926/`的`document_alignment_summary.json`、`document_numeric_audit.json`、`window_checks.json`和实际图件总览；用户指定的`两台机器协同台账.md`仅追加Q3本轮结果。未改模型、代码、冻结数值或共享论文；历史候选/稳定性表为保留记录复算，不称为本轮重训。允许正常浮点/舍入差，不追求渲染字节相同。05/13/14媒体定位、全稿排版整合和最终上传包验收仍是既有待办，本次数值对齐通过不替代这些任务。

本轮共享入口XeLaTeX三次编译完成，输出66页，最终日志无未定义引用、重复标签或Overfull警告；抽查第17页Q1关键图、第32页交互公式及第43页30行结果表显示正常。核对版保存于`复核报告/Q1_Q2_文稿核对_20260926/main.pdf`，并同步到`latex/main.pdf`；旧共享PDF归档路径见temp.md。构建源/PDF哈希及页面检查见`build_check.json`。保留模板字体/选项提示，未据此宣称全文最终格式验收。

## LaTeX旧稿归档与配图依赖补齐（2026-09-26）

按用户要求，将`latex/main_q1_checked.tex`、`latex/generated_q1_review/`、`latex/README.md`移入`/home/yz/temp/latex_旧检查稿_20260926T0910Z/`，迁移去向逐项记于temp.md；保留Git已跟踪的Q1/Q3图目录`.gitkeep`。当前main.tex未引用上述旧稿。`Q1/src/build_team_preview.py`是生成旧检查副本的历史入口，产物已归档，后续共享论文不使用该入口；脚本未被当前共享编译调用，保留冻结源码不改写。旧outline及编译缓存不在本次指定迁移范围。

配图规范从latex移至用户指定的根目录`E题科研配图统一规范.md`，只保留视觉与工具选用规则，环境版本/安装命令统一指向requirement.md；旧顶层picture目录建议也改为现有各问图源和latex/figures路径。

MS补装8个工具包：seaborn、graphviz、SciencePlots、adjustText、tslearn、shap、captum、plotly，并新增7个依赖包，所有原有包版本均未改变。OpenCV沿用opencv-contrib-python 4.11.0.86，不重复安装提供cv2的headless包；系统dot已存在。精确版本及新机系统Graphviz安装已同步requirement.md。依赖解析、安装日志、版本前后比较及功能产物保存在`复核报告/配图库安装_20260926/`。pip check、绘图/Graphviz SVG/DTW/IG/SHAP对象/Plotly功能检查、Q2四项自检和Q1完整性校验通过；未据此声明重新训练或Q3全量推理已重跑。

当前参考文献采用手写thebibliography：Q3章尾保留主文献表，main.tex在其末尾接入latex/q1_bibitems.tex中的openSMILE、MediaPipe与Whisper三条文献，BERT复用已有共享键。references.bib和gmcm.bst属于未接入的BibTeX候选库/样式，保留但修改它们不会更新当前PDF；后续如统一到BibTeX，需整体切换文献入口，不能与当前手写表重复叠加。

## 全文参考文献统一（2026-09-26，取代前述手写文献入口）

按用户确认，当前共享论文仅使用`latex/references.bib`统一维护三问文献；`latex/main.tex`在全文末尾调用`bibliographystyle{gmcm}`和`bibliography{references}`。正文统一使用cite键，Q1三个带q1前缀的键已统一，BERT共享同一条目；Q3章尾手写文献表已移除。`latex/q1_bibitems.tex`已归档，去向见temp.md。独立历史Q1论文包未更改，不能作为共享稿文献入口。

库中17条记录，当前正文引用11条，其余6条保留为未引用候选，不使用nocite强制列入。Q3原有文献信息按原稿迁入，未声称本轮完成全文文献真实性/支撑关系审查；Q2当前尚无cite，后续全文审查需按实际方法补齐来源。openSMILE及MediaPipe文档未提供明确出版年份，保留访问日期2026-09-26，BibTeX两项空年份提示留待核实，不编造出版年份。

模板gmcm.bst的series/volume/booktitle分支原有多余and及缺失if$，已修复并保留修改前备份，同时启用URL/DOI/note显示配置。latexmk完成XeLaTeX/BibTeX编译，66页，唯一文献表含11条；最终无未定义引用、重复标签或Overfull警告，main.pdf已同步。证据为`复核报告/全文参考文献统一_20260926/verification.json`及编译日志。后续在latex目录运行`latexmk -xelatex main.tex`自动更新文献；持久修改应编辑references.bib，不编辑生成的bbl。

## LaTeX写作目录与大纲（2026-09-26）

目录命名保持现有统一约定：`latex/sections/`存正文，`latex/figures/Q1/`、`Q2/`、`Q3/`存各问图片，题号与工程保持一致；用户指定`latex/大纲/`存写作过程材料。已将latex根目录全部outline.*移入该目录，去向记于temp.md；大纲已注明待确认，并更新文献统一已完成的状态。大纲独立编译，不由main.tex引用；最终交付必须排除整个`latex/大纲/`，后续不再使用时移入/home/yz/temp/而非永久删除。此次不改正式论文章节结构，先与用户确定大纲再写作。

## 交付清单勾选口径确认（2026-09-26）

用户确认：清单1.2的“换机器后仍可运行”指从作者机器迁移到当前服务器并通过MS复验，保留完成状态；最终交付包独立解压验收仍按Phase 5另行执行。2.1的各问完整闭环、2.2的整体完成标准及4.1名称一致取消勾选，待Q3遗留问题和全文整合核验完成。3.2图片编号、公式编号、引用格式按当前稿已完成勾选，表格格式、字体和文献来源补全仍待办。下一步先确认3.1大纲，以latex/大纲/outline.tex为讨论稿，尚未确认正式结构。

## 论文大纲重新细化口径（2026-09-26）

用户最新要求：以latex/大纲/参考文件.md中的往届作品作为行文逻辑和目录组织参考，不复制其文字、模型或结论；原outline.tex/PDF不再作为新大纲的约束。根据当前题面、Q1/Q2/Q3代码及已核验结果重新讨论章节安排，允许细化各问内部结构，后续统一文风并补充正文。本轮已阅读参考作品目录与正文组织、官方题面、三问共享正文及实际入口/核心代码，提出新大纲供确认；尚未改写正式正文，3.1仍待确认。Q3媒体定位由另一台机器继续处理，对应方法与结果待新证据核验后写入。

## 全文前置稿与配图占位（2026-09-26）

按用户要求新增latex/sections/frontmatter.tex并接入main.tex，补写背景、任务关系、附件用途与基本约定的前置草稿；保留三问内部章节及既有结果。新增共用latex/figures/example.png及6处待绘制图：全文任务关系、附件数据流、Q1时间聚合、Q1掩码填充、Q2训练冻结流程、Q3局部干预。图注明确绘图要素，均标“待绘制”，占位不代表实验或媒体映射完成；最终交付前必须替换或移除全部占位。Q3本轮仅在共享正文增加流程示意占位，未改其工程或媒体定位结论。旧正文和PDF备份去向见temp.md；大纲最终确认仍未勾选。

占位工作稿已用XeLaTeX/BibTeX编译通过并同步latex/main.pdf，共71页；6处待绘制标记均出现在PDF中，最终日志无未定义引用、重复标签或Overfull。构建日志和中间文件位于/home/yz/temp/latex_placeholder_build及同名.log；模板字体提示和既有两项文献年份提示仍保留。

## 写作基线副本与Git暂存（2026-09-26）

用户要求保留修改前正文并允许后续改写sections。现场新建的latex/sections copy与含占位图的sections相同，因此先将两处当前文件完整备份至temp，再从论文图占位前_20260926T104035Z备份恢复两处q1.tex/q2.tex/q3.tex，逐字节相同。此处“修改前”指上一轮图占位前、已完成数值及统一文献修订的共享正文，不回退到旧Git初稿。三问中的4处新增图占位随恢复撤回，原有图表保持；前置稿保留2处图占位，新增3处表占位，均复用figures/example.png并在标题注明内容。sections copy作为基线保留，后续正文仅编辑sections；最终交付排除sections copy、大纲和所有未完成占位。

本轮Git暂存覆盖已有跟踪文件变更、当前论文与基线副本、根目录约定及权重来源/配置/词表/哈希；不执行commit或push。保留此前/Q1/、/Q3/忽略规则，两问工程不因本次暂存新增纳入Git。增加复核报告、Q3_temp、final_release、大模型权重及递归LaTeX缓存忽略规则，文件原地保留。Git暂存不是完整仓库备份，也不替代正式提交。

恢复与表占位后的共享稿编译通过，PDF已同步latex/main.pdf；核对三问两处副本均与插图前快照相同，PDF包含2处图占位、3处表占位，无未定义引用、重复标签或Overfull。构建输出在/home/yz/temp/latex_table_placeholder_build。

## sections copy固定为核验时原稿（2026-09-26，最新约定）

按用户澄清，latex/sections copy仅保存q1.tex、q2.tex、q3.tex，作为后续写作的固定参照，不随sections同步修改。已恢复至2026-09-26 08:55文稿核验时的共享正文：Q1/Q3取统一参考文献前归档，Q2取当前仍未改变的已核验正文；三份SHA256分别严格匹配复核报告/Q1_Q2_文稿核对_20260926/build_check.json中的source_sha256，Q3亦匹配其独立document_alignment_summary.json的paper_sha256。该版本先于统一BibTeX及后续图占位，保留其原有引用写法与文献内容，用于内容参照，不接入main.tex、不作为独立编译入口。

不能将Git初始化版本视为三问原稿：当时Q1/Q3只是空占位，Q2亦未包含后续核验修正。本次恢复的是可确证的已核验原稿，不声称恢复作者最早写作版本。参考目录原有frontmatter.tex已移出，去向见temp.md；当前sections及main.pdf均未改动。后续仅改sections，查证可对照固定副本和实际代码；最新复验若发现科学事实变化，应明确记录差异，不静默覆盖参考副本。

## 当前版本重新建库（2026-09-26，最新Git约定）

用户要求以当前工程作为新仓库首次提交。旧.git完整移至`/home/yz/temp/数学建模比赛_旧Git_20260926T112231Z/.git`，回查去向见temp.md；当前目录重新git init，初始分支main，不继承旧历史、不配置远端。重新编写.gitignore，取消Q1/Q3整目录忽略，将三问代码、配置、正式模型、结果、冻结证据及论文工作稿/sections copy纳入版本管理。Q1现有工程内原视频亦保留，以维持冻结材料的完整性；题目/E题数据下官方大数据、公共预训练大权重、复核报告运行产物、Q3_temp、final_release、本机环境及共享LaTeX编译缓存不纳入新提交，均原地保留。公共权重来源、哈希、配置和词表纳入提交。新仓库是工程版本基线，不是完整数据镜像，也不是最终上传包；新位置运行仍需准备忽略的外部数据和公共权重。此前“只暂存、Q1/Q3忽略”的约定被本条替代。

## 项目级论文技能（2026-09-26）

按用户明确要求将第三方技能安装于`.agents/skills/`，仅用于本项目的科学写作、配图及PDF检查。此目录内SKILL.md、上游参考文档、示例与许可证属于用户授权安装的技能包，作为说明文件管理规则的限定例外；不得借此新增项目操作报告。安装未改MS依赖、正式论文或sections copy。技能从下一轮可发现；按任务选择，不要求每次全部使用。

- `pdf`：来源 https://github.com/openai/skills/tree/main/skills/.curated/pdf；安装时SKILL.md SHA256 `d108cf2b36355ab37eb5962933f4d09785ec002f3105c506129320209306b9d2`。
- `scientific-writing`：来源 https://github.com/K-Dense-AI/scientific-agent-skills/tree/main/skills/scientific-writing；安装时SKILL.md SHA256 `f6026e7d79cd3133e9343a7d6e6c5e06f4ad061888efb6a73fcb95e073eebf67`。
- `scientific-visualization`：来源 https://github.com/K-Dense-AI/scientific-agent-skills/tree/main/skills/scientific-visualization；安装时SKILL.md SHA256 `f7c7f9a2350ea02db2db55cd28921a54c74b089f6762f1b0b63a13b8f6eeec33`。

适用边界：项目题面、用户约定和本文件优先，保留gmcmthesis/XeLaTeX/BibTeX工作流；技能的期刊模板、临床报告指引不直接套用于数模竞赛。继续使用既有代码、正式结果及核验记录支撑正文，不凭技能填造结果、引用或完成状态。技能自带示例不代表本项目实测。环境安装统一经requirement.md和MS处理，不运行示例中的uv隔离环境或版本升级；无需为安装技能预装可选依赖。中间文件写/home/yz/temp/，不永久删除；不另建claims/README等重复工程记录，不将正文上传外部服务。技能工具检查不替代科学核验与PDF目视检查；上游自引建议不自动写入论文，文献仍按实际支撑关系在全文审查时核实。

## 前置两章与三张表完善（2026-09-26）

按用户授权采用子代理撰写、独立内容审阅和主代理编译目视检查。仅完善latex/sections/frontmatter.tex：背景及三问任务、总体思路、附件用途、输入接口、符号及评价口径。三处表占位替换为可编辑LaTeX表：数据用途、主要符号、评价指标。两个图占位仍明确标为待绘制。数据划分3395/728/727核对Q2接口审计与正文；区分Q2重算BERT且声画标准化、Q3预计算text且三模态标准化，区分Q1物理时间及自建维度和官方对齐位置；专项集不报告无标签指标，Q2 test非完全盲测。未宣称Q3媒体定位已完成。

独立审阅未发现必须修正的科学矛盾；主代理检查前4页和Q1起始第5页，表格和图注无遮挡溢出。XeLaTeX/BibTeX编译70页，最终日志无未定义引用、重复标签或Overfull，已同步latex/main.pdf；构建与渲染页位于/home/yz/temp/frontmatter_review_build。三问正文及sections copy全部SHA256保持编辑前一致。本轮为前置稿完善，尚非整篇最终验收；剩余两幅示意图、摘要、全文评价、Q1/Q2逐节润色及文献审查继续待办。
