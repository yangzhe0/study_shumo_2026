# 项目必读与强制操作约定

所有 AI 在本目录及子目录执行操作前必须读取本文件。本文件是唯一当前工程说明、运行约定和任务状态入口；用户指定的根目录 `requirement.md` 是唯一环境依赖与可复制命令入口。迁移去向只记在根目录 `temp.md`。

## 文件与说明管理（强制）

- 环境依赖仅维护根目录 `requirement.md`，这是用户指定的例外，不再另建sh、requirements.txt或environment目录。
- 禁止在任意子目录新增 README、说明、总结、审查报告、workboard、计划等说明类 Markdown，也不允许换成其他文件名继续散落。新增操作说明、结论和待办直接更新本文件对应部分。
- 不再为每次工具运行建立说明文档。计算输出用 JSON、CSV、日志等实际产物；不得把说明文章改后缀为JSON来绕过本规则。
- 实验快照中的历史文档保持原始内容，不视为当前入口；论文正文、直接参与生成论文的写作源、字体/第三方许可证与来源文件保留其用途，不作为项目操作说明。写作仍归 `latex/`，不在代码目录新建论文副本。
- 闲置内容移动到 `/home/yz/temp/`，禁止直接永久删除。唯一迁移记录为 `temp.md`，记录原路径和新路径。不得再新增迁移报告或清单文档。
- 当前整理覆盖公共顶层及Q1、Q2、Q3。全项目后续新增文件遵守上述规则。
- 修改文件位置前检查运行时引用、生成程序和当前完整性清单；修复有效引用并验证。历史实验配置、快照与输入哈希不能为清理而改写。

## 目录职责

|目录/文件|用途|
|---|---|
|`Q1/`、`Q2/`、`Q3/`|各问代码、配置、正式结果和必要实验依据|
|`latex/`|三问共用论文；每问一个section，图片在figures/Q1、Q2、Q3|
|`题目/`、`数论坛/`|官方题面、原附件与反馈，只读原始数据|
|`weights/`|公共预训练模型、来源记录与哈希|
|`requirement.md`|唯一环境依赖文件，包含激活、完整版本与安装代码框|
|历史复核材料|已移出工作区，回查位置见temp.md；当前Q3正式验收依据保留在Q3/runs/|
|`AGENTS.md`、`temp.md`|唯一工程说明及唯一迁移去向记录|

顶层旧`picture/`为历史候选图，已移入temp；Q1/Q3内部正在使用的图源不属于该目录。原why/yz保留于`/home/yz/temp/Q3_作者原始材料_20260926/`，不能用它们作为当前运行依赖。

## 公共环境与依赖

在项目根目录按 `requirement.md` 的“当前服务器”代码框激活MS。安装与激活命令、Conda构建和Python包版本都在该文件内，不依赖独立脚本或requirements文件。

- Q1/Q2/Q3共用 `/home/yz/.conda/envs/MS`，不新建环境，不恢复旧venv路径。公共权重从同级weights读取。
- 现有MS无需重装；新机安装段仅用于MS不存在时。安装成功不等于各问复验通过。
- 新依赖先核对版本约束，使用MS的 `python -m pip` 安装，并同步 `requirement.md` 内的清单、验证受影响问题。
- Q3现用说明及命令以本文件和 `requirement.md` 为准；作者原件与实验快照仅用于来源追溯。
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

`reproduce`从锁定输入重聚合，要求数组及dtype完全一致；`full-reproduce`从100条原视频重新提取、审计和按历史协议运行ASR，再严格比较。MS锁定重聚合已通过；两次服务器原视频推理的最终2,800数组相同。Q1以服务器当前正式版本为基准。证据在`/home/yz/temp/复核报告_20260926T133546Z/Q1_MS_20260926/`。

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

复验数据在`/home/yz/temp/复核报告_20260926T133546Z/Q2_MS_20260926/full_replay_20260926T054950Z/`，以`artifact_review.json`、`training_comparison.json`及`frozen_valid_comparison.json`为证据。正式模型仍取`Q2/model/docs/final_freeze.json`指定的历史权重；正式30条预测为`Q2/model/outputs/final_delivery/20260925T143008492352Z/attachment3_predictions.csv`，SHA256为`168f19d3370ed3e97176656bcb04d76dfb5ec4342bbecc71500b427569d076de`。

Q2可以进入封包；最终压缩包尚未验收。旧环境、BERT缓存与完整重训目录不进入包。题面四项有证据，但不能声称attention独立收益或附件3准确率。Q2/Q2为正式入口使用的支撑模块，暂不为目录好看改写冻结导入链。

## Q3正式入口与验收状态（2026-09-26）

正式工程为`Q3/`，使用公共MS、现有Q1语音定位工具及公共weights。冻结情感预测模型仍为M3、alpha=0.75、seed=42，模型与标准化参数不变。`run.py`保留预测、验证、训练、解释、归因、绘图与作者稿编译入口，并接入完整媒体重建和正式结果验收。

正式结果为`Q3/submission/attachment4_predictions_explanations.csv`、`results.json`、`evidence.html`及`media/`。本次在正式Q3从原始附件4视频完整重跑：20条预测、40个关键窗口复算通过，1380项预测/干预字段最大数值差为0；17条文本主导样本的34个目标映射原文，05/13/14的6个音视频目标均通过短语定位，输出6段WAV、18张实际PTS帧和20张解释卡。Shapley/IG科学列保留既有核验结果，本次没有重新训练或重算Shapley/IG。

13、14均已通过所需目标的短语级定位。13分类片段为4.6025–5.6650秒。逐词边界的不确定性和can/could识别差异随结果保留；时间用于语义回看，不声称恢复原特征提取器的池化边界，也不报告未经人工真值测量的定位准确率。文本主导样本的可选媒体诊断不作为其原文证据通过的条件。

计算依据位于`Q3/runs/release_20260926_final/`：`verification.json`与`publication_verification.json`记录完整验收，`inference/frozen_comparison.json`记录数值比较，`refined/refined_policy_tests.json`记录14项反例/偏移检查，`tamper_tests.json`记录实际验收器拒绝时间与采样范围篡改。`config/current_delivery.json`指向当前运行，`source_manifest.json`锁定计算输入，`MANIFEST.json`锁定正式工程内容（不含动态runs目录）。运行命令统一见requirement.md。

用户指定的写作参考稿为`latex/sections copy/q3.tex`，内容与本次正式结果一致，保留现有章节结构。`latex/sections/q3.tex`由后续论文整合工作处理。本次未将参考稿接入正文，也不代替三问最终上传包的生成、体积检查与解压验收。
## 共同待办和核验要求

- 已完成：Q2 MS训练/推理复验审阅；公共权重路径统一。
- 待完成：三问论文最终合并、真正生成上传包并检查匿名/路径/缺件/总附件≤50MB。
- 原数据、历史结果保留；新实验用独立目录。必须区分运行成功、统计相同、数值容差符合、逐元素相同，不得放宽检查或替换输入冒充复现通过。
- 历史说明归档去向查根目录`temp.md`；需要其中细节时读取归档，不将其复制回各层目录。

## Q1/Q2最终代码复验（2026-09-26）

按本轮分工仅复核Q1/Q2，未改算法、代码、冻结模型、正式结果或依赖。现场环境为`/home/yz/.conda/envs/MS`，未发现名为MSP的环境；`python -m pip check`通过。扫描51个运行代码/配置文件，未发现Windows盘符、旧用户目录、旧venv或归档目录的硬编码依赖；静态扫描与现场运行不替代最终压缩包异地解压验收。用户指定的根目录`两台机器协同台账.md`仅回填Q1/Q2最终状态，Q3交由另一方维护。

本轮计算输出在`/home/yz/temp/复核报告_20260926T133546Z/Q1_Q2_最终代码复验_20260926T120000Z/`，实际执行时间以`integrity_paths.json`和`q2_comparison.json`中的UTC字段为准；目录后缀仅为批次标识。`execution.json`记录六项命令、退出码和耗时，对应日志均保留。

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

核对程序及实际产物在`/home/yz/temp/复核报告_20260926T133546Z/Q1_Q2_文稿核对_20260926/`：`check_paper.py`、`paper_checks.json`、`paper_checks_initial.json`、`figure_sync.json`与编译日志。初检记录保留了9张Q1旧图和1项Q2历史源码哈希不一致，最终检查分别通过图件同步与历史源码/结构核验解决，没有放宽数值检查。当前属于文稿与证据对齐，不代表摘要、整体结构、匿名性、总页数或最终上传包已验收。

## Q3文档与代码对齐复核（2026-09-26）

按用户分工核查共享`latex/sections/q3.tex`，12张表的数值/配置口径和12张引用图已对照正式Q3；247项数值重算与1496项分类/回归最大影响窗口检查通过。最终Accuracy 63.46%、Macro-F1 61.61%、MAE 0.6025、Pearson 0.6363与冻结结果一致；均值、样本标准差、最大值、验证集/附件4和712/710配对分母未混用。典型局部图的柱高为覆盖窗口影响均值，选窗为单窗口最大影响，二者已在图注区分。现有主PDF的Q3核心数值也与源稿一致。

证据在`/home/yz/temp/复核报告_20260926T133546Z/Q3_document_alignment_20260926/`的`document_alignment_summary.json`、`document_numeric_audit.json`、`window_checks.json`和实际图件总览；用户指定的`两台机器协同台账.md`仅追加Q3本轮结果。未改模型、代码、冻结数值或共享论文；历史候选/稳定性表为保留记录复算，不称为本轮重训。允许正常浮点/舍入差，不追求渲染字节相同。全稿排版整合和最终上传包验收仍待完成。

本轮共享入口XeLaTeX三次编译完成，输出66页，最终日志无未定义引用、重复标签或Overfull警告；抽查第17页Q1关键图、第32页交互公式及第43页30行结果表显示正常。核对版保存于`/home/yz/temp/复核报告_20260926T133546Z/Q1_Q2_文稿核对_20260926/main.pdf`，并同步到`latex/main.pdf`；旧共享PDF归档路径见temp.md。构建源/PDF哈希及页面检查见`build_check.json`。保留模板字体/选项提示，未据此宣称全文最终格式验收。

## LaTeX旧稿归档与配图依赖补齐（2026-09-26）

按用户要求，将`latex/main_q1_checked.tex`、`latex/generated_q1_review/`、`latex/README.md`移入`/home/yz/temp/latex_旧检查稿_20260926T0910Z/`，迁移去向逐项记于temp.md；保留Git已跟踪的Q1/Q3图目录`.gitkeep`。当前main.tex未引用上述旧稿。`Q1/src/build_team_preview.py`是生成旧检查副本的历史入口，产物已归档，后续共享论文不使用该入口；脚本未被当前共享编译调用，保留冻结源码不改写。旧outline及编译缓存不在本次指定迁移范围。

配图规范从latex移至用户指定的根目录`E题科研配图统一规范.md`，只保留视觉与工具选用规则，环境版本/安装命令统一指向requirement.md；旧顶层picture目录建议也改为现有各问图源和latex/figures路径。

MS补装8个工具包：seaborn、graphviz、SciencePlots、adjustText、tslearn、shap、captum、plotly，并新增7个依赖包，所有原有包版本均未改变。OpenCV沿用opencv-contrib-python 4.11.0.86，不重复安装提供cv2的headless包；系统dot已存在。精确版本及新机系统Graphviz安装已同步requirement.md。依赖解析、安装日志、版本前后比较及功能产物保存在`/home/yz/temp/复核报告_20260926T133546Z/配图库安装_20260926/`。pip check、绘图/Graphviz SVG/DTW/IG/SHAP对象/Plotly功能检查、Q2四项自检和Q1完整性校验通过；未据此声明重新训练或Q3全量推理已重跑。

当前参考文献采用手写thebibliography：Q3章尾保留主文献表，main.tex在其末尾接入latex/q1_bibitems.tex中的openSMILE、MediaPipe与Whisper三条文献，BERT复用已有共享键。references.bib和gmcm.bst属于未接入的BibTeX候选库/样式，保留但修改它们不会更新当前PDF；后续如统一到BibTeX，需整体切换文献入口，不能与当前手写表重复叠加。

## 全文参考文献统一（2026-09-26，取代前述手写文献入口）

按用户确认，当前共享论文仅使用`latex/references.bib`统一维护三问文献；`latex/main.tex`在全文末尾调用`bibliographystyle{gmcm}`和`bibliography{references}`。正文统一使用cite键，Q1三个带q1前缀的键已统一，BERT共享同一条目；Q3章尾手写文献表已移除。`latex/q1_bibitems.tex`已归档，去向见temp.md。独立历史Q1论文包未更改，不能作为共享稿文献入口。

库中17条记录，当前正文引用11条，其余6条保留为未引用候选，不使用nocite强制列入。Q3原有文献信息按原稿迁入，未声称本轮完成全文文献真实性/支撑关系审查；Q2当前尚无cite，后续全文审查需按实际方法补齐来源。openSMILE及MediaPipe文档未提供明确出版年份，保留访问日期2026-09-26，BibTeX两项空年份提示留待核实，不编造出版年份。

模板gmcm.bst的series/volume/booktitle分支原有多余and及缺失if$，已修复并保留修改前备份，同时启用URL/DOI/note显示配置。latexmk完成XeLaTeX/BibTeX编译，66页，唯一文献表含11条；最终无未定义引用、重复标签或Overfull警告，main.pdf已同步。证据为`/home/yz/temp/复核报告_20260926T133546Z/全文参考文献统一_20260926/verification.json`及编译日志。后续在latex目录运行`latexmk -xelatex main.tex`自动更新文献；持久修改应编辑references.bib，不编辑生成的bbl。

## LaTeX写作目录与大纲（2026-09-26）

目录命名保持现有统一约定：`latex/sections/`存正文，`latex/figures/Q1/`、`Q2/`、`Q3/`存各问图片，题号与工程保持一致；用户指定`latex/大纲/`存写作过程材料。已将latex根目录全部outline.*移入该目录，去向记于temp.md；大纲已注明待确认，并更新文献统一已完成的状态。大纲独立编译，不由main.tex引用；最终交付必须排除整个`latex/大纲/`，后续不再使用时移入/home/yz/temp/而非永久删除。此次不改正式论文章节结构，先与用户确定大纲再写作。

## 交付清单勾选口径确认（2026-09-26）

用户确认：清单1.2的“换机器后仍可运行”指从作者机器迁移到当前服务器并通过MS复验，保留完成状态；最终交付包独立解压验收仍按Phase 5另行执行。2.1的各问完整闭环已勾选；2.2的整体完成标准及4.1名称一致待全文整合核验完成。3.2图片编号、公式编号、引用格式按当前稿已完成勾选，表格格式、字体和文献来源补全仍待办。下一步先确认3.1大纲，以latex/大纲/outline.tex为讨论稿，尚未确认正式结构。

## 论文大纲重新细化口径（2026-09-26）

用户最新要求：以latex/大纲/参考文件.md中的往届作品作为行文逻辑和目录组织参考，不复制其文字、模型或结论；原outline.tex/PDF不再作为新大纲的约束。根据当前题面、Q1/Q2/Q3代码及已核验结果重新讨论章节安排，允许细化各问内部结构，后续统一文风并补充正文。本轮已阅读参考作品目录与正文组织、官方题面、三问共享正文及实际入口/核心代码，提出新大纲供确认；尚未改写正式正文，3.1仍待确认。Q3写作以正式结果及sections copy/q3.tex为参照。

## 全文前置稿与配图占位（2026-09-26）

按用户要求新增latex/sections/frontmatter.tex并接入main.tex，补写背景、任务关系、附件用途与基本约定的前置草稿；保留三问内部章节及既有结果。新增共用latex/figures/example.png及6处待绘制图：全文任务关系、附件数据流、Q1时间聚合、Q1掩码填充、Q2训练冻结流程、Q3局部干预。图注明确绘图要素，均标“待绘制”，占位不代表实验或媒体映射完成；最终交付前必须替换或移除全部占位。Q3本轮仅在共享正文增加流程示意占位，未改其工程。旧正文和PDF备份去向见temp.md；大纲最终确认仍未勾选。

占位工作稿已用XeLaTeX/BibTeX编译通过并同步latex/main.pdf，共71页；6处待绘制标记均出现在PDF中，最终日志无未定义引用、重复标签或Overfull。构建日志和中间文件位于/home/yz/temp/latex_placeholder_build及同名.log；模板字体提示和既有两项文献年份提示仍保留。

## 写作基线副本与Git暂存（2026-09-26）

用户要求保留修改前正文并允许后续改写sections。现场新建的latex/sections copy与含占位图的sections相同，因此先将两处当前文件完整备份至temp，再从论文图占位前_20260926T104035Z备份恢复两处q1.tex/q2.tex/q3.tex，逐字节相同。此处“修改前”指上一轮图占位前、已完成数值及统一文献修订的共享正文，不回退到旧Git初稿。三问中的4处新增图占位随恢复撤回，原有图表保持；前置稿保留2处图占位，新增3处表占位，均复用figures/example.png并在标题注明内容。sections copy作为基线保留，后续正文仅编辑sections；最终交付排除sections copy、大纲和所有未完成占位。

本轮Git暂存覆盖已有跟踪文件变更、当前论文与基线副本、根目录约定及权重来源/配置/词表/哈希；不执行commit或push。保留此前/Q1/、/Q3/忽略规则，两问工程不因本次暂存新增纳入Git。增加复核报告、Q3_temp、final_release、大模型权重及递归LaTeX缓存忽略规则，文件原地保留。Git暂存不是完整仓库备份，也不替代正式提交。

恢复与表占位后的共享稿编译通过，PDF已同步latex/main.pdf；核对三问两处副本均与插图前快照相同，PDF包含2处图占位、3处表占位，无未定义引用、重复标签或Overfull。构建输出在/home/yz/temp/latex_table_placeholder_build。

## sections copy写作参照（2026-09-26，当前约定）

`latex/sections copy/`仅保存q1.tex、q2.tex、q3.tex，供后续写作参照，不接入main.tex。Q1/Q2保持既有核验原稿；按用户最新要求，Q3采用本次已验收的完整证据链参考稿。后续正文编辑在`latex/sections/`进行，不自动反向同步参考目录。最终上传包排除sections copy。

## 当前版本重新建库（2026-09-26，最新Git约定）

用户要求以当前工程作为新仓库首次提交。旧.git完整移至`/home/yz/temp/数学建模比赛_旧Git_20260926T112231Z/.git`，回查去向见temp.md；当前目录重新git init，初始分支main，不继承旧历史、不配置远端。重新编写.gitignore，取消Q1/Q3整目录忽略，将三问代码、配置、正式模型、结果、冻结证据及论文工作稿/sections copy纳入版本管理。Q1现有工程内原视频亦保留，以维持冻结材料的完整性；题目/E题数据下官方大数据、公共预训练大权重、复核报告运行产物、Q3_temp、final_release、本机环境及共享LaTeX编译缓存不纳入新提交，均原地保留。公共权重来源、哈希、配置和词表纳入提交。新仓库是工程版本基线，不是完整数据镜像，也不是最终上传包；新位置运行仍需准备忽略的外部数据和公共权重。此前“只暂存、Q1/Q3忽略”的约定被本条替代。

## 项目级论文技能（2026-09-26）

按用户明确要求将第三方技能安装于`.agents/skills/`，仅用于本项目的科学写作、配图及PDF检查。此目录内SKILL.md、上游参考文档、示例与许可证属于用户授权安装的技能包，作为说明文件管理规则的限定例外；不得借此新增项目操作报告。安装未改MS依赖、正式论文或sections copy。技能从下一轮可发现；按任务选择，不要求每次全部使用。

- `pdf`：来源 https://github.com/openai/skills/tree/main/skills/.curated/pdf；安装时SKILL.md SHA256 `d108cf2b36355ab37eb5962933f4d09785ec002f3105c506129320209306b9d2`。
- `scientific-writing`：来源 https://github.com/K-Dense-AI/scientific-agent-skills/tree/main/skills/scientific-writing；安装时SKILL.md SHA256 `f6026e7d79cd3133e9343a7d6e6c5e06f4ad061888efb6a73fcb95e073eebf67`。
- `scientific-visualization`：来源 https://github.com/K-Dense-AI/scientific-agent-skills/tree/main/skills/scientific-visualization；安装时SKILL.md SHA256 `f7c7f9a2350ea02db2db55cd28921a54c74b089f6762f1b0b63a13b8f6eeec33`。

适用边界：项目题面、用户约定和本文件优先，保留gmcmthesis/XeLaTeX/BibTeX工作流；技能的期刊模板、临床报告指引不直接套用于数模竞赛。继续使用既有代码、正式结果及核验记录支撑正文，不凭技能填造结果、引用或完成状态。技能自带示例不代表本项目实测。环境安装统一经requirement.md和MS处理，不运行示例中的uv隔离环境或版本升级；无需为安装技能预装可选依赖。中间文件写/home/yz/temp/，不永久删除；不另建claims/README等重复工程记录，不将正文上传外部服务。技能工具检查不替代科学核验与PDF目视检查；上游自引建议不自动写入论文，文献仍按实际支撑关系在全文审查时核实。

## 前置两章与三张表完善（2026-09-26）

按用户授权采用子代理撰写、独立内容审阅和主代理编译目视检查。仅完善latex/sections/frontmatter.tex：背景及三问任务、总体思路、附件用途、输入接口、符号及评价口径。三处表占位替换为可编辑LaTeX表：数据用途、主要符号、评价指标。两个图占位仍明确标为待绘制。数据划分3395/728/727核对Q2接口审计与正文；区分Q2重算BERT且声画标准化、Q3预计算text且三模态标准化，区分Q1物理时间及自建维度和官方对齐位置；专项集不报告无标签指标，Q2 test非完全盲测。

独立审阅未发现必须修正的科学矛盾；主代理检查前4页和Q1起始第5页，表格和图注无遮挡溢出。XeLaTeX/BibTeX编译70页，最终日志无未定义引用、重复标签或Overfull，已同步latex/main.pdf；构建与渲染页位于/home/yz/temp/frontmatter_review_build。三问正文及sections copy全部SHA256保持编辑前一致。本轮为前置稿完善，尚非整篇最终验收；剩余两幅示意图、摘要、全文评价、Q1/Q2逐节润色及文献审查继续待办。


## 当前目录整理状态（2026-09-26）

用户指定的Q3_temp和全部复核报告已移出项目目录，原目录不保留链接；迁移去向统一见temp.md。正式Q3继续使用Q3/runs/release_20260926_final及submission内的计算依据与结果，不依赖已归档的候选目录。历史快照和原始来源记录保持原样。final_release现为空目录，封包、50MB及解压验收仍待完成。

归档后检查：Q1 verify通过（1705个工程文件、19个公共权重文件），Q2四项selftest通过，Q3 verify含正式媒体结果核验通过；requirement.md内140项固定版本与MS安装值一致，pip check通过。当前服务器运行及环境项已在交付清单勾选；全文定稿、最终PDF与上传包验收按实际进度保留待办。本轮仅迁移材料、更新索引及清单，没有修改三问模型、代码或预测结果。


## 全文改写与候选配图工作稿（2026-09-26）

本轮在sections内完成三问第一轮行文调整，新增摘要与全文评价草稿并接入main.tex；sections copy保持参考用途。Q3原始内容回溯及后续案例采用最新参考稿的已验收口径，配图来源指向release_20260926_final。未修改模型或正式预测结果。

按用户“多图多字、先放example供绘图者判断”的要求，新增14处候选配图（Q1五处、Q2四处、Q3五处），复用figures/example.png。图注明确建议内容、数据或代码依据及解释边界；绘图者后续决定绘制或删除。前置两处占位已替换为任务关系及数据用途示意图，生成源在latex/figures/common/draw_overview.py。这些示意图不表示新增实验。

共享稿XeLaTeX/BibTeX编译通过，共78页，已同步latex/main.pdf；最终日志无未定义引用、重复标签或Overfull，抽查摘要及若干候选图、Q3媒体回溯页布局。Q1/Q2表格和公式数值序列与改写前快照一致；该结构检查不代替重新运行模型。构建及检查产物在/home/yz/temp/full_paper_rewrite_build/。本轮为扩充工作稿，全文文献支撑审查、逐节精修、候选图取舍及最终排版仍待完成，不视为最终交付验收。


## 2026 模板迁入（2026-09-26）

按用户指定采用temp内Huawei_Cup_2026_Mathematical_Modeling_latex-main的类文件及logo2026/title2026资源，恢复模板封面、标题摘要页和目录；旧layout覆盖已归档，去向见temp.md。修复上游标题条件语句，代码字体改用Linux现有Latin Modern Mono，中文使用Fandol。学校、队号与队员字段保持空白，待实际填写。沿用已修复的共享gmcm.bst及references.bib，避免恢复旧样式缺陷。

图片仍在figures/Q1、Q2、Q3；sections/q1.tex、q2.tex、q3.tex原本即可由模板input，不需合并或重写。Linux等价编译命令统一写入requirement.md；不引入遍历所有tex或永久删除缓存的上游BAT/SH脚本。新模板工作稿72页，封面和摘要页已目视检查，正文候选配图保留；未声称官方格式或最终交付验收完成。


## 官方格式、身份封面与主文件改名（2026-09-26，最新入口）

已读取题目/要求内格式规范、官方模板、上传手册和AI使用规定，以及题目/个人信息.md。当前共享入口改为latex/E26108560180.tex，输出同名PDF，取上传手册“题号+队号”规则；此前main.tex/main.pdf为历史名称。摘要页从1起连续页脚居中编号，取消目录使摘要下一页直接进入正文，无页眉，正文采用小四宋体单倍行距，标题沿用三号黑体、一级标题四号黑体居中。候选图仍保留，故此稿不是最终提交定稿。

个人信息填入metadata.tex，仅由单独生成的封面展示（上海工程技术大学、26108560180、杨哲/邱宇强/王恒岳）；匿名论文启用withoutpreface，不含身份封面。latex/封面.tex及封面.pdf供本地保存，不合并进匿名论文。抽取正文文本未发现上述身份字段；已目视检查封面、摘要和正文起始页，编译无Overfull或未定义引用。此检查不是全文件匿名验收。

旧主文件及缓存、template_compat.tex已归档，修复代码并入主入口，去向见temp.md。保留sections及figures、参考文献库和样式、metadata、latexmk配置；sections copy及大纲仍为用户约定的写作参照，不属于匿名交付包。未按“与模板不同”误删正文和证据图。

AI使用规定还要求按真实使用情况标注辅助数据分析/编程的工具、型号、机构及发布日期，并由队员理解核查、用自身语言表达。现阶段尚未完成全文与全部程序的AI使用标注核验，不编造工具发布日期或宣称该项已完成；后续按实际使用记录补齐。


## 图3.2词元聚合候选图（2026-09-26）

按用户要求仅在服务器公共MS环境中生成，依据根目录E题科研配图统一规范；当前正文图3.2的必要性评价为建议保留、优先级中等。统一例句为“I really overrated this movie”，公共weights/bert现场分词得到over与##rated，word_id均为2；特殊词元为−1，不进入原词均值。六种候选A–F尚未选定，未替换正文占位。源码在Q1/authoring/picture/src/token_to_word/，单文件HTML、六套可编辑SVG、600 dpi PNG与机器校验产物在latex/figures/Q1/token_to_word_candidates/。字体使用服务器Noto Sans CJK SC和STIX，HTML/SVG内嵌字体；SVG由MS Python与Node生成，PNG用服务器librsvg/Cairo渲染。六个单图弹窗及165 mm预览已检查，1920×1080下文本包围框无重叠。本轮本地候选文件已按用户要求删除，仅通过SSH转发预览服务器文件。


## 2026论文模板格式修正（2026-09-26，覆盖此前“无封面、无目录”工作稿）

按用户要求恢复2026模板原生maketitle完整输出：封面、题目摘要关键词页、目录、正文位于同一份latex/E26108560180.pdf，页码从摘要页1开始，封面不显示页码；目录从2继续。封面中学校和参赛队号在信息栏内水平居中；队员姓名居中，前面的1/2/3编号固定在姓名栏左侧。Q1/Q2/Q3仍各自位于sections/q1.tex、q2.tex、q3.tex，图片目录结构不变。此前分离封面和取消目录的说明属于已撤销的历史尝试，不是当前论文状态。

核对官方Word模板：题目标签、摘要标签、关键词标签的东亚字体为“隶书”，字号36半点即18pt。服务器现已提供真正的中文LiSu，文件在/usr/local/share/fonts/chinese/LiSu.ttf，项目latex/LiSu.ttf亦保留；gmcmthesis.cls的fandol分支将lishu指定为LiSu，三个标签均能显示。先前误用的Noto Sans Lisu属于另一种文字，已撤销。封面信息表居中排版。

XeLaTeX/BibTeX编译成功，PDF 72页；目视检查前3页，PDF字体检查确认嵌入LiSu，无未定义引用和Overfull。构建与预览在/home/yz/temp/latex_template_check_20260926/。当前仍为含候选图的工作稿，最终格式和匿名性需要在全部内容定稿后再验收。


## 论文标题、图注与行距调整（2026-09-26，当前排版）

按用户目视反馈统一三级标题：一级四号黑体居中，二级小四黑体左对齐，三级小四宋体加粗并缩进1.5em，分别设置段前段后间距。图片图注由小四宋体改为五号黑体；表格标题沿用原口径。正文维持小四宋体，LaTeX基线伸缩由1.0调为1.18改善视觉行距。目录中二、三级编号栏宽分别从3.5/4.5em收至2.6/3.4em，缩短编号与标题的留白；较长三级编号已目视检查。前置任务示意图宽度由0.88调为0.76行宽，使图及图注回到正文页。

XeLaTeX/BibTeX编译通过，工作稿共78页；目视检查目录、正文起始页、图注和三级标题页，无未定义引用或Overfull。新版PDF已同步到latex/E26108560180.pdf，构建和页面预览位于/home/yz/temp/latex_typography_20260926/。当前候选图仍待取舍和绘制，最终格式验收仍需全文定稿后进行。


## 最新图宽和行距约定（2026-09-26）

按用户纠正，前置任务示意图恢复原来的0.88\linewidth，不再为排版擅自缩放图片。正文LaTeX基线伸缩从1.18略增至1.22；此次未调整其他图片尺寸、标题、图注或目录。论文重编译成功，输出仍位于latex/E26108560180.pdf；此前0.76图宽及1.18行距属于历史尝试，以本条为准。


## 图3.2选定Version E并待审核（2026-09-26）

用户已选定极简Version E。按要求移除图内底部“Example verified…”与“Symbols denote…”两行说明，画布从1120×540收至1120×470；保留特殊词元排除说明、词位关系和公式。修订SVG、600 dpi PNG及单图审核页面version_E_review.html仍在latex/figures/Q1/token_to_word_candidates/，源码同步更新。上一版保存在/home/yz/temp/token_to_word_E_before_edit_开头的目录。本次未改LaTeX正文或插入图片，等待用户审核确认后再接入。


## 图3.2 Version E 中文精简修订（2026-09-26）

按用户审核意见移除左侧四个英文层名和底部特殊词元英文说明，改在[CLS]、[SEP]对应位置用灰色“不聚合”标记；原文词、子词、向量和词级结果使用统一低饱和蓝色底卡，重点词颜色稍深。服务器MS环境重生成可编辑SVG、600 dpi PNG及version_E_review.html供审核，仍未插入LaTeX正文。


## 图表注统一与模板清单（2026-09-26）

按用户要求，gmcmthesis.cls中table caption由小四宋体改为与figure caption相同的五号黑体，间距同为6pt；没有调整图片尺寸。使用当前latex/E26108560180.tex重编译成功，当前正文行距取该文件中用户设置的1.35。抽查同页图注、表注及表格可读，编译日志无未定义引用或Overfull。PDF已同步到latex/E26108560180.pdf（86页）。交付前的清单.md任务3.2的表格格式、字体及模板格式调整已勾选；最终提交前的图表编号、参考文献、LaTeX错误等全稿验收项仍按实际进度单独核对。


## 正文文献引用上标（2026-09-26）

用户指出当前正文文献序号与正文同字号。共享入口latex/E26108560180.tex现对natbib启用numbers、super、square、sort&compress，正文\cite显示为方括号数字上标；统一references.bib、gmcm.bst及文献表内容不变。按requirement.md中的Linux命令编译成功，共86页，抽查正文第5页CMU-MOSEI后的[1]已为上标，最终日志无未定义引用或Overfull。PDF已同步。


## 图3.2候选已接入正文（2026-09-26）

用户确认采用中文精简、蓝色底卡版Version E。正式PNG已复制为latex/figures/Q1/token_to_word_E.png，替换sections/q1.tex中原词元聚合候选图位置；图注改为中文正式表述，并将WordPiece井号写为LaTeX可编译的\#\#rated。服务器E26108560180.tex使用latexmk/xelatex重新编译通过，输出86页；当前自动编号为图3.4（前序图件导致），对应位置为问题一文本上下文表示小节。LaTeX正文已完成接入。


## 官方身份信息口径纠正（2026-09-26，最新）

经重新核对题目/要求中的2026年官方论文模板、格式规范和上传手册，官方模板首页为填写学校、参赛队号和三位队员姓名的封面；上传手册要求按模板生成并上传题号+队伍编号命名的完整PDF。格式规范所说“论文中不能有任何可能显示答题人身份的标志”应落实为封面以外的摘要页、目录和正文不再出现身份标志，不能将封面删去。当前latex/E26108560180.pdf为含封面的同一份文件；抽取第2页至末页文本未检出学校、队号和三位队员姓名。交付前的清单.md最终冻结条目已据此改正，5.1中的PDF示例名也改为E26108560180.pdf。旧“匿名论文不含身份封面”“无姓名/学校/队伍信息”表述属于已纠正的历史口径。最终提交前仍要对整份PDF做完整核查。

## LaTeX 推送前目录整理（2026-09-26）

当前唯一主入口为`latex/E26108560180.tex`，直接生成含封面、摘要、目录和正文的同名PDF。单独的`封面.tex`/PDF已过时；旧`figures/logo.pdf`、`title.pdf`不被现用模板调用，模板使用`figures/template/`中的2026资源。上述旧文件、根目录及大纲的编译缓存、Q2未被正文引用的`contact_sheet.png`、Q1已定稿后的候选比较目录和插图过程JSON已移至`/home/yz/temp/`，各路径见`temp.md`。Q1候选图的生成源码仍在`Q1/authoring/picture/src/token_to_word/`，如需修改可重新生成；正式`figures/Q1/token_to_word_E.png`保留。

当前正文、正式图、`sections copy`、`大纲/outline.tex`及参考文件、`LiSu.ttf`、文献库、模板类与`E26108560180.pdf`均保留。`requirement.md`编译命令已移除过时的独立封面步骤。本次只是工作目录整理，未执行Git提交或push；最终上传包及全部候选占位仍需另行验收。

另将当前主稿和`sections copy`均未引用的Q2两张生成图、Q3若干预览/重复格式图、公共示意图的PNG副本归档；正式引用的PDF/PNG及Q3可编辑SVG、绘图源码保留，具体迁移路径仍见`temp.md`。


## Nature绘图技能安装（2026-09-26）

按用户要求，将第三方Yuan1z0825/nature-skills的nature-figure（manifest版本2.8.0）安装到`.agents/skills/nature-figure/`，并补齐其引用的`nature-shared/`共享资源。来源：https://github.com/Yuan1z0825/nature-skills/tree/main/skills/nature-figure 。SKILL.md SHA256：`46f2cf74d473604ff9ad884893bbe2360b3431fec631009fce5c487945acf652`。manifest中核心、后端及按需参考文件存在性检查通过；本轮未执行绘图示例或安装环境依赖。原有技能保留。

此技能只作为配图风格和流程的可选参考，不强制使用，不代表Nature官方出品。沿用项目技能包文档例外；项目配图规范、真实数据和竞赛要求优先，不套用期刊投稿规则。依赖继续统一在MS及根目录requirement.md维护，不直接执行技能自带依赖安装或新建环境；不自动调用外部图像API或上传正文数据。

用户确认`.agents/`中的技能仅留在本地，不上传到Git仓库；`.gitignore`已排除该目录，既有已跟踪的技能文件也从Git索引撤出，磁盘原文件保留。
