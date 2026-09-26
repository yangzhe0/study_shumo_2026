# 配套材料与复现入口

本附录对应服务器项目中的Q1工程。除特别说明，路径相对于Q1目录。结果表述对应锁定实验；服务器新运行的比较报告单独记录，不以旧文件存在代替重新计算。

## 环境、模型与输入

从项目根目录按`requirement.md`中的激活代码框，进入统一的Conda环境MS。Q1、Q2和Q3后续共用该环境；环境约定见项目根目录`AGENTS.md`，完整依赖及安装命令统一见`requirement.md`。激活后使用`python`运行，不调用系统`python3`或另建临时环境。

预训练模型位于与Q1同级的`weights/`目录，三个模型的配置、分词器和权重均在其中保存。运行不引用其他问题的模型目录。原始视频、官方表格与清单位于`data/`；`native/`保存原生特征、词记录及音轨；`config/`保存窗口、门控、提取和ASR参数。媒体解码使用服务器安装的Linux版FFmpeg与ffprobe；程序记录版本与输入哈希。

`results/`下100个样本目录保存最终特征、文本、时间关联和质量记录；`summary_100.csv`与`automatic_diagnostics_100.csv`给出逐样本结果和自动检测指标。`evidence/asr_audit.json`是锁定ASR输入，`evidence/visual_quality/`保存原生帧质量证据。100份最终特征可直接读取；批量张量与可推导数组可由程序按原样本顺序重新生成。

## 特征重算与原始视频重提取

在项目根目录、MS环境中执行：

```
python Q1/run.py verify
python Q1/run.py reproduce
```

聚合重算使用锁定ASR、媒体审计和原生特征，重新计算匹配、门控、归一化、窗口聚合及批量填充，再核对逐样本数组、时间索引与质量记录。结果写到独立输出目录，保留原结果用于比较。原始视频重提取调用冻结模型，命令、输出目录与比较口径见项目根目录`AGENTS.md`的Q1部分。两类运行的证据范围分别记录。

当前锁定ASR由99条原批次记录和1条定向重识别记录组成。核验这些记录时须复用各样本生效的解码协议；将最新默认参数应用到全部样本形成新的实验，不由参数名称相似推定输出一致。

## 图件与论文生成

正文、摘要、附录与文献元数据的写作源位于`paper/source/`。在项目根目录执行：

```
python Q1/run.py figures
python Q1/run.py paper
```

图件由Q1内的绘图代码、实验数据和原始观测生成，保存到`paper/figures/`；方法图保留已选定的版式。图件依赖与来源说明见项目根目录`AGENTS.md`的Q1部分。论文生成器从源稿与结果数据生成Markdown、LaTeX、表格及PDF，生成表格写入`paper/tables/`，不改写锁定实验结果。

PDF编译使用服务器XeLaTeX，以及TeX Live提供的Fandol中文字体和TeX Gyre西文字体。工作稿与紧凑版入口为`paper/latex/main.tex`与`paper/latex/submission.tex`，对应PDF分别为`问题1正式章节.pdf`和`问题1官方提交版.pdf`。后者是本问的排版产物，是否满足完整三问的最终提交要求须在合并后验收。

合并接口位于`paper/latex/merge/`：`q1.tex`保留动态章节、图表与文献引用；`q1_bibitems.tex`仅包含本章引用的文献条目。合并稿应使用一份统一参考文献表，并按全稿首次引用顺序排列条目；不能只复制本章而漏掉引用接口。具体路径设置和所需宏包见同目录说明。

## 补充实验

`python Q1/run.py text-experiment`对三种文本格式处理方案重新编码，复算并比较锁定指标；协议、字符映射与实测变化在`experiments/text/`。完整分析源稿为`paper/source/text_sensitivity_supplement.md`，对应图件为06—07。该实验评价表示敏感性，不评价情感预测性能或时间边界准确率。

`python Q1/run.py typical-experiment`独立重算正常样本的9个窗口，保存逐窗JSON/CSV、数组与核验报告。文本和视觉示例展示前三维，语音示例展示第0、10、13维；完整向量参与比较。

`python Q1/run.py alignment-experiment`运行九组参数计算、四种音轨解码、平移配对汇总与独立核验。原音轨与三种补静音音轨共400条记录，已完成且输入签名相同的解码可能被复用。实际重跑应使用全新输出目录，保留原记录作比较；仅复算汇总可用`python Q1/run.py alignment-report`。协议、逐样本状态、逐词配对、逐窗明细及核验范围随实验保存，详见复现说明。
