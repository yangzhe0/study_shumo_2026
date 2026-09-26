# Q3：可解释多模态情感预测

本目录是与Q1、Q2平级的正式工程。用户已确认以原Q3_up的冻结模型、标准化、正式结果表和论文为基础，补入旧Q3的必要绘图数据。旧版本全部保留在`/home/yz/temp/Q3_作者原始材料_20260926/`；本工程运行不从归档目录加载代码、数据或环境。

## 环境与入口

在项目根目录执行：

```bash
source activate_MS.sh
python Q3/run.py verify
python Q3/run.py predict --output /home/yz/temp/q3_prediction_new
python Q3/run.py validate
python Q3/run.py token-map
python Q3/run.py explain --output /home/yz/temp/q3_explanation_new
python Q3/run.py attribution --output /home/yz/temp/q3_attribution_new
python Q3/run.py figures --output /home/yz/temp/q3_figures_new
python Q3/run.py paper --output /home/yz/temp/q3_paper_new
```

所有带`--output`的目录必须是工程外新目录，不覆盖已有结果。入口从自身位置解析路径，可以从其他工作目录调用。公共环境MS本轮实测Python 3.11.16、torch 2.7.1+cu128、NumPy 1.26.4，CUDA可用；最新版本记录以根目录锁定文件及本问验收报告为准。不安装旧提交版requirements中的整套版本，也不另建tokenizer环境。

## 文件对应

| 内容 | 当前路径 |
|---|---|
| 唯一运行入口 | `run.py`；`runtime/`为当前运行适配 |
| 冻结M3模型 | `outputs_q3_final/m3_weighted_alpha075_seed42_final.pt`，alpha=.75、seed=42 |
| 标准化与配置 | `outputs_q3_final/preprocessing.npz`、`model_config.json` |
| 正式20条预测解释表 | `submission/attachment4_predictions_explanations.csv` |
| 附件4特征与分词配置 | `data/attachment4/aligned_50/`、`tokenizer/` |
| 附件2 train/valid | 默认使用同级题目目录；可传`--aligned-data`或`Q3_ALIGNED_DATA` |
| 历史实验与训练记录 | `outputs_*/`、`training_record/`；原数值不覆盖 |
| 作者最终论文 | `paper/问题三_最终定稿_一致性修订版.pdf`及对应TeX、12幅图 |
| 当前绘图源码和独立输入 | `figure_sources/`，包含字体与许可 |
| 来源及改动记录 | `provenance/import_sources.json`、`engineering_changes.json`及原作者清单 |
| 本轮验收 | `docs/MS验收报告.md`、项目根目录`复核报告/Q3_MS_20260926/` |

根目录保留的研究脚本用于算法与历史过程追溯，其中部分仍含历史路径。正式操作使用`run.py`。需要重跑尚未纳入入口的历史对照实验时，应先适配参数及输入路径，不直接执行旧脚本。

## 验收范围

- predict重新执行20条预测；validate读取728条valid。train/valid专用读取器在test载荷前停止，不对附件2 test再次评价。
- explain重新执行模态删除、滑窗和Comp/Suff；attribution重新执行728+20条Shapley及50节点IG。verify-evidence仅独立核算已有证据，不能替代重新推理。
- token-map核对token与字符区间，不调用BERT大权重，也不重新提取官方特征。
- figures从保存的数值数据和图源重新生成正文全部12张图，输出到新目录；使用Noto Sans CJK SC/STIX，图像文件不要求与作者旧渲染逐字节相同。
- paper在新目录复制作者源稿及原图并重新编译，保持作者稿原件不变。新生成的图暂不自动替换作者稿或团队共享latex正文。

本轮实际预测与解释对比见验收报告。05、13、14仍为媒体定位unresolved，特征位置不冒充秒数或视频帧。路径整理和推理一致不能补足这一科学证据缺口。

## 训练

```bash
python Q3/run.py train --check-only --output /home/yz/temp/q3_training_check_new
python Q3/run.py train --output /home/yz/temp/q3_training_new
```

本轮只运行训练前置检查：3395条train、728条valid、标准化逐元素比较、类别权重及损失检查；没有重训或重新选模。完整训练要求CUDA，可能得到不同的浮点轨迹，应独立比较，不覆盖冻结checkpoint。

NumPy 2文件在MS NumPy 1.26中的读取通过限定模块名兼容处理完成，未转换或改写原特征文件。只对已核验的可信官方/作者文件使用pickle读取器。

历史媒体诊断和完整候选模型训练尚未纳入本轮验收。Q3无需为了冻结特征推理加载why、yz中的环境或BERT/ASR大权重。若后续确需原始媒体诊断，公共模型从项目weights解析，另行建立验证入口。

归档位置迁移记录见 `provenance/archive_location.json`。历史来源清单中的 `Q3_作者原始材料/` 前缀对应此记录的新绝对路径；原始哈希与历史验收报告保留原样。迁移核验见项目根目录 `复核报告/Q3_归档迁移_20260926/`。
