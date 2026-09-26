# Q3工程约定

- 先读取项目根目录AGENTS.md，运行命令与环境统一以requirement.md为准。
- 正式入口run.py；冻结M3 alpha=.75 seed=42及标准化不变，附件4采用官方aligned_50特征。
- 完整证据重建使用deliver，输出至Q3/runs下不存在的新目录；其余预测、训练等独立复跑仍输出至工程外新目录。
- deliver验收后发布至submission；verify同时验证工程完整性、冻结预测、既有归因证据和当前正式媒体结果。动态runs不纳入工程MANIFEST，按自身来源及证据链核验。
- 只以短语级通过表述音视频回看；逐词不确定性、识别变体及重建时间的适用范围必须随结果保留。
- 科学源数据、冻结模型及来源哈希不随状态清理改写。更新代码或发布结果后刷新MANIFEST并重新核验。
- 绘图前读figure_sources/style_guide.md；共享论文只按用户指定位置修改。
