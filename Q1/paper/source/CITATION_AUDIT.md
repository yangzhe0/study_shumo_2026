# Q1引用与源稿核验（2026-09-26）

正文引用改用稳定的`[[CITE:key]]`标记，`references.json`保存排版条目，生成时按首次引用顺序分配编号；TeX输出使用`\cite{q1:key}`和`\bibitem{q1:key}`。同一文献复用同一键，合并稿自行决定全稿编号。章节指代使用稳定标签，合并后不依赖本章原来处在第4节。

| 文献键 | 核查来源与对应陈述 |
|---|---|
| zadeh2018mosei | [ACL原论文PDF，第1页](https://aclanthology.org/P18-1208.pdf)：语言、视觉与声学构成异质、异步序列。PDF署名含Jonathan Vanbriesen等8位作者；ACL当前HTML元数据仅列5位，依其网站“PDF为权威”说明保留PDF署名。 |
| devlin2019bert | [ACL原文](https://aclanthology.org/N19-1423/)：BERT在各层联合利用左右上下文；引用仅支持表示方法，不作为本题性能提升的证据。 |
| eyben2016gemaps | [论文DOI](https://doi.org/10.1109/TAFFC.2015.2457417)：GeMAPS情感相关声学参数依据；实际25维由openSMILE文档另行支持。 |
| mediapipe_face | [官方Face Mesh文档](https://github.com/google-ai-edge/mediapipe/blob/master/docs/solutions/face_mesh.md)：468点，x/y按宽高归一化，z为与x相近尺度的相对深度。 |
| tsai2019mult | [ACL原文](https://aclanthology.org/P19-1656/)：未对齐多模态序列问题；不据此宣称0.5秒窗口最优。 |
| mcauliffe2017mfa | [ISCA原论文PDF，第2页](https://www.isca-archive.org/interspeech_2017/mcauliffe17_interspeech.pdf)：转写偏差导致对齐错误，并利用识别文本与原转写比较辅助人工核查。 |
| mao2022msena | [ACL原论文PDF，第1页](https://aclanthology.org/2022.acl-demo.20.pdf)：区分特征提取、训练和结果分析模块；讨论模糊特征/骨干配置对复现与比较的影响。 |
| ffmpeg_formats | [官方MOV/MP4选项](https://ffmpeg.org/ffmpeg-formats.html#mov_002fmp4_002f3gp)：默认ignore_editlist为false，时间轴按edit list修改。 |
| opensmile_doc | [openSMILE 2.6.0官方文档](https://audeering.github.io/opensmile-python/)：eGeMAPSv02的低层描述符25维、functionals 88维。 |
| radford2023whisper | [PMLR原文](https://proceedings.mlr.press/v202/radford23a.html)：Whisper语音识别方法；具体base模型、int8和逐样本协议来自本工程记录。 |

数值事实保留服务器锁定基线；本次引用及编译修复不证明正在执行的原始视频或400次解码已与本机一致。新运行结论应依据独立比较报告更新，不覆盖历史证据。

学术表达审查保留有关“不是情感概率”“不是真实边界”等限定，因为它们区分模型特征、自动代理与真实标签；未添加模板化对照句。
