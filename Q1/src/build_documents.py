"""Build matching Markdown and gmcmthesis chapter/PDF from one manuscript source."""
from pathlib import Path
import sys,json,csv,re,shutil,subprocess,argparse,hashlib
ROOT=Path(__file__).resolve().parents[1]
PROJECT_LAYOUT=(ROOT/'results').is_dir()
OUT=ROOT/'paper' if PROJECT_LAYOUT else ROOT
SOURCE=OUT/'source' if PROJECT_LAYOUT else ROOT/'scripts'
RESULTS=ROOT/'results' if PROJECT_LAYOUT else ROOT/'data'
TEXT_EXPERIMENT=ROOT/'experiments/text' if PROJECT_LAYOUT else ROOT/'data/text_preprocessing_ablation'
import pypandoc
sys.stdout.reconfigure(encoding='utf-8')
def load(name):return list(csv.DictReader(((TEXT_EXPERIMENT/name.split('/')[-1]) if name.startswith('text_preprocessing_ablation/') else (RESULTS/name)).open(encoding='utf-8-sig')))
def esc(s):
 return str(s).replace('\\','\\textbackslash{}').replace('&','\\&').replace('%','\\%').replace('$','\\$').replace('_','\\_').replace('#','\\#')
def mdtable(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(str(x).replace('|','/') for x in r)+' |' for r in rows])
TABLES={}
TABLES['symbols']=(['符号','含义、维度与单位'],[
 (r'$i,r,j,k$','样本、原文词位、模态原生观测及统一窗口索引'),
 (r'$D_i,W_i$','样本默认呈现时长（秒）与原文空白分隔位置数'),
 (r'$H_{ij},h_{ir}$','WordPiece上下文表示与原文词表示；均为768维'),
 (r'$f^m_{ij},t^m_{ij}$','模态原生表示及观测时刻（秒）；m为A或V，维度为25或1404'),
 (r'$g_{ir},J_{ir}$','官方词时间门控（0或1）及通过门控的候选区间（秒）'),
 (r'$\rho_i,\eta_i$','原文有序词匹配率与ASR额外词比例；由规范化序列计算'),
 (r'$v^V_{ij},r_i^V$','帧级人脸有效掩码（0或1）与样本人脸有效帧比例'),
 (r'$I_{ik},L_i$','第k个真实窗口（秒）与样本真实窗口数；标称窗宽0.5秒'),
 (r'$x^m_{ik},M^m_{ik}$','模态窗口特征与独立有效性掩码；m为T、A或V'),
 (r'$M^{\rm time}_{ik},L_{\max}$','真实时间掩码与批内最大窗口数；用于区分缺失与填充')])
TABLES['modalities']=(['模态','采样率／特征输出频率','特征维度','时间粒度'],[
 ('文本','不固定，随语速与停顿变化','768','词级区间'),
 ('语音','约100 Hz（特征步长10 ms）','25','短时分析帧'),
 ('视觉','随原视频帧率变化，按真实PTS定位','1404（468×3）','原生视频帧')])
TABLES['parameters']=(['环节','表示与关键参数'],[
 ('样本与时间轴','100条；唯一键video_id与clip_id；默认edit list；真实PTS；整数微秒入窗'),('文本','冻结bert-base-uncased；最后层768维；WordPiece按原词均值；特殊token不入词均值'),('音频','16 kHz单声道PCM16；eGeMAPSv02低层25维；10 ms步长；工具窗口中心入窗'),('视觉','全部原生帧；单人脸468×3；检测/跟踪阈值0.5；不启用精细虹膜点；质心与二维RMS归一化'),('视觉质量代理','160×90整帧灰度；拉普拉斯方差下限4；亮度范围8—247；非人脸遮挡概率'),('VAD','Silero；阈值0.5/回落0.35；最短语音100 ms、最短静音200 ms；两侧补边30 ms'),('ASR原批次','Whisper base；CPU int8；beam=5；best_of=1；temperature=0；不提供官方文本提示'),('ASR修正记录','1条定向重识别；best_of=3；温度回退0至1、步长0.2；重复惩罚1.05；可触发VAD重试与1.15重复惩罚'),('词时间门控','仅Q0/Q1；完整规范化匹配；连续段≥2单元；最低词分数≥0.5；VAD交叠比例≥0.1'),('窗口与缺失','0.5秒左闭右开；文本交叠加权；音视频有效观测均值；零填充同时保存独立mask')])
TABLES['quality']=(['主类别','自动判定含义及主要条件','条数'],[
 ('Q0','识别与英语证据可用；词序匹配比例≥0.8，额外词未达Q1门槛','52'),('Q1','满足Q0的匹配比例；ASR额外规范化词≥2且比例≥15%','23'),('Q2','识别较可靠的英语片段，官方词序匹配比例<0.5','12'),('Q3','精确全零音频，或VAD语音<0.12秒且识别不可用','4'),('Q4','整体或足够长局部窗口存在概率≥0.8的非英语证据','3'),('Q5','严重削波、低可靠识别或大量无效时间戳等质量问题','0'),('Q6','辅助失败、VAD/ASR冲突、0.5≤匹配比例<0.8或其他证据不足','6')])
TABLES['output_schema']=(['字段','批量形状／类型','含义与缺失约定'],[
 ('sample_id / valid_length','(100,)；字符串／int32','样本键和真实窗口数；样本位置不因缺失而删除'),
 ('text_feature','(100,59,768)；float32','文本窗口表示；无有效词或padding时填零'),
 ('audio_feature','(100,59,25)；float32','有效语音窗口表示；无有效语音或padding时填零'),
 ('vision_feature','(100,59,1404)；float32','人脸几何窗口表示；无有效人脸或padding时填零'),
 ('time_mask','(100,59)；bool','真实时间窗为1；padding为0'),
 ('text_mask / audio_mask / vision_mask','各(100,59)；bool','各模态独立标记；真实窗口内也允许为0'),
 ('time_index_us','(100,59,2)；int64','左闭右开边界，单位微秒；padding为[-1,-1]'),
 ('audio_observed_feature / audio_observed_mask','(100,59,25)／(100,59)','完整音频观测及布尔掩码；不要求处于VAD语音区间'),
 ('official_label','(100,)；float64','保留原标签；不参与质量门控')])
summary=load('summary_100.csv')
TABLES['all100']=(['序号','样本ID','时长/s','维度T/A/V','粒度/s','L','有效窗T/A/V','Q'],[[r['number'],f"`{r['sample_id']}`",f"{float(r['duration_sec']):.3f}",'768/25/1404','0.5',r['valid_length'],f"{r['text_valid_windows']}/{r['audio_valid_windows']}/{r['vision_valid_windows']}",r['quality_candidate']] for r in summary])
captions={
 'symbols':'主要符号及含义（T、A、V依次表示文本、语音、视觉）',
 'modalities':'三模态特征的异质性与时间粒度（当前第一问实现，统一窗口聚合前）',
 'parameters':'特征定义与关键参数（阈值为固定工程设定，未经独立标定）',
 'quality':'当前100条样本的自动主质量候选（分母100；Q0/Q1开放词级时间检查）',
 'output_schema':'标准化输出的核心字段（当前批量结果；T/A/V分别对应文本、语音和视觉）',
 'all100':'全部100条样本特征构建结果（维度与有效窗均按T/A/V顺序列示）',
 'diagnostic_cases':'典型样本的自动文本指标与人脸有效帧统计' }
figures={
 'method':('01_method','围绕三个子问题的特征构建流程。时间聚合采用0.5秒窗口，三模态维度保持独立；文本词序差异和人脸有效帧条件共同限定可参与聚合的观测。'),
 'coverage':('02_coverage_quality','三模态可用窗口与自动主质量候选。左图分母为1627个真实窗口，灰色部分为该分支无有效观测；右图分母为100条样本，Q0—Q6为固定规则产生的候选。'),
 'normal':('04_normal_correspondence_paper','高匹配样本的关键帧、波形、三模态窗口特征与官方词时间对应。窗口宽0.5秒；热图按全样本有效窗口逐维标准化，色阶限于±2；斜线标记缺失。词边界为自动候选，时间采用播放器呈现秒数。'),
 'mismatch':('05_mismatch_case_paper','有序词匹配率为0的Q2样本。官方词保留原文且不连接时间轴；文本与视觉窗口均无有效观测，以斜线标记。声学热图按全样本有效窗口逐维标准化，色阶限于±2。原帧可解码不代表人脸几何可用。')}
figures['diagnostics']=('03_automatic_diagnostics','自动检测指标。上图仅展示通过前置检查、进入词序匹配分流的样本，虚线为0.5和0.8阈值；下图为全部100条样本的人脸有效帧比例，分母为各自原生帧数。编号与全100条汇总表一致。')
diagnostic_rows=load('automatic_diagnostics_100.csv')
case_ids=['-UuX1xuaiiE$_$3','-I_e4mIh0yE$_$3','-iRBcNs9oI8$_$6']
TABLES['diagnostic_cases']=(['样本ID','原文/ASR/匹配单元','匹配率','额外词比例','Q','有效人脸帧'],[
 [f"`{r['sample_id']}`",f"{r['official_units']}/{r['asr_units']}/{r['matched_units']}",f"{float(r['match_ratio']):.4f}",f"{float(r['extra_ratio']):.4f}",r['quality_candidate'],f"{r['valid_face_frames']}/{r['native_frames']}"]
 for sid in case_ids for r in diagnostic_rows if r['sample_id']==sid])
ablation_rows = load('text_preprocessing_ablation/metrics.csv')
TABLES['text_ablation'] = (
 ['方案','修改条数','比例/%','Token总数','减少量','映射/%'],
 [[r['variant'],r['changed_samples'],r['changed_percent'],r['total_tokens'],r['removed_tokens'],f"{float(r['mapping_percent']):.0f}"] for r in ablation_rows])
captions['text_ablation'] = '附件一100条文本的处理范围与映射检查（各组共同正文Token均为2051个）'
figures.update({
 'text_features': ('06_text_preprocessing_features','附件一文本清洗范围及Reagan案例的正文特征变化。上图分母为100条；下图比较同一正文词与原文编码的余弦相似度，不表示预测准确率。'),
 'text_sensitivity': ('07_text_preprocessing_sensitivity','四条受影响样本的共同正文表示变化。B去身份注释，C再去独立边界引号。S1至S4按正文列示顺序；平均余弦及相对变化量均为样本内计算，不是情感识别指标。')
})

typical=json.loads((ROOT/'experiments/typical_window/window_details.json').read_text('utf-8'))
focus=typical['windows'][typical['focus_window_index']]
triplet=lambda values:'；'.join(f'd{j}={value:.6f}' for j,value in enumerate(values))
TABLES['typical_window']=(['模态/维度','来源与时间/s','聚合规则','输出分量示例'],[
 ['文本/768','词位1 goal：[0.64,0.84)；词位2 is：[0.84,1.28)','交叠0.20/0.16秒；权重5/9、4/9',triplet(focus['text_feature_first3'])],
 ['语音/25','行49—98，共50行；中心0.50—0.99','有效声学行均值','；'.join(f"{label}={item['value']:.6f}" for label,item in zip(['响度','基频半音','HNR'],focus['audio_selected']))],
 ['视觉/1404','原帧15—29，共15帧；PTS 0.500000—0.966667','逐帧归一化后均值',triplet(focus['vision_feature_first3'])]])
captions['typical_window']='正常样本窗口[0.5,1.0)的三模态特征对应（窗口索引1；各索引从0开始）'
figures['typical_window']=('08_typical_window_features','窗口[0.5,1.0)的实际特征与原始观测。声学曲线使用三个分量各自的数值尺度，虚线表示窗口均值；人脸坐标先逐帧归一化。文本热图显示原数值前三维，颜色仅用于显示；三张原帧属于参与视觉聚合的15帧。词区间仍是自动候选。')

alignment=ROOT/'experiments/alignment'
shift_rows=list(csv.DictReader((alignment/'shift_summary.csv').open(encoding='utf-8-sig')))
parameter_rows=list(csv.DictReader((alignment/'parameter_summary.csv').open(encoding='utf-8-sig')))
TABLES['shift_validation']=(['平移/s','保留/%','丢失/新增','有效词对','均值/ms','P90/ms','≤100ms/%'],[
 [f"{float(r['shift_sec']):g}",f"{float(r['lexical_retention_percent']):.2f}",f"{r['lost_words']}/{r['added_words']}",r['valid_time_pairs'],
  f"{1000*float(r['max_mean']):.2f}",f"{1000*float(r['max_p90']):.0f}",f"{100*float(r['max_within_100ms']):.2f}"] for r in shift_rows])
captions['shift_validation']='全100条样本的输入平移检验（残差取两端点最大值；每组2条全零源音轨跳过）'
labels={'baseline':'基线','match_0p75':'匹配0.75','match_0p85':'匹配0.85','prob_0p4':'词分数0.4','prob_0p6':'词分数0.6','vad_0p05':'VAD 0.05','vad_0p2':'VAD 0.2'}
TABLES['alignment_gates']=(['变化参数','保留词','联合覆盖/%','跨模型/ms','平移残差/ms'],[
 [labels[r['configuration']],r['timed_words'],f"{float(r['joint_coverage_percent']):.2f}",
 f"{1000*float(r['retained_disagreement_mean']):.2f}",f"{1000*float(r['shift_max_mean']):.2f}"] for r in parameter_rows if r['configuration'] in labels])
captions['alignment_gates']='邻近门槛对照（其余参数固定；两个时间指标均为保留集合内的均值）'
window_rows=[next(r for r in parameter_rows if r['configuration']==name) for name in ['window_0p25','baseline','window_1p0']]
TABLES['alignment_windows']=(['窗宽/s','窗口数','联合覆盖/%','语音损失','视觉损失','行/帧中位数'],[
 [f"{float(r['window_sec']):g}",r['windows'],f"{float(r['joint_coverage_percent']):.2f}",f"{float(r['audio_nrmse']):.3f}",
 f"{float(r['vision_nrmse']):.3f}",f"{float(r['audio_observations_median']):g}/{float(r['vision_observations_median']):g}"] for r in window_rows])
captions['alignment_windows']='三种窗宽的覆盖与归一化平滑损失（观测中位数按各模态有效窗口计算）'
figures.update({
 'shift_validation':('09_alignment_shift','输入平移残差与解码内容变化。A以全部有效时间对为分母，展示包含长尾的完整残差分布；横轴0至0.02秒为线性刻度，其后为对数刻度。B显示丢失和新增的规范化词，未赋予零残差。'),
 'alignment_windows':('10_alignment_window_tradeoff','窗宽对覆盖与原生变化平滑的影响。覆盖按窗口实际时长加权，语音与视觉损失分别在96条与90条可计算样本上等权平均；损失是数值平滑指标。'),
 'alignment_curves':('11_alignment_native_curves','正常样本在三种窗宽下的原生观测与窗口均值。上排为响度，下排为逐帧归一化后关键点13与14的纵坐标差；灰点表示有效原生观测，彩线为该窗均值。几何差值不等同于表情强度。')})

def number_items(src):
 tn={};fn={};section=0;counts={}
 for line in src.splitlines():
  if line.startswith('# ') and line!='# 参考文献':section+=1
  for kind,key in re.findall(r'\[\[(TABLE|FIG):([^\]]+)\]\]',line):
   counts[(section,kind)]=counts.get((section,kind),0)+1
   (tn if kind=='TABLE' else fn)[key]=f'{section}.{counts[(section,kind)]}'
 return tn,fn
def tabtex(k):
 headers,rows=TABLES[k]
 if k=='all100':
  spec='@{}r l r c r r c c@{}';size='\\fontsize{12bp}{14.4bp}\\selectfont';sep='2pt'
 else:
  specs={'symbols':'@{}p{4.0cm}p{11.5cm}@{}','modalities':'@{}p{1.3cm}p{6.2cm}p{3.8cm}p{3.6cm}@{}','parameters':'@{}p{2.5cm}p{13cm}@{}','quality':'@{}p{1.4cm}p{12.9cm}r@{}','review':'@{}llccccc@{}','cross':'@{}llcccc@{}'}
  specs['output_schema']='@{}p{5.0cm}p{4.3cm}p{5.4cm}@{}'
  specs['text_ablation']='@{}lrrrrr@{}'
  specs['diagnostic_cases']='@{}p{4.2cm}p{3.0cm}p{1.5cm}p{2.2cm}p{.7cm}p{2.2cm}@{}'
  specs['typical_window']='@{}p{1.9cm}p{4.1cm}p{3.6cm}p{5.0cm}@{}'
  specs.update(shift_validation='@{}rrrrrrr@{}',alignment_gates='@{}lrrrr@{}',alignment_windows='@{}rrrrrr@{}')
  spec=specs[k];size='\\fontsize{12bp}{14.4bp}\\selectfont';sep='4pt'
 def cell(v):
  v=str(v)
  if k=='output_schema' and '_' in v:
   return r'\raggedright\arraybackslash '+r' / '.join(r'\mbox{\texttt{'+esc(part)+'}}' for part in v.split(' / '))
  if v.startswith('$') and v.endswith('$'):return v
  if v.startswith('`'):return '\\texttt{'+esc(v.strip('`'))+'}'
  return esc(v)
 head=' & '.join('\\textbf{'+esc(x)+'}' for x in headers)+r' \\'
 if k=='all100':
  head=r'\textbf{序号} & \textbf{样本ID} & \textbf{时长/s} & \shortstack{\textbf{维度}\\\textbf{T/A/V}} & \shortstack{\textbf{粒度}\\\textbf{/s}} & \textbf{L} & \shortstack{\textbf{有效窗}\\\textbf{T/A/V}} & \textbf{Q} \\'
 lines=['\\begingroup',size,'\\setlength{\\tabcolsep}{'+sep+'}','\\renewcommand{\\arraystretch}{1.18}','\\begin{longtable}{'+spec+'}',r'\caption{'+captions[k]+r'}\label{tab:q1:'+k+r'}\\',r'\toprule',head,r'\midrule',r'\endfirsthead',r'\multicolumn{'+str(len(headers))+r'}{c}{表\thetable\quad 续表}\\',r'\toprule',head,r'\midrule',r'\endhead',r'\midrule',r'\multicolumn{'+str(len(headers))+r'}{r}{续下页}\\',r'\endfoot',r'\bottomrule',r'\endlastfoot']
 lines+=[' & '.join(cell(v) for v in row)+r' \\' for row in rows]
 lines += [r'\end{longtable}',r'\endgroup']
 if k in {'shift_validation','alignment_gates','alignment_windows'}:
  lines.insert(0,r'\Needspace{'+str(len(rows)+6)+r'\baselineskip}')
 return '\n'.join(lines)
def build(compile_pdf=True):
 for path in ['latex/tables','latex/sections','latex/merge','tables']:
  (OUT/path).mkdir(parents=True,exist_ok=True)
 src=(SOURCE/'paper_source.md').read_text('utf-8');md=src;texsrc=src
 references=json.loads((SOURCE/'references.json').read_text('utf-8'))
 cited=list(dict.fromkeys(re.findall(r'\[\[CITE:([^\]]+)\]\]',src)))
 missing=set(cited)-set(references)
 if missing: raise ValueError(f'Unknown references: {sorted(missing)}')
 for n,key in enumerate(cited,1):
  md=md.replace('[[CITE:'+key+']]',f'[{n}]')
  texsrc=texsrc.replace('[[CITE:'+key+']]',r'\cite{q1:'+key+'}')
 # Section references follow their actual number after insertion into a team paper.
 counters=[0,0,0]
 section_numbers={}
 for line in src.splitlines():
  match=re.match(r'^(#{1,3}) (.*)',line)
  if match:
   level=len(match[1]);counters[level-1]+=1;counters[level:]=[0]*(3-level)
   anchor=re.search(r'\{#sec:q1:([^}]+)\}',line)
   if anchor: section_numbers[anchor[1]]='.'.join(map(str,counters[:level]))
 for key,number in section_numbers.items():
  md=md.replace('[[SEC:'+key+']]',f'第{number}节')
  texsrc=texsrc.replace('[[SEC:'+key+']]',r'第\ref{sec:q1:'+key+'}节')
 md=re.sub(r' \{#sec:q1:[^}]+\}', '', md)
 tn,fn=number_items(src)
 for k,(head,rows) in TABLES.items():
  if k not in tn:continue
  table=mdtable(head,rows);md=md.replace('[[TABLE:'+k+']]',f'表{tn[k]} {captions[k]}\n\n'+table)
  texsrc=texsrc.replace('[[TABLE:'+k+']]',r'\FloatBarrier'+'\n'+r'\input{tables/'+k+'}'+'\n\\FloatBarrier')
  (OUT/'latex/tables').mkdir(parents=True,exist_ok=True);(OUT/'latex/tables'/f'{k}.tex').write_text(tabtex(k),'utf-8')
  md=md.replace('[[TAB:'+k+']]',f'表{tn[k]}');texsrc=texsrc.replace('[[TAB:'+k+']]',r'表\ref{tab:q1:'+k+'}')
 for k,(f,cap) in figures.items():
  if k not in fn:continue
  md=md.replace('[[FIG:'+k+']]',f'![图{fn[k]} {cap}](figures/{f}.png)\n\n图{fn[k]} {cap}')
  size = 'width=16cm' if k in {'normal','mismatch'} else r'width=\linewidth'
  raw='\n'.join([r'\begin{figure}[htbp]',r'\centering',r'\includegraphics['+size+']{../figures/'+f+'.png}',r'\caption{'+esc(cap)+r'}\label{fig:q1:'+k+'}',r'\end{figure}'])
  texsrc=texsrc.replace('[[FIG:'+k+']]',raw)
  for tag in ['[[FIGREF:'+k+']]']:
   md=md.replace(tag,f'图{fn[k]}');texsrc=texsrc.replace(tag,r'图\ref{fig:q1:'+k+'}')
 # Bibliography metadata has one source; TeX emits real citation links, not literal numbers.
 def reference_md(key):
  item=references[key]
  access=' 访问日期：'+item['accessed']+'。' if item.get('accessed') else ''
  return item['text']+' ['+item['url']+']('+item['url']+')。'+access
 def bibitem(key):
  item=references[key]
  access=' 访问日期：'+item['accessed']+'。' if item.get('accessed') else ''
  return r'\bibitem{q1:'+key+'} '+esc(item['text'])+r' \url{'+item['url']+'}。'+access
 bibitems='\n\n'.join(bibitem(key) for key in cited)+'\n'
 bibliography=r'\begin{thebibliography}{99}'+'\n'+bibitems+r'\end{thebibliography}'+'\n'
 (OUT/'latex/sections/bibliography.tex').write_text(bibliography,'utf-8')
 (OUT/'latex/merge/q1_all_bibitems.tex').write_text(bibitems,'utf-8')
 md+='\n# 参考文献\n\n'+'\n\n'.join(f'[{n}] '+reference_md(key) for n,key in enumerate(cited,1))+'\n'
 texsrc+='\n\n'+r'\clearpage'+'\n'+r'\input{sections/bibliography}'+'\n'
 assert '[[' not in md and '[[' not in texsrc
 (OUT/'问题1正文.md').write_text(md,'utf-8')
 tex=pypandoc.convert_text(texsrc,'latex',format='markdown+raw_tex+tex_math_dollars',extra_args=['--wrap=preserve','--top-level-division=section']).replace('\r\n','\n').replace('\r','\n')
 # pypandoc on Windows can expose CRCRLF; remove blank paragraphs inside display math.
 tex=re.sub(r'\\\[(.*?)\\\]',lambda m:'\\[\n'+re.sub(r'\n\s*\n','\n',m[1]).strip()+'\n\\]',tex,flags=re.S)
 # Number the displayed formulas; this does not alter their mathematical content.
 tex=re.sub(r'^\\\[\s*$',lambda m:'\\begin{equation}',tex,flags=re.M)
 tex=re.sub(r'^\\\]\s*$',lambda m:'\\end{equation}',tex,flags=re.M)
 tex=tex.replace('\\subsection{','\\FloatBarrier\n\\subsection{').replace('\\subsubsection{','\\FloatBarrier\n\\subsubsection{')
 tex=tex.replace(r'\subsubsection{正常样本与部分对应样本}',r'\Needspace{16\baselineskip}'+'\n'+r'\subsubsection{正常样本与部分对应样本}')
 tex=tex.replace(r'\subsection{特征定义与提取}',r'\Needspace{12\baselineskip}'+'\n'+r'\subsection{特征定义与提取}')
 tex=tex.replace(r'\section{模型评价}',r'\clearpage'+'\n'+r'\section{模型评价}')
 tex=tex.replace(r'\section*{参考文献}',r'\clearpage'+'\n'+r'\section*{参考文献}')
 marker=r'\section{问题一：多模态情感特征提取与时序对齐模型}'
 start=tex.index(marker);end=tex.index(r'\clearpage'+'\n'+r'\section{模型评价}')
 # Keep the hyperref anchor with the matching section, not the preceding fragment.
 prefix=tex[:start];chapter=tex[start:end];ending=tex[end:]
 for name,content in [('preliminaries',prefix),('q1',chapter),('evaluation_references',ending)]:
  (OUT/'latex/sections'/f'{name}.tex').write_text(content,'utf-8')
 # Namespace all auto-generated section anchors to avoid collisions during merging.
 # Pandoc explicit sec:q1 labels already carry their namespace.
 merge_chapter=chapter.replace(r'\input{tables/',r'\input{\QOneRoot/latex/tables/').replace('{../figures/','{'+r'\QOneRoot/figures/')
 merge_chapter=r'\providecommand{\QOneRoot}{../Q1/paper}'+'\n'+merge_chapter
 (OUT/'latex/merge/q1.tex').write_text(merge_chapter,'utf-8')
 (OUT/'q1.tex').write_text(merge_chapter,'utf-8')
 chapter_cited=list(dict.fromkeys(re.findall(r'\\cite\{q1:([^}]+)\}',chapter)))
 (OUT/'latex/merge/q1_bibitems.tex').write_text('\n\n'.join(bibitem(key) for key in chapter_cited)+'\n','utf-8')
 (OUT/'latex/merge/citation_order.json').write_text(json.dumps({'full_manuscript':cited,'chapter_only':chapter_cited},ensure_ascii=False,indent=2)+'\n','utf-8')
 (OUT/'问题1独立章节.md').write_text(md.split('# 问题一：',1)[1].split('# 模型评价',1)[0].join(['# 问题一：','']),'utf-8')
 metadata=json.loads((OUT/'document_metadata.json').read_text('utf-8'))
 meta_lines=[r'\title{'+esc(metadata['title'])+'}',r'\schoolname{'+esc(metadata['school'])+'}',r'\baominghao{'+esc(metadata['team_number'])+'}']
 meta_lines += ['\\member'+letter+'{'+esc(member)+'}' for letter,member in zip('abc',metadata['members'])]
 (OUT/'latex/metadata.tex').write_text('\n'.join(meta_lines)+'\n','utf-8')
 abstract=(SOURCE/'abstract_source.md').read_text('utf-8')
 appendix=(SOURCE/'appendix_source.md').read_text('utf-8')
 for name,content in [('abstract',abstract),('appendix',appendix)]:
  fragment=pypandoc.convert_text(content,'latex',format='markdown+raw_tex+tex_math_dollars',extra_args=['--wrap=preserve','--top-level-division=section']).replace('\r\n','\n').replace('\r','\n')
  if name=='appendix':
   # xurl wraps paths, but \path removes spaces from commands. Keep commands in texttt.
   def wrap_path(match):
    value=match[1].replace(r'\_','_').replace('\\ ',' ').replace(r'\/','')
    # xurl's verbatim path font cannot render CJK filenames; keep xeCJK texttt.
    return match[0] if re.search(r'\s|[^\x00-\x7f]',value) else r'\path{'+value+'}'
   fragment=re.sub(r'\\texttt\{([^{}]+)\}',wrap_path,fragment)
  (OUT/'latex/sections'/f'{name}.tex').write_text(fragment,'utf-8')
 compat=r'''% Minimal wrapper fixes; the copied gmcmthesis.cls remains byte-identical.
\makeatletter
% The workspace class opens its preface conditional but omits the closing fi.
\patchcmd{\ge@maketitle}{\makenametitle}{\fi\makenametitle}{}{\PackageError{q1}{Template preface patch failed}{Check the workspace class.}}
\makeatother
% Explicit page breaks in main.tex avoid the template's trailing newpage/null.
\renewcommand{\endabstract}{\endquotation\par}
'''
 (OUT/'latex/template_compat.tex').write_text(compat,'utf-8')
 layout=r'''% Two presentation variants share one scientific manuscript.
\geometry{a4paper,top=30mm,bottom=25mm,left=22.5mm,right=22.5mm,footskip=7.5mm}
\ifSubmissionLayout
  \def\BodyBaseline{14.4bp}
\else
  \def\BodyBaseline{19.87bp}
\fi
\makeatletter
\renewcommand\normalsize{\@setfontsize\normalsize{12bp}{\BodyBaseline}%
  \abovedisplayskip 9bp plus 2bp minus 2bp
  \belowdisplayskip 9bp plus 2bp minus 2bp
  \abovedisplayshortskip 3bp plus 2bp
  \belowdisplayshortskip 6bp plus 2bp minus 2bp}
\renewcommand\section{\@startsection{section}{1}{\z@}%
  {18bp plus 3bp minus 2bp}{10bp plus 2bp}%
  {\normalfont\heiti\bfseries\fontsize{14bp}{20bp}\selectfont\centering}}
\renewcommand\subsection{\@startsection{subsection}{2}{\z@}%
  {12bp plus 2bp minus 1bp}{6bp plus 1bp}%
  {\normalfont\songti\normalsize\bfseries}}
\renewcommand\subsubsection{\@startsection{subsubsection}{3}{\z@}%
  {9bp plus 2bp minus 1bp}{4bp plus 1bp}%
  {\normalfont\songti\normalsize\bfseries}}
\ifSubmissionLayout
\renewcommand{\maketitle}{\clearpage\setcounter{page}{1}\thispagestyle{plain}%
  \pdfbookmark[1]{题目与摘要}{title}%
  \begin{center}{\heiti\bfseries\fontsize{16bp}{22bp}\selectfont\@title\par}\end{center}\vspace{8bp}}
\hypersetup{pdfauthor={}}
\fi
\makeatother
\AtBeginDocument{\normalsize\setlength{\parindent}{24bp}\setlength{\parskip}{3.6bp}\raggedbottom}
\renewenvironment{abstract}{\begin{center}\songti\normalsize\bfseries 摘\quad 要\end{center}\par}{\par}
\renewcommand{\keywords}[1]{\par\vspace{6bp}\noindent{\songti\normalsize\bfseries 关键词：}#1\par}
\counterwithin{figure}{section}
\counterwithin{table}{section}
\numberwithin{equation}{section}
\captionsetup{font=normalsize,labelfont=normalfont,skip=6bp}
\renewcommand{\cftsecfont}{\songti\normalsize\bfseries}
\renewcommand{\cftsubsecfont}{\songti\normalsize}
\renewcommand{\cftsubsubsecfont}{\songti\normalsize}
'''
 (OUT/'latex/layout.tex').write_text(layout,'utf-8')
 main=r'''% !TEX program = xelatex
\documentclass[bwprint,fontset=fandol]{gmcmthesis}
\newif\ifSubmissionLayout
LAYOUTFLAG
\usepackage{microtype}
\usepackage{bookmark}
\usepackage{placeins}
\usepackage{needspace}
\usepackage{etoolbox}
\usepackage{xurl}
\pdfstringdefDisableCommands{\def\thinskip{}\def\quad{ }}
\hypersetup{hidelinks,pdftitle={问题1 多模态情感特征提取与时序对齐},pdfauthor={PDFAUTHOR},pdfsubject={100条样本的自动文本异常检测与人脸有效帧掩码}}
\setmonofont{texgyrecursor-regular.otf}[BoldFont=texgyrecursor-bold.otf,ItalicFont=texgyrecursor-italic.otf,BoldItalicFont=texgyrecursor-bolditalic.otf,Scale=0.88]
\setlength{\emergencystretch}{2em}
\setlength{\LTpre}{8pt}
\setlength{\LTpost}{10pt}
\setcounter{topnumber}{3}
\renewcommand{\topfraction}{0.9}
\renewcommand{\textfraction}{0.08}
\renewcommand{\floatpagefraction}{0.7}
\providecommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\providecommand{\passthrough}[1]{#1}
\setcounter{tocdepth}{3}
\setlength{\cftsubsecnumwidth}{3.5em}
\setlength{\cftsubsubsecnumwidth}{4.5em}
\input{template_compat}
\input{metadata}
\input{layout}
\begin{document}
\hypersetup{pageanchor=false}
\maketitle
\hypersetup{pageanchor=true}
\begin{abstract}
\input{sections/abstract}
\keywords{KEYWORDS}
\end{abstract}
\clearpage
\pagestyle{plain}
\ifSubmissionLayout\else
\maketoc
\clearpage
\fi
\input{sections/preliminaries}
\clearpage
\input{sections/q1}
\input{sections/evaluation_references}
\clearpage
\appendix
\renewcommand{\theHsection}{appendix.\Alph{section}}
\renewcommand{\theHsubsection}{appendix.\Alph{section}.\arabic{subsection}}
\renewcommand{\thesubsection}{\Alph{section}.\arabic{subsection}}
{\def\BodyBaseline{14.4bp}\normalsize\input{sections/appendix}}
\end{document}
'''
 main=main.replace('KEYWORDS',r'\quad '.join(esc(k) for k in metadata['keywords']))
 main=main.replace('PDFAUTHOR',esc('、'.join(m for m in metadata['members'] if m)))
 (OUT/'latex/main.tex').write_text(main.replace('LAYOUTFLAG',r'\SubmissionLayoutfalse'),'utf-8')
 (OUT/'latex/submission.tex').write_text(main.replace('LAYOUTFLAG',r'\SubmissionLayouttrue'),'utf-8')
 # A readable full manuscript mirrors the front matter and chapter structure.
 toc=[]
 for line in src.splitlines():
  if line.startswith('#'):
   level=len(line)-len(line.lstrip('#'));title=re.sub(r' \{#sec:q1:[^}]+\}', '', line[level:].strip())
   toc.append('  '*(level-1)+'- '+title)
 full='# '+metadata['title']+'\n\n学校：'+metadata['school']+'\n\n参赛队号：'+metadata['team_number']+'\n\n队员姓名：'+'、'.join(m for m in metadata['members'] if m)+'\n\n## 摘要\n\n'+abstract+'\n\n关键词：'+'；'.join(metadata['keywords'])+'\n\n## 目录\n\n'+'\n'.join(toc)+'\n- 附录A 配套材料与复现入口\n\n'+md+'\n\n'+appendix.replace('# 配套材料与复现入口','# 附录A 配套材料与复现入口',1)
 (OUT/'问题1排版全文.md').write_text(full,'utf-8')
 for k,(headers,rows) in TABLES.items():
  pass  # Tables already appear in the generated manuscript and LaTeX.
 with (OUT/'tables/modality_comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(TABLES['modalities'][0]);w.writerows(TABLES['modalities'][1])
 with (OUT/'tables/output_schema.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(TABLES['output_schema'][0]);w.writerows(TABLES['output_schema'][1])
 if not compile_pdf:
  print('Markdown, TeX, tables and citation interface generated; PDF compilation skipped.')
  return
 if not shutil.which('xelatex'): raise RuntimeError('XeLaTeX not found. Install TeX Live with Chinese/Fandol fonts and add xelatex to PATH.')
 (OUT/'latex/build').mkdir(exist_ok=True)
 for entry,output in [('main','问题1正式章节.pdf'),('submission','问题1官方提交版.pdf')]:
  for n in range(1,4):
   proc=subprocess.run(['xelatex','-interaction=nonstopmode','-halt-on-error','-file-line-error','-output-directory=build',entry+'.tex'],cwd=OUT/'latex',stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
   (OUT/'latex/build'/f'{entry}_compile_{n}.txt').write_bytes(proc.stdout)
   if proc.returncode:print(proc.stdout.decode('utf-8','replace')[-5500:]);raise SystemExit(proc.returncode)
 for entry,output in [('main','问题1正式章节.pdf'),('submission','问题1官方提交版.pdf')]:
  shutil.copy2(OUT/'latex/build'/f'{entry}.pdf',OUT/output)
 if (OUT/'latex/main.pdf').exists():
  shutil.copy2(OUT/'latex/build/main.pdf',OUT/'latex/main.pdf')
 print('Markdown, standalone chapter, template source and PDF built.')
if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--no-compile',action='store_true',help='Generate sources without running XeLaTeX')
 args=parser.parse_args()
 build(compile_pdf=not args.no_compile)
