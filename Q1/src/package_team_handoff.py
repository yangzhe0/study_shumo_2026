"""Package the current Q1 manuscript and results for teammates, without inference."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]

README = '''# 第一问交接

先看 `paper/问题1答案.pdf`（32页），整合正文用 `paper/问题1独立章节.md`。
`paper/问题1正文.md`包含背景、模型评价和参考文献；`paper/source/`是写作源，
`paper/latex/sections/q1.tex`和`paper/latex/tables/`供LaTeX整合。
图件在`paper/figures/`，图4.4、4.6使用带`_paper`后缀的最新版。
合入总论文时统一章节号、图表号、公式号和参考文献序号。

| 内容 | 位置 |
|---|---|
| 最新答案、可编辑章节与图件 | paper/ |
| 100条最终特征、时间映射、质量记录 | results/各样本目录 |
| 100条汇总、来源清单、字段定义 | results/summary_100.csv、source_manifest_100.csv、output_schema.csv |
| 时序检验、典型窗口及文本敏感性实验 | experiments/ |
| 核心处理代码与参数 | src/、config/ |
| 锁定ASR、媒体审计及验证证据 | evidence/ |
| 文件哈希与来源 | PACKAGE_MANIFEST.json |

读取和检查（Python 3.11，NumPy）：

```powershell
python -m pip install -r requirements.txt
python verify_handoff.py
python read_features.py
```

`read_features.load_sample(key)`读取单样本；`load_batch()`在内存中补齐100条，
返回文本(100,59,768)、语音(100,59,25)、视觉(100,59,1404)及独立掩码。
必须同时使用`time_mask`与`text_mask/audio_mask/vision_mask`。
零向量可能表示缺失，不等于情感中性；时间单位为微秒。
NPZ保留26个数组，省略的词均值和CLS表示可由保留的token特征推导。

本包用于第一问结果交接、读取和论文整合，不是整题最终提交包。
附件一原视频、全量native缓存、预训练权重和本机环境仍保存在原作者的
完整`Q1_final`工程。本包中的原始输入路径及完整重跑说明指向该工程；
单独解压本包不能执行全量原始特征提取或重新推理。核心源代码原样附带。
无需让队友为整合论文重新训练或运行ASR。

合并三问后再按官方模板补齐整题封皮，生成最终PDF及MD5，并统一控制附件大小。
'''

READER = '''"""Read locked Q1 results without raw media, models, or inference."""
from pathlib import Path
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parent

def rows():
    with (ROOT/'results/summary_100.csv').open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def load_sample(key):
    if key not in {r['key'] for r in rows()}:
        raise KeyError(key)
    directory = ROOT/'results'/key
    with np.load(directory/'features.npz', allow_pickle=False) as data:
        arrays = {name: data[name].copy() for name in data.files}
    metadata = json.loads((directory/'metadata.json').read_text('utf-8'))
    return arrays, metadata

def load_batch():
    samples = [load_sample(row['key']) for row in rows()]
    lengths = [len(arrays['time_mask']) for arrays, _ in samples]
    n, maximum = len(samples), max(lengths)
    result = {'sample_id': np.array([m['sample_id'] for _, m in samples]),
              'valid_length': np.array(lengths, dtype=np.int64),
              'official_label': np.array([m['label'] for _, m in samples], dtype=np.float64)}
    fields = ['text_feature', 'audio_feature', 'vision_feature',
              'text_mask', 'audio_mask', 'vision_mask', 'time_mask', 'time_index_us',
              'audio_observed_feature', 'audio_observed_mask']
    for name in fields:
        example = samples[0][0][name]
        result[name] = np.zeros((n, maximum, *example.shape[1:]), dtype=example.dtype)
        for i, (arrays, _) in enumerate(samples):
            result[name][i, :lengths[i]] = arrays[name]
    return result

if __name__ == '__main__':
    print(json.dumps({k: list(v.shape) for k, v in load_batch().items()}, indent=2))
'''

VERIFIER = '''"""Validate all package bytes, 100 sample identities, arrays and masks."""
from pathlib import Path
import hashlib
import json
import numpy as np
from read_features import rows, load_sample, load_batch

ROOT = Path(__file__).resolve().parent

def require(value, message):
    if not value:
        raise ValueError(message)

def verify():
    manifest = json.loads((ROOT/'PACKAGE_MANIFEST.json').read_text('utf-8'))
    for item in manifest['files']:
        path = (ROOT/item['path']).resolve()
        require(path.is_relative_to(ROOT), 'Invalid manifest path')
        require(path.is_file(), 'Missing file: '+item['path'])
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        require(digest == item['sha256'], 'Changed file: '+item['path'])
    summary = rows()
    require(len(summary) == len({r['sample_id'] for r in summary}) == 100, 'Sample count or IDs')
    require(len({r['key'] for r in summary}) == 100, 'Duplicate sample keys')
    require({r['key'] for r in summary} == {p.parent.name for p in (ROOT/'results').glob('*/features.npz')}, 'Feature set')
    windows = 0
    for row in summary:
        arrays, metadata = load_sample(row['key'])
        require(metadata['sample_id'] == row['sample_id'] and metadata['key'] == row['key'], 'Sample identity')
        file = ROOT/'results'/row['key']/'features.npz'
        require(hashlib.sha256(file.read_bytes()).hexdigest() == metadata['feature_sha256'], 'Feature reference hash')
        count = int(row['valid_length'])
        windows += count
        require(arrays['time_mask'].shape == (count,) and arrays['time_mask'].all(), 'Unpadded time mask')
        for modality, dimension in [('text',768),('audio',25),('vision',1404)]:
            values, mask = arrays[modality+'_feature'], arrays[modality+'_mask']
            require(values.shape == (count,dimension) and mask.shape == (count,), 'Feature shape')
            require(np.isfinite(values).all(), 'Non-finite feature')
            require((values[~mask] == 0).all(), 'Missing-value convention')
        require(arrays['time_index_us'].shape == (count,2), 'Time intervals')
    batch = load_batch()
    statistics = json.loads((ROOT/'results/statistics.json').read_text('utf-8'))
    require(windows == statistics['time_windows'] == 1627, 'Window count')
    for name, shape in statistics['padded_shapes'].items():
        require(list(batch[name].shape) == shape, 'Padded shape: '+name)
    for modality in ['text','audio','vision','audio_observed']:
        require(int(batch[modality+'_mask'].sum()) == statistics['valid_windows'][modality], 'Mask total: '+modality)
    print(json.dumps({'status':'passed','files_verified':len(manifest['files']),
        'samples':100,'windows':windows,'max_windows':59,'arrays_finite':True,
        'feature_hashes_and_metadata':'passed','batch_and_masks':'passed'}, indent=2))

if __name__ == '__main__':
    verify()
'''


def build(output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    archive = output/'第一问交接.zip'
    if archive.exists():
        raise FileExistsError('The handoff already exists; review it before rebuilding.')
    files = {}
    source_map = {}

    def add(path, name=None):
        path = Path(path)
        name = name or path.relative_to(ROOT).as_posix()
        files[name] = path.read_bytes()
        source_map[name] = path.relative_to(ROOT).as_posix()

    for folder in ['results', 'config', 'experiments']:
        for path in sorted((ROOT/folder).rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts:
                add(path)
    for path in sorted((ROOT/'src').glob('*.py')):
        if not path.name.startswith(('package_', 'test_')):
            add(path)
    evidence_names = ['asr_audit.json','media_audit.json','feature_definitions.json',
        'run_manifest.json','reproduction_check.json','automatic_detection_checks.json',
        'text_representation_checks.json','viewer_paper_figures.json','viewer_paper_pdf_checks.json',
        'school_figure_render_report.json','alignment_revision_validation.json',
        'sampling_rate_revision.json']
    for name in evidence_names:
        add(ROOT/'evidence'/name)
    for path in sorted((ROOT/'evidence/visual_quality').rglob('*')):
        if path.is_file():
            add(path)
    add(ROOT/'data/inventory_100.csv')
    add(ROOT/'data/label-100.xlsx')
    add(ROOT/'tools/mmsa_fet_patched.zip')
    add(ROOT/'tools/LICENSE')
    add(ROOT/'paper/问题1官方提交版.pdf', 'paper/问题1答案.pdf')
    for name in ['问题1独立章节.md', '问题1正文.md']:
        add(ROOT/'paper'/name)
    for folder in ['paper/source','paper/latex']:
        for path in sorted((ROOT/folder).rglob('*')):
            if path.is_file() and 'build' not in path.relative_to(ROOT).parts:
                add(path)
    images = set()
    for name, content in list(files.items()):
        if name.endswith('.md') and name.startswith('paper/'):
            for relative in re.findall(r'!\[[^\]]*\]\(([^)]+)\)', content.decode('utf-8')):
                image = (ROOT/name).parent.joinpath(relative).resolve()
                if image.is_relative_to(ROOT/'paper') and image.is_file():
                    images.add(image)
    for path in sorted(images):
        add(path)
    for stem in ['04_normal_correspondence_paper','05_mismatch_case_paper']:
        for suffix in ['.svg','.json']:
            add(ROOT/'paper/figures'/(stem+suffix))
    # Freeze original model provenance without copying large pretrained weights.
    for path in sorted((ROOT/'models').rglob('provenance.json')):
        add(path)
    files['AGENTS.md'] = README.encode('utf-8')
    files['requirements.txt'] = b'numpy==1.26.4\n'
    files['read_features.py'] = READER.encode('utf-8')
    files['verify_handoff.py'] = VERIFIER.encode('utf-8')
    manifest = {'kind':'Q1-teammate-handoff', 'manuscript_revision':'q1-sampling-rate-correction-20260926',
        'sample_count':100, 'raw_inference_inputs_included':False,
        'files':[{'path':name,'size_bytes':len(content),'sha256':hashlib.sha256(content).hexdigest(),
                  'source':source_map.get(name,'generated by package_team_handoff.py')}
                 for name,content in sorted(files.items())]}
    files['PACKAGE_MANIFEST.json'] = (json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name,content in sorted(files.items()):
            z.writestr('第一问交接/'+name,content)
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError('Archive CRC validation failed')
    report={'archive':archive.name,'bytes':archive.stat().st_size,
        'sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'files':len(files),
        'samples':100,'manuscript_pages':32,'crc':'passed',
        'isolated_validation':'pending','source_feature_files_unchanged':True}
    (output/'交接校验.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n','utf-8')
    print(json.dumps(report,ensure_ascii=True,indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT.parent/'交接')
    build(parser.parse_args().output)
