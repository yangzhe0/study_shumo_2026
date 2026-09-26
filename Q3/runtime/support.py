"""Resource resolution for original auxiliary-attribution implementation."""
from pathlib import Path
import os,sys,json,subprocess
ROOT=Path(__file__).resolve().parents[1]
def aligned_data():
 p=Path(os.environ.get('Q3_ALIGNED_DATA',ROOT.parent/'题目/E题数据/附件2-数据集特征文件/aligned_50.pkl')).expanduser().resolve()
 if not p.is_file():raise FileNotFoundError('Set Q3_ALIGNED_DATA or pass --aligned-data')
 return p
def tokenize_existing(final):
 py=os.environ.get('Q3_TOKENIZER_PYTHON',sys.executable)
 if Path(py).resolve()!=Path(sys.executable).resolve():raise ValueError('Use the same MS interpreter for tokenization')
 return json.loads(subprocess.check_output([py,'-B',str(ROOT/'runtime/tokenizer_worker.py'),str(ROOT)],text=True))
