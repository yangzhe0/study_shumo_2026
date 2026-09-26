"""Extract native inputs from the supplied 100 videos into a new directory.

The extractor is the successful final batch's run_one, with its obsolete demo
entry and preview plot removed. Historical CTC values are diagnostic only;
final temporal anchors are selected by build_features.py from locked ASR.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import logging
import gc
from platform_tools import model_dir

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT/'reproduced_native')
    p.add_argument('--limit', type=int)
    args = p.parse_args()
    if args.limit is not None and not 1 <= args.limit <= 100:
        p.error('--limit must be between 1 and 100')
    target = args.output.resolve()
    if target == ROOT or target == ROOT/'native' or target.is_relative_to(ROOT/'native'):
        p.error('Do not overwrite retained native inputs')
    target.mkdir(parents=True, exist_ok=True)
    import extract_native as pipeline
    import openpyxl
    pipeline.torch.set_num_threads(4)
    pipeline.torch.manual_seed(20260923)
    pipeline.np.random.seed(20260923)
    keys=json.loads((ROOT/'config/sample_keys.json').read_text('utf-8'))
    rows=list(csv.DictReader((ROOT/'data/inventory_100.csv').open(encoding='utf-8-sig')))
    book=openpyxl.load_workbook(ROOT/'data/label-100.xlsx',read_only=True,data_only=True)
    originals={(str(a),str(b)):(c,float(d),e) for a,b,c,d,e in book['label'].iter_rows(min_row=2,values_only=True)}
    book.close()
    assert len(originals)==len(rows)==len(keys)==100
    processor=pipeline.Wav2Vec2Processor.from_pretrained(model_dir('wav2vec2'),local_files_only=True)
    model=pipeline.Wav2Vec2ForCTC.from_pretrained(model_dir('wav2vec2'),local_files_only=True).eval()
    completed=[]
    for row in rows[:args.limit] if args.limit else rows:
        for name in ['duration_sec','video_duration_sec','video_start_sec','audio_start_sec','label']:
            row[name]=float(row[name])
        for name in ['width','height','sample_rate','channels']: row[name]=int(row[name])
        assert originals[(row['video_id'],row['clip_id'])]==(row['text'],row['label'],row['annotation'])
        row['selection']=keys[row['sample_id']]
        row['sha256']=hashlib.sha256((ROOT/row['video_path']).read_bytes()).hexdigest()
        completed.append(pipeline.run_one(row,processor,model,target))
        logger=logging.getLogger('FET-Single')
        for handler in list(logger.handlers):handler.close();logger.removeHandler(handler)
        gc.collect()
    (target/'extraction_report.json').write_text(json.dumps({'samples':completed,'count':len(completed)},ensure_ascii=False,indent=2),'utf-8')


if __name__=='__main__':main()
