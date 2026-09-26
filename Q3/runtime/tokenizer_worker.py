"""Tokenizer worker; no BERT weights, raw media or attachment2 are loaded."""
from pathlib import Path
import sys,json,os
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
from transformers import AutoTokenizer
root=Path(sys.argv[1]);t=AutoTokenizer.from_pretrained(root/'tokenizer',local_files_only=True,use_fast=True)
rows=json.loads((root/'outputs_q3_final/attachment4_final/attachment4_results.json').read_text())['results']
result={}
for r in rows:
 e=t(r['raw_text'],truncation=True,max_length=50,padding='max_length',return_offsets_mapping=True)
 result[r['id']]={'ids':e['input_ids'],'mask':e['attention_mask'],'type_ids':e['token_type_ids'],'offsets':e['offset_mapping'],'tokens':t.convert_ids_to_tokens(e['input_ids'])}
print(json.dumps(result,ensure_ascii=False))
