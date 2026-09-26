"""Portable submission entry point. Frozen scientific sources and data remain immutable."""
from pathlib import Path
import sys,os,argparse,json,hashlib,pickle,subprocess,shutil,importlib.util
sys.dont_write_bytecode=True
os.environ['PYTHONDONTWRITEBYTECODE']='1'
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from runtime.compat import configure
configure()
FINAL=ROOT/'outputs_q3_final'
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(p,obj):Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def fresh_output(p,create=True):
 p=Path(p).expanduser().resolve()
 if p.is_relative_to(ROOT) or p.exists():raise ValueError('Output must be a NEW path outside the submission directory')
 if create:p.mkdir(parents=True)
 return p
def get_data(path=None):
 p=Path(path or os.environ.get('Q3_ALIGNED_DATA',ROOT.parent/'题目/E题数据/附件2-数据集特征文件/aligned_50.pkl')).expanduser().resolve()
 if not p.is_file():raise FileNotFoundError('Provide --aligned-data or Q3_ALIGNED_DATA pointing to official attachment2 aligned_50.pkl')
 return p
def check_manifest():
 m=json.loads((ROOT/'MANIFEST.json').read_text())
 expected=m['files'];actual={str(p.relative_to(ROOT)) for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='MANIFEST.json' and 'runs' not in p.relative_to(ROOT).parts}
 assert actual==set(expected),{'extra':sorted(actual-set(expected)),'missing':sorted(set(expected)-actual)}
 for rel,v in expected.items():
  p=ROOT/rel;assert p.stat().st_size==v['bytes'] and digest(p)==v['sha256'],rel
 return len(expected)
def components():
 import torch
 import run_comparison as base
 cp=FINAL/'m3_weighted_alpha075_seed42_final.pt'
 assert digest(cp)=='4a89a9b28feedf73bb382eb2de8461761f5892ee011cf16c993feb4e45a6d24e'
 assert digest(FINAL/'preprocessing.npz')=='c946c7054f3292d7620e62710196f8c6239aef2d926ea9462c845410a1fe8e27'
 ck=torch.load(cp,map_location='cpu',weights_only=True);cfg=ck['config']
 assert ck['model']=='M3' and ck['seed']==42 and cfg['class_weight_alpha']==.75
 base.seed_all(42);torch.set_num_threads(cfg['threads'])
 device='cuda' if torch.cuda.is_available() else 'cpu'
 model=base.Candidate('M3',cfg).to(device);model.load_state_dict(ck['state_dict']);model.eval();model.requires_grad_(False)
 return base,model,device,ck
def normalize(xs,mask):
 import numpy as np
 with np.load(FINAL/'preprocessing.npz') as norm:
  for name,x in zip(['text','audio','vision'],xs):
   zero=np.all(x==0,axis=-1);x-=norm[name+'_mean'];x/=norm[name+'_std'];x[zero|~mask]=0
   assert np.isfinite(x).all()
 return xs
def forward(model,device,xs,lengths):
 import torch,numpy as np
 ys=[];ps=[]
 with torch.inference_mode():
  for i in range(0,len(lengths),32):
   logits,y,_=model([torch.from_numpy(x[i:i+32]).to(device) for x in xs],torch.from_numpy(lengths[i:i+32]))
   ys.append(y.cpu().numpy());ps.append(logits.softmax(1).cpu().numpy())
 return np.concatenate(ys),np.concatenate(ps)
def attachment4():
 import numpy as np
 paths=sorted((ROOT/'data/attachment4/aligned_50').glob('*.pkl'));assert len(paths)==20
 hashes=json.loads((FINAL/'attachment4_final/inference_audit.json').read_text())['feature_hashes']
 for p in paths:assert digest(p)==hashes[p.name],p.name
 records=[pickle.loads(p.read_bytes()) for p in paths]
 b=np.stack([r['text_bert'] for r in records]);assert b.shape==(20,3,50)
 lengths=b[:,1].sum(1).astype(np.int64)-2
 assert np.isin(b[:,1],[0,1]).all() and np.all((lengths>=1)&(lengths<=48))
 assert (b[:,0,0]==101).all() and (b[np.arange(20),0,lengths+1]==102).all()
 mask=np.arange(48)[None,:]<lengths[:,None]
 xs=[np.stack([r[m] for r in records])[:,1:49].astype(np.float32,copy=True) for m in ['text','audio','vision']]
 for x in xs:x[~mask]=0
 return records,normalize(xs,mask),lengths
def predict(args):
 import numpy as np,pandas as pd
 _,model,device,_=components();records,xs,lengths=attachment4();y,p=forward(model,device,xs,lengths)
 old=json.loads((FINAL/'attachment4_final/inference_results.json').read_text())['results']
 assert [str(r['id']) for r in records]==[r['id'] for r in old]
 delta=float(np.max(abs(y-np.array([r['pred_strength'] for r in old]))));assert delta<1e-6
 assert p.argmax(1).tolist()==[r['pred_class_index'] for r in old]
 probability_delta=float(np.max(abs(p-np.array([[r['p_negative'],r['p_neutral'],r['p_positive']] for r in old]))))
 assert probability_delta<1e-6
 report={'n':20,'device':device,'max_strength_error':delta,'max_probability_error':float(np.max(abs(p-np.array([[r['p_negative'],r['p_neutral'],r['p_positive']] for r in old])))),'classes_match':True}
 if args.output:
  out=fresh_output(args.output);names=['Negative','Neutral','Positive']
  pd.DataFrame([{'id':str(r['id']),'pred_class':names[int(p[i].argmax())],'pred_strength':float(y[i]),'p_negative':float(p[i,0]),'p_neutral':float(p[i,1]),'p_positive':float(p[i,2])} for i,r in enumerate(records)]).to_csv(out/'predictions.csv',index=False,encoding='utf-8-sig')
  save(out/'verification.json',report)
 return report
def validate(args):
 import numpy as np,pandas as pd
 from read_valid_only import read_valid
 from sklearn.metrics import accuracy_score,f1_score,mean_absolute_error
 base,model,device,_=components();s,reader=read_valid(get_data(args.aligned_data))
 xs,ln,ys,cs,ids,mask=base.extract_split(s);saved=pd.read_csv(FINAL/'modality_ablation_valid.csv')
 assert ids==saved.id.tolist() and np.array_equal(cs,saved.true_class)
 y,p=forward(model,device,normalize(xs,mask),ln)
 assert np.max(abs(y-saved.pred_reg.to_numpy()))<1e-6 and p.argmax(1).tolist()==saved.pred_class.tolist()
 return {'n':len(ids),'max_strength_error':float(np.max(abs(y-saved.pred_reg.to_numpy()))),'classes_match':True,'accuracy':accuracy_score(cs,p.argmax(1)),'macro_f1':f1_score(cs,p.argmax(1),average='macro'),'mae':mean_absolute_error(ys,y),'pearson':float(np.corrcoef(ys,y)[0,1]),'reader':reader}
def evidence():
 # The original independent checker is executed with its only output write removed.
 import ast,contextlib,io
 src=(ROOT/'verify_attribution_outputs.py').read_text();tree=ast.parse(src)
 removed=[]
 for node in list(tree.body):
  if isinstance(node,ast.Expr) and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and node.value.func.attr=='write_text':tree.body.remove(node);removed.append(node.lineno)
 assert len(removed)==1
 ns={'__file__':str(ROOT/'verify_attribution_outputs.py'),'__name__':'__evidence_check__'}
 with contextlib.redirect_stdout(io.StringIO()):
  exec(compile(tree,str(ROOT/'verify_attribution_outputs.py'),'exec'),ns)
 checks=dict(ns['checks']);checks.pop('unresolved_ids',None)
 checks['scope']='frozen Shapley/IG and window attribution; current media is checked by verify-delivery'
 return checks
def tokens(python=None):
 py=python or os.environ.get('Q3_TOKENIZER_PYTHON',sys.executable)
 cmd=[py,'-B',str(ROOT/'runtime/tokenizer_worker.py'),str(ROOT)]
 if Path(py).resolve()!=Path(sys.executable).resolve():raise ValueError('Use the same MS interpreter for tokenization')
 return json.loads(subprocess.check_output(cmd,text=True))
def check_tokens(args):
 import numpy as np
 token_map=tokens(args.tokenizer_python)
 meta=json.loads((FINAL/'attachment4_final/inference_results.json').read_text())['token_metadata']
 rows=json.loads((FINAL/'attachment4_final/attachment4_results.json').read_text())['results']
 for r,b in zip(rows,meta):
  t=token_map[r['id']];assert r['id']==b['id']
  assert np.array_equal([t['ids'],t['mask'],t['type_ids']],b['text_bert'])
  for task in ['reg','cls']:
   positions=r[f'best_{task}_effective_positions'];a,z=t['offsets'][positions[0]][0],t['offsets'][positions[-1]][1]
   assert a==r[f'{task}_key_char_start'] and z==r[f'{task}_key_char_end']
   assert r['raw_text'][a:z]==r[f'{task}_key_text_fragment']
 return {'token_channels_match':20,'reg_cls_character_spans_match':40,'bert_feature_vectors_recomputed':False,'media_verification_entry':'verify-delivery'}
def explain(args):
 import numpy as np
 out=fresh_output(args.output)
 from runtime import infer_features as task
 task.ROOT=ROOT;task.FINAL=FINAL;task.DATA=ROOT/'data/attachment4/aligned_50';task.OUT=out
 task.main()
 old=json.loads((FINAL/'attachment4_final/inference_results.json').read_text())['results'];new=json.loads((out/'inference_results.json').read_text())['results']
 assert len(old)==len(new)==20
 maxdelta=0.;count=0
 for a,b in zip(old,new):
  assert a['id']==b['id']
  for k,v in a.items():
   if k in ['feature_file','video_file']:continue
   if isinstance(v,float):maxdelta=max(maxdelta,abs(v-b[k]));assert abs(v-b[k])<2e-6,(a['id'],k,v,b[k])
   else:assert v==b[k],(a['id'],k)
   count+=1
 report={'n':20,'checked_fields':count,'max_numeric_error':maxdelta,'existing_results_changed':False,'raw_media_needed':False}
 save(out/'replay_verification.json',report)
 return report
def train(args):
 import numpy as np,torch
 import run_comparison as base,run_weighted_ce as weighted
 from unittest.mock import patch
 from runtime.read_splits import read_train_valid
 data=get_data(args.aligned_data);out=fresh_output(args.output)
 splits,reader=read_train_valid(data)
 # Reuse the original normalization, datasets and training functions byte-for-byte.
 # Supply only the safely extracted train/valid dictionary to the original loader.
 with patch.object(base.pickle,'load',return_value=splits):tr,va,ids=base.load_data(data,out)
 with np.load(out/'preprocessing.npz') as a,np.load(FINAL/'preprocessing.npz') as b:
  assert set(a.files)==set(b.files) and all(np.array_equal(a[k],b[k]) for k in a.files)
 cfg=json.loads((ROOT/'config/final_training.json').read_text());cfg['data']=str(data);cfg['output']=str(out)
 counts=torch.bincount(tr.tensors[-1],minlength=3).numpy()
 assert np.allclose((len(tr)/(3*counts.astype(float)))**.75,cfg['class_weights'],atol=1e-14,rtol=0)
 assert ids==__import__('pandas').read_csv(FINAL/'modality_ablation_valid.csv').id.tolist()
 weighted.test_loss(cfg['class_weights']);save(out/'config.json',cfg)
 report={'train_n':len(tr),'valid_n':len(va),'class_counts':counts.tolist(),'normalizers_match_frozen_exactly':True,'weighted_loss_check':True,'reader':reader,'training_executed':not args.check_only}
 save(out/'preflight.json',report)
 if not args.check_only:
  assert torch.cuda.is_available(),'Original training requires CUDA'
  torch.set_num_threads(cfg['threads']);base.loss_fn=weighted.weighted_loss
  report['training_result']=base.train_one('M3',42,cfg,tr,va,ids,out,torch.device('cuda'))
 return report
def attribution(args):
 out=fresh_output(args.output,create=False)
 os.environ['Q3_ALIGNED_DATA']=str(get_data(args.aligned_data))
 if args.tokenizer_python and Path(args.tokenizer_python).resolve()!=Path(sys.executable).resolve():raise ValueError('Use the same MS interpreter for tokenization')
 os.environ['Q3_TOKENIZER_PYTHON']=sys.executable
 from runtime import attribution as task
 sys.argv=['attribution','--output',str(out)] + (['--smoke'] if args.smoke else [])
 task.main()
 comparison=None
 if not args.smoke:
  from runtime.compare_attribution import compare
  comparison=compare(out)['status']
 return {'output':str(out),'smoke':args.smoke,'frozen_results_overwritten':False,'comparison':comparison}
def verify(args):
 files=check_manifest();pred=predict(argparse.Namespace(output=None));ev=evidence()
 provenance=json.loads((ROOT/'provenance/source_hashes.json').read_text())
 for rel,h in provenance.items():
  # The published CSV is verified against fresh inference and media evidence.
  # This original import checksum remains historical and is not rewritten.
  if rel=='submission/attachment4_predictions_explanations.csv':continue
  assert digest(ROOT/rel)==h,rel
 from publish_delivery import verify_published
 delivery=verify_published()
 return {'status':'PASS','manifest_files':files,'preserved_import_sources':len(provenance)-1,'prediction':pred,'evidence':ev,'delivery':delivery}

def main():
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
 sub.add_parser('verify');sub.add_parser('verify-evidence')
 sub.add_parser('verify-delivery')
 q=sub.add_parser('media-map');q.add_argument('--output',required=True);q.add_argument('--media-root',default=os.environ.get('Q3_MEDIA_ROOT',str(ROOT.parent/'题目/E题数据/附件4-可解释专项视频样本与特征文件/附件4-可解释专项视频样本与特征文件/对齐版本/videos')))
 q=sub.add_parser('deliver');q.add_argument('--output',type=Path,required=True);q.add_argument('--media-evidence',type=Path);q.add_argument('--rebuild-media',action='store_true')
 for name in ['figures','paper']:
  q=sub.add_parser(name);q.add_argument('--output',required=True)
 q=sub.add_parser('predict');q.add_argument('--output',required=True)
 q=sub.add_parser('validate');q.add_argument('--aligned-data')
 q=sub.add_parser('token-map');q.add_argument('--tokenizer-python')
 q=sub.add_parser('explain');q.add_argument('--output',required=True)
 q=sub.add_parser('train');q.add_argument('--output',required=True);q.add_argument('--aligned-data');q.add_argument('--check-only',action='store_true')
 q=sub.add_parser('attribution');q.add_argument('--output',required=True);q.add_argument('--aligned-data');q.add_argument('--tokenizer-python');q.add_argument('--smoke',action='store_true')
 args=p.parse_args();actions={'verify':verify,'predict':predict,'validate':validate,'token-map':check_tokens,'explain':explain,'train':train,'attribution':attribution}
 if args.command=='media-map':
  from runtime import media_map
  out=Path(args.output).resolve();assert out.is_relative_to(ROOT/'runs')
  result=media_map.run(ROOT,out,args.media_root)
 elif args.command=='deliver':
  import close_loop
  close_loop.run(args)
  from publish_delivery import publish
  result=publish(args.output)
 elif args.command=='verify-delivery':
  from publish_delivery import verify_published
  result=verify_published()
 elif args.command in ['figures','paper']:
  from runtime import build_artifacts
  result=getattr(build_artifacts,args.command)(fresh_output(args.output))
 else:result=evidence() if args.command=='verify-evidence' else actions[args.command](args)
 print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
if __name__=='__main__':main()
