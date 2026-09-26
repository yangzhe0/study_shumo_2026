"""Extract only the trusted official train and valid splits, stopping before test payload."""
import pickle
from read_valid_only import ValidOnlyUnpickler,ValidFound
class TrainValidUnpickler(ValidOnlyUnpickler):
 dispatch=ValidOnlyUnpickler.dispatch.copy()
 def load_setitems(self):
  pickle._Unpickler.load_setitems(self)
  d=self.stack[-1]
  if isinstance(d,dict) and all(k in d for k in ('id','text_bert','text','audio','vision','classification_labels','regression_labels','raw_text')):
   if len(d['id'])==3395:self.train=d
   if len(d['id'])==728:
    if not hasattr(self,'train'):raise RuntimeError('Expected official train before valid')
    raise ValidFound({'train':self.train,'valid':d})
 dispatch[pickle.SETITEMS[0]]=load_setitems
def read_train_valid(path):
 with open(path,'rb',buffering=0) as f:
  try:TrainValidUnpickler(f).load()
  except ValidFound as e:return e.value,{'bytes_consumed':f.tell(),'test_payload_deserialized':False,'train_n':3395,'valid_n':728}
 raise RuntimeError('Expected train/valid dictionary not found')
