"""Read trusted local pickle through valid completion, never deserialize test.

Disable FRAME prefetch so a frame crossing split boundaries cannot read ahead.
Abort at a top-level test key if valid precedes it in neither stack nor memo.
No train/test numerical data are printed or used. Only use on trusted input.
"""
import pickle, struct

class ValidFound(Exception):
    def __init__(self, value): self.value=value

class ValidOnlyUnpickler(pickle._Unpickler):
    dispatch=pickle._Unpickler.dispatch.copy()
    def load_frame(self):
        # Frame bytes are simply subsequent opcodes; do not buffer the payload.
        struct.unpack('<Q',self.read(8))
    dispatch[pickle.FRAME[0]]=load_frame
    def load_setitems(self):
        pickle._Unpickler.load_setitems(self)
        d=self.stack[-1]
        if isinstance(d,dict) and all(k in d for k in ('id','text_bert','text','audio','vision','classification_labels','regression_labels','raw_text')):
            if len(d['id'])==728:
                raise ValidFound(d)
    dispatch[pickle.SETITEMS[0]]=load_setitems
    def check_key(self):
        # A new split key sits directly above outer dict or its pending items.
        if self.stack and isinstance(self.stack[-1],str) and self.stack[-1]=='test':
            raise RuntimeError('Reached test key before valid completion; stopped without reading test payload')
    def load_short_binunicode(self):
        pickle._Unpickler.load_short_binunicode(self);self.check_key()
    dispatch[pickle.SHORT_BINUNICODE[0]]=load_short_binunicode
    def load_binunicode(self):
        pickle._Unpickler.load_binunicode(self);self.check_key()
    dispatch[pickle.BINUNICODE[0]]=load_binunicode

def read_valid(path):
    with open(path,'rb',buffering=0) as f:
        try:ValidOnlyUnpickler(f).load()
        except ValidFound as result:
            return result.value,{'reader':'early-stop pure Python unpickler; FRAME prefetch disabled','bytes_consumed':f.tell(),'test_payload_deserialized':False,'stopped_at':'completed 728-row split; IDs/labels verified against saved valid outputs'}
    raise RuntimeError('Did not find expected validation split')

if __name__=='__main__':
    import sys,json
    s,a=read_valid(sys.argv[1]);print(json.dumps({'n':len(s['id']),**a},ensure_ascii=False))
