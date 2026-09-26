"""Read-only Attachment 3 numeric parser; support module only."""
import csv,hashlib,json,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str((ROOT/'src').resolve()))
from e_model.data.static_pickle import inspect_pickle,Symbol,Buffer

def numeric(path,symbol):
    if isinstance(symbol,Symbol) and isinstance(symbol.kind,Symbol) and symbol.kind.args==('numpy','asarray'):
        dt=np.dtype(symbol.args[1]) if len(symbol.args)>1 else np.dtype('float32')
        if dt.hasobject or dt.kind not in 'fiu':raise ValueError('Unsupported inline dtype')
        a=np.asarray(symbol.args[0],dtype=dt)
        if not np.isfinite(a).all():raise ValueError('Nonfinite values')
        return a
    if not isinstance(symbol,Symbol) or not isinstance(symbol.state,tuple) or len(symbol.state)!=5:raise ValueError('Unsupported numeric array')
    version,shape,dtype,fort,buf=symbol.state
    if not isinstance(buf,Buffer) or not isinstance(dtype,Symbol):raise ValueError('Unsupported array buffer')
    dt=np.dtype(dtype.args[0]).newbyteorder(dtype.state[1])
    if dt.hasobject or dt.kind not in 'fiu' or int(np.prod(shape))*dt.itemsize!=buf.size:raise ValueError('Unsupported numeric dtype/shape')
    a=np.memmap(path,dtype=dt,mode='r',offset=buf.offset,shape=shape,order='F' if fort else 'C')
    if not np.isfinite(a).all():raise ValueError('Nonfinite values')
    return np.asarray(a)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
