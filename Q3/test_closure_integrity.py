"""Actual final verifier must reject contradictory time/sample claims."""
from pathlib import Path
import copy,sys
sys.dont_write_bytecode=True
import close_loop as c
from runtime import media_map as m
root=Path(__file__).resolve().parent;out=Path(sys.argv[1]).resolve()
assert out.is_relative_to(root/'runs')
original=m.read;tests=[]
assert c.verify(out)['status']=='PASS'
for mode in ('seconds','sample_range'):
    def altered(path):
        value=original(path)
        if Path(path)==out/'results.json':
            value=copy.deepcopy(value)
            target=next(e for e in value['results'] if e['prediction']['id']=='05')['targets']['reg']
            if mode=='seconds':target['audio_start']+=.1
            else:target['audio_sample_range'][0]+=1600
        return value
    m.read=altered
    try:
        c.verify(out)
    except AssertionError:tests.append(dict(mutation=mode,rejected=True))
    else:raise AssertionError('tampering escaped verification: '+mode)
    finally:m.read=original
report=dict(status='PASS',tests=tests,actual_artifacts_modified=False)
m.save(out/'tamper_tests.json',report);print(report)
