"""Adversarial and nonzero-offset tests for the new refinement branch."""
from pathlib import Path
import sys,copy
sys.dont_write_bytecode=True
import numpy as np
import refine_anchors as r
from runtime import media_map as m
root=Path(__file__).resolve().parent;out=Path(sys.argv[1]).resolve()
assert out.is_relative_to(root/'runs')
execution=m.read(out/'execution.json');prior=root/execution['phrase_run']
entry=next(e for e in m.read(prior/'media_mapping.json')['results'] if e['id']=='13')
d=m.read(out/'13.json')['cls'];_,_,cfg=m.load_q1(root)
media=root.parent/execution['media_root'];pts=r.p.frame_pts(media/'13.mp4',entry['timeline']['origin'])
tests=[]
def check(name,condition):
    assert condition,name
    tests.append(dict(name=name,passed=True))
def call(e=entry,context=d['context'],crops=d['crops'],acoustic=d['acoustic'],times=pts):
    return r.evaluate(e,e['targets']['cls'],context,crops,acoustic,times,cfg)
base=call();check('actual_target_localized',base is not None)
for token in ('NOT','CANT','DONT','WONT','NEVER','CANNOT'):
    a=copy.deepcopy(d['acoustic'])
    for crop in a:
        for run in crop:
            j=next(i for i,w in enumerate(run['blind']) if w['word']=='I')
            run['blind'][j+1]['word']=run['blind'][j+1]['normalized']=token
    check('reject_negation_'+token,call(acoustic=a) is None)
a=copy.deepcopy(d['acoustic'])
for crop in a:
    for run in crop:run['blind']=[w for w in run['blind'] if w['word']!='RELATIONSHIP']
check('reject_missing_endpoint',call(acoustic=a) is None)
a=copy.deepcopy(d['acoustic'])
for crop in a:
    for run in crop:run['blind']*=2
check('reject_duplicate_anchors',call(acoustic=a) is None)
a=copy.deepcopy(d['acoustic'])
for crop in a:
    for run in crop:
        for w in run['blind']:w['start']+=.5;w['end']+=.5
check('reject_shifted_blind_audio',call(acoustic=a) is None)
c=copy.deepcopy(d['crops'])
for crop in c:
    for run in crop['asr_runs']:
        for w in run['words']:w['start']+=.5;w['end']+=.5
check('reject_wrong_asr_times',call(crops=c) is None)
c=copy.deepcopy(d['context']);c['status']='unresolved'
check('requires_verified_enclosing_context',call(context=c) is None)
e=copy.deepcopy(entry);e['timeline']['audio_offset']+=2.
c=copy.deepcopy(d['context']);c['audio_start']+=2.;c['audio_end']+=2.
shift=call(e=e,context=c,times=pts+2.)
check('nonzero_audio_offset_preserves_sample_location',shift is not None and abs(shift['audio_start']-base['audio_start']-2.)<1e-10 and abs(shift['audio_end']-base['audio_end']-2.)<1e-10)
check('nonzero_offset_preserves_frame_indices',[f['index'] for f in shift['frames']]==[f['index'] for f in base['frames']])
report=dict(status='PASS',checks=len(tests),tests=tests,script_sha256=m.sha(Path(__file__)))
m.save(out/'refined_policy_tests.json',report);print(report)
