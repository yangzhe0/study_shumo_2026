"""Behavior checks for false anchors, timeline failure and phrase/word distinction."""
from pathlib import Path
import copy
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from runtime import media_map as m
_,q1,config=m.load_q1(ROOT)
official=m.lex('Hi my name is')
ctc=[dict(w,start=1+i*.2,end=1.15+i*.2,score=.9) for i,w in enumerate(official)]
asr={'accepted':True,'language':'en','language_probability':.99,
     'words':[dict(w,start=c['start'],end=c['end'],probability=.99) for w,c in zip(official,ctc)]}
vad=[(1.,2.)]
def check(a=asr,c=ctc,v=vad):
    return m.target_candidate(official,list(range(4)),c,a,v,q1,config,3.)
base=check();assert base['passed']
early=copy.deepcopy(asr);early['words'][0]['start']=.4
fixed=check(early);assert fixed['passed'] and fixed['interval'][0]==1. and fixed['raw_interval'][0]==.4
wrong=copy.deepcopy(asr);wrong['words'][3]['normalized']='WAS'
assert not check(wrong)['passed']
assert not check(v=[])['passed']
ambiguous=copy.deepcopy(asr);ambiguous['words']*=2
assert not check(ambiguous)['passed']
weak=copy.deepcopy(ctc)
for w in weak:w['score']=.01
assert not check(c=weak)['passed']
internal=copy.deepcopy(asr);internal['words'][1]['start']=1.;internal['words'][1]['end']=1.5
candidate=check(internal)
# A larger internal boundary difference must not be reported as precise words.
internal['words'][2]['start']=1.15
candidate=check(internal)
assert candidate['passed'] and not candidate['word_boundaries_consistent']
timeline={'passed':True,'audio_offset':.5,'origin':10.}
pts=np.arange(0,3,.04)
r=m.final_target([candidate]*3,timeline,pts)
assert r['status']=='phrase_verified' and r['word_status']=='uncertain'
assert r['audio_start']==1.5 and all(1.5<=f['pts']<r['audio_end'] for f in r['frames'])
assert m.final_target([base]*3,dict(timeline,passed=False),pts)['status']=='unresolved'
assert m.final_target([base]*3,timeline,np.array([0.]))['status']=='unresolved'
bad=copy.deepcopy(base);bad['passed']=False;bad['reasons']=['text_changed']
assert m.final_target([base,bad,base],timeline,pts)['audio_start'] is None
print('PASS: valid phrase, silence correction, wrong word, silence, ambiguity, weak acoustic support, internal word uncertainty, timestamp offset, timeline rejection, absent frame, failed perturbation')
