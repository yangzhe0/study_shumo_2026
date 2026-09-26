"""Adversarial checks using actual recorded Q3 candidates; no new inference."""
from pathlib import Path
import copy
import sys
sys.dont_write_bytecode=True
import phrase_recheck as p
from runtime import media_map as m

root=Path(__file__).resolve().parent
out=Path(sys.argv[1]).resolve()
assert out.is_relative_to(root/'runs')
_,q1,config=m.load_q1(root)
base={e['id']:e for e in m.read(root/'runs/full_02/media_mapping.json')['results']}
e=base['13'];target=e['targets']['cls'];idx=p.indexes(e['ctc_words'],target)
ctc=m.read(out/'13.json')['ctc_runs'][0]['words']
def context(a=e['asr_runs'][0],c=ctc,v=e['vad']):
    return p.context_candidate(e['ctc_words'],idx,c,a,v,q1,config,e['timeline']['decoded_duration'])

results=[]
def check(name,condition):
    assert condition,name
    results.append(dict(name=name,passed=True))
check('real_context_is_accepted',context()['passed'])
check('can_could_variant_remains_explicit',bool(context(e['asr_runs'][1])['recognition_variants']))

reference=['DATA','I','CAN','FIND','A','RELATIONSHIP','BETWEEN']
for name,tokens in [
    ('negation_added',['DATA','I','CAN','NOT','FIND','A','RELATIONSHIP','BETWEEN']),
    ('negation_substitution',['DATA','I','CANNOT','FIND','A','RELATIONSHIP','BETWEEN']),
    ('missing_content',['DATA','I','CAN','FIND','A','BETWEEN']),
    ('wrong_content',['DATA','I','CAN','FIND','A','FRIENDSHIP','BETWEEN']),
    ('wrong_left_anchor',['DELTA','I','CAN','FIND','A','RELATIONSHIP','BETWEEN']),
    ('wrong_right_anchor',['DATA','I','CAN','FIND','A','RELATIONSHIP','BEFORE']),
]:
    check(name,not p.context_matches(reference,tokens))

ambiguous=copy.deepcopy(e['asr_runs'][0]);ambiguous['words']*=2
check('duplicate_context_is_rejected',not context(ambiguous)['passed'])
check('missing_speech_is_rejected',not context(v=[])['passed'])
weak=copy.deepcopy(ctc);weak[idx[0]-1]['score']=.01
check('weak_external_sound_anchor_is_rejected',not context(c=weak)['passed'])
displaced=copy.deepcopy(ctc)
for w in displaced:
    w['start']+=.5;w['end']+=.5
check('shifted_sound_alignment_is_rejected',not context(c=displaced)['passed'])

f=base['14'];j=p.indexes(f['ctc_words'],f['targets']['reg'])
fc=m.read(out/'14.json')['ctc_runs'][0]['words']
c=p.phrase_candidate(f['ctc_words'],j,fc,f['asr_runs'][2],f['vad'],q1,config,f['timeline']['decoded_duration'])
check('real_phrase_passes_without_claiming_word_confidence',c['passed'] and not c['word_confidence_passed'])
bad=copy.deepcopy(fc);bad[j[0]]['score']=.01
c=p.phrase_candidate(f['ctc_words'],j,bad,f['asr_runs'][2],f['vad'],q1,config,f['timeline']['decoded_duration'])
check('weak_phrase_endpoint_is_rejected',not c['passed'])
report=dict(status='PASS',checks=len(results),results=results,source_sha256=m.sha(Path(__file__)))
m.save(out/'phrase_policy_tests.json',report)
print(report)
