"""Shared fail-closed mapping policy. Pure Python; never loads a model or media."""
from copy import deepcopy

POLICY_VERSION = '2.0'
REQUIRED_CHECKS = {
    'transcript_matches_speech': 'raw_text与真实语音的基本一致性未确认或不匹配',
    'effective_human_speech': '有效人声未确认或不存在',
    'no_blocking_long_silence': '存在影响关键内容定位的长时间静音或尚未检查',
    'language_correspondence_reliable': '语言与raw_text的可靠对应未确认',
    'key_words_locatable': '关键词在音频中无法定位或尚未确认',
}
TIME_FIELDS = ('audio_start','audio_end','evidence_audio_start','evidence_audio_end',
               'video_frame_start','video_frame_mid','video_frame_end',
               'frame_time_start','frame_time_mid','frame_time_end')

def prealignment_gate(checks):
    """All checks must be affirmative and backed by recorded observations."""
    reasons=[message for key,message in REQUIRED_CHECKS.items() if checks.get(key) is not True]
    if not checks.get('evidence_note'): reasons.append('缺少文本/语音核对依据记录')
    return not reasons, reasons

def unresolved(sample, reasons, attempted=False):
    result=deepcopy(sample)
    # Retain the row and every prediction/effect/text field, changing mapping fields only.
    result.update(alignment_status='unresolved',alignment_note='；'.join(reasons),
                  mapping_policy_version=POLICY_VERSION,forced_alignment_run=attempted)
    for key in TIME_FIELDS:result[key]=None
    for key in ['frames','word_timestamps','word_alignment_candidates']:
        result[key]=[]
    if 'token_word_mapping' in result:
        for token in result['token_word_mapping']:token['word_spans']=[]
    return result

def guarded_alignment(sample, checks, alignment_callback):
    """The only supported batch alignment entry: callback is unreachable on failure."""
    passed,reasons=prealignment_gate(checks)
    if not passed:return unresolved(sample,reasons,attempted=False)
    try:
        payload=alignment_callback()
    except Exception as error:
        return unresolved(sample,[f'前置核对通过，但对齐执行失败：{type(error).__name__}: {error}'],attempted=True)
    required=('keywords_timed','monotonic','within_actual_media_support','timeline_verified')
    failed=[key for key in required if payload.get('checks',{}).get(key) is not True]
    if failed:return unresolved(sample,['对齐后质量检查失败：'+','.join(failed)],attempted=True)
    result=deepcopy(sample)
    # Callback cannot replace model outputs or remove samples.
    allowed=set(TIME_FIELDS)|{'frames','word_timestamps','word_alignment_candidates','token_word_mapping','alignment_note'}
    result.update({k:deepcopy(v) for k,v in payload.items() if k in allowed})
    result.update(alignment_status='reliable' if payload.get('independent_boundary_review_passed') is True else 'partially_reliable',
                  mapping_policy_version=POLICY_VERSION,forced_alignment_run=True)
    result['prealignment_checks']=deepcopy(checks)
    return result
