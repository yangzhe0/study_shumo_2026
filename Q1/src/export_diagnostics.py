"""Recompute paper diagnostics from locked automatic outputs; no model rerun."""
from pathlib import Path
import csv, json, hashlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reproduced'

def main(output=None):
    global OUT
    if output is not None: OUT=Path(output)
    summary = list(csv.DictReader((ROOT/'results/summary_100.csv').open(encoding='utf-8-sig')))
    rows = []
    hashes = {}
    for r in summary:
        folder = OUT/r['key']
        q = json.loads((folder/'quality.json').read_text('utf-8'))
        m = q['metrics']
        nu, nb, nc = (int(m[k]) for k in ['official_normalized_units','asr_normalized_units','ordered_matched_units'])
        rho, eta = nc/max(1,nu), (nb-nc)/max(1,nb)
        assert abs(rho-m['official_match_ratio']) < 1e-12
        assert nb-nc == m['extra_asr_units']
        eligible = any(reason in q['reasons'] for reason in ['automatically_consistent_candidate', 'recognized_speech_not_covered_by_official_text', 'low_official_asr_ordered_match', 'intermediate_match_requires_review'])
        if eligible:
            expected = 'Q2' if rho < .5 else ('Q6' if rho < .8 else ('Q1' if nb-nc >= 2 and eta >= .15 else 'Q0'))
            assert expected == q['quality_flag']
        with np.load(folder/'features.npz', allow_pickle=False) as z:
            valid = z['native_vision_valid'].astype(bool)
            t = z['native_vision_time_us']
            intervals = z['time_index_us']
            window_mask = np.array([np.any(valid & (t>=a) & (t<b)) for a,b in intervals])
            assert np.array_equal(window_mask, z['vision_mask'])
            assert len(valid) == len(z['source_video_pts_us'])
            assert int(window_mask.sum()) == int(r['vision_valid_windows'])
            row = dict(number=int(r['number']), sample_id=r['sample_id'], quality_candidate=q['quality_flag'],
                       official_units=nu, asr_units=nb, matched_units=nc, match_ratio=rho, extra_ratio=eta,
                       text_comparison_eligible=eligible, mean_asr_word_probability=m['mean_asr_word_probability'],
                       mean_segment_logprob=m['mean_segment_logprob'], max_compression_ratio=m['max_compression_ratio'],
                       language=m['language'], language_probability=m['language_probability'],
                       vad_speech_sec=m['vad_speech_sec'], native_frames=len(valid), valid_face_frames=int(valid.sum()),
                       face_valid_ratio=float(valid.mean()) if len(valid) else 0, valid_visual_windows=int(window_mask.sum()),
                       real_windows=len(window_mask))
            rows.append(row)
        for name in ['quality.json','features.npz']:
            file = folder/name
            hashes[file.relative_to(OUT).as_posix()] = hashlib.sha256(file.read_bytes()).hexdigest()
    path = OUT/'automatic_diagnostics_100.csv'
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    result = dict(sample_count=len(rows), matched_ratio_checks='passed_all_100',
                  eligible_text_rule_checks='passed', text_comparison_eligible_count=sum(r['text_comparison_eligible'] for r in rows),
                  frame_to_window_mask_checks='passed_all_100', native_frames=sum(r['native_frames'] for r in rows),
                  valid_face_frames=sum(r['valid_face_frames'] for r in rows),
                  samples_without_valid_face=sum(r['valid_face_frames']==0 for r in rows),
                  valid_visual_windows=sum(r['valid_visual_windows'] for r in rows), source_sha256=hashes)
    assert result['native_frames']==23241 and result['valid_face_frames']==20472
    (OUT/'automatic_detection_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n','utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'},ensure_ascii=False))

if __name__=='__main__':main()
