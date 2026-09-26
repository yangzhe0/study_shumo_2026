"""Compare recomputed final arrays and independently check the frame masks."""
from pathlib import Path
import csv
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def read(path):return json.loads(Path(path).read_text('utf-8-sig'))


def verify(output):
    output=Path(output)
    rows=list(csv.DictReader((ROOT/'results/summary_100.csv').open(encoding='utf-8-sig')))
    assert len(rows)==100
    array_count=0
    totals=dict(time_windows=0,text_valid_windows=0,audio_valid_windows=0,vision_valid_windows=0,
                timed_positions=0,native_video_frames=0,valid_face_frames=0)
    diagnostics=[]
    with np.load(output/'features_100_padded.npz',allow_pickle=False) as batch:
        for i,r in enumerate(rows):
            key=r['key'];ref=ROOT/'results'/key;new=output/key
            assert batch['sample_id'][i]==r['sample_id']
            assert int(batch['valid_length'][i])==int(r['valid_length'])
            meta=read(ref/'metadata.json');new_meta=read(new/'metadata.json')
            for field in ['sample_id','official_text','label','duration','source_sha256','tokens','valid_length']:
                assert meta[field]==new_meta[field],(key,field)
            assert float(batch['official_label'][i])==float(meta['label'])
            with np.load(ref/'features.npz',allow_pickle=False) as a,np.load(new/'features.npz',allow_pickle=False) as b:
                # The official delivery intentionally omitted two derived arrays.
                # Check those as well against their exact reconstruction.
                assert set(b.files)-set(a.files)=={'text_global_feature','official_word_feature'},(key,'array keys')
                assert set(a.files).issubset(b.files)
                assert np.array_equal(b['text_global_feature'],a['text_token_feature'][0])
                word_means=np.stack([a['text_token_feature'][a['token_to_word']==j].mean(axis=0)
                                     for j in range(len(a['official_word_char_offsets']))])
                assert np.array_equal(b['official_word_feature'],word_means)
                for name in a.files:
                    assert a[name].dtype==b[name].dtype and np.array_equal(a[name],b[name]),(key,name)
                    array_count+=1
                n=len(b['time_mask'])
                for name in ['text_feature','audio_feature','vision_feature','text_mask','audio_mask','vision_mask',
                             'time_mask','time_index_us','audio_observed_feature','audio_observed_mask']:
                    assert np.array_equal(batch[name][i,:n],a[name]),(key,name,'padded')
                    assert np.all(batch[name][i,n:]==(-1 if name=='time_index_us' else 0))
                valid=b['native_vision_valid'];ticks=b['native_vision_time_us']
                independent=np.array([np.any(valid & (ticks>=lo) & (ticks<hi)) for lo,hi in b['time_index_us']])
                assert np.array_equal(independent,b['vision_mask'])
                totals['time_windows']+=n
                for modality in ['text','audio','vision']:totals[modality+'_valid_windows']+=int(b[modality+'_mask'].sum())
                totals['timed_positions']+=int(b['official_word_time_mask'].sum())
                totals['native_video_frames']+=len(valid);totals['valid_face_frames']+=int(valid.sum())
            q=read(new/'quality.json');qref=read(ref/'quality.json')
            for field in ['metrics','quality_flags','reasons','visual_flags']:assert q[field]==qref[field],(key,field)
            align=read(new/'alignment.json');locked_align=read(ref/'alignment.json')
            for field in ['words','window_source_indices']:assert align[field]==locked_align[field],(key,field)
            m=q['metrics'];nu,nb,nc=[int(m[k]) for k in ['official_normalized_units','asr_normalized_units','ordered_matched_units']]
            assert abs(nc/max(1,nu)-m['official_match_ratio'])<1e-12
            diagnostics.append(dict(sample_id=r['sample_id'],quality_candidate=q['quality_flag'],
                match_ratio=nc/max(1,nu),extra_ratio=(nb-nc)/max(1,nb)))
    expected=dict(time_windows=1627,text_valid_windows=1017,audio_valid_windows=1477,
        vision_valid_windows=1431,timed_positions=1395,native_video_frames=23241,valid_face_frames=20472)
    assert totals==expected,totals
    from export_diagnostics import main as export_diagnostics
    export_diagnostics(output)
    diagnostic_reference=list(csv.DictReader((ROOT/'results/automatic_diagnostics_100.csv').open(encoding='utf-8-sig')))
    diagnostic_actual=list(csv.DictReader((output/'automatic_diagnostics_100.csv').open(encoding='utf-8-sig')))
    assert diagnostic_reference==diagnostic_actual
    report=dict(status='passed',samples=100,arrays_compared=array_count,comparison='dtype and exact element equality',
        padded_arrays_checked=True,omitted_derived_arrays_reconstructed_and_checked=200,
        quality_metrics_equal=True,automatic_diagnostic_table_equal=True,alignment_and_window_mapping_equal=True,
        frame_to_window_masks_independently_recomputed=True,totals=totals)
    (output/'reproduction_check.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n','utf-8')
    return report


def verify_text():
    maximum=0.0
    for name in ['metrics.csv','representation_changes.csv','token_cosines.csv']:
        a=list(csv.DictReader((ROOT/'experiments/text'/name).open(encoding='utf-8-sig')))
        b=list(csv.DictReader((ROOT/'reproduced_text'/name).open(encoding='utf-8-sig')))
        assert len(a)==len(b)
        for x,y in zip(a,b):
            assert x.keys()==y.keys()
            for key in x:
                if x[key]==y[key]:continue
                try:delta=abs(float(x[key])-float(y[key]))
                except ValueError:raise AssertionError((name,key,x[key],y[key]))
                assert np.isfinite(delta) and delta<1e-6,(name,key,delta)
                maximum=max(maximum,delta)
    assert read(ROOT/'experiments/text/text_variants_and_mapping.json')==read(ROOT/'reproduced_text/text_variants_and_mapping.json')
    report={'status':'passed','samples':100,'variants':3,'maximum_numeric_difference':maximum,
            'character_mapping_equal':True,'tolerance':1e-6}
    (ROOT/'reproduced_text/comparison.json').write_text(json.dumps(report,indent=2)+'\n','utf-8')
    return report
