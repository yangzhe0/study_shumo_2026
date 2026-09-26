"""Publish verified Q3 results and verify their relation to a reproducible run."""
from pathlib import Path
import csv,io,json,shutil,sys
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
from runtime import media_map as m
import close_loop

def merged_csv(out):
    def rows(p):
        with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
    reference=rows(ROOT/'config/prediction_reference.csv')
    current=rows(out/'attachment4_predictions_explanations.csv')
    assert len(reference)==len(current)==20
    merged=[]
    for old,new in zip(reference,current):
        assert old['id']==new['id']
        # Carry forward scientific attribution columns, not import-time media diagnostics.
        obsolete={'feature_file','video_file','audio_rms','audio_pcm_duration','prealignment_text_match','source_video_sha256'}
        scientific={k:v for k,v in old.items() if k not in obsolete and not k.startswith(('media_','semantic_','blind_asr'))}
        merged.append({**scientific,**new})
    buffer=io.StringIO(newline='')
    writer=csv.DictWriter(buffer,fieldnames=list(merged[0]));writer.writeheader();writer.writerows(merged)
    return ('\ufeff'+buffer.getvalue()).encode('utf-8')

def run_path():
    out=(ROOT/m.read(ROOT/'config/current_delivery.json')['run']).resolve()
    assert out.is_relative_to(ROOT/'runs')
    return out

def verify_published():
    out=run_path();report=close_loop.verify(out);dest=ROOT/'submission'
    manifest=m.read(dest/'publication_manifest.json')['files']
    actual={str(p.relative_to(dest)) for p in dest.rglob('*') if p.is_file() and p.name!='publication_manifest.json'}
    assert actual==set(manifest)
    for rel,h in manifest.items():assert m.sha(dest/rel)==h,rel
    assert (dest/'attachment4_predictions_explanations.csv').read_bytes()==merged_csv(out)
    for rel in ['results.json','evidence.html']+[str(p.relative_to(out)) for p in (out/'media').rglob('*') if p.is_file()]:
        assert (dest/rel).read_bytes()==(out/rel).read_bytes(),rel
    return dict(**report,published_files=len(manifest),run=str(out.relative_to(ROOT)))

def publish(out):
    out=Path(out).resolve();assert out.is_relative_to(ROOT/'runs')
    close_loop.verify(out)
    dest=ROOT/'submission';dest.mkdir(exist_ok=True)
    (dest/'attachment4_predictions_explanations.csv').write_bytes(merged_csv(out))
    for name in ['results.json','evidence.html']:shutil.copy2(out/name,dest/name)
    shutil.copytree(out/'media',dest/'media',dirs_exist_ok=True)
    m.save(ROOT/'config/current_delivery.json',dict(run=str(out.relative_to(ROOT))))
    m.save(dest/'publication_manifest.json',dict(files={str(p.relative_to(dest)):m.sha(p) for p in dest.rglob('*') if p.is_file() and p.name!='publication_manifest.json'}))
    report=verify_published();m.save(out/'publication_verification.json',report)
    m.save(ROOT/'MANIFEST.json',dict(files={str(p.relative_to(ROOT)):dict(sha256=m.sha(p),bytes=p.stat().st_size)
        for p in sorted(ROOT.rglob('*')) if p.is_file() and '__pycache__' not in p.parts
        and 'runs' not in p.relative_to(ROOT).parts and p.name!='MANIFEST.json'}))
    return report

if __name__=='__main__':print(json.dumps(publish(sys.argv[1]),ensure_ascii=False,indent=2))
