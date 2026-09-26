"""Decode selected frames to a null sink and compare actual showinfo PTS."""
from pathlib import Path
import json
import re
import subprocess
import sys

root=Path(__file__).resolve().parent
output=Path(sys.argv[1]).resolve()
assert output.is_relative_to(root/'runs')
execution=json.loads((output/'execution.json').read_text())
media=(root.parent/execution['media_root']).resolve()
mapping=json.loads((output/'media_mapping.json').read_text())
results=[]
for e in mapping['results']:
    expected={f['index']:f['absolute_pts'] for r in e['targets'].values() for f in r['frames']}
    if not expected:
        continue
    indexes=sorted(expected)
    expression='+'.join(f'eq(n,{i})' for i in indexes)
    args=[str(Path(sys.executable).parent/'ffmpeg'),'-v','info','-copyts','-i',str(media/e['video_name']),
          '-map','0:v:0','-vf',f"select='{expression}',showinfo",'-fps_mode','passthrough','-f','null','-']
    result=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,check=True)
    stamps=[float(v) for v in re.findall(r'pts_time:([-+0-9.eE]+)',result.stderr)]
    assert len(stamps)==len(indexes),(e['id'],stamps,indexes)
    errors=[abs(stamp-expected[i]) for i,stamp in zip(indexes,stamps)]
    assert max(errors)<.0001,(e['id'],errors)
    results.append(dict(id=e['id'],frame_indices=indexes,decoded_pts=stamps,max_pts_error=max(errors)))
report=dict(status='PASS',samples=len(results),unique_frames=sum(len(r['frame_indices']) for r in results),
            exported_media_files=0,results=results)
(output/'frame_readback.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k!='results'}))
