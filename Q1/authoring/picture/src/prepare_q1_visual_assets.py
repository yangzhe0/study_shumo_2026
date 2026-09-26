"""Read one existing sample; derive genuine visual material for the pipeline."""
from pathlib import Path
import hashlib,json,subprocess
import numpy as np
import soundfile as sf
from PIL import Image

BASE=Path(__file__).resolve().parents[1]
ROOT=BASE.parents[1]
OUT=BASE/'source_data/q1_visual_pipeline';OUT.mkdir(exist_ok=True,parents=True)
KEY='sample_181201990630'
native=ROOT/f'native/{KEY}'
result=ROOT/f'results/{KEY}'
meta=json.loads((result/'metadata.json').read_text('utf-8'))
alignment=json.loads((result/'alignment.json').read_text('utf-8'))
video=ROOT/meta['original']['video_path']
frame_index=40
subprocess.run(['ffmpeg','-v','error','-i',str(video),'-vf',f'select=eq(n\\,{frame_index}),scale=640:-2','-fps_mode','vfr','-frames:v','1','-y',str(OUT/'frame_40.png')],check=True)
y,sr=sf.read(native/'audio_16k.wav',dtype='float64')
assert sr==16000 and y.ndim==1
bins=[]
for a,b in zip(np.linspace(0,len(y),601,dtype=int)[:-1],np.linspace(0,len(y),601,dtype=int)[1:]):
 bins.append([float(np.min(y[a:b])),float(np.max(y[a:b]))])
frames=np.lib.stride_tricks.sliding_window_view(y,512)[::160]*np.hanning(512)
power=np.abs(np.fft.rfft(frames,axis=1))**2
db=np.clip(10*np.log10(np.maximum(power,1e-20)/power.max()),-70,0)
u=(db.T[::-1]+70)/70
low=np.array([255,255,255]);mid=np.array([244,210,166]);high=np.array([113,73,35])
rgb=np.where((u<.6)[...,None],low+(mid-low)*(u/.6)[...,None],mid+(high-mid)*((u-.6)/.4)[...,None])
Image.fromarray(np.clip(rgb,0,255).astype('uint8')).resize((760,220),Image.Resampling.BILINEAR).save(OUT/'spectrogram.png')
z=np.load(native/'features.npz');final=np.load(result/'features.npz')
pts=z['vision'][frame_index].reshape(468,3)
assert z['vision_valid'][frame_index]
im=Image.open(OUT/'frame_40.png')
xy=pts[:,:2]*np.array(im.size)
center=(xy.min(0)+xy.max(0))/2
side=max(np.ptp(xy,axis=0))*1.45
crop=[max(0,int(center[0]-side/2)),max(0,int(center[1]-side/2)),min(im.width,int(center[0]+side/2)),min(im.height,int(center[1]+side/2))]
im.crop(crop).save(OUT/'face_40.png')
info={'sample_id':meta['sample_id'],'key':KEY,'official_text':meta['official_text'],
      'duration':meta['duration'],'audio_rate':sr,'audio_duration':len(y)/sr,'wave_bins':bins,
      'wave_peak':float(np.abs(y).max()),'landmarks':pts[:,:2].tolist(),
      'frame_index':frame_index,'frame_pts':float(z['source_video_pts'][frame_index]),
      'frame_native_size':[1280,720],'words':alignment['words'],
      'face_crop_on_640px_frame':crop,
      'window_time_us':final['time_index_us'].tolist(),
      'masks':{k:final[k].tolist() for k in ['text_mask','audio_mask','vision_mask']},
      'spectrogram':{'window_samples':512,'hop_samples':160,'window':'Hann','power_db_relative_to_sample_peak':[-70,0],'frequency_hz':[0,8000],'purpose':'audio input illustration only, not the feature extraction algorithm'},
      'sources':[{'path':str(p.relative_to(ROOT)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in [video,native/'audio_16k.wav',native/'features.npz',result/'metadata.json',result/'alignment.json',result/'features.npz']]}
(OUT/'assets.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:info[k] for k in ['sample_id','official_text','duration','frame_index','frame_pts','audio_rate']},ensure_ascii=False))

(OUT/'native_observations.json').write_text(json.dumps({'audio_centers':z['audio_timestamps'].tolist(),'vision_pts':z['source_video_pts'].tolist(),'vision_valid':z['vision_valid'].tolist()},indent=2),encoding='utf-8')
