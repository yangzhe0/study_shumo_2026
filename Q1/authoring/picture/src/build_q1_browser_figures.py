"""Build actual HTML/CSS layouts; render on the active server with Chromium."""
from pathlib import Path
import json,base64
from fontTools.ttLib import TTFont
import numpy as np
from PIL import Image

BASE=Path(__file__).resolve().parents[1]
for font in (BASE/'assets/fonts').glob('*.otf'):
    converted=TTFont(font)
    converted.flavor='woff'
    converted.save(font.with_suffix('.woff'))
ROOT=BASE.parents[1]
DATA=BASE/'source_data/q1_browser'
DATA.mkdir(exist_ok=True,parents=True)
P=BASE/'source_data/q1_visual_pipeline'
A=json.loads((P/'assets.json').read_text('utf-8'))
N=json.loads((P/'native_observations.json').read_text('utf-8'))
native_path=ROOT/'native/sample_181201990630/features.npz'
final_path=ROOT/'results/sample_181201990630/features.npz'
cache=DATA/'feature_inputs.npz'
native=np.load(native_path);final=np.load(final_path)
np.savez_compressed(cache,native_words=native['word_text'],native_audio=native['audio'],**{k:final[k] for k in ['text_feature','audio_feature','vision_feature']})
COLORS=['#4C78A8','#E28E2C','#59A14F']

def image_uri(path):return 'data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()

def matrix(z,name,k):
    z=np.asarray(z,dtype=float)
    # Per-feature display normalization, solely for tiny feature thumbnails.
    lo=np.nanpercentile(z,2,axis=0,keepdims=True)
    hi=np.nanpercentile(z,98,axis=0,keepdims=True)
    u=np.clip((z-lo)/np.maximum(hi-lo,1e-8),0,1)
    u=np.nan_to_num(u)
    cc=np.array([int(COLORS[k][i:i+2],16) for i in [1,3,5]])
    rgb=255+(cc-255)*(.06+.85*u[...,None])
    im=Image.fromarray(rgb.astype('uint8')).resize((600,180),Image.Resampling.BOX)
    im.save(DATA/name)
    return image_uri(DATA/name)

def svg(body,w,h):return f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">{body}</svg>'

def wave():
    bins=A['wave_bins'];peak=A['wave_peak'];s=[]
    for i,(lo,hi) in enumerate(bins):
        x=i*280/len(bins)
        s.append(f'M{x:.2f},{28-hi/peak*25:.2f}V{28-lo/peak*25:.2f}')
    return svg('<path d="'+' '.join(s)+'" stroke="#E28E2C" stroke-width=".65" fill="none"/>',280,56)

def face_points():
    xy=np.array(A['landmarks'])*[1280,720]
    xy-=xy.min(0);xy*=100/xy[:,1].max();xy[:,0]+=(180-xy[:,0].max())/2;xy[:,1]+=4
    s=''.join(f'<circle cx="{x:.2f}" cy="{y:.2f}" r=".65" fill="#59A14F"/>' for x,y in xy)
    return svg(s,180,110)

INPUTS=[f'<div class="quote">My goal is to<br>become a human<br>rights lawyer</div>',
        '<div class="wave">'+wave()+'</div><img class="spectrum" src="'+image_uri(P/'spectrogram.png')+'">',
        '<img class="video" src="'+image_uri(P/'frame_40.png')+'">']
FEATURES=[matrix(native['word_text'],'bert_words.png',0),matrix(native['audio'].T,'audio_descriptors.png',1),None]
OUTPUTS=[matrix(final[k+'_feature'],f'output_{k}.png',i) for i,k in enumerate(['text','audio','vision'])]

def source(k):
    return f'<section class="source m{k}" id="s{k}"><h2>{["Text 文本","Audio 音频","Vision 视觉"][k]}</h2><div class="input-visual">{INPUTS[k]}</div></section>'

def encoder(k):
    visual=f'<img src="{FEATURES[k]}" class="features">' if k<2 else '<div class="face-points">'+face_points()+'</div>'
    return f'<section class="encoder m{k}" id="e{k}"><h2>{["BERT","openSMILE","FaceMesh"][k]}</h2><div class="encoder-visual">{visual}</div><p>{["768维原词表示","16 kHz · 25维","1404维人脸几何"][k]}</p></section>'

def timeline():
    duration=A['duration'];w=340;x0=20;span=300;rails=[]
    sx=lambda t:x0+t/duration*span
    for k in range(3):
        y=20;s=[]
        s.append(f'<rect x="{sx(1.5)}" y="0" width="{sx(2)-sx(1.5)}" height="40" fill="#8C6BB1" fill-opacity=".09"/>')
        for t in np.arange(0,duration,.5):s.append(f'<path d="M{sx(t)},0V40" stroke="#DDE2E7" stroke-width=".7"/>')
        s.append(f'<path d="M20,{y}H320" stroke="{COLORS[k]}" stroke-opacity=".18"/>')
        if k==0:
            for word in A['words']:
                if word['alignment_valid']:
                    a,b=word['start_sec'],word['end_sec']
                    s.append(f'<rect x="{sx(a)+.3}" y="{y-10}" width="{max(1,sx(b)-sx(a)-1)}" height="20" rx="2" fill="{COLORS[k]}" fill-opacity=".7"/>')
        else:
            # Selected native timestamps improve diagram legibility. They are
            # not counts or an assertion that intervening observations lack.
            times=N['audio_centers'][::20] if k==1 else [t for t,v in zip(N['vision_pts'],N['vision_valid']) if v][::6]
            for t in times:s.append(f'<circle cx="{sx(t)}" cy="{y}" r="3.6" fill="{COLORS[k]}" fill-opacity=".85"/>')
        chart=svg(''.join(s),350,40).replace('<svg ','<svg preserveAspectRatio="none" ')
        rails.append(f'<div class="rail m{k}" data-rail="{k}">{chart}<span>{["文本两级门控","VAD / 音轨质量","有效人脸 / 帧质量"][k]}</span></div>')
    return '<div class="rails">'+''.join(rails)+'</div><div class="time-axis"><span style="left:5.7%">0</span><span style="left:47.2%">2</span><span style="left:88.7%">4 s</span></div>'

def sync():return '<section class="sync" id="sync"><h2>共同呈现时间</h2><div class="time-plot">'+timeline()+'</div></section>'

def pool():
    rows=''.join('<div class="window-row m'+str(k)+'">'+''.join('<i></i>' for _ in range(4))+'</div>' for k in range(3))
    return '<section class="pool" id="pool"><h2><b>0.50 s</b><span>窗口聚合</span></h2><div class="window-grid">'+rows+'</div><p>文本交叠加权<br>音视有效均值</p></section>'

def output():
    chips=''.join(f'<div class="tensor m{k}"><img src="{OUTPUTS[k]}"><span>{["Text","Audio","Vision"][k]}</span></div>' for k in range(3))
    return '<section class="output" id="output"><h2>标准化输出</h2><div class="tensors">'+chips+'</div></section>'

CSS='''
@font-face{font-family:Noto;src:url(../assets/fonts/NotoSansCJKsc-Regular.woff) format('woff');font-weight:400;font-display:block}
@font-face{font-family:Noto;src:url(../assets/fonts/NotoSansCJKsc-Medium.woff) format('woff');font-weight:500;font-display:block}
:root{--ink:#2B2B2B;--line:#DDE2E7;--shared:#8C6BB1;--neutral:#7A7A7A}
*{box-sizing:border-box}html,body{margin:0;background:white}body{font-family:Noto,sans-serif;color:var(--ink)}
.figure{position:relative;width:1560px;height:820px;overflow:hidden;background:white}
.m0{--color:#4C78A8;--tint:#edf2f8}.m1{--color:#E28E2C;--tint:#fcf3e8}.m2{--color:#59A14F;--tint:#eff6ed}
h2,p{margin:0}h2{font-size:32px;font-weight:500;line-height:1.4}p{font-size:27px;line-height:1.6}
.topline{position:absolute;left:60px;right:60px;top:27px;height:50px;display:grid;grid-template-columns:550px 360px 430px;gap:50px;font-size:32px;font-weight:500}
.topline span{border-bottom:1.4px solid var(--line);padding-bottom:14px}
.content{position:absolute;left:60px;right:60px;top:112px;bottom:30px;display:grid;grid-template-columns:280px 220px 360px 210px 170px;column-gap:50px;grid-template-rows:repeat(3,1fr);row-gap:20px}
.source,.encoder{position:relative;align-self:center;z-index:2}.source h2,.encoder h2{color:var(--color)}
.source{grid-column:1}.encoder{grid-column:2;text-align:center}.source.m0,.encoder.m0{grid-row:1}.source.m1,.encoder.m1{grid-row:2}.source.m2,.encoder.m2{grid-row:3}
.input-visual{height:143px;margin-top:13px;display:flex;flex-direction:column;justify-content:center}
.quote{border-left:3px solid var(--color);padding-left:13px;font-size:27px;line-height:1.65;white-space:normal}
.wave{width:280px;height:56px}.wave svg{width:100%;height:100%}.spectrum{width:280px;height:76px;object-fit:fill;margin-top:4px}
.video{width:254px;height:143px;object-fit:cover;border-radius:3px}
.encoder-visual{height:98px;display:flex;align-items:center;justify-content:center;margin:8px 0 5px}
.encoder .features{width:196px;height:72px;object-fit:fill;border:1px solid var(--line);border-radius:2px}
.encoder p{font-size:27px;white-space:nowrap}.face-points{height:104px;width:180px}.face-points svg{width:100%;height:100%}
.sync{grid-column:3;grid-row:1/4;align-self:center;z-index:2}.sync h2{color:var(--shared);text-align:center;font-size:34px;margin-bottom:26px}.time-plot svg{width:360px;display:block}
.pool{grid-column:4;grid-row:1/4;align-self:center;z-index:2;text-align:left}.pool h2{color:var(--shared)}.pool h2 b{font-size:36px;font-weight:500;display:block}.pool h2 span{display:block;font-size:30px;margin-top:3px}
.window-grid{display:grid;gap:19px;margin:32px 0}.window-row{display:flex;gap:5px}.window-row i{display:block;flex:1;height:22px;border:1.7px solid var(--color);background:var(--tint);border-radius:2px}.pool p{font-size:27px;white-space:nowrap}
.output{grid-column:5;grid-row:1/4;align-self:center;z-index:2}.output h2{font-size:30px;white-space:nowrap;color:var(--shared);margin-bottom:24px}.tensors{display:flex;flex-direction:column;gap:22px}.tensor img{width:160px;height:53px;object-fit:fill;border:1px solid var(--line);display:block}.tensor span{display:block;color:var(--color);font-size:27px;line-height:1.4;margin-top:4px}
.wires{position:absolute;inset:0;width:100%;height:100%;z-index:1;pointer-events:none}
.v2 .topline{grid-template-columns:600px 420px 320px}.v2 .content{grid-template-columns:260px 290px 420px 320px;column-gap:50px}.v2 .encoder{grid-column:2}.v2 .sync{grid-column:3}.v2 .time-plot svg{width:410px}.v2 .pool{grid-column:4;grid-row:1/3;align-self:start;margin-top:42px}.v2 .pool h2{display:flex;align-items:baseline;gap:16px}.v2 .window-grid{margin:25px 0;gap:16px}.v2 .pool p{font-size:27px}.v2 .output{grid-column:4;grid-row:3;align-self:center;margin-top:-27px}.v2 .tensors{flex-direction:row;gap:13px}.v2 .tensor img{width:98px;height:76px}.v2 .output h2{margin-bottom:19px}.v2 .tensor span{font-size:26.7px}.v2 .sync{border-top:2px solid #DDE2E7;border-bottom:2px solid #DDE2E7;padding:19px 0 13px}.v2 .sync h2{margin-bottom:18px}
.v3 .topline{display:none}.v3 .content{display:block;left:60px;right:60px;top:42px;bottom:30px}.v3 .branch{position:absolute;top:0;display:grid;grid-template-columns:248px 178px;gap:19px;width:446px;height:254px}.v3 .branch.b0{left:0}.v3 .branch.b1{left:497px}.v3 .branch.b2{left:994px}.v3 .branch .source{grid-row:1;grid-column:1}.v3 .branch .encoder{grid-row:1;grid-column:2}.v3 .source h2{font-size:32px}.v3 .encoder h2{font-size:30px}.v3 .quote{font-size:26.7px;line-height:1.55;white-space:normal}.v3 .quote br{display:none}.v3 .wave,.v3 .spectrum{width:235px}.v3 .video{width:235px;height:132px}.v3 .encoder .features{width:168px;height:80px}.v3 .encoder p{font-size:26.7px;white-space:normal;line-height:1.4}.v3 .encoder-visual{margin:6px 0}.v3 .face-points{width:150px}
.v3 .sync{position:absolute;left:0;top:371px;width:840px;height:340px;border:1.5px solid var(--line);border-radius:5px;padding:16px 24px}.v3 .sync h2{text-align:left;font-size:32px;margin:0}.v3 .time-plot{height:260px;overflow:hidden}.v3 .pool{position:absolute;left:900px;top:395px;width:226px}.v3 .pool h2 b,.v3 .pool h2 span{display:inline;font-size:30px}.v3 .pool h2 span{margin-left:12px}.v3 .window-grid{margin:30px 0}.v3 .output{position:absolute;left:1200px;top:387px;width:240px}.v3 .tensors{gap:12px}.v3 .tensor{display:flex;align-items:center;gap:14px}.v3 .tensor img{width:145px;height:50px}.v3 .tensor span{font-size:26.7px}.v3 .output h2{margin-bottom:26px}
.sync{align-self:stretch;display:flex;flex-direction:column;min-height:0}.sync h2{flex:none;margin:0 0 18px}.time-plot{display:flex;flex-direction:column;flex:1;min-height:0}.rails{display:grid;grid-template-rows:repeat(3,1fr);flex:1;min-height:0}.rail{display:flex;flex-direction:column;justify-content:center;gap:13px}.rail span{font-size:27px;line-height:1.4;color:var(--color);padding-left:20px;white-space:nowrap}.time-plot .rail svg{display:block;width:100%;height:40px;flex:none}.time-axis{position:relative;height:42px;flex:none;border-top:1px solid var(--line)}.time-axis span{position:absolute;top:4px;transform:translateX(-50%);font-size:27px;color:var(--neutral)}
.v2 .sync{align-self:stretch}.v3 .sync{display:flex;align-self:auto}.v3 .sync h2{margin-bottom:16px}.v3 .rails{display:grid;grid-template-rows:repeat(3,1fr)}.v3 .rail{display:flex;flex-direction:row;align-items:center;gap:0}.v3 .rail span{width:267px;order:-1;padding:0;font-size:27px;flex:none}.v3 .time-plot .rail svg{height:40px;width:calc(100% - 267px)}.v3 .time-axis{margin-left:267px}.v3 .branch{grid-template-columns:235px 197px;gap:30px;width:462px}.v3 .encoder p{white-space:nowrap}
@media print{@page{size:165.1mm 86.8mm;margin:0}body{zoom:.4}}
.v3 .quote br{display:initial}
'''

JS=r'''
function bounds(id){const b=document.getElementById(id).getBoundingClientRect();return{x:b.x,y:b.y,w:b.width,h:b.height}}
function line(x1,y1,x2,y2,color='#7A7A7A',vertical=false){let d;if(vertical){const m=(y2-y1)*.48;d=`M${x1},${y1} C${x1},${y1+m} ${x2},${y2-m} ${x2},${y2}`}else{const m=(x2-x1)*.46;d=`M${x1},${y1} C${x1+m},${y1} ${x2-m},${y2} ${x2},${y2}`}return `<path d="${d}" fill="none" stroke="${color}" stroke-width="2" stroke-linecap="round" marker-end="url(#arr)"/>`}
async function draw(){await document.fonts.ready;await Promise.all(Array.from(document.images).map(im=>im.decode().catch(()=>{})));let parts=[];const v=Number(document.body.dataset.variant),cc=['#4C78A8','#E28E2C','#59A14F'];const sync=bounds('sync'),pool=bounds('pool'),out=bounds('output');
for(let k=0;k<3;k++){const s=bounds('s'+k),e=bounds('e'+k);const sv=document.querySelector('#s'+k+' .input-visual').getBoundingClientRect(),ev=document.querySelector('#e'+k+' .encoder-visual').getBoundingClientRect();const yy=(sv.y+sv.height*.5+ev.y+ev.height*.5)/2;parts.push(line(s.x+s.w+4,yy,e.x-4,yy));if(v===3){parts.push(line(e.x+e.w/2,e.y+e.h+15,sync.x+sync.w*(.2+k*.3),sync.y-11,cc[k],true))}else{const pl=document.querySelector('[data-rail="'+k+'"] svg').getBoundingClientRect();const targetY=pl.y+pl.height*.5;parts.push(line(e.x+e.w-10,ev.y+ev.height*.5,sync.x-3,targetY,cc[k]));}}
if(v===1){parts.push(line(sync.x+sync.w+6,sync.y+sync.h*.53,pool.x-14,pool.y+pool.h*.55));parts.push(line(pool.x+pool.w+8,pool.y+pool.h*.55,out.x-14,out.y+out.h*.51))}
if(v===2){parts.push(line(sync.x+sync.w+6,pool.y+pool.h*.52,pool.x-14,pool.y+pool.h*.52));parts.push(line(pool.x+pool.w*.5,pool.y+pool.h+12,out.x+out.w*.5,out.y-11,'#7A7A7A',true))}
if(v===3){parts.push(line(sync.x+sync.w+7,sync.y+sync.h*.5,pool.x-15,pool.y+pool.h*.53));parts.push(line(pool.x+pool.w+10,pool.y+pool.h*.53,out.x-15,out.y+out.h*.55));}
document.getElementById('connections').innerHTML=parts.join('');window.FIGURE_READY=true;
}
draw();
'''

for v in [1,2,3]:
    if v<3:content=''.join(source(k)+encoder(k) for k in range(3))
    else:content=''.join(f'<div class="branch b{k}">'+source(k)+encoder(k)+'</div>' for k in range(3))
    title=['C · 连续信息流','C · 中央对齐机制','C · 三路展开'][v-1]
    body=f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>{title}</title><style>{CSS}</style></head><body data-variant="{v}"><main class="figure v{v}"><div class="topline"><span>多模态输入与特征提取</span><span>时序对齐</span><span>窗口聚合与统一表示</span></div><div class="content">{content}{sync()}{pool()}{output()}</div><svg class="wires" viewBox="0 0 1560 820"><defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M1,1L9,5L1,9" fill="none" stroke="#7A7A7A" stroke-width="1.3"/></marker></defs><g id="connections"></g></svg></main><script>{JS}</script></body></html>'''
    (BASE/f'src/fig_q1_browser_c{v}.html').write_text(body,encoding='utf-8')
print('Built three native HTML/CSS figures for local browser rendering.')
