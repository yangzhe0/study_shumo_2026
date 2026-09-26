from pathlib import Path
import base64, io, json, subprocess, hashlib, sys, platform, re
from datetime import datetime, timezone
from fontTools import subset
from fontTools.ttLib import TTFont
from transformers import AutoTokenizer
ROOT=Path('/home/yz/数学建模比赛')
SRC=Path(__file__).parent
OUT=ROOT/'latex/figures/Q1/token_to_word_candidates'
OUT.mkdir(parents=True,exist_ok=True)
html=(SRC/'page.template.html').read_text()
chars=html+''.join(chr(c) for c in range(32,127))+'₀₁₂₃₄₅₆₇πᵣ−→…'
faces=[]
for family,path in [('PaperSans',ROOT/'Q1/authoring/picture/assets/fonts/NotoSansCJKsc-Regular.otf'),('PaperMath',Path('/usr/share/fonts/opentype/stix-word/STIX-Regular.otf'))]:
 font=TTFont(path);opts=subset.Options();opts.flavor='woff';opts.name_IDs=['*'];opts.name_legacy=True
 sub=subset.Subsetter(options=opts);sub.populate(text=chars);sub.subset(font);font.flavor='woff';buf=io.BytesIO();font.save(buf)
 faces.append('@font-face{font-family:'+family+';src:url(data:font/woff;base64,'+base64.b64encode(buf.getvalue()).decode()+") format('woff');font-style:normal;font-weight:100 900;font-display:block}")
face=''.join(faces)
html=html.replace('__FONT_FACE__',face).replace('__FONT_JS__',json.dumps(face))
# Execute the same pure SVG generators on the server, without a browser.
js=html.split('<script>')[1].split('</script>')[0]
js=js[:js.index('function render()')]+"\nprocess.stdout.write(JSON.stringify(meta.map(m=>({id:m[0],svg:m[4]()}))));"
res=subprocess.run(['node','-'],input=js,text=True,capture_output=True,check=True)
svgs=json.loads(res.stdout)
for obj in svgs:
 svg=obj['svg'].replace('width="1120" height=', 'width="1120" height=',1)
 (OUT/('token_to_word_'+obj['id']+'.svg')).write_text(svg)
(OUT/'token_to_word_candidates.html').write_text(html)
review=(SRC/'review_page.template.html').read_text().replace('__SVG__', next(o['svg'] for o in svgs if o['id']=='E')).replace('__HEIGHT_MM__', f'{165*482/1120:.2f}mm')
(OUT/'version_E_review.html').write_text(review)
t=AutoTokenizer.from_pretrained(ROOT/'weights/bert',local_files_only=True)
e=t('I really overrated this movie'.split(),is_split_into_words=True)
tokens=t.convert_ids_to_tokens(e['input_ids']); mapping=[-1 if x is None else x for x in e.word_ids()]
assert tokens==['[CLS]','i','really','over','##rated','this','movie','[SEP]']
assert mapping==[-1,0,1,2,2,3,4,-1]
manifest={'generated_utc':datetime.now(timezone.utc).isoformat(),'host':platform.node(),'python':sys.executable,'sentence':'I really overrated this movie','tokens':tokens,'token_to_word':mapping,'files':{},'source_sha256':{}}
for path in [ROOT/'E题科研配图统一规范.md',ROOT/'latex/sections/q1.tex',ROOT/'Q1/src/extract_native.py',SRC/'page.template.html']:
 manifest['source_sha256'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
for path in OUT.glob('*'):
 if path.is_file():manifest['files'][path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
(OUT/'generation.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
print(json.dumps({'host':platform.node(),'python':sys.executable,'output':str(OUT),'svg_count':len(svgs)},ensure_ascii=False))
