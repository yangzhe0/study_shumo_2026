import ctypes as c, ctypes.util, re, json, io
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw,ImageFont
ROOT=Path('/home/yz/数学建模比赛')
OUT=ROOT/'latex/figures/Q1/token_to_word_candidates'
rsvg=c.CDLL(ctypes.util.find_library('rsvg-2')); cairo=c.CDLL(ctypes.util.find_library('cairo')); obj=c.CDLL(ctypes.util.find_library('gobject-2.0'))
rsvg.rsvg_handle_new_from_data.argtypes=[c.c_char_p,c.c_size_t,c.c_void_p];rsvg.rsvg_handle_new_from_data.restype=c.c_void_p
rsvg.rsvg_handle_render_cairo.argtypes=[c.c_void_p,c.c_void_p];rsvg.rsvg_handle_render_cairo.restype=c.c_int
cairo.cairo_image_surface_create.argtypes=[c.c_int,c.c_int,c.c_int];cairo.cairo_image_surface_create.restype=c.c_void_p
cairo.cairo_create.argtypes=[c.c_void_p];cairo.cairo_create.restype=c.c_void_p
cairo.cairo_scale.argtypes=[c.c_void_p,c.c_double,c.c_double]
cairo.cairo_surface_write_to_png.argtypes=[c.c_void_p,c.c_char_p];cairo.cairo_surface_write_to_png.restype=c.c_int
cairo.cairo_destroy.argtypes=[c.c_void_p];cairo.cairo_surface_destroy.argtypes=[c.c_void_p];obj.g_object_unref.argtypes=[c.c_void_p]
report=[]
for path in sorted(OUT.glob('token_to_word_?.svg')):
 raw=path.read_text(); h=int(re.search(r'viewBox="0 0 1120 (\d+)"',raw).group(1))
 # Browser embeds fonts; librsvg uses the same installed server font families.
 raw=re.sub(r'@font-face\{[^}]+\}','',raw).replace('PaperSans', 'Noto Sans CJK SC').replace('PaperMath','STIX')
 data=raw.encode();handle=rsvg.rsvg_handle_new_from_data(data,len(data),None)
 width=round(165/25.4*600);height=round(width*h/1120);surface=cairo.cairo_image_surface_create(0,width,height);ctx=cairo.cairo_create(surface);cairo.cairo_scale(ctx,width/1120,width/1120)
 assert rsvg.rsvg_handle_render_cairo(handle,ctx)
 png=path.with_suffix('.png'); assert cairo.cairo_surface_write_to_png(surface,str(png).encode())==0
 cairo.cairo_destroy(ctx);cairo.cairo_surface_destroy(surface);obj.g_object_unref(handle)
 im=Image.open(png).convert('RGB');im.save(png,dpi=(600,600))
 preview=im.copy();preview.thumbnail((1120,700));preview.save(OUT/(path.stem+'_preview.jpg'),quality=90)
 report.append({'file':png.name,'width':width,'height':height,'dpi':600})
thumbs=[]
f=ImageFont.truetype(str(ROOT/'Q1/authoring/picture/assets/fonts/NotoSansCJKsc-Regular.otf'),22)
for p in sorted(OUT.glob('*_preview.jpg')):
 im=Image.open(p);im.thumbnail((760,470));canvas=Image.new('RGB',(800,525),'white');canvas.paste(im,((800-im.width)//2,45));ImageDraw.Draw(canvas).text((20,5),'Version '+p.stem.split('_')[3],font=f,fill='#293641');thumbs.append(canvas)
contact=Image.new('RGB',(1600,1575),'#dce3e9')
for i,im in enumerate(thumbs):contact.paste(im,((i%2)*800,(i//2)*525))
contact.save(OUT/'overview.jpg',quality=90)
(OUT/'raster_generation.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report))
