"""Render the selected c1 method figure on the active server."""
from pathlib import Path
import hashlib, io, json, platform
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from functools import partial
from threading import Thread
from PIL import Image
from playwright.sync_api import sync_playwright

base=Path(__file__).resolve().parents[1]
server=ThreadingHTTPServer(('127.0.0.1',0),partial(SimpleHTTPRequestHandler,directory=str(base)))
Thread(target=server.serve_forever,daemon=True).start()
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,channel='chromium')
    page=browser.new_page(viewport={'width':1560,'height':820},device_scale_factor=2.5)
    page.on('console',lambda message: print('browser:',message.text))
    page.goto(f'http://127.0.0.1:{server.server_port}/src/fig_q1_browser_c1.html')
    page.wait_for_function('window.FIGURE_READY===true')
    try:
        page.evaluate("document.fonts.load('27px Noto')")
    except Exception as error:
        print(str(error))
    qa=page.evaluate("""()=>({fontsLoaded:document.fonts.check('27px Noto'),images:Array.from(document.images).every(i=>i.complete&&i.naturalWidth>0),quote:document.querySelector('.quote').innerText.replace(/\\s+/g,' ').trim(),overflow:Array.from(document.querySelectorAll('section,h2,p')).map(e=>({tag:e.tagName,id:e.id,b:e.getBoundingClientRect().toJSON()})).filter(o=>o.b.right>1560.2||o.b.bottom>820.2||o.b.x<0||o.b.y<0)})""")
    if not qa['fontsLoaded'] or not qa['images'] or qa['overflow'] or qa['quote']!='My goal is to become a human rights lawyer':
        page.screenshot(path=str(base/'previews/browser_failure.png'))
        print(page.evaluate("()=>({url:location.href,title:document.title,text:document.body.innerText.slice(0,1000),quote:document.querySelector('.quote').outerHTML,fonts:[...document.fonts].map(f=>({family:f.family,status:f.status}))})"))
        raise RuntimeError(qa)
    png=page.screenshot(clip={'x':0,'y':0,'width':1560,'height':820})
    im=Image.open(io.BytesIO(png))
    output=base/'final/01_method.png'
    im.save(output,dpi=(600,600))
    im.resize((1560,820)).save(base/'previews/01_method.png')
    page.emulate_media(media='print')
    page.pdf(path=str(base/'final/01_method.pdf'),prefer_css_page_size=True,print_background=True)
    version=browser.version
    browser.close()
server.shutdown();server.server_close()
report=json.loads((base/'render_report.json').read_text('utf-8'))
item=next(r for r in report['figures'] if r['name']=='01_method')
item.update(sha256=hashlib.sha256(output.read_bytes()).hexdigest(),renderer='server Chromium HTML c1',pixels=list(im.size),dpi=600)
(base/'render_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),'utf-8')
qa.update(browser_version=version,platform=platform.platform(),sha256=item['sha256'],selected='c1')
(base/'source_data/q1_browser/render_qa.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2),'utf-8')
print(json.dumps(qa,ensure_ascii=False))
