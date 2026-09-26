const path = require('path');
const fs = require('fs');
const {pathToFileURL} = require('url');
const runtime = 'C:/Users/52400/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/';
const {chromium} = require(runtime + 'playwright');
const sharp = require(runtime + 'sharp');
const base = path.resolve(__dirname,'..');
(async()=>{
 const browser = await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true});
 const page=await browser.newPage({viewport:{width:1560,height:820},deviceScaleFactor:2.5});
 const records=[];
 for(let k=1;k<=3;k++){
  await page.goto(pathToFileURL(path.join(__dirname,`fig_q1_browser_c${k}.html`)).href);
  await page.waitForFunction(()=>window.FIGURE_READY===true);
  const qa=await page.evaluate(()=>({fontsLoaded:document.fonts.check('27px Noto'),images:Array.from(document.images).every(i=>i.complete&&i.naturalWidth>0),quote:document.querySelector('.quote').innerText.replace(/\s+/g,' ').trim(),overflow:Array.from(document.querySelectorAll('section,h2,p')).map(e=>({tag:e.tagName,id:e.id,text:e.textContent,b:e.getBoundingClientRect().toJSON()})).filter(o=>o.b.right>1560.2||o.b.bottom>820.2||o.b.x<0||o.b.y<0)}));
  if(!qa.fontsLoaded||!qa.images||qa.overflow.length||qa.quote!=='My goal is to become a human rights lawyer')throw new Error(JSON.stringify(qa));
  const png=await page.screenshot({clip:{x:0,y:0,width:1560,height:820}});
  await sharp(png).withMetadata({density:600}).png().toFile(path.join(base,'final',`fig_q1_browser_c${k}.png`));
  await sharp(png).resize(1560,820).png().toFile(path.join(base,'previews',`fig_q1_browser_c${k}.png`));
  await page.emulateMedia({media:'print'});
  await page.pdf({path:path.join(base,'final',`fig_q1_browser_c${k}.pdf`),preferCSSPageSize:true,printBackground:true});
  await page.emulateMedia({media:'screen'});
  records.push({version:k,...qa,width:3900,height:2050,dpi:600,renderer:'Local headless Chrome with HTML/CSS layout',remoteServer:false});
 }
 fs.writeFileSync(path.join(base,'source_data/q1_browser/render_qa.json'),JSON.stringify(records,null,2));
 await browser.close();console.log(JSON.stringify(records));
})().catch(e=>{console.error(e);process.exit(1)});
