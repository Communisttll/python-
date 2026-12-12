const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");
const root = path.resolve(__dirname,"..");
const runtime = path.join(root,".runtime","browser-check");

(async()=>{
  const recording=JSON.parse(await fs.readFile(path.join(root,"output","demo","recording.json"),"utf8"));
  const inspection=path.join(root,".runtime","video-inspection");
  await fs.mkdir(inspection,{recursive:true});
  const context=await chromium.launchPersistentContext("",{
    executablePath:process.env.COMPASS_BROWSER || "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
    headless:true,viewport:{width:1440,height:900},locale:"zh-CN",timezoneId:"Asia/Shanghai",
    env:{...process.env,TEMP:path.join(root,".runtime","tmp"),TMP:path.join(root,".runtime","tmp"),APPDATA:path.join(runtime,"roaming"),LOCALAPPDATA:path.join(runtime,"local")},
    args:["--no-first-run","--disable-breakpad","--disable-crash-reporter","--disk-cache-size=1024","--disable-gpu-shader-disk-cache"]
  });
  try {
    const page=context.pages()[0];page.setDefaultTimeout(10000);
    await page.goto(pathToFileURL(path.join(root,"output","demo",recording.file)).href);
    const video=page.locator("video");await video.waitFor();
    const metadata=await video.evaluate(async video=>{
      if(video.readyState<1) await new Promise(resolve=>video.addEventListener("loadedmetadata",resolve,{once:true}));
      video.controls=false;video.pause();
      return {duration:video.duration,width:video.videoWidth,height:video.videoHeight};
    });
    assert(metadata.duration>150 && metadata.duration<300);
    assert.equal(metadata.width,1440);assert.equal(metadata.height,900);
    const chapters=["科研导航 ·","07 /","10 /","13B /","15 /","17 /","20 /"];
    const samples=[];
    for (const title of chapters) {
      const scene=recording.timeline.find(s=>s.title.startsWith(title));
      const time=Math.min(scene.time+2,metadata.duration-1);
      await video.evaluate(async(video,time)=>{
        await new Promise(resolve=>{video.addEventListener("seeked",resolve,{once:true});video.currentTime=time;});
      },time);
      const filename=`${Math.round(time)}s.png`;
      samples.push({title:scene.title,time});
      await video.screenshot({path:path.join(inspection,filename)});
      if(title === "07 /") await video.screenshot({path:path.join(root,"output","demo","poster.png")});
    }
    await context.clearCookies();
    await page.setViewportSize({width:390,height:844});
    await page.goto(process.env.COMPASS_BASE_URL || "http://127.0.0.1:8008/");
    await page.locator('[data-demo="mentor_zhang"]').click();
    await page.locator("#app-shell").waitFor({state:"visible"});
    assert(await page.locator('.switch-role').evaluate(n=>{const r=n.getBoundingClientRect();return r.top>=0&&r.bottom<=innerHeight&&r.width>0;}),"Account switch must remain in viewport");
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth+1),false);
    await page.locator('html.campus-on,html.campus-fallback').waitFor({state:'attached'});
    await page.locator('[data-action="logout"]').click();
    await page.locator("#login-screen").waitFor({state:"visible"});
    await fs.writeFile(path.join(root,"tests","artifact-validation.json"),JSON.stringify({video:recording.file,...metadata,sampled_frames:samples.length,samples,mobile_logout:"passed",mobile_overflow:false},null,2),"utf8");
    console.log(`Video decoded and ${samples.length} scene frames verified: ${metadata.duration.toFixed(2)} s, ${metadata.width} × ${metadata.height}. Mobile account switch passed.`);
    console.log(`Inspection frames: ${inspection}`);
  } finally {await context.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
