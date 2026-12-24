const assert = require("node:assert/strict");
const {createHash} = require("node:crypto");
const fs = require("node:fs/promises");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");
const root = path.resolve(__dirname,"..");
const runtime = path.join(root,".runtime","browser-check");

(async()=>{
  const recording=JSON.parse(await fs.readFile(path.join(root,"output","demo","recording.json"),"utf8"));
  const file=path.join(root,"output","demo",recording.file);
  const bytes=await fs.readFile(file);
  assert.equal(bytes.length,recording.bytes);
  assert.equal(createHash("sha256").update(bytes).digest("hex"),recording.sha256);
  const inspection=path.join(root,".runtime","video-inspection");
  await fs.mkdir(inspection,{recursive:true});
  const context=await chromium.launchPersistentContext("",{
    executablePath:process.env.COMPASS_BROWSER || "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
    headless:true,viewport:{width:recording.width,height:recording.height},locale:"zh-CN",timezoneId:"Asia/Shanghai",
    env:{...process.env,TEMP:path.join(root,".runtime","tmp"),TMP:path.join(root,".runtime","tmp"),APPDATA:path.join(runtime,"roaming"),LOCALAPPDATA:path.join(runtime,"local")},
    args:["--no-first-run","--disable-breakpad","--disable-crash-reporter","--disk-cache-size=1024","--disable-gpu-shader-disk-cache"]
  });
  try {
    const page=context.pages()[0];page.setDefaultTimeout(10000);
    await page.goto(pathToFileURL(file).href);
    const video=page.locator("video");await video.waitFor();
    const metadata=await video.evaluate(async video=>{
      if(video.readyState<1) await new Promise(resolve=>video.addEventListener("loadedmetadata",resolve,{once:true}));
      video.controls=false;video.pause();
      return {duration:video.duration,width:video.videoWidth,height:video.videoHeight};
    });
    assert(metadata.duration>150 && metadata.duration<300);
    assert.equal(metadata.duration,recording.duration_seconds);
    assert.equal(metadata.width,recording.width);
    assert.equal(metadata.height,recording.height);
    assert.equal(Math.round(metadata.duration*recording.fps),recording.frames_captured);
    assert.equal(recording.timeline.length,59);
    const samples=[];
    for (const [i,scene] of recording.timeline.entries()) {
      const end=recording.timeline[i+1]?.time ?? metadata.duration;
      assert(end>scene.time && end<=metadata.duration);
      const time=Number(((scene.time+end)/2).toFixed(2));
      const actual=await video.evaluate(async(video,time)=>{
        await new Promise((resolve,reject)=>{
          const timer=setTimeout(()=>reject(new Error("Video seek timed out")),5000);
          video.addEventListener("seeked",()=>{clearTimeout(timer);resolve();},{once:true});
          video.currentTime=time;
        });
        return {time:video.currentTime,ready:video.readyState};
      },time);
      assert(actual.ready>=2 && Math.abs(actual.time-time)<0.08,scene.title);
      const filename=String(i+1).padStart(2,"0")+"-"+scene.title+".png";
      samples.push({title:scene.title,time});
      const frame=await video.screenshot({path:path.join(inspection,filename)});
      if(scene.title==="试算 3 级") await fs.writeFile(path.join(root,"output","demo","poster.png"),frame);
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
