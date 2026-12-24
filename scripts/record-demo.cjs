// Record actual browser operations with Chromium's built-in canvas encoder.
// No downloaded video tools and no temporary frame files are needed.
const fs = require("node:fs/promises");
const path = require("node:path");
const { chromium } = require("playwright");
const root = path.resolve(__dirname,"..");
const runtime = path.join(root,".runtime","browser-demo");
const out = path.join(runtime,"recording");
const base = process.env.COMPASS_BASE_URL || "http://127.0.0.1:8009";
const sleep = ms => new Promise(resolve=>setTimeout(resolve,ms));
const timeline = [];

(async()=>{
  await fs.mkdir(out,{recursive:true});
  const context=await chromium.launchPersistentContext("",{
    executablePath:process.env.COMPASS_BROWSER || "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
    headless:true,viewport:{width:1440,height:900},locale:"zh-CN",timezoneId:"Asia/Shanghai",
    env:{...process.env,TEMP:path.join(root,".runtime","tmp"),TMP:path.join(root,".runtime","tmp"),APPDATA:path.join(runtime,"roaming"),LOCALAPPDATA:path.join(runtime,"local")},
    args:["--no-first-run","--disable-breakpad","--disable-crash-reporter","--disk-cache-size=1024","--disable-gpu-shader-disk-cache"]
  });
  const page=context.pages()[0]; page.setDefaultTimeout(10000);
  const encoder=await context.newPage();
  await encoder.setContent('<canvas width="1440" height="900"></canvas>');
  const mime=await encoder.evaluate(()=>{
    const canvas=document.querySelector("canvas");
    window.chunks=[];
    const mimeType=MediaRecorder.isTypeSupported("video/mp4") ? "video/mp4" : "video/webm;codecs=vp9";
    window.recorder=new MediaRecorder(canvas.captureStream(4),{mimeType,videoBitsPerSecond:2200000});
    recorder.ondataavailable=event=>{if(event.data.size) chunks.push(event.data);};
    recorder.start(1000);
    return recorder.mimeType;
  });
  console.log(`ENCODER ${mime}`);
  await page.bringToFront();
  const started=Date.now(); let timer,busy=false,frames=0,captureError;
  const capture=async()=>{
    if(busy) return;
    busy=true;
    try {
      const frame=await page.screenshot({type:"jpeg",quality:88});
      await encoder.evaluate(async data=>{
        const image=new Image(); image.src=`data:image/jpeg;base64,${data}`;
        await image.decode(); document.querySelector("canvas").getContext("2d").drawImage(image,0,0,1440,900);
      },frame.toString("base64"));
      frames++;
    } catch(error) {captureError=error;}
    finally {busy=false;}
  };
  timer=setInterval(capture,250);
  const click=selector=>page.locator(selector).first().click();
  const nav=key=>click(`#navigation [data-nav="${key}"]`);
  const login=async name=>{await click(`[data-demo="${name}"]`);await page.locator("#app-shell").waitFor({state:"visible"});};
  const logout=async()=>{await click('[data-action="logout"]');await page.locator("#login-screen").waitFor({state:"visible"});};
  const close=()=>click('#modal .modal-header [data-action="modal-close"]');
  const save=async()=>{await click('[form="modal-form"]');await page.locator("#modal").waitFor({state:"hidden"});};
  const caption=async(title,detail)=>page.evaluate(({title,detail})=>{
    let node=document.querySelector("#video-caption");
    if(!node){node=document.createElement("div");node.id="video-caption";node.setAttribute("popover","manual");document.body.append(node);}
    node.style.cssText="position:fixed;inset:auto 24px 20px 24px;margin:0;width:calc(100% - 48px);border:1px solid #b1bed355;border-radius:12px;padding:13px 22px;background:#172143f7;color:white;box-shadow:0 5px 28px #202d4930;font:14px/1.7 'Microsoft YaHei UI','Microsoft YaHei',sans-serif;pointer-events:none";
    node.replaceChildren(); const heading=document.createElement("strong"),body=document.createElement("span");
    heading.style.cssText="font-size:16px;margin-right:20px;color:#f6d497";heading.textContent=title;
    body.textContent=detail;node.append(heading,body);
    if(node.matches(":popover-open")) node.hidePopover(); node.showPopover();
  },{title,detail});
  const stage=async(title,detail,action,seconds)=>{
    console.log(`SCENE ${Math.round((Date.now()-started)/1000)}s ${title}`);
    await action();
    await caption(title,detail);
    timeline.push({time:Number(((Date.now()-started)/1000).toFixed(2)),title,detail});
    await sleep(seconds*1000);
  };
  const diagram=(await fs.readFile(path.join(root,"diagrams","00-cdm-core.svg"))).toString("base64");
  async function showScores() {
    const response=await page.request.get(`${base}/_demo/score-check`);
    const {query,rows}=await response.json();
    if(rows.length!==2 || rows[0].total_score!==78.86 || rows[1].total_score!==96) throw Error("Unexpected historical scores");
    await page.setContent(`<html lang="zh-CN"><body style="margin:0;font-family:'Microsoft YaHei UI',sans-serif;background:#f4f6fb;color:#192145;padding:65px 95px">
      <style>h1{font-size:39px;margin:12px 0}p{font-size:19px;color:#455477}pre{background:#1a2344;color:#fff;padding:30px 40px;font:22px/1.65 Consolas,monospace;border-radius:18px;margin:35px 0}table{border-collapse:collapse;width:100%;background:white;font-size:22px;text-align:center}td,th{border-bottom:1px solid #dce1ee;padding:20px}th{color:#455477;font-size:18px;font-weight:500}td:nth-child(5){font-weight:700;color:#263473;background:#f9f0de}</style>
      <div style="letter-spacing:2px;color:#405083">RESEARCH COMPASS　/　POSTGRESQL</div>
      <h1>从数据库核对两次正式推荐</h1><p>王唯卓　·　校园科研机会数据平台　·　隔离演示库实查</p>
      <pre></pre><table><thead><tr><th>画像</th><th>机会排名</th><th>能力原始分</th><th>兴趣原始分</th><th>总匹配分</th><th>策略版本</th></tr></thead><tbody></tbody></table>
      <p>在 pgAdmin 4 中运行 database/06-demo-queries.sql 可复核。试算没有生成推荐批次。</p></body></html>`);
    await page.evaluate(({query,rows})=>{
      document.querySelector("pre").textContent=query;
      for(const r of rows) {
        const tr=document.querySelector("tbody").insertRow();
        for(const item of ["V"+r.version_no,r.rank_no,r.ability_score.toFixed(2),r.interest_score.toFixed(2),r.total_score.toFixed(2),r.policy_version]) tr.insertCell().textContent=item;
      }
    },{query,rows});
  }
  const testLevel=async (level,total)=>{
    await click(`[data-level="${level}"]`);
    await page.locator("#plan-result:not([aria-busy]) .after strong").filter({hasText:total}).waitFor();
  };
  try {
    await stage("科研导航 · 学生画像与科研推荐系统","选题 12｜23 个实体、34 条关系｜PostgreSQL + pgAdmin 4",async()=>{
      await page.setContent(`<html lang="zh-CN"><body style="margin:0;background:#f4f6fb;color:#192145;font:18px 'Microsoft YaHei UI',sans-serif;padding:42px 70px"><span style="letter-spacing:3px;color:#405083;font-size:13px">RESEARCH COMPASS / DATABASE COURSE DESIGN</span><h1 style="font-size:42px;margin:15px 0 10px">从能力证据，找到下一步。</h1><p style="color:#505a70;margin:10px 0">学生完善经历 → 管理员审核 → 可解释推荐 → 成长试算 → 按范围授权</p><div style="height:520px;background:white;border:1px solid #dce1ee;border-radius:15px;margin-top:28px;padding:15px"><img alt="核心业务 E-R 图" src="data:image/svg+xml;base64,${diagram}" style="width:100%;height:100%;object-fit:contain"></div></body></html>`);
    },9);
    await stage("01 / 三类角色","学生发现机会，导师发布方向，管理员维护可信的能力材料。",async()=>{
      await page.goto(base);await page.locator("#login-screen").waitFor({state:"visible"});
    },7);
    await stage("02 / 从成长概览找到方向","已申报的统计能力正在审核，目标课题在 9 个机会里排第 2。",async()=>{
      await login("student_wang");
      await page.locator("html.campus-on,html.campus-fallback").waitFor({state:"attached"});
    },7);
    await stage("02B / 八维画像","四项能力与四项投入分开展示，正式推荐按每个机会的具体要求计算。",async()=>{
      await page.locator(".radar").evaluate(n=>n.scrollIntoView({block:"center",behavior:"instant"}));
    },6);
    await stage("03 / 推荐从真实画像出发","同一画像匹配导师、课题和竞赛。当前目标课题得分为 78.86。",async()=>{
      await page.locator(".overview-recs").scrollIntoViewIfNeeded();
    },7);
    await stage("04 / 完善课程经历","添加概率统计课程成绩，为能力申报提供可以核对的来源。",async()=>{
      await nav("records");await click('[data-action="record-add"]');
      await page.selectOption('#modal [name="course_id"]',"3");await page.fill('#modal [name="grade"]',"95");
    },6);
    await save();
    await stage("05 / 提交能力及证据","申报统计分析三级，引用自己的课程经历，说明独立完成的分析成果。",async()=>{
      await nav("tags");await click('[data-action="tag-edit"][data-id="3"]');
      await page.selectOption('#modal [name="level"]',"3");await page.selectOption('#modal [name="evidence_kind"]',"course");
      const value=await page.locator('#modal [name="source_id"] option').filter({hasText:"概率统计"}).getAttribute("value");
      await page.selectOption('#modal [name="source_id"]',value);await page.fill('#modal [name="description"]',"独立完成统计分析报告，能选择检验方法、检查数据并解释实验结果。");
    },7);
    await save();
    await stage("06 / 解释分数与能力差距","尚未通过审核的统计能力按 0 计分；每个标签可展开查看要求、兴趣和证据。",async()=>{
      await nav("recommendations");await page.locator(".rec-card").filter({hasText:"校园科研机会数据平台"}).locator('[data-action="rec-detail"]').click();
      await page.locator("#modal .detail-score").waitFor();
      await page.locator(".match-row").filter({hasText:"统计分析"}).locator("summary").click();
    },9);
    await stage("06B / 先试算 2 级","只调整统计分析，匹配分变为 90.29，仍排第 2。",async()=>{
      await click('[data-action="plan-from-rec"]');
      await page.locator("#plan-result:not([aria-busy]) .after strong").filter({hasText:"96.00"}).waitFor();
      await testLevel(2,"90.29");
    },6);
    await stage("07 / 成长路线试算","统计分析达到 3 级，匹配分从 78.86 提升至 96.00，机会排名从第 2 升至第 1。",async()=>{
      await testLevel(3,"96.00");
      await click("#plan-result .score-notes summary");
    },10);
    await stage("08 / 超过要求还会加分吗？","提高到 4 级仍得 96.00。单项达到目标后按满额计算，试算不写入正式画像。",async()=>{
      await testLevel(4,"96.00");
    },7);
    await stage("09 / 学生掌握资料开放范围","分别授权画像摘要、课程、竞赛和科研经历，也可设置到期时间。",async()=>{
      await nav("grants");await click('[data-action="grant"][data-id="1"]');
    },7);
    await close();await logout();
    await stage("10 / 管理员核对证据","审核意见追加保存；审核触发器同步能力状态，通过后才能用于正式画像。",async()=>{
      await login("admin");await nav("reviews");await click('[data-action="review-detail"][data-id="103"]');
      await page.fill('#modal [name="comment"]',"已核对课程成绩与统计分析成果，支持独立完成任务的三级能力。");
    },9);
    await save();
    await stage("11 / 策略有版本，反馈可观察","默认能力 80% + 兴趣 20%。浏览和兴趣反馈用于观察，历史策略保留。",async()=>{
      await nav("policies");
    },8);
    await logout();
    await stage("12 / 刷新正式推荐","材料审核通过后，保存新画像并重新计算；目标课题正式得分达到 96.00。",async()=>{
      await login("student_wang");await nav("recommendations");await click('[data-action="generate"]');
      await page.getByText("画像 V2",{exact:false}).first().waitFor();
    },10);
    await stage("13 / 保存每一次成长","统计分析通过 3 级审核。专业技能新增一项，平均等级随之变化。",async()=>{
      await nav("history");
    },6);
    await stage("13B / 对照两版推荐","同一份策略之下，逐项比较课题得分。旧版保留生成时的证据和要求。",async()=>{
      await click("#run-comparison summary");
      await page.locator("#run-comparison .diff-row").first().waitFor();
      await page.locator("#run-comparison").evaluate(n=>n.scrollIntoView({block:"center",behavior:"instant"}));
    },7);
    await stage("14 / 历史评分仍可追溯","回看 V1 的推荐，仍保留原来的 78.86 和当时的标签、权重与能力差距。",async()=>{
      await page.locator(".timeline-item").filter({hasText:"V1"}).click();await click('[data-action="history-recs"]');
      await page.waitForFunction(()=>document.querySelector("#breadcrumb").textContent === "为我推荐");
      await page.locator(".rec-card").filter({hasText:"校园科研机会数据平台"}).locator('[data-action="rec-detail"]').click();await page.locator("#modal .detail-score").waitFor();
    },8);
    await close();await logout();
    await stage("15 / 导师按授权范围查看","张老师仅获画像摘要与课程授权，界面不会开放该学生的竞赛和科研经历。",async()=>{
      await login("mentor_zhang");await nav("students");await click('[data-action="student-detail"][data-id="1"]');await page.locator("#modal .scope-title").waitFor();
      await sleep(2700);
      await page.locator("#modal .scope-title").first().evaluate(n=>n.scrollIntoView({block:"center",behavior:"instant"}));
    },9);
    await close();await logout();
    await stage("16 / 授权可随时撤销","取消向张老师开放的范围并保存，撤销立即生效。",async()=>{
      await login("student_wang");await nav("grants");await click('[data-action="grant"][data-id="1"]');
      for(const checkbox of await page.locator('#modal [name="scope"]').all()) await checkbox.uncheck();
    },5);
    await save();await logout();
    await stage("17 / 撤销后，导师无法继续查看","授权学生列表已移除该学生；后端同样拒绝未授权的直接访问。",async()=>{
      await login("mentor_zhang");await nav("students");
      const denied=await page.request.get(`${base}/api/mentor/students/1`);
      if(denied.status()!==404) throw new Error("Revoked mentor access was not denied");
    },7);
    await stage("18 / 导师维护机会与能力要求","招募对象统一关联导师、课题或竞赛，配置标签等级和重要性后参与评分。",async()=>{
      await nav("targets");await click('[data-action="target-edit"][data-id="201"]');
    },8);
    await close();
    await stage("19 / 从模型到实际运行","原生 CDM/LDM/PDM、23 张表、34 条外键、3 个视图、1 个审核触发器、4 个函数。",async()=>{
      await nav("overview");
    },7);
    await stage("20 / 在 PostgreSQL 中验证","排名视图展示每个批次的得分和策略。两次正式推荐之间的试算没有留下额外版本。",showScores,12);
    await stage("科研导航 / 成长有迹可循","15 项数据库测试、9 项应用测试及浏览器流程通过。演示全程使用隔离数据库。",async()=>{},5);
    clearInterval(timer);while(busy) await sleep(50);await capture();
    if(captureError) throw captureError;
    const encoded=await encoder.evaluate(async()=>{
      await new Promise(resolve=>{recorder.onstop=resolve;recorder.stop();});
      const blob=new Blob(chunks,{type:recorder.mimeType});
      const url=URL.createObjectURL(blob),video=document.createElement("video");video.src=url;video.muted=true;
      await new Promise((resolve,reject)=>{video.onloadedmetadata=resolve;video.onerror=()=>reject(new Error("Recorded video could not be decoded"));});
      const data=await new Promise(resolve=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result.split(",")[1]);reader.readAsDataURL(blob);});
      return {data,mime:blob.type,duration:video.duration,width:video.videoWidth,height:video.videoHeight};
    });
    const filename=`research-compass-demo.${mime.startsWith("video/mp4") ? "mp4" : "webm"}`;
    const videoFile=path.join(out,filename),buffer=Buffer.from(encoded.data,"base64");
    await fs.writeFile(videoFile,buffer);
    const duration=Number(((Date.now()-started)/1000).toFixed(2));
    const metadata={file:filename,mime:encoded.mime,duration_seconds:Number.isFinite(encoded.duration) ? encoded.duration : duration,wall_seconds:duration,width:encoded.width,height:encoded.height,frames_captured:frames,bytes:buffer.length,timeline};
    await fs.writeFile(path.join(out,"recording.json"),JSON.stringify(metadata,null,2),"utf8");
    if(duration>=300 || encoded.width!==1440 || buffer.length<10000) throw new Error("Video verification failed");
    console.log(`VIDEO ${videoFile} | ${metadata.duration_seconds.toFixed(1)} s | ${buffer.length} bytes | ${encoded.width} × ${encoded.height}`);
  } finally {clearInterval(timer);await context.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
