const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");
const { chromium } = require("playwright");

const root = path.resolve(__dirname, "..");
const runtime = path.join(root, ".runtime", "browser-check");
const output = path.join(root, "output", "app");
const base = process.env.COMPASS_BASE_URL || "http://127.0.0.1:8009";
const errors = [];

(async () => {
  await fs.mkdir(output, {recursive:true});
  const context = await chromium.launchPersistentContext("", {
    executablePath:process.env.COMPASS_BROWSER || "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
    headless:true, viewport:{width:1440,height:1024}, deviceScaleFactor:1,
    locale:"zh-CN", timezoneId:"Asia/Shanghai",
    env:{...process.env,TEMP:path.join(root,".runtime","tmp"),TMP:path.join(root,".runtime","tmp"),APPDATA:path.join(runtime,"roaming"),LOCALAPPDATA:path.join(runtime,"local")},
    args:["--no-first-run","--disable-breakpad","--disable-crash-reporter","--disk-cache-size=1024","--disable-gpu-shader-disk-cache"]
  });
  const page = context.pages()[0];
  page.setDefaultTimeout(10000);
  page.on("pageerror", error => errors.push(error.message));
  page.on("response", response => {if(response.status()>=500) errors.push(`${response.status()} ${response.url()}`);});
  const click = async selector => {await page.locator(selector).first().click();};
  const screenshot = async name => {
    await page.locator('#toast').waitFor({state:'hidden'});
    await page.evaluate(()=>document.fonts.ready);
    return page.screenshot({path:path.join(output,name)});
  };
  const inView = selector => page.locator(selector).first().evaluate(n=>{
    const b=n.getBoundingClientRect();
    return b.width>0 && b.height>0 && b.top>=0 && b.left>=0 && b.right<=innerWidth && b.bottom<=innerHeight;
  });
  const waitScore = value => page.locator('#plan-result:not([aria-busy]) .after strong').filter({hasText:value}).waitFor();
  const nav = async name => {await click(`#navigation [data-nav="${name}"]`);};
  const demoLogin = async name => {await click(`[data-demo="${name}"]`);await page.locator("#app-shell").waitFor({state:"visible"});};
  const logout = async () => {await click('[data-action="logout"]');await page.locator("#login-screen").waitFor({state:"visible"});};
  try {
    await page.goto(base);
    await page.locator("#login-screen").waitFor({state:"visible"});
    assert.equal(await page.locator("#campus-canvas").count(),0);
    assert.equal(await page.evaluate(()=>performance.getEntriesByType("resource").some(e=>e.name.endsWith("/campus3d.js"))),false);
    await screenshot("01-login.png");
    await demoLogin("student_wang");
    await page.locator("html.campus-on,html.campus-fallback").waitFor({state:"attached"});
    await page.evaluate(()=>document.fonts.ready);
    await page.setViewportSize({width:1366,height:768});
    assert(await inView('.focus-strip [data-action="plan-from-rec"]'));
    assert.match(await page.locator('.focus-strip').innerText(),/78\.86/);
    await page.setViewportSize({width:1440,height:1024});
    assert.equal((await page.locator("#user-name").innerText()).trim(),"王唯卓");
    await screenshot("02-student-overview.png");
    await nav("records");
    assert.equal(await page.locator(".data-table tbody tr").count(),2);
    await click('[data-action="record-add"]');
    await page.selectOption('#modal [name="course_id"]',"3");
    await page.fill('#modal [name="grade"]',"95");
    await click('[form="modal-form"]');
    await page.locator("#modal").waitFor({state:"hidden"});
    assert.equal(await page.locator(".data-table tbody tr").count(),3);
    await nav("tags");
    await click('[data-action="tag-edit"][data-id="3"]');
    await page.selectOption('#modal [name="level"]',"3");
    await page.selectOption('#modal [name="evidence_kind"]',"course");
    const courseOption = await page.locator('#modal [name="source_id"] option').filter({hasText:"概率统计"}).getAttribute("value");
    await page.selectOption('#modal [name="source_id"]',courseOption);
    await page.fill('#modal [name="description"]',"独立完成统计分析报告，能选择检验方法并解释实验结果。");
    await click('[form="modal-form"]');
    await page.locator("#modal").waitFor({state:"hidden"});
    await nav("recommendations");
    await page.locator(".rec-card").filter({hasText:"校园科研机会数据平台"}).locator('[data-action="rec-detail"]').click();
    await page.locator("#modal").waitFor({state:"visible"});
    assert.match(await page.locator("#modal").innerText(),/78\.86/);
    await click('[data-action="plan-from-rec"]');
    await waitScore("96.00");
    for (const [level,total] of [[2,"90.29"],[3,"96.00"],[4,"96.00"],[0,"78.86"],[3,"96.00"]]) {
      await click(`[data-level="${level}"]`);
      await waitScore(total);
    }
    await click('[data-action="simulate"]');
    await waitScore("96.00");
    await click('#plan-result summary');
    assert.match(await page.locator('#plan-result').innerText(),/62\.86 → 80\.00/);
    await screenshot("03-growth-simulation.png");
    for (const width of [360,390,768]) {
      await page.setViewportSize({width,height:844});
      assert(await inView(".switch-role"),"Student logout is off-screen");
      assert(await page.locator('.planner-side,#plan-result').evaluateAll(nodes=>nodes.every(n=>
        n.getBoundingClientRect().right<=innerWidth && n.scrollWidth<=n.clientWidth+1)));
    }
    await page.setViewportSize({width:1440,height:1024});
    await nav("history");
    await click('[data-action="history-recs"]');
    await page.waitForFunction(()=>document.querySelector("#breadcrumb").textContent === "为我推荐");
    assert.match(await page.locator("#content").innerText(),/历史推荐/);
    await nav("grants");
    await click('[data-action="grant"][data-id="1"]');
    assert.equal(await page.locator('#modal [name="scope"]:checked').count(),2);
    await click('[data-action="modal-close"]');
    await logout();

    await demoLogin("admin");
    await nav("reviews");
    await click('[data-action="review-detail"][data-id="103"]');
    await page.fill('#modal [name="comment"]',"已核对课程成绩与统计分析成果，支持独立完成任务的三级能力。");
    await click('[form="modal-form"]');
    await page.locator("#modal").waitFor({state:"hidden"});
    for (const [width,height] of [[360,740],[390,844],[1280,720]]) {
      await page.setViewportSize({width,height});
      await nav("portraits");
      assert(await inView('.switch-role'),"Administrator logout is off-screen");
      assert(await inView('[data-action="portrait-detail"]'),"Portrait button is off-screen");
    }
    await page.setViewportSize({width:1440,height:1024});
    await nav("catalog");
    assert.equal(await page.locator(".catalog-block").count(),4);
    await nav("policies");
    await screenshot("04-admin-policy.png");
    await nav("accounts");
    await click('[data-action="account-add"]');
    await page.selectOption('#modal [name="role"]',"mentor");
    assert.equal(await page.locator('#modal [name="staff_no"]').count(),1);
    await click('[data-action="modal-close"]');
    await logout();

    await demoLogin("student_wang");
    await nav("recommendations");
    await click('[data-action="generate"]');
    await page.getByText("画像 V2",{exact:false}).first().waitFor();
    const improved=page.locator(".rec-card").filter({hasText:"校园科研机会数据平台"});
    assert.match(await improved.innerText(),/96\.00/);
    await screenshot("05-approved-recommendation.png");
    await nav("history");
    assert.equal(await page.locator(".timeline-item").count(),2);
    assert.match(await page.locator("#content").innerText(),/0 → 3 级/);
    await click('#run-comparison summary');
    await page.locator('#run-comparison .diff-row').filter({hasText:"校园科研机会数据平台"}).waitFor();
    assert.match(await page.locator("#run-comparison").innerText(),/78\.86 → 96\.00/);
    await page.setViewportSize({width:1440,height:1240});
    await screenshot("06-portrait-history.png");
    await page.setViewportSize({width:1440,height:1024});
    await logout();

    await demoLogin("mentor_zhang");
    await nav("students");
    await click('[data-action="student-detail"][data-id="1"]');
    await page.locator("#modal .scope-title").waitFor();
    assert.match(await page.locator("#modal").innerText(),/王唯卓/);
    assert.match(await page.locator("#modal").innerText(),/2024401038/);
    assert.match(await page.locator("#modal").innerText(),/课程经历/);
    assert.doesNotMatch(await page.locator("#modal").innerText(),/科研经历/);
    await screenshot("07-mentor-authorization.png");
    await click('[data-action="modal-close"]');
    await nav("targets");
    await click('[data-action="target-edit"][data-id="201"]');
    assert.equal(await page.locator(".requirement-row").count(),4);
    await click('[data-action="modal-close"]');
    await nav("mentor-profile");
    assert.equal(await page.locator('#mentor-profile-form [name="bio"]').count(),1);
    await page.setViewportSize({width:390,height:844});
    await nav("overview");
    const overflow = await page.evaluate(()=>document.documentElement.scrollWidth > innerWidth+1);
    assert.equal(overflow,false,"The mobile page must not overflow horizontally");
    assert(await inView('.switch-role'),"Mentor logout is off-screen");
    await screenshot("08-mobile-overview.png");
    await logout();
    assert.deepEqual(errors,[]);
    console.log("Browser checks passed: evidence → review → 96.00 recommendation; simulation; V1/V2 history; scoped mentor access; all roles and mobile layout.");
    console.log(`Screenshots: ${output}`);
  } finally { await context.close(); }
})().catch(error=>{console.error(error);process.exitCode=1;});
