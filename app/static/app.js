"use strict";

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const num = value => Number(value || 0).toFixed(2);
const dateText = value => value ? new Date(value).toLocaleString("zh-CN", {hour12:false}) : "长期有效";
const dateInput = value => value ? String(value).slice(0, 10) : "";
const S = {user:null, data:null, page:"overview", recordKind:"course", reviewStatus:"pending", recKind:"all", search:"", historical:null, snapshot:null, planTarget:201, overrides:{}, simulation:null};
const roleNames = {student:"学生工作台", mentor:"导师工作台", admin:"学业中心"};
const kindNames = {mentor:"导师招募", project:"科研课题", competition:"竞赛机会"};
const recordNames = {course:"课程经历", competition:"竞赛经历", research:"科研经历"};
const scopeNames = {profile:"画像摘要", course:"课程经历", competition:"竞赛经历", research:"科研经历"};
const statusNames = {approved:"已通过",pending:"待审核",rejected:"已驳回",published:"已发布",draft:"草稿",closed:"已关闭",active:"使用中",disabled:"已停用"};
const icons = {
  overview:'<path d="M3 10 12 3l9 7v10a1 1 0 0 1-1 1h-5v-7H9v7H4a1 1 0 0 1-1-1z"/>',
  records:'<path d="M4 4h6l2 3h8v13H4z"/><path d="M8 12h8M8 16h5"/>',
  tags:'<path d="M3 4h9l9 9-8 8-10-10z"/><circle cx="7.5" cy="8" r="1"/>',
  recommendations:'<path d="m12 2 3 7 7 3-7 3-3 7-3-7-7-3 7-3z"/>',
  plan:'<path d="m4 19 6-6 4 3 6-12M14 4h6v6"/><path d="M4 4v15h16"/>',
  history:'<path d="M3 11a9 9 0 1 1 2 7M3 5v6h6M12 7v5l4 2"/>',
  grants:'<path d="m12 3 8 3v6c0 5-8 9-8 9s-8-4-8-9V6z"/><path d="m8 12 3 3 5-6"/>',
  mentor:'<circle cx="12" cy="7" r="4"/><path d="M4 21v-3a8 8 0 0 1 16 0v3"/>',
  project:'<path d="M5 3h10l4 4v14H5zM14 3v5h5M8 12h8M8 16h5"/>',
  competition:'<path d="M8 3h8v7a4 4 0 0 1-8 0zM8 5H4v3a4 4 0 0 0 4 4M16 5h4v3a4 4 0 0 1-4 4M12 14v5M8 21h8"/>',
  reviews:'<path d="M8 4H5v17h14V4h-3M9 2h6v5H9zM8 14l3 3 5-6"/>',
  catalog:'<path d="M4 4h6v6H4zM14 4h6v6h-6zM4 14h6v6H4zM14 14h6v6h-6z"/>',
  policies:'<path d="M4 6h16M4 12h16M4 18h16"/><circle cx="8" cy="6" r="2"/><circle cx="16" cy="12" r="2"/><circle cx="10" cy="18" r="2"/>',
  accounts:'<circle cx="9" cy="7" r="4"/><path d="M2 21v-3a7 7 0 0 1 14 0v3M18 4a4 4 0 0 1 0 7M19 15a6 6 0 0 1 3 6"/>'
};
const icon = key => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${icons[key] || icons.project}</svg>`;
const button = (label, action, id = "", type = "primary") => `<button type="button" class="button ${type}" data-action="${action}" data-id="${esc(id)}">${label}</button>`;
const textButton = (label, action, id = "") => `<button type="button" class="text-button" data-action="${action}" data-id="${esc(id)}">${label}</button>`;
const navButton = (label, page) => `<button type="button" class="text-button" data-nav="${page}">${label}</button>`;
const badge = (status, label) => `<span class="badge ${{approved:"green",published:"green",active:"green",pending:"amber",rejected:"red",closed:"gray",disabled:"gray",draft:"amber"}[status] || "gray"}">${esc(label || statusNames[status] || status)}</span>`;
const level = value => `<span class="level" aria-label="${Number(value)}级">${Array.from({length:5}, (_, i) => `<i class="${i < value ? "on" : ""}"></i>`).join("")}</span>`;
const empty = text => `<div class="empty"><span class="empty-icon">✧</span>${esc(text)}</div>`;
const heading = (title, subtitle, action = "") => `<div class="page-heading"><div><span class="eyebrow">RESEARCH COMPASS</span><h1>${esc(title)}</h1><p>${esc(subtitle)}</p></div><div class="actions">${action}</div></div>`;
const metric = (title, value, unit, glyph) => `<div class="card metric"><div><small>${esc(title)}</small><strong>${value}<em>${esc(unit)}</em></strong></div><span class="metric-icon">${icon(glyph)}</span></div>`;
const table = (heads, body) => `<div class="table-wrap"><table class="data-table"><thead><tr>${heads.map(h=>`<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>${body || `<tr><td colspan="${heads.length}">${empty("暂无记录")}</td></tr>`}</tbody></table></div>`;
const field = (label, name, value = "", type = "text", extra = "") => `<label>${label}<input name="${name}" type="${type}" value="${esc(value)}" ${extra}></label>`;
const area = (label, name, value = "", extra = "") => `<label class="span-2">${label}<textarea name="${name}" ${extra}>${esc(value)}</textarea></label>`;
const options = (items, value) => items.map(([id, title]) => `<option value="${esc(id)}" ${String(id) === String(value) ? "selected" : ""}>${esc(title)}</option>`).join("");
const select = (label, name, items, value) => `<label>${label}<select name="${name}">${options(items,value)}</select></label>`;
const formData = form => Object.fromEntries(new FormData(form));
const tagById = id => S.data.catalog.tags.find(t=>t.tag_id === Number(id));
const activeGrant = grant => !grant.revoked_at && (!grant.expires_at || new Date(grant.expires_at) > new Date());

async function api(path, method = "GET", data) {
  const response = await fetch(`/api${path}`, {method, credentials:"same-origin", headers:method === "GET" ? {} : {"Content-Type":"application/json"}, body:method === "GET" ? undefined : JSON.stringify(data || {})});
  const result = await response.json();
  if (!response.ok) {
    if (response.status === 401 && path !== "/login") showLogin();
    throw new Error(result.error || "操作失败，请稍后重试");
  }
  return result;
}

let toastTimer;
function toast(message, error = false) {
  const node = $("#toast");
  node.textContent = message;
  node.className = `toast${error ? " error" : ""}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(()=>node.classList.add("hidden"), 4200);
}

function showLogin() {
  S.user = null; S.data = null;
  clearTimeout(toastTimer); $("#toast").classList.add("hidden");
  $("#app-shell").classList.add("hidden");
  $("#login-screen").classList.remove("hidden");
  if ($("#modal").open) $("#modal").close();
}

async function login(loginName, password) {
  $("#login-error").textContent = "";
  const result = await api("/login", "POST", {login_name:loginName, password});
  S.user = result.user; S.page = "overview"; S.historical = null; S.simulation = null; S.overrides = {}; S.snapshot = null;
  await refresh();
}

const navigation = {
  student:[["overview","成长概览"],["records","我的经历"],["tags","能力与兴趣"],["recommendations","为我推荐"],["plan","成长路线试算"],["history","画像历史"],["grants","隐私授权"]],
  mentor:[["overview","工作概览"],["targets","我的机会"],["students","授权学生"],["mentor-profile","导师资料"]],
  admin:[["overview","管理概览"],["reviews","材料审核"],["catalog","标签与目录"],["targets","机会管理"],["policies","推荐策略"],["accounts","账户管理"]]
};

async function refresh() {
  S.data = await api(`/${S.user.role}/workspace`);
  $("#login-screen").classList.add("hidden");
  $("#app-shell").classList.remove("hidden");
  $("#role-label").textContent = roleNames[S.user.role];
  $("#user-name").textContent = S.user.display_name;
  $("#user-avatar").textContent = S.user.display_name.slice(-2);
  render();
}

function navigate(page) {
  S.page = page;
  render();
  window.scrollTo({top:0,behavior:"instant"});
}

function render() {
  if (!S.data) return;
  const nav = navigation[S.user.role];
  $("#navigation").innerHTML = nav.map(([key,title])=>`<button class="nav-item ${S.page === key ? "active" : ""}" data-nav="${key}" title="${title}">${icon(key === "students" || key === "mentor-profile" ? "mentor" : key === "targets" ? "recommendations" : key)}<span>${title}</span>${key === "reviews" && S.data.counts?.pending ? `<span class="nav-count">${S.data.counts.pending}</span>` : ""}</button>`).join("");
  $("#breadcrumb").textContent = nav.find(([key])=>key === S.page)?.[1] || "工作台";
  const pages = S.user.role === "student" ? {overview:studentOverview,records:recordsPage,tags:tagsPage,recommendations:recommendationsPage,plan:planPage,history:historyPage,grants:grantsPage} : S.user.role === "mentor" ? {overview:mentorOverview,targets:targetsPage,students:studentsPage,"mentor-profile":mentorProfilePage} : {overview:adminOverview,reviews:reviewsPage,catalog:catalogPage,targets:targetsPage,policies:policiesPage,accounts:accountsPage};
  $("#content").innerHTML = (pages[S.page] || pages.overview)();
}

function radar(profile) {
  const categories = [["course","课程基础"],["skill","专业技能"],["competition","竞赛实践"],["research","科研素养"]];
  const values = categories.map(([code])=>{
    const tags = (profile.approved_tags || []).filter(t=>t.category === code);
    return tags.length ? tags.reduce((sum,t)=>sum+t.level,0)/tags.length : 0;
  });
  const point = (i, radius) => [155+Math.sin(i*Math.PI/2)*radius,110-Math.cos(i*Math.PI/2)*radius];
  const polygon = radius => categories.map((_,i)=>point(i,radius).join(",")).join(" ");
  return `<svg class="radar" viewBox="0 0 310 235" role="img" aria-label="四类已审核能力的平均等级，最高五级">${[1,2,3,4,5].map(v=>`<polygon points="${polygon(v*16)}" fill="${v%2 ? "#f7f9f4" : "none"}" stroke="#e6ece1"/>`).reverse().join("")}${categories.map((_,i)=>`<line x1="155" y1="110" x2="${point(i,80)[0]}" y2="${point(i,80)[1]}" stroke="#e1e9dd"/>`).join("")}<polygon points="${values.map((v,i)=>point(i,v*16).join(",")).join(" ")}" fill="#5c9c8430" stroke="#438d77" stroke-width="1.8"/>${values.map((v,i)=>`<circle cx="${point(i,v*16)[0]}" cy="${point(i,v*16)[1]}" r="3" fill="#438d77"/>`).join("")}${categories.map(([,name],i)=>`<text x="${point(i,i%2 ? 112 : 99)[0]}" y="${point(i,99)[1]+4}" text-anchor="middle">${name} ${values[i].toFixed(1)}</text>`).join("")}</svg><div class="legend"><i></i>已审核标签的类内平均等级 / 5</div>`;
}

function recCard(item) {
  const e = item.explanation_data, gaps = e.requirements.filter(r=>r.gap>0);
  return `<article class="card rec-card"><div class="rec-top"><span class="kind-icon ${e.target_kind}">${icon(e.target_kind)}</span><span class="score">${num(item.total_score)}<small>MATCH SCORE</small></span></div><h3>${esc(e.headline)}</h3><p>${gaps.length ? `还可补齐：${gaps.map(r=>esc(r.tag_name)).join("、")}。` : "已审核能力满足全部标签要求，可进一步了解参与方向。"}</p><div class="chip-row">${e.requirements.slice(0,3).map(r=>`<span class="chip">${esc(r.tag_name)} ${r.student_level}/${r.required_level}</span>`).join("")}</div><div class="rec-footer"><span class="type-label">${kindNames[e.target_kind]} · 第 ${item.rank_no} 名${item.attitude === "interested" ? " · 已感兴趣" : ""}</span>${textButton("查看推荐依据 →","rec-detail",item.item_id)}</div></article>`;
}

function studentOverview() {
  const d = S.data, p = d.portrait, pending = d.tags.filter(t=>t.review_status === "pending").length;
  return heading("成长概览", `${p.major} · ${p.cohort} 级`,textButton("更新个人介绍","student-bio")) + `<div class="card hero"><div><span class="eyebrow">MAKE YOUR NEXT MOVE</span><h1>${esc(p.display_name)}，让每一份积累<br>成为下一次机会的起点。</h1><p>${esc(p.bio || "从完善经历开始，建立有证据的能力画像。")}</p>${button("探索适合我的机会 →","go-recommendations","","primary")}</div><span class="hero-glyph" aria-hidden="true">✦</span></div><div class="metrics">${metric("已审核能力",p.approved_tags.length,"项","tags")}${metric("已记录经历",Number(p.course_count)+Number(p.competition_count)+Number(p.research_count),"份","records")}${metric("为你匹配的机会",d.recommendations.items.length,"个","recommendations")}</div><div class="grid-2"><section class="card"><div class="section-head"><div><h3>我的能力画像</h3><p>材料审核后，能力进入画像与推荐。</p></div>${navButton("管理能力 →","tags")}</div>${radar(p)}</section><section class="card"><div class="section-head"><div><h3>下一步，从这里开始</h3><p>让成长有方向，让准备有依据。</p></div></div><div class="next-step"><span class="eyebrow">01 / EVIDENCE</span><h4>${pending ? `${pending} 项能力材料等待审核` : "补充一份有说服力的证据"}</h4><p>课程成果、竞赛经历或科研贡献，都能支撑你的能力标签。</p>${navButton("查看材料与审核进度 →","tags")}</div><div class="next-step"><span class="eyebrow">02 / POSSIBILITIES</span><h4>如果补齐能力，会有哪些新机会？</h4><p>调整假设能力等级，比较得分和排名变化，再决定下一步准备。</p>${navButton("试算我的成长路线 →","plan")}</div></section></div><section class="overview-recs"><div class="section-head"><div><h3>值得关注的机会</h3><p>基于你的已审核能力与兴趣方向</p></div>${navButton("查看全部 →","recommendations")}</div><div class="rec-grid">${d.recommendations.items.slice(0,3).map(recCard).join("") || empty("还没有推荐，先完善画像并生成推荐。")}</div></section>`;
}

function recordsTable(kind, records, editable = false) {
  const definition = {course:["课程 / 学期","成绩","学分"],competition:["竞赛 / 赛季","参与角色","成果"],research:["科研课题","参与角色","贡献"]}[kind];
  const body = records.map(r=>`<tr><td><strong>${esc(r.course_name || r.competition_name || r.project_title)}</strong><small>${esc(r.term || r.season || r.research_direction)}</small></td><td>${esc(kind === "course" ? num(r.grade) : r.member_role)}</td><td>${esc(kind === "course" ? r.credits : kind === "competition" ? r.award : r.contribution)}</td>${editable ? `<td><div class="actions">${textButton("编辑","record-edit",r[`${kind}_record_id`])}${textButton("删除","record-delete",r[`${kind}_record_id`])}</div></td>` : ""}</tr>`).join("");
  return table(editable ? [...definition,"操作"] : definition, body);
}

function recordsPage() {
  return heading("我的经历","把学习与实践整理成可引用的能力证据。",button("＋ 添加经历","record-add")) + `<div class="toolbar"><div class="tabs">${Object.entries(recordNames).map(([key,name])=>`<button class="tab-button ${S.recordKind === key ? "active" : ""}" data-action="record-tab" data-id="${key}">${name} <span class="muted">${S.data.records[key].length}</span></button>`).join("")}</div><span class="small muted">修改已引用的经历后，相关能力将重新审核。</span></div>${recordsTable(S.recordKind,S.data.records[S.recordKind],true)}`;
}

function tagsPage() {
  return heading("能力与兴趣","用材料支撑能力，用兴趣表达方向。",button("设置兴趣","interests","","soft")+button("＋ 申报能力","tag-add")) + `<div class="banner">等级 1—5 表示能力熟练度。仅已通过审核的能力参与正式推荐，兴趣偏好无需审核。</div><div class="grid-2"><section><div class="section-head"><h3>我的能力材料</h3><span class="small muted">${S.data.tags.length} 项申报</span></div><div class="stack">${S.data.tags.map(t=>`<article class="card tag-card"><div class="section-head"><div><h3>${esc(t.tag_name)}</h3>${badge(t.review_status)}</div>${textButton("补充 / 修改","tag-edit",t.tag_id)}</div><div class="tag-meta"><span>${level(t.level)} <span class="small">${t.level}/5 级 · ${esc(t.category_name)}</span></span><span class="small">${dateText(t.submitted_at)}</span></div>${t.evidence.map(e=>`<p class="evidence-preview">${esc(e.source_title)}：${esc(e.description)}</p>`).join("")}${t.reviews.length ? `<p class="review-comment">最近审核：${esc(t.reviews[0].comment)}</p>` : ""}</article>`).join("") || empty("尚未申报能力，先添加一项并关联材料。")}</div></section><aside><div class="card"><div class="section-head"><div><h3>我感兴趣的方向</h3><p>优先级越高，相关机会的兴趣得分越高。</p></div></div>${S.data.portrait.interests.map(t=>`<div class="diff-row"><span>${esc(t.tag_name)}</span><span>${level(t.priority)} <small class="muted">${t.priority}/5</small></span></div>`).join("") || empty("还没有选择兴趣方向")}${button("调整兴趣方向","interests","","soft full")}</div><div class="next-step"><span class="eyebrow">FROM EVIDENCE TO OPPORTUNITY</span><h4>一个清晰的等级标准</h4><p>1 了解概念 · 2 能在指导下完成任务 · 3 能独立完成任务 · 4 能解决复杂任务 · 5 能指导他人。具体要求以标签说明与审核意见为准。</p></div></aside></div>`;
}

function currentRecommendations() { return S.historical || S.data.recommendations; }
function recommendationsPage() {
  const rec = currentRecommendations();
  const items = rec.items.filter(i=>(S.recKind === "all" || i.explanation_data.target_kind === S.recKind) && i.explanation_data.headline.toLowerCase().includes(S.search.toLowerCase()));
  return heading("为我推荐","每一个分数，都能找到对应的能力、兴趣与差距。",button("兴趣设置","interests","","soft")+button("刷新正式推荐 ↻","generate")) + (S.historical ? `<div class="banner">正在查看画像 V${rec.run.version_no} 的历史推荐。${textButton("返回最新推荐","latest-recs")}</div>` : "") + `<div class="toolbar"><div class="tabs">${[["all","全部机会"],...Object.entries(kindNames)].map(([key,name])=>`<button class="tab-button ${S.recKind===key ? "active" : ""}" data-action="rec-tab" data-id="${key}">${name}</button>`).join("")}</div><input class="search" id="rec-search" aria-label="搜索机会" placeholder="搜索机会名称…" value="${esc(S.search)}"></div>${rec.run ? `<p class="saved-time">画像 V${rec.run.version_no} · 策略 ${esc(rec.run.version_code)} · ${dateText(rec.run.created_at)} · 分数保留生成时的依据</p><br>` : ""}<div class="rec-grid">${items.map(recCard).join("") || empty("暂无符合条件的推荐")}</div>`;
}

function planPage() {
  const candidates = S.data.recommendations.items.filter(i=>i.target_status === "published");
  let selected = candidates.find(i=>i.target_id===Number(S.planTarget)) || candidates[0];
  if (!selected) return heading("成长路线试算","从能力差距出发，看看下一步的可能。")+empty("先生成一次推荐，再选择希望了解的机会。");
  S.planTarget = selected.target_id;
  const skills = selected.explanation_data.requirements;
  const approved = Object.fromEntries(S.data.portrait.approved_tags.map(t=>[t.tag_id,t.level]));
  const projected = S.simulation?.items.find(i=>i.target_id === S.planTarget);
  return heading("成长路线试算","先看清提升的价值，再安排自己的准备。",navButton("回到真实能力材料 →","tags")) + `<div class="banner">假设试算 · 使用当前已审核画像、已发布机会与启用策略。调整等级不会提交审核或更新真实能力。</div><div class="planner-grid"><section class="card planner-side"><div class="section-head"><div><h3>我想争取这个机会</h3><p>选择目标，并调整你准备提升的能力。</p></div></div>${select("目标机会","plan_target",candidates.map(i=>[i.target_id,i.explanation_data.headline]),S.planTarget)}<div id="plan-skills">${skills.map(r=>`<div class="plan-skill"><label for="plan-${r.tag_id}">${esc(r.tag_name)}<span class="slider-value">${S.overrides[r.tag_id] ?? approved[r.tag_id] ?? 0} / 5</span></label><input id="plan-${r.tag_id}" type="range" min="0" max="5" value="${S.overrides[r.tag_id] ?? approved[r.tag_id] ?? 0}" data-plan-tag="${r.tag_id}" aria-label="假设${esc(r.tag_name)}等级"><p>已审核 ${approved[r.tag_id] || 0} 级 / 目标要求 ${r.required_level} 级 / 重要性 ${r.importance}</p></div>`).join("")}</div>${button("查看提升后的机会 →","simulate","","primary full")}<p class="hint">0 表示当前没有该项已审核能力。完成学习后，仍需提交真实证据并通过审核。</p></section><section><div class="card">${projected ? `<div class="section-head"><div><span class="eyebrow">YOUR GROWTH SCENARIO</span><h3>${esc(projected.explanation_data.headline)}</h3></div>${badge("pending","假设结果")}</div><div class="score-comparison"><div><small>当前画像</small><strong>${num(projected.before_score)}</strong></div><span class="compare-arrow">→</span><div class="after"><small>假设提升后</small><strong>${num(projected.total_score)}</strong></div></div><div class="improvement"><span>得分变化 ${projected.delta>=0 ? "+" : ""}${num(projected.delta)}</span><span>排名 ${projected.before_rank} → ${projected.after_rank}</span></div><div class="section-space"><h4>这次试算的假设条件</h4>${S.simulation.changes.map(c=>`<div class="diff-row"><span>${esc(c.tag_name)}</span><span>${c.before} → ${c.after} 级</span></div>`).join("") || `<p class="hint">本次未改变能力等级。</p>`}</div><p class="hint">策略 ${esc(S.simulation.policy.version_code)} · 得分不是录取概率，实际参与仍需沟通。</p>` : `<div class="simulation-empty"><span class="simulation-glyph">✧</span><h3>把“如果”变成清晰的方向</h3><p>调整左侧的假设等级，查看这个机会与其他机会的得分和排名如何变化。</p></div>`}</div>${S.simulation ? `<div class="card section-space"><div class="section-head"><h3>其他机会也会怎样变化？</h3></div>${S.simulation.items.filter(i=>i.target_id !== S.planTarget).slice(0,4).map(i=>`<div class="compare-item"><div class="row"><span>${esc(i.explanation_data.headline)}</span><strong>${num(i.before_score)} → ${num(i.total_score)}</strong></div><div class="compare-bars"><i style="width:${i.total_score}%"></i><i class="before" style="width:${i.before_score}%;height:2px"></i></div><p class="hint">排名 ${i.before_rank} → ${i.after_rank}</p></div>`).join("")}</div>` : ""}</section></div>`;
}

function historyPage() {
  const snapshots = S.data.snapshots;
  if (!snapshots.length) return heading("画像历史","每次正式推荐，保留当时的你。")+empty("生成正式推荐后，会在这里保存画像版本。");
  const current = snapshots.find(s=>s.snapshot_id===S.snapshot) || snapshots[0];
  S.snapshot = current.snapshot_id;
  const p = current.snapshot_data, previous = snapshots.find(s=>s.version_no === current.version_no-1);
  const before = Object.fromEntries((previous?.snapshot_data.approved_tags || []).map(t=>[t.tag_id,t]));
  const after = Object.fromEntries(p.approved_tags.map(t=>[t.tag_id,t]));
  const changes = [...new Set([...Object.keys(before),...Object.keys(after)])].filter(id=>(before[id]?.level || 0)!==(after[id]?.level || 0));
  return heading("画像历史","能力成长有迹可循，历史推荐也有据可查。")+`<div class="timeline"><aside>${snapshots.map(s=>`<button class="timeline-item ${s.snapshot_id === current.snapshot_id ? "active" : ""}" style="width:100%;text-align:left" data-action="snapshot" data-id="${s.snapshot_id}"><span class="version">画像版本 V${s.version_no}</span>${s===snapshots[0] ? "<b>最新保存</b>" : ""}<time>${dateText(s.created_at)}</time><p>${s.snapshot_data.approved_tags.length} 项已审核能力 · ${s.snapshot_data.course_count} 门课程</p></button>`).join("")}</aside><section><div class="card"><div class="section-head"><div><h3>V${current.version_no} · ${esc(p.display_name)}</h3><p>${dateText(current.created_at)} 保存的画像</p></div>${current.run_id ? button("查看当时的推荐","history-recs",current.run_id,"soft small") : ""}</div>${radar(p)}<div class="chip-row">${p.approved_tags.map(t=>`<span class="chip">${esc(t.tag_name)} ${t.level}/5</span>`).join("")}</div><div class="mini-stats"><div><strong>${p.course_count}</strong><small>课程经历</small></div><div><strong>${p.competition_count}</strong><small>竞赛经历</small></div><div><strong>${p.research_count}</strong><small>科研经历</small></div></div></div><div class="card section-space"><h3>${previous ? `相较 V${previous.version_no} 的能力变化` : "第一个画像版本"}</h3>${previous ? changes.map(id=>`<div class="diff-row"><span>${esc(after[id]?.tag_name || before[id].tag_name)}</span><strong>${before[id]?.level || 0} → ${after[id]?.level || 0} 级</strong></div>`).join("") || `<p class="hint">已审核能力等级与上一版一致；经历和兴趣可能有更新。</p>` : `<p class="hint">这是成长记录的起点。后续正式推荐将保存新的版本。</p>`}<details class="section-space"><summary class="small muted">查看当时保存的经历</summary><div class="section-space">${recordsTable("course",p.courses || [])}</div><div class="section-space">${recordsTable("competition",p.competitions || [])}</div><div class="section-space">${recordsTable("research",p.research_records || p.research || [])}</div></details></div></section></div>`;
}

function grantsPage() {
  return heading("隐私授权","由你决定，向哪位导师开放哪些资料。")+`<div class="banner">画像摘要包含基本信息、审核后的能力和兴趣；证据材料详情需另行开放对应经历范围。授权可随时撤销，也可设置到期时间。</div><div class="grant-grid">${S.data.catalog.mentors.map(m=>{
    const grants=S.data.grants.filter(g=>g.mentor_id===m.mentor_id && activeGrant(g));
    return `<article class="card grant-card"><div class="section-head"><div class="profile-summary"><span class="avatar large">${esc(m.display_name.slice(0,1))}</span><div><h3>${esc(m.display_name)}</h3><span class="small muted">${esc(m.department)} · ${esc(m.title)}</span></div></div>${badge(grants.length ? "approved" : "closed",grants.length ? "已授权" : "未授权")}</div><p>${esc(m.bio)}</p><div class="chip-row">${grants.map(g=>`<span class="chip">${scopeNames[g.scope]}</span>`).join("") || `<span class="small muted">当前没有开放任何资料</span>`}</div><div class="rec-footer"><span class="saved-time">${grants.some(g=>g.expires_at) ? `到期 ${dateText(grants.find(g=>g.expires_at).expires_at)}` : grants.length ? "长期有效，可随时撤销" : "等待你的主动授权"}</span>${textButton("管理授权 →","grant",m.mentor_id)}</div></article>`;
  }).join("")}</div>`;
}

function targetCard(target) {
  return `<article class="card rec-card"><div class="rec-top"><span class="kind-icon ${target.target_kind}">${icon(target.target_kind)}</span>${badge(target.status)}</div><h3>${esc(target.headline)}</h3><p>${esc(target.summary)}</p><div class="chip-row">${target.requirements.map(r=>`<span class="chip">${esc(r.tag_name)} ≥${r.required_level}级</span>`).join("")}</div><p class="saved-time">${esc(target.publisher_name)} · ${target.deadline ? `截止 ${dateText(target.deadline)}` : "长期招募"}</p><div class="feedback-stat"><span>浏览 <b>${target.clicks}</b> 次</span><span>感兴趣 <b>${target.interested}</b> 人</span></div><div class="rec-footer"><span class="type-label">${kindNames[target.target_kind]}</span><div class="actions">${textButton("编辑","target-edit",target.target_id)}${target.status !== "closed" ? textButton("关闭","target-close",target.target_id) : ""}</div></div></article>`;
}

function targetsPage() {
  return heading(S.user.role === "mentor" ? "我的机会" : "机会管理","用清晰的能力要求，连接适合的学生。",button("新建科研课题","project-add","","soft")+button("＋ 发布机会","target-add"))+`<div class="banner">草稿不参与推荐；已发布且未过截止时间的机会参与评分。关闭或修改机会后，历史推荐仍保留原来的评分依据。</div><div class="rec-grid">${S.data.targets.map(targetCard).join("") || empty("还没有发布机会，可先建立课题，再配置招募要求。")}</div>`;
}

function mentorOverview() {
  const d=S.data, published=d.targets.filter(t=>t.status === "published");
  return heading("工作概览",`${d.profile.department} · ${d.profile.title}`)+`<div class="card hero"><div><span class="eyebrow">CONNECT WITH POTENTIAL</span><h1>${esc(S.user.display_name)}，<br>让合适的机会遇见合适的人。</h1><p>维护你的招募方向，查看学生主动开放的材料。</p>${button("维护我的招募机会 →","go-targets")}</div><span class="hero-glyph">✧</span></div><div class="metrics">${metric("已发布机会",published.length,"个","recommendations")}${metric("授权学生",d.students.length,"位","grants")}${metric("机会浏览",d.targets.reduce((sum,t)=>sum+Number(t.clicks),0),"次","mentor")}</div><section class="card"><div class="section-head"><div><h3>学生主动开放的资料</h3><p>每份资料按当前有效的授权范围展示。</p></div>${navButton("查看全部 →","students")}</div>${studentsTable(d.students)}</section><section class="section-space"><div class="section-head"><h3>我的招募方向</h3>${navButton("管理机会 →","targets")}</div><div class="rec-grid">${d.targets.slice(0,3).map(targetCard).join("") || empty("还没有机会，发布第一条招募吧。")}</div></section>`;
}

function studentsTable(students) {
  return table(["学生","已开放范围","操作"], students.map(s=>`<tr><td><strong>${esc(s.display_name || `授权学生 #${s.student_id}`)}</strong><small>${s.display_name ? "已开放画像摘要" : "姓名未开放"}</small></td><td><div class="chip-row" style="margin:0">${s.scopes.map(scope=>`<span class="chip">${scopeNames[scope]}</span>`).join("")}</div></td><td>${textButton("查看授权资料 →","student-detail",s.student_id)}</td></tr>`).join(""));
}

function studentsPage() {
  return heading("授权学生","学生撤销或到期后，相关资料将即时停止开放。")+studentsTable(S.data.students);
}

function mentorProfilePage() {
  const p=S.data.profile;
  return heading("导师资料","让学生了解你的研究方向和参与方式。")+`<section class="card inline-profile"><form id="mentor-profile-form">${field("院系或单位","department",p.department,"text","required")}${field("职称","title",p.title,"text","required")}${area("研究方向介绍","bio",p.bio,"required")}<button class="button primary" type="submit">保存资料</button></form></section>`;
}

function adminOverview() {
  const d=S.data, pending=d.reviews.filter(t=>t.review_status === "pending");
  return heading("管理概览","从可信材料，到可追溯的推荐。",button("处理待审材料 →","go-reviews"))+`<div class="metrics">${metric("待审能力材料",d.counts.pending,"项","reviews")}${metric("学生 / 导师",`${d.counts.students} / ${d.counts.mentors}`,"位","accounts")}${metric("已生成推荐",d.counts.runs,"批","recommendations")}</div><div class="grid-2"><section class="card"><div class="section-head"><div><h3>待审核的能力申报</h3><p>核对证据来源、等级与具体成果。</p></div>${navButton("审核队列 →","reviews")}</div>${table(["学生 / 能力","申报等级","证据","操作"],pending.slice(0,5).map(t=>`<tr><td><strong>${esc(t.student_name)}</strong><small>${esc(t.tag_name)}</small></td><td>${level(t.level)} ${t.level}</td><td>${t.evidence.length} 份</td><td>${textButton("查看审核","review-detail",t.student_tag_id)}</td></tr>`).join(""))}</section><section class="card"><div class="section-head"><div><h3>推荐运行情况</h3><p>以明确的策略版本，保留每次计算的依据。</p></div></div>${d.policies.filter(p=>p.is_active).map(p=>`<div class="next-step"><span class="eyebrow">ACTIVE POLICY / ${esc(p.version_code)}</span><h3>${esc(p.policy_name)}</h3><p>能力 ${Math.round(p.ability_weight*100)}% ＋ 兴趣 ${Math.round(p.interest_weight*100)}%</p>${navButton("查看策略与反馈 →","policies")}</div>`).join("")}<div class="mini-stats"><div><strong>${d.targets.length}</strong><small>推荐对象</small></div><div><strong>${d.catalog.tags.length}</strong><small>能力标签</small></div><div><strong>${d.counts.clicks}</strong><small>浏览事件</small></div></div></section></div>`;
}

function evidenceHTML(e) {
  const details = Object.entries(e.source_data || {}).map(([key,value])=>`${{grade:"成绩",term:"学期",award:"成果",member_role:"角色",contribution:"贡献"}[key] || key}：${value}`).join(" · ");
  return `<div class="review-evidence"><strong>${esc(e.source_title)}</strong>${details ? `<p>${esc(details)}</p>` : ""}<p>${esc(e.description)}</p></div>`;
}

function reviewCard(tag) {
  return `<article class="card review-card"><div class="section-head"><div><h3>${esc(tag.tag_name)} <span class="small muted">${tag.level}/5 级</span></h3><p>${esc(tag.student_name)} · ${esc(tag.category_name)}</p></div>${badge(tag.review_status)}</div>${tag.evidence.map(evidenceHTML).join("")}${tag.reviews[0] ? `<p class="review-opinion">最近审核：${esc(tag.reviews[0].reviewer_name)} · ${esc(tag.reviews[0].comment)}</p>` : ""}<div class="rec-footer"><span class="saved-time">${dateText(tag.submitted_at)}</span>${textButton(tag.review_status === "pending" ? "核对并审核 →" : "查看审核记录 →","review-detail",tag.student_tag_id)}</div></article>`;
}

function reviewsPage() {
  const items=S.data.reviews.filter(t=>S.reviewStatus === "all" || t.review_status === S.reviewStatus);
  return heading("材料审核","审核意见将保留记录；通过的能力才进入画像。")+`<div class="toolbar"><div class="tabs">${[["pending","待审核"],["approved","已通过"],["rejected","已驳回"],["all","全部材料"]].map(([key,name])=>`<button class="tab-button ${key === S.reviewStatus ? "active" : ""}" data-action="review-tab" data-id="${key}">${name} ${S.data.reviews.filter(t=>key === "all" || t.review_status === key).length}</button>`).join("")}</div></div><div class="review-grid">${items.map(reviewCard).join("") || empty("这个状态下没有材料")}</div>`;
}

function catalogPage() {
  const c=S.data.catalog;
  return heading("标签与目录","四类标签共同描述能力，课程和项目承载具体经历。")+`<section class="catalog-block"><div class="catalog-title"><h3>能力标签</h3>${button("＋ 新增标签","catalog-tag-add","","soft small")}</div>${table(["标签","分类","等级说明","操作"],c.tags.map(t=>`<tr><td><strong>${esc(t.tag_name)}</strong><small>${esc(t.tag_code)}</small></td><td>${esc(t.category_name)}</td><td>${esc(t.description)}</td><td>${textButton("编辑","catalog-tag-edit",t.tag_id)}</td></tr>`).join(""))}</section><section class="catalog-block"><div class="catalog-title"><h3>课程目录</h3>${button("＋ 新增课程","catalog-course-add","","soft small")}</div>${table(["课程","代码","学分","操作"],c.courses.map(i=>`<tr><td>${esc(i.course_name)}</td><td>${esc(i.course_code)}</td><td>${i.credits}</td><td>${textButton("编辑","catalog-course-edit",i.course_id)}</td></tr>`).join(""))}</section><section class="catalog-block"><div class="catalog-title"><h3>竞赛目录</h3>${button("＋ 新增竞赛","catalog-competition-add","","soft small")}</div>${table(["竞赛 / 赛季","级别","组织方","操作"],c.competitions.map(i=>`<tr><td><strong>${esc(i.competition_name)}</strong><small>${esc(i.season)}</small></td><td>${esc(i.competition_level)}</td><td>${esc(i.organizer)}</td><td>${textButton("编辑","catalog-competition-edit",i.competition_id)}</td></tr>`).join(""))}</section><section class="catalog-block"><div class="catalog-title"><h3>科研课题目录</h3>${button("＋ 新建课题","project-add","","soft small")}</div>${table(["课题 / 方向","导师","状态","操作"],c.projects.map(i=>`<tr><td><strong>${esc(i.project_title)}</strong><small>${esc(i.research_direction)}</small></td><td>${esc(i.mentor_name || "待指定")}</td><td>${{planned:"计划中",ongoing:"进行中",completed:"已完成"}[i.status]}</td><td>${textButton("编辑","project-edit",i.project_id)}</td></tr>`).join(""))}</section>`;
}

function policiesPage() {
  const d=S.data, p=d.policies.find(p=>p.is_active);
  return heading("推荐策略","明确权重，观察反馈，用版本保留每次调整。",button("＋ 新建并启用版本","policy-add"))+`<section class="policy-panel"><div class="section-head"><div><span class="eyebrow">ACTIVE SCORING POLICY</span><h2>${esc(p.policy_name)}</h2><p>${esc(p.version_code)} · ${dateText(p.created_at)}</p></div>${badge("approved","当前启用")}</div><div class="policy-weights"><span style="width:${p.ability_weight*100}%">能力匹配 ${Math.round(p.ability_weight*100)}%</span><span style="width:${p.interest_weight*100}%">兴趣 ${Math.round(p.interest_weight*100)}%</span></div><p class="small muted">能力按要求的重要性加权，已达到要求的部分按满额计算。反馈用于观察，不会自动改变权重。</p></section><section class="catalog-block"><div class="catalog-title"><h3>机会反馈概览</h3><span class="small muted">浏览为事件次数；态度按每位学生对同一机会的最近一次反馈统计。</span></div>${table(["推荐对象","浏览次数","感兴趣人数","不感兴趣人数"],d.targets.map(t=>`<tr><td>${esc(t.headline)}</td><td>${t.clicks}</td><td>${t.interested}</td><td>${t.not_interested}</td></tr>`).join(""))}</section><section><div class="catalog-title"><h3>策略版本</h3></div>${table(["版本","名称","能力 / 兴趣","状态"],d.policies.map(i=>`<tr><td>${esc(i.version_code)}</td><td>${esc(i.policy_name)}</td><td>${Math.round(i.ability_weight*100)}% / ${Math.round(i.interest_weight*100)}%</td><td>${badge(i.is_active ? "approved" : "closed",i.is_active ? "当前启用" : "历史保留")}</td></tr>`).join(""))}</section>`;
}

function accountsPage() {
  return heading("账户管理","为学生和导师建立账户与相应的业务档案。",button("＋ 新增账户","account-add"))+table(["姓名 / 登录名","角色","学号或教师编号","状态","操作"],S.data.accounts.map(a=>`<tr><td><strong>${esc(a.display_name)}</strong><small>${esc(a.login_name)}</small></td><td>${{student:"学生",mentor:"导师",admin:"管理员"}[a.role]}</td><td>${esc(a.student_no || a.staff_no || "—")}</td><td>${badge(a.status)}</td><td>${a.role === "admin" ? "—" : textButton(a.status === "active" ? "停用" : "启用","account-status",a.account_id)}</td></tr>`).join(""));
}

function openModal(title, content, footer = "", wide = false) {
  const modal=$("#modal");
  modal.className=`modal${wide ? " wide" : ""}`;
  modal.innerHTML=`<div class="modal-header"><h2>${esc(title)}</h2><button class="close-button" data-action="modal-close" aria-label="关闭">×</button></div><div class="modal-body">${content}</div>${footer ? `<div class="modal-footer">${footer}</div>` : ""}`;
  if (!modal.open) modal.showModal();
}

function openForm(title, content, submit, wide = false, label = "保存") {
  openModal(title,`<form id="modal-form"><div class="form-grid">${content}</div><p id="form-error" class="form-error" role="alert"></p></form>`,`<button class="button soft" data-action="modal-close">取消</button><button class="button primary" type="submit" form="modal-form">${label}</button>`,wide);
  $("#modal-form").addEventListener("submit",async event=>{
    event.preventDefault();
    const submitButton=$('[type="submit"][form="modal-form"]');
    submitButton.disabled=true;
    try {
      await submit(formData(event.target),event.target);
      await refresh();
      $("#modal").close();
      toast("已保存");
    } catch(error) { $("#form-error").textContent=error.message; }
    finally { submitButton.disabled=false; }
  });
}

function recordForm(id) {
  const kind=S.recordKind, old=S.data.records[kind].find(r=>r[`${kind}_record_id`]===Number(id)) || {};
  let content;
  if (kind === "course") content=select("课程","course_id",S.data.catalog.courses.map(c=>[c.course_id,c.course_name]),old.course_id)+field("修读学期","term",old.term || "2026秋","text","required")+field("成绩（0—100）","grade",old.grade ?? "","number",'required min="0" max="100" step="0.01"');
  if (kind === "competition") content=select("竞赛","competition_id",S.data.catalog.competitions.map(c=>[c.competition_id,`${c.competition_name} · ${c.season}`]),old.competition_id)+field("参与角色","member_role",old.member_role,"text","required")+field("成果或奖项","award",old.award,"text","required")+field("参与日期","participated_on",dateInput(old.participated_on),"date","required");
  if (kind === "research") content=select("科研课题","project_id",S.data.catalog.projects.map(c=>[c.project_id,c.project_title]),old.project_id)+field("参与角色","member_role",old.member_role,"text","required")+field("加入日期","joined_on",dateInput(old.joined_on),"date","required")+field("结束日期（可留空）","left_on",dateInput(old.left_on),"date")+area("具体贡献","contribution",old.contribution,"required");
  openForm(`${id ? "编辑" : "添加"}${recordNames[kind]}`,content+`<p class="hint span-2">${id ? "修改被引用的经历后，相关能力标签将回到待审核状态。" : "保存后可在能力申报中引用这份经历。"}</p>`,data=>api(`/student/records/${kind}${id ? `/${id}` : ""}`,id ? "PUT" : "POST",data));
}

function sourceOptions(kind, value) {
  if (kind === "self") return `<input name="source_id" type="hidden" value=""><p class="hint">请说明可核对的成果、方法与自己的贡献。</p>`;
  return `<select name="source_id" required>${options(S.data.records[kind].map(r=>[r[`${kind}_record_id`],r.course_name || r.competition_name || r.project_title]),value)}</select>`;
}

function evidenceRow(item = {}) {
  const kind=item.evidence_kind || "self", source=item.course_record_id || item.competition_record_id || item.research_record_id;
  return `<div class="evidence-row"><div class="section-head"><span class="small muted">一份可核对的材料</span>${textButton("移除","row-remove")}</div><div class="form-grid">${select("材料类型","evidence_kind",[["self","自主提交"],...Object.entries(recordNames)],kind)}<label class="evidence-source">引用自己的经历${sourceOptions(kind,source)}</label>${area("材料说明","description",item.description || "","required")}</div></div>`;
}

function tagForm(id) {
  const old=S.data.tags.find(t=>t.tag_id===Number(id));
  openForm(old ? "补充能力材料" : "申报能力",select("能力标签","tag_id",S.data.catalog.tags.map(t=>[t.tag_id,`${t.tag_name} · ${t.category_name}`]),id)+select("申报等级","level",[1,2,3,4,5].map(i=>[i,`${i} 级`]),old?.level || 1)+`<p id="tag-description" class="hint span-2">${esc(tagById(id || S.data.catalog.tags[0]?.tag_id)?.description)}</p><div class="span-2 form-section"><div class="section-head"><h4>支撑证据</h4>${textButton("＋ 添加材料","evidence-add")}</div><div id="evidence-rows">${(old?.evidence.length ? old.evidence : [{}]).map(evidenceRow).join("")}</div><p class="hint">提交后需重新审核，原审核意见保留在历史记录中。</p></div>`,(data,form)=>api(`/student/tags/${data.tag_id}`,"PUT",{level:Number(data.level),evidence: $$(".evidence-row",form).map(row=>({kind:$('[name="evidence_kind"]',row).value,source_id:$('[name="source_id"]',row)?.value,description:$('[name="description"]',row).value}))}),true,"提交审核");
  if (old) $('[name="tag_id"]',$("#modal")).disabled=true;
  // A disabled select isn't included in FormData, so retain the original tag id.
  if (old) $("#modal-form").insertAdjacentHTML("beforeend",`<input type="hidden" name="tag_id" value="${old.tag_id}">`);
}

function interestsForm() {
  const saved=Object.fromEntries(S.data.portrait.interests.map(t=>[t.tag_id,t.priority]));
  openForm("调整兴趣方向",`<div class="span-2"><p class="banner">0 为不选择，1—5 为兴趣优先级。兴趣反映你的意愿，不作为已审核能力。</p><div class="interest-list">${S.data.catalog.tags.map(t=>`<div class="interest-row"><label>${esc(t.tag_name)}<span class="slider-value">${saved[t.tag_id] || 0}</span></label><input type="range" name="interest-${t.tag_id}" min="0" max="5" value="${saved[t.tag_id] || 0}" data-interest="${t.tag_id}"></div>`).join("")}</div></div>`,(data,form)=>api("/student/interests","PUT",{interests:$$('[data-interest]',form).filter(i=>Number(i.value)>0).map(i=>({tag_id:Number(i.dataset.interest),priority:Number(i.value)}))}),true);
}

function recDetail(id) {
  const item=currentRecommendations().items.find(i=>i.item_id===Number(id)) || S.data.recommendations.items.find(i=>i.item_id===Number(id));
  if (!item) return;
  const e=item.explanation_data;
  openModal(e.headline,`<div class="detail-score"><div><small>总匹配分</small><strong>${num(item.total_score)}</strong></div><div><small>能力匹配 · ${Math.round(e.ability_weight*100)}%</small><strong>${num(item.ability_score)}</strong></div><div><small>兴趣匹配 · ${Math.round(e.interest_weight*100)}%</small><strong>${num(item.interest_score)}</strong></div></div><p class="banner">分数反映与标签要求的匹配情况。策略 ${esc(e.policy_version)} · 第 ${item.rank_no} 名</p>${e.requirements.map(r=>`<details class="match-row"><summary><span><strong>${esc(r.tag_name)}</strong> <span class="muted">${r.student_level} / ${r.required_level} 级</span></span><span class="${r.gap ? "gap" : "met"}">${r.gap ? `还差 ${r.gap} 级` : "已满足"} · 重要性 ${r.importance} ▾</span></summary><p class="hint">兴趣优先级 ${r.interest_priority}/5；能力比例按 ${r.student_level}/${r.required_level} 计，最高为 1。</p><ul>${r.evidence.length ? r.evidence.map(v=>`<li>${esc(v.description)}</li>`).join("") : "<li>生成推荐时，没有这项已审核能力的证据。</li>"}</ul></details>`).join("")}<p class="hint">${item.target_status === "published" ? esc(item.summary) : "这条机会当前已关闭或转为草稿；以上是生成推荐时的评分记录。"}</p><div class="form-section"><label>反馈原因（可选）<input id="feedback-reason" placeholder="例如：方向符合兴趣，但希望先补充统计能力"></label></div>`,`${textButton("试算如何补齐 →","plan-from-rec",item.target_id)}${button(item.attitude === "not_interested" ? "已不感兴趣" : "不感兴趣","feedback-no",id,"soft small")}${button(item.attitude === "interested" ? "已感兴趣" : "感兴趣","feedback-yes",id,"primary small")}`,true);
  api("/student/feedback","POST",{item_id:item.item_id,action:"click"}).catch(error=>toast(error.message,true));
}

function grantForm(id) {
  const mentor=S.data.catalog.mentors.find(m=>m.mentor_id===Number(id));
  const current=S.data.grants.filter(g=>g.mentor_id===Number(id) && activeGrant(g));
  const expires=current.find(g=>g.expires_at)?.expires_at;
  const datetimeLocal=value=>value ? new Date(new Date(value).getTime()-new Date(value).getTimezoneOffset()*60000).toISOString().slice(0,16) : "";
  openForm(`向${mentor.display_name}开放资料`,`<div class="span-2">${Object.entries(scopeNames).map(([key,name])=>`<label class="checkbox-row"><input type="checkbox" name="scope" value="${key}" ${current.some(g=>g.scope===key) ? "checked" : ""}><span>${name}<small>${key === "profile" ? "基本信息、审核后的能力与兴趣，不含证据详情" : `开放自己的${name}详情`}</small></span></label>`).join("")}</div><div class="span-2">${field("到期时间（留空为长期有效）","expires_at",datetimeLocal(expires),"datetime-local")}<p class="hint">取消全部勾选并保存，即撤销向这位导师开放的所有范围。</p></div>`,(data,form)=>api(`/student/grants/${id}`,"PUT",{scopes:new FormData(form).getAll("scope"),expires_at:data.expires_at || null}));
}

function targetSources(kind) {
  const c=S.data.catalog, mine=S.user.role === "mentor";
  if (kind === "mentor") return c.mentors.filter(m=>!mine || m.account_id===S.user.account_id).map(m=>[m.mentor_id,m.display_name]);
  if (kind === "project") return c.projects.filter(p=>!mine || p.mentor_id===S.data.profile.mentor_id).map(p=>[p.project_id,p.project_title]);
  return c.competitions.map(c=>[c.competition_id,`${c.competition_name} · ${c.season}`]);
}

function requirementRow(item = {}) {
  return `<div class="requirement-row">${select("能力标签","req_tag",S.data.catalog.tags.map(t=>[t.tag_id,t.tag_name]),item.tag_id)}${select("要求等级","req_level",[1,2,3,4,5].map(i=>[i,`${i} 级`]),item.required_level || 3)}${select("重要性","req_importance",[1,2,3,4,5].map(i=>[i,i]),item.importance || 3)}<button type="button" class="close-button" data-action="row-remove" aria-label="移除标签要求">×</button></div>`;
}

function targetForm(id) {
  const old=S.data.targets.find(t=>t.target_id===Number(id)) || {}, kind=old.target_kind || "project";
  const localDeadline=old.deadline ? new Date(new Date(old.deadline).getTime()-new Date(old.deadline).getTimezoneOffset()*60000).toISOString().slice(0,16) : "";
  openForm(id ? "编辑推荐机会" : "发布推荐机会",select("机会类型","target_kind",Object.entries(kindNames),kind)+select("关联对象","source_id",targetSources(kind),old.mentor_id || old.project_id || old.competition_id)+field("机会标题","headline",old.headline,"text","required")+select("状态","status",[["draft","草稿"],["published","发布"],["closed","关闭"]],old.status || "draft")+area("机会简介与参与方式","summary",old.summary,"required")+field("截止时间（可留空）","deadline",localDeadline,"datetime-local")+`<div class="span-2 form-section"><div class="section-head"><h4>能力要求</h4>${textButton("＋ 添加要求","requirement-add")}</div><p class="hint">等级和重要性均为 1—5。发布前至少有一项要求，同一标签只配置一次。</p><div id="requirement-rows">${(old.requirements?.length ? old.requirements : [{}]).map(requirementRow).join("")}</div></div>`,(data,form)=>api(`/targets${id ? `/${id}` : ""}`,id ? "PUT" : "POST",{...data,requirements: $$(".requirement-row",form).map(row=>({tag_id:Number($('[name="req_tag"]',row).value),required_level:Number($('[name="req_level"]',row).value),importance:Number($('[name="req_importance"]',row).value)}))}),true);
}

function projectForm(id) {
  const p=S.data.catalog.projects.find(p=>p.project_id===Number(id)) || {};
  openForm(id ? "编辑科研课题" : "建立科研课题",field("课题名称","project_title",p.project_title,"text","required")+field("研究方向","research_direction",p.research_direction,"text","required")+area("课题简介","summary",p.summary,"required")+select("项目状态","status",[["planned","计划中"],["ongoing","进行中"],["completed","已完成"]],p.status || "planned")+(S.user.role === "admin" ? select("指导导师","mentor_id",[["","待指定"],...S.data.catalog.mentors.map(m=>[m.mentor_id,m.display_name])],p.mentor_id) : "")+field("开始日期","starts_on",dateInput(p.starts_on),"date","required")+field("结束日期（可留空）","ends_on",dateInput(p.ends_on),"date"),data=>api(`/projects${id ? `/${id}` : ""}`,id ? "PUT" : "POST",data));
}

async function studentDetail(id) {
  const result=await api(`/mentor/students/${id}`), p=result.profile;
  openModal(p ? `${p.display_name}的授权资料` : `授权学生 #${id}`,`<div class="scope-title">当前开放：${result.scopes.map(scope=>scopeNames[scope]).join("、")}</div>${p ? `<div class="profile-summary"><span class="avatar large">${esc(p.display_name.slice(-2))}</span><div><h2>${esc(p.display_name)}</h2><p class="small muted">${esc(p.major)} · ${p.cohort} 级 · ${esc(p.student_no)}</p></div></div><p class="small muted">${esc(p.bio)}</p>${radar(p)}<div class="chip-row">${p.approved_tags.map(t=>`<span class="chip">${esc(t.tag_name)} ${t.level}/5</span>`).join("")}</div><p class="hint">兴趣：${p.interests.map(t=>`${esc(t.tag_name)} ${t.priority}/5`).join("、") || "尚未设置"}</p>` : ""}${Object.entries(result.records).map(([kind,items])=>`<section class="section-space"><h3>${recordNames[kind]}</h3><br>${recordsTable(kind,items)}</section>`).join("")}`,button("关闭资料","modal-close","","soft"),true);
}

function reviewDetail(id) {
  const t=S.data.reviews.find(t=>t.student_tag_id===Number(id));
  const summary=`<div class="span-2"><div class="section-head"><div><h3>${esc(t.student_name)} · ${esc(t.tag_name)}</h3><p class="small muted">申报 ${t.level}/5 级 · ${esc(t.category_name)}</p></div>${badge(t.review_status)}</div><p class="banner">${esc(tagById(t.tag_id).description)}</p>${t.evidence.map(evidenceHTML).join("")}${t.reviews.length ? `<details class="section-space"><summary class="small muted">既有审核记录（${t.reviews.length}）</summary>${t.reviews.map(r=>`<p class="review-opinion">${dateText(r.reviewed_at)} · ${esc(r.reviewer_name)} · ${esc(statusNames[r.decision])}<br>${esc(r.comment)}</p>`).join("")}</details>` : ""}</div>`;
  if (t.review_status !== "pending") { openModal("能力材料与审核记录",summary,button("关闭","modal-close","","soft"),true); return; }
  openForm("核对并审核能力材料",summary+select("审核结论","decision",[["approved","通过：能力与证据相符"],["rejected","驳回：请补充或修正材料"]],"approved")+area("审核意见","comment","",'required placeholder="请说明等级判断依据，或需要补充的内容"'),data=>api(`/admin/reviews/${id}`,"POST",data),true,"提交审核结论");
}

function catalogTagForm(id) {
  const t=tagById(id) || {};
  openForm(id ? "编辑能力标签" : "新增能力标签",field("标签名称","tag_name",t.tag_name,"text","required")+field("标签代码","tag_code",t.tag_code,"text","required")+select("所属分类","category_id",S.data.catalog.categories.map(c=>[c.category_id,c.category_name]),t.category_id)+area("能力与等级说明","description",t.description,"required"),data=>api(`/admin/tags${id ? `/${id}` : ""}`,id ? "PUT" : "POST",data));
}

function catalogForm(kind,id) {
  const source=kind === "course" ? S.data.catalog.courses : S.data.catalog.competitions;
  const item=source.find(i=>i[`${kind}_id`]===Number(id)) || {};
  const content=kind === "course" ? field("课程名称","course_name",item.course_name,"text","required")+field("课程代码","course_code",item.course_code,"text","required")+field("学分","credits",item.credits,"number",'required min="0.1" step="0.1"') : field("竞赛名称","competition_name",item.competition_name,"text","required")+field("赛季","season",item.season || "2026","text","required")+field("竞赛级别","competition_level",item.competition_level,"text","required")+field("组织方","organizer",item.organizer,"text","required");
  openForm(`${id ? "编辑" : "新增"}${kind === "course" ? "课程" : "竞赛"}`,content,data=>api(`/admin/catalog/${kind}${id ? `/${id}` : ""}`,id ? "PUT" : "POST",data));
}

function policyForm() {
  const current=S.data.policies.find(p=>p.is_active);
  openForm("新建并启用策略版本",field("版本号","version_code",`v${S.data.policies.length+1}`,"text","required maxlength=32")+field("策略名称","policy_name","能力与兴趣匹配","text","required")+`<div class="span-2"><label>能力权重 <span id="weight-label" class="slider-value">${Math.round(current.ability_weight*100)}%</span><input type="range" name="ability_weight" min="0" max="1" step="0.01" value="${current.ability_weight}"></label><p class="hint" id="interest-weight-label">兴趣权重 ${Math.round(current.interest_weight*100)}%，两者之和为 100%。</p><p class="banner section-space">新版本将用于下一次正式推荐和试算。既有推荐保留当时的策略和得分。</p></div>`,data=>api("/admin/policies","POST",data),false,"启用新版本");
}

function accountFields(role) {
  return role === "student" ? field("学号","student_no","","text","required")+field("专业","major","计算机科学与技术","text","required")+field("年级","cohort",2026,"number","required min=2000 max=2100") : field("教师编号","staff_no","","text","required")+field("院系或单位","department","","text","required")+field("职称","title","导师","text","required")+area("研究方向介绍","bio","");
}

function accountForm() {
  openForm("建立学生或导师账户",select("角色","role",[["student","学生"],["mentor","导师"]],"student")+field("姓名","display_name","","text","required")+field("登录名","login_name","","text","required autocomplete=off")+field("初始密码","password","","password","required minlength=8 autocomplete=new-password")+`<div id="account-fields" class="span-2 form-grid">${accountFields("student")}</div>`,data=>api("/admin/accounts","POST",data));
}

async function handleAction(action,id,node) {
  switch(action) {
    case "logout": await api("/logout","POST"); showLogin(); break;
    case "modal-close": $("#modal").close(); break;
    case "go-recommendations": S.historical=null; navigate("recommendations"); break;
    case "go-targets": navigate("targets"); break;
    case "go-reviews": navigate("reviews"); break;
    case "student-bio": openForm("我的研究兴趣与介绍",area("个人介绍","bio",S.data.portrait.bio),data=>api("/student/profile","PUT",data)); break;
    case "record-tab": S.recordKind=id; render(); break;
    case "record-add": recordForm(); break;
    case "record-edit": recordForm(id); break;
    case "record-delete": openForm("删除这份经历？",`<p class="span-2 muted">已被能力证据引用的经历需先调整证据关联，才能删除。</p>`,()=>api(`/student/records/${S.recordKind}/${id}`,"DELETE"),false,"确认删除"); break;
    case "tag-add": tagForm(); break;
    case "tag-edit": tagForm(id); break;
    case "evidence-add": $("#evidence-rows").insertAdjacentHTML("beforeend",evidenceRow()); break;
    case "row-remove": node.closest(".evidence-row,.requirement-row").remove(); break;
    case "interests": interestsForm(); break;
    case "rec-tab": S.recKind=id; render(); break;
    case "rec-detail": recDetail(id); break;
    case "generate": await api("/student/recommendations","POST"); S.historical=null; S.simulation=null; await refresh(); toast("已保存新画像，并生成正式推荐"); break;
    case "latest-recs": S.historical=null; render(); break;
    case "feedback-yes":
    case "feedback-no": {
      await api("/student/feedback","POST",{item_id:Number(id),action:action === "feedback-yes" ? "interested" : "not_interested",reason:$("#feedback-reason").value});
      if (S.historical) S.historical=await api(`/student/recommendations?run_id=${S.historical.run.run_id}`);
      $("#modal").close(); await refresh(); toast("反馈已记录，感谢分享你的选择"); break;
    }
    case "plan-from-rec": {
      const item=currentRecommendations().items.find(i=>i.target_id===Number(id));
      S.planTarget=Number(id); S.overrides={}; S.simulation=null;
      if (item) for (const r of item.explanation_data.requirements) if (r.gap>0) S.overrides[r.tag_id]=r.required_level;
      $("#modal").close(); navigate("plan"); break;
    }
    case "simulate": {
      const overrides={...S.overrides};
      for (const input of $$("[data-plan-tag]")) overrides[input.dataset.planTag]=Number(input.value);
      S.overrides=overrides; S.simulation=await api("/student/simulate","POST",{overrides}); render(); break;
    }
    case "snapshot": S.snapshot=Number(id); render(); break;
    case "history-recs": S.historical=await api(`/student/recommendations?run_id=${id}`); S.recKind="all"; S.search=""; navigate("recommendations"); break;
    case "grant": grantForm(id); break;
    case "target-add": targetForm(); break;
    case "target-edit": targetForm(id); break;
    case "target-close": openForm("关闭这条机会？",`<p class="span-2 muted">关闭后不再参与新推荐，已有推荐与学生反馈保留。</p>`,()=>api(`/targets/${id}/close`,"POST"),false,"关闭机会"); break;
    case "requirement-add": $("#requirement-rows").insertAdjacentHTML("beforeend",requirementRow()); break;
    case "project-add": projectForm(); break;
    case "project-edit": projectForm(id); break;
    case "student-detail": await studentDetail(id); break;
    case "review-tab": S.reviewStatus=id; render(); break;
    case "review-detail": reviewDetail(id); break;
    case "catalog-tag-add": catalogTagForm(); break;
    case "catalog-tag-edit": catalogTagForm(id); break;
    case "catalog-course-add": catalogForm("course"); break;
    case "catalog-course-edit": catalogForm("course",id); break;
    case "catalog-competition-add": catalogForm("competition"); break;
    case "catalog-competition-edit": catalogForm("competition",id); break;
    case "policy-add": policyForm(); break;
    case "account-add": accountForm(); break;
    case "account-status": {
      const account=S.data.accounts.find(a=>a.account_id===Number(id));
      await api(`/admin/accounts/${id}/status`,"PUT",{status:account.status === "active" ? "disabled" : "active"}); await refresh(); toast("账户状态已更新"); break;
    }
  }
}

document.addEventListener("click",async event=>{
  const node=event.target.closest("[data-action],[data-nav],[data-demo]");
  if (!node || node.disabled) return;
  event.preventDefault();
  if (node.dataset.nav) { navigate(node.dataset.nav); return; }
  node.disabled=true;
  try {
    if (node.dataset.demo) await login(node.dataset.demo,"Compass2026!");
    else await handleAction(node.dataset.action,node.dataset.id,node);
  } catch(error) { toast(error.message,true); }
  finally { node.disabled=false; }
});

document.addEventListener("change",event=>{
  const node=event.target, modal=$("#modal");
  if (node.name === "evidence_kind") $(".evidence-source",node.closest(".evidence-row")).innerHTML=`引用自己的经历${sourceOptions(node.value)}`;
  if (node.name === "target_kind") $('[name="source_id"]',modal).innerHTML=options(targetSources(node.value));
  if (node.name === "tag_id" && S.user?.role === "student") $("#tag-description").textContent=tagById(node.value)?.description || "";
  if (node.name === "plan_target") {S.planTarget=Number(node.value); S.overrides={}; S.simulation=null; render();}
  if (node.name === "role" && $("#account-fields")) $("#account-fields").innerHTML=accountFields(node.value);
});

document.addEventListener("input",event=>{
  const node=event.target;
  if (node.dataset.interest) $(".slider-value",node.closest(".interest-row")).textContent=node.value;
  if (node.dataset.planTag) {
    S.overrides[node.dataset.planTag]=Number(node.value); S.simulation=null;
    $(".slider-value",node.closest(".plan-skill")).textContent=`${node.value} / 5`;
    $(".planner-grid > section:last-child").innerHTML=`<div class="card simulation-empty"><span class="simulation-glyph">✧</span><h3>假设条件已调整</h3><p>点击“查看提升后的机会”，按新的假设重新计算。</p></div>`;
  }
  if (node.name === "ability_weight") {$("#weight-label").textContent=`${Math.round(node.value*100)}%`; $("#interest-weight-label").textContent=`兴趣权重 ${100-Math.round(node.value*100)}%，两者之和为 100%。`;}
  if (node.id === "rec-search") {
    const position=node.selectionStart;
    S.search=node.value; render();
    $("#rec-search").focus(); $("#rec-search").setSelectionRange(position,position);
  }
});

$("#login-form").addEventListener("submit",async event=>{
  event.preventDefault();
  const form=event.target, data=formData(form), submit=$('[type="submit"]',form);
  submit.disabled=true;
  try { await login(data.login_name,data.password); }
  catch(error) { $("#login-error").textContent=error.message; }
  finally {submit.disabled=false;}
});

document.addEventListener("submit",async event=>{
  if (event.target.id !== "mentor-profile-form") return;
  event.preventDefault();
  try {await api("/mentor/profile","PUT",formData(event.target)); await refresh(); toast("导师资料已更新");}
  catch(error) {toast(error.message,true);}
});

(async()=>{
  try { S.user=await api("/me"); await refresh(); }
  catch(error) {if (S.user) toast(error.message,true); showLogin();}
})();
