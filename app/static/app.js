"use strict";

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const num = value => Number(value || 0).toFixed(2);
const dateText = value => value ? new Date(value).toLocaleString("zh-CN", {hour12:false}) : "长期有效";
const dateInput = value => value ? String(value).slice(0, 10) : "";
const S = {user:null, data:null, page:"overview", recordKind:"course", reviewStatus:"pending", recKind:"all", search:"", historical:null, snapshot:null, planTarget:null, overrides:{}, simulation:null, feedbackKind:"all"};
let planRevision=0, planTimer;
let campusRequested=false;

function loadCampus() {
  if (campusRequested) return;
  // 先绘制工作台，独立校园预览仍按原方式加载。
  requestAnimationFrame(()=>requestAnimationFrame(()=>{
    if (campusRequested || !S.user || $("#app-shell").classList.contains("hidden")) return;
    campusRequested=true;
    import("/static/campus3d.js").catch(()=>{
      document.documentElement.classList.add("campus-fallback");
      campusRequested=false;
    });
  }));
}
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
  accounts:'<circle cx="9" cy="7" r="4"/><path d="M2 21v-3a7 7 0 0 1 14 0v3M18 4a4 4 0 0 1 0 7M19 15a6 6 0 0 1 3 6"/>',
  portraits:'<circle cx="8" cy="7" r="3.5"/><path d="M2 21v-1.5a6 6 0 0 1 12 0V21"/><path d="M17 21v-6M20.5 21V9"/>',
  feedback:'<path d="M4 5h16v11H9l-5 4z"/><path d="M8 9h8M8 12h5"/>'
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
  resetPlan(); S.planTarget=null; S.historical=null;
  clearTimeout(toastTimer); $("#toast").classList.add("hidden");
  $("#app-shell").classList.add("hidden");
  $("#login-screen").classList.remove("hidden");
  if ($("#modal").open) $("#modal").close();
}

async function login(loginName, password) {
  $("#login-error").textContent = "";
  const result = await api("/login", "POST", {login_name:loginName, password});
  S.user=result.user; S.page="overview"; S.historical=null; S.snapshot=null;
  S.planTarget=null; S.search=""; S.recKind="all"; resetPlan();
  await refresh();
}

const navigation = {
  student:[["overview","成长概览"],["records","我的经历"],["tags","能力与兴趣"],["recommendations","为我推荐"],["plan","成长路线试算"],["history","画像历史"],["grants","隐私授权"]],
  mentor:[["overview","工作概览"],["targets","我的机会"],["students","授权学生"],["mentor-profile","导师资料"]],
  admin:[["overview","管理概览"],["reviews","材料审核"],["catalog","标签与目录"],["portraits","画像宽表"],["targets","机会管理"],["policies","推荐策略"],["feedback","反馈日志"],["accounts","账户管理"]]
};

async function refresh() {
  S.data = await api(`/${S.user.role}/workspace`);
  $("#login-screen").classList.add("hidden");
  $("#app-shell").classList.remove("hidden");
  $("#role-label").textContent = roleNames[S.user.role];
  $("#user-name").textContent = S.user.display_name;
  $("#user-avatar").textContent = S.user.display_name.slice(-2);
  if (S.page==="plan") await loadPlan();
  else render();
  loadCampus();
}

function navigate(page, source=null) {
  const user=S.user;
  const swap = () => {
    if (!user || S.user!==user) return;
    if (S.page==="plan") resetPlan();
    S.page=page;
    if (page==="plan") loadPlan(source);
    else render();
    window.scrollTo({top:0,behavior:"instant"});
  };
  // 装饰层提供页面切换过渡（旧页淡出 → 新页淡入）；没有装饰层或已关闭动效时立即切换。
  if (typeof window.compassPageTransition === "function") window.compassPageTransition(swap);
  else swap();
}

function render() {
  if (!S.data) return;
  const nav = navigation[S.user.role];
  $("#navigation").innerHTML = nav.map(([key,title])=>`<button class="nav-item ${S.page === key ? "active" : ""}" data-nav="${key}" title="${title}" aria-label="${title}">${icon(key === "students" || key === "mentor-profile" ? "mentor" : key === "targets" ? "recommendations" : key)}<span>${title}</span>${key === "reviews" && S.data.counts?.pending ? `<span class="nav-count">${S.data.counts.pending}</span>` : ""}</button>`).join("");
  $("#breadcrumb").textContent = nav.find(([key])=>key === S.page)?.[1] || "工作台";
  const pages = S.user.role === "student" ? {overview:studentOverview,records:recordsPage,tags:tagsPage,recommendations:recommendationsPage,plan:planPage,history:historyPage,grants:grantsPage} : S.user.role === "mentor" ? {overview:mentorOverview,targets:targetsPage,students:studentsPage,"mentor-profile":mentorProfilePage} : {overview:adminOverview,reviews:reviewsPage,catalog:catalogPage,portraits:portraitsPage,targets:targetsPage,policies:policiesPage,feedback:feedbackPage,accounts:accountsPage};
  $("#content").dataset.page=S.page;
  $("#content").innerHTML = (pages[S.page] || pages.overview)();
  const comparison=$("#run-comparison");
  if (comparison) comparison.addEventListener("toggle",()=>{if(comparison.open) compareRuns(comparison)});
}

// 画像八个维度：前四项是能力（已审核标签的类内平均等级），后四项是投入（证据、经历、兴趣与覆盖度），统一以 5 分封顶。
function radarAxes(profile, snapshot=false) {
  const tags = profile.approved_tags || [];
  const average = (list, pick) => list.length ? list.reduce((sum,item)=>sum+Number(pick(item) || 0),0)/list.length : 0;
  const inCategory = code => average(tags.filter(tag=>tag.category === code), tag=>tag.level);
  const evidenceOf = tag => Array.isArray(tag.evidence) ? tag.evidence.length : Number(tag.evidence_count || 0);
  const records = Number(profile.course_count || 0) + Number(profile.competition_count || 0) + Number(profile.research_count || 0);
  const library = snapshot ? profile.catalog_size : S.data.catalog.tags.length;
  return [
    {key:"course", name:"课程基础", group:"ability", value:inCategory("course")},
    {key:"skill", name:"专业技能", group:"ability", value:inCategory("skill")},
    {key:"competition", name:"竞赛实践", group:"ability", value:inCategory("competition")},
    {key:"research", name:"科研素养", group:"ability", value:inCategory("research")},
    {key:"evidence", name:"证据厚度", group:"input", value:tags.length ? Math.min(5, average(tags, evidenceOf) * 2.5) : 0},
    {key:"records", name:"经历积累", group:"input", value:Math.min(5, records)},
    {key:"interest", name:"兴趣热度", group:"input", value:average(profile.interests || [], item=>item.priority)},
    {key:"breadth", name:"能力广度", group:"input", value:library ? Math.min(5, tags.length / library * 5) : null}
  ];
}

function radar(profile, large = false) {
  const axes = radarAxes(profile,large), count = axes.length, radius = 170;
  // 缺失的历史广度留空，避免其他七个轴在不同版本之间旋转。
  const shapeTag=axes.some(axis=>axis.value==null) ? "polyline" : "polygon";
  const axisLabel=axis=>axis.value==null ? "—" : axis.value.toFixed(1);
  const angle = i => i * 2 * Math.PI / count - Math.PI / 2;
  const at = (i, r) => [Math.cos(angle(i)) * r, Math.sin(angle(i)) * r];
  const ring = r => axes.map((_,i)=>at(i,r).map(v=>v.toFixed(1)).join(",")).join(" ");
  const vertex = (axis,i) => at(i, axis.value / 5 * radius).map(v=>v.toFixed(1));
  const rings = [5,4,3,2,1].map(v=>`<polygon class="radar-ring${v % 2 ? " odd" : ""}" points="${ring(v * radius / 5)}"/>`).join("");
  const spokes = axes.map((_,i)=>{ const [x,y] = at(i, radius); return `<line class="radar-spoke" x1="0" y1="0" x2="${x.toFixed(1)}" y2="${y.toFixed(1)}"/>`; }).join("");
  const shape = axes.map((axis,i)=>axis.value==null ? "" : vertex(axis,i).join(",")).join(" ");
  const dots = axes.map((axis,i)=>{ if (axis.value==null) return ""; const [x,y] = vertex(axis,i); return `<circle class="radar-dot ${axis.group}" cx="${x}" cy="${y}" r="${large ? 4.4 : 3.8}"/>`; }).join("");
  const labels = axes.map((axis,i)=>{
    const [x,y] = at(i, radius + 26), cos = Math.cos(angle(i)), sin = Math.sin(angle(i));
    const anchor = Math.abs(cos) < 0.25 ? "middle" : cos > 0 ? "start" : "end";
    const dy = sin < -0.25 ? -4 : sin > 0.25 ? 13 : 4;
    return `<text class="radar-label ${axis.group}" x="${x.toFixed(1)}" y="${(y + dy).toFixed(1)}" text-anchor="${anchor}">${axis.name}<tspan class="radar-value ${axis.group}" dx="5">${axisLabel(axis)}</tspan></text>`;
  }).join("");
  const note = large ? `<p class="hint radar-note">能力维度取该类已审核标签的平均等级；证据厚度 = 平均每项能力的证据份数 × 2.5；经历积累 = 课程、竞赛与科研记录数；兴趣热度 = 兴趣优先级平均；${profile.catalog_size ? `能力广度按当时的 ${profile.approved_tags.length} / ${profile.catalog_size} 项换算。` : `已审核 ${profile.approved_tags.length} 项。该版未保存标签库大小，能力广度留空。`}画像用于概览，推荐按机会要求逐项计算。</p>` : "";
  return `<svg class="radar${large ? " large" : ""}" viewBox="-300 -225 600 450" role="img" aria-label="${count} 个画像维度的得分，满分五分">${rings}${spokes}<${shapeTag} class="radar-shape" points="${shape}"/>${dots}${labels}</svg><div class="legend"><span><i class="ability"></i>能力维度 · 类内已审核标签平均等级</span><span><i class="input"></i>投入维度 · 证据、经历、兴趣与覆盖度</span></div><ul class="radar-values">${axes.map(axis=>`<li class="${axis.group}"><span>${axis.name}</span><b>${axisLabel(axis)}</b></li>`).join("")}</ul>${note}`;
}

function scoreParts(item) {
  const e = item.explanation_data;
  return {ability: Number(item.ability_score || 0) * Number(e.ability_weight || 0), interest: Number(item.interest_score || 0) * Number(e.interest_weight || 0)};
}

function scoreBar(item) {
  const {ability, interest} = scoreParts(item);
  return `<div class="score-bar" role="img" aria-label="能力贡献 ${num(ability)}，兴趣贡献 ${num(interest)}"><i class="ability" style="width:${num(ability)}%"></i><i class="interest" style="width:${num(interest)}%"></i></div><div class="score-legend"><span>能力贡献 <b>${num(ability)}</b></span><span>兴趣贡献 <b>${num(interest)}</b></span></div>`;
}

function scoreCompose(item) {
  const e = item.explanation_data, {ability, interest} = scoreParts(item);
  return `<div class="compose"><div class="compose-bar" role="img" aria-label="总分由能力与兴趣两部分构成"><i class="ability" style="width:${num(ability)}%"></i><i class="interest" style="width:${num(interest)}%"></i></div><div class="compose-legend"><span><i class="ability"></i>能力贡献 ${num(ability)}（能力分 ${num(item.ability_score)} × ${Math.round(e.ability_weight*100)}%）</span><span><i class="interest"></i>兴趣贡献 ${num(interest)}（兴趣分 ${num(item.interest_score)} × ${Math.round(e.interest_weight*100)}%）</span></div><p class="hint">总分 ${num(item.total_score)} = 能力分 × 能力权重 + 兴趣分 × 兴趣权重。能力分按每项要求的重要性加权，已达标部分按满额计算；兴趣分按你的兴趣优先级加权。</p></div>`;
}

function recCard(item) {
  const e = item.explanation_data, gaps = e.requirements.filter(r=>r.gap>0);
  return `<article class="card rec-card" data-target="${item.target_id}" data-kind="${e.target_kind}"><div class="rec-top"><span class="kind-icon ${e.target_kind}">${icon(e.target_kind)}</span><span class="score">${num(item.total_score)}<small>MATCH SCORE</small></span></div><h3>${esc(e.headline)}</h3><p>${gaps.length ? `还可补齐 · ${gaps.map(r=>esc(r.tag_name)).join("、")}。` : "已审核能力满足全部标签要求，可进一步了解参与方向。"}</p>${scoreBar(item)}<div class="chip-row">${[...e.requirements].sort((a,b)=>Number(b.gap>0)-Number(a.gap>0)).slice(0,3).map(r=>`<span class="chip">${esc(r.tag_name)} ${r.student_level}/${r.required_level}</span>`).join("")}</div><div class="rec-footer"><span class="type-label">${kindNames[e.target_kind]} · 第 ${item.rank_no} 名${item.attitude === "interested" ? " · 已感兴趣" : ""}</span>${textButton("查看推荐依据 →","rec-detail",item.item_id)}</div></article>`;
}

function focusStrip() {
  const {recommendations:rec,portrait:p,tags}=S.data;
  const items=rec.items.filter(i=>i.available);
  const target=planCandidate(items);
  if (!target) {
    const start=p.course_count+p.competition_count+p.research_count===0;
    return `<div class="card quick-links focus-strip"><strong>${start?"先记录一段课程或实践经历":"准备好后，生成一份正式推荐"}</strong>${start?navButton("添加经历 →","records"):button("生成正式推荐","generate","","soft small")}</div>`;
  }
  const e=target.explanation_data, gap=e.requirements.find(r=>r.gap>0);
  const submission=gap && tags.find(t=>t.tag_id===gap.tag_id);
  const next=gap ? `${esc(gap.tag_name)}要求 ${gap.required_level} 级`+
    (submission?.review_status==="pending" ? ` · 已申报 ${submission.level} 级，待审核` :
     submission?.review_status==="approved" && submission.level>=gap.required_level ? " · 已通过，请刷新推荐" :
     gap.student_level ? ` · 当时已审核 ${gap.student_level} 级`:" · 当时未计分") : "本次推荐的能力要求均已满足";
  return `<div class="card quick-links focus-strip">
    <div class="focus-title"><small>画像 V${rec.run.version_no} · ${S.planTarget===target.target_id?"试算目标":gap?"可提升的机会":"推荐机会"} · 第 ${target.rank_no} 名</small>
    <h3>${esc(e.headline)}</h3></div><strong class="focus-score">${num(target.total_score)}</strong>
    <div class="focus-gap">${next}</div>
    <div class="actions">${textButton("查看依据","rec-detail",target.item_id)}
    <button class="quick-link" type="button" data-action="plan-from-rec" data-id="${target.target_id}">试算成长路线 <span>→</span></button></div></div>`;
}

function studentOverview() {
  const d = S.data, p = d.portrait, pending = d.tags.filter(t=>t.review_status === "pending").length;
  return heading("成长概览", `${p.major} · ${p.cohort} 级`,textButton("更新个人介绍","student-bio")) + `<div class="card hero"><div><span class="eyebrow">MAKE YOUR NEXT MOVE</span><h1>${esc(p.display_name)}，让每一份积累<br>成为下一次机会的起点。</h1><p>${esc(p.bio || "从完善经历开始，建立有证据的能力画像。")}</p>${button("探索适合我的机会 →","go-recommendations","","primary")}</div><span class="hero-glyph" aria-hidden="true">✦</span></div>${focusStrip()}<div class="metrics">${metric("已审核能力",p.approved_tags.length,"项","tags")}${metric("已记录经历",Number(p.course_count)+Number(p.competition_count)+Number(p.research_count),"份","records")}${metric("匹配机会",d.recommendations.items.length,"个","recommendations")}</div><div class="grid-2"><section class="card"><div class="section-head"><div><h3>我的能力画像</h3><p>材料审核后，能力进入画像与推荐。</p></div>${navButton("管理能力 →","tags")}</div>${radar(p)}</section><section class="card"><div class="section-head"><div><h3>下一步，从这里开始</h3><p>让成长有方向，让准备有依据。</p></div></div><div class="next-step"><span class="eyebrow">01 / EVIDENCE</span><h4>${pending ? `${pending} 项能力材料等待审核` : "补充一份有说服力的证据"}</h4><p>课程成果、竞赛经历或科研贡献，都能支撑你的能力标签。</p>${navButton("查看材料与审核进度 →","tags")}</div><div class="next-step"><span class="eyebrow">02 / POSSIBILITIES</span><h4>如果补齐能力，会有哪些新机会？</h4><p>调整假设能力等级，比较得分和排名变化，再决定下一步准备。</p>${navButton("试算我的成长路线 →","plan")}</div></section></div><section class="overview-recs"><div class="section-head"><div><h3>值得关注的机会</h3><p>基于你的已审核能力与兴趣方向</p></div>${navButton("查看全部 →","recommendations")}</div><div class="rec-grid">${d.recommendations.items.slice(0,3).map(recCard).join("") || empty("还没有推荐，先完善画像并生成推荐。")}</div></section>`;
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

function planCandidate(items) {
  return items.find(item=>item.target_id === S.planTarget) ||
    items.find(item=>item.explanation_data.requirements.some(r=>r.gap>0)) || items[0];
}

function planItem() {
  return S.planBase?.items.find(item=>item.target_id===S.planTarget);
}

function conditions(item) {
  const e = item.explanation_data;
  return JSON.stringify([e.headline, e.policy_version, e.requirements.map(r=>[r.tag_id,r.required_level,r.importance])]);
}

function resetPlan() {
  planRevision++;
  clearTimeout(planTimer);
  S.planBase=null;
  S.overrides={};
  S.simulation=null;
  S.planNotice="";
}

async function loadPlan(source) {
  resetPlan();
  const revision=planRevision;
  render();
  try {
    const result=await api("/student/simulate","POST",{});
    if (revision!==planRevision) return;
    S.planBase=result;
    const target=source ? result.items.find(i=>i.target_id===source.target_id) : planCandidate(result.items);
    S.planTarget=target?.target_id ?? null;
    if (source && !target) {
      S.planNotice=`“${source.explanation_data.headline}”已关闭、已截止或暂未发布，请重新选择机会。`;
    } else if (source && conditions(source)!==conditions(target)) {
      S.planNotice="目标或策略已更新。请核对当前要求后再试算。";
    } else if (source) {
      for (const r of target.explanation_data.requirements) if (r.gap>0) S.overrides[r.tag_id]=r.required_level;
    }
    render();
    if (target && !S.planNotice && Object.keys(S.overrides).length) await runPlan();
  } catch(error) {
    if (revision!==planRevision) return;
    S.planNotice=error.message;
    render();
  }
}

async function runPlan(scroll=false) {
  clearTimeout(planTimer);
  const revision=++planRevision;
  const target=planItem(), panel=$("#plan-result");
  if (!target || !panel) return;
  panel.setAttribute("aria-busy","true");
  $("#plan-status").textContent="试算中…";
  $("#plan-mobile-score").textContent="试算中…";
  try {
    const trial=await api("/student/simulate","POST",{overrides:S.overrides,basis:S.planBase.basis});
    if (revision!==planRevision) return;
    if (trial.updated) {
      S.planBase=trial;
      S.overrides={};
      S.simulation=null;
      S.planNotice=planItem() ? "画像、策略或机会已更新，已清除旧假设。请按当前要求重新试算。" :
        `“${target.explanation_data.headline}”已关闭、已截止或暂未发布，请重新选择机会。`;
      if (!planItem()) S.planTarget=null;
      render();
      $(".plan-notice").scrollIntoView({block:"nearest"});
      return;
    }
    S.simulation=trial;
    $(".plan-notice")?.remove();
    S.planNotice="";
    const expanded=$(".score-notes",panel)?.open;
    panel.innerHTML=planResult(target);
    if (expanded) $(".score-notes",panel).open=true;
    const next=trial.items.find(i=>i.target_id===target.target_id);
    $("#plan-mobile-score").textContent=scoreSummary(target,next);
    if (scroll && matchMedia("(max-width:800px)").matches) panel.scrollIntoView({block:"start"});
  } catch(error) {
    if (revision===planRevision) {
      S.simulation=null;
      panel.innerHTML=planResult(target);
      $("#plan-status").textContent="试算失败，当前仅显示基准分";
      $("#plan-mobile-score").textContent="试算失败，请重试";
      toast(error.message,true);
    }
  } finally {
    if (revision===planRevision) panel.removeAttribute("aria-busy");
  }
}

function setAssumption(tagId,value,immediate) {
  const target=planItem(), r=target.explanation_data.requirements.find(row=>row.tag_id===tagId);
  const skill=$(`#plan-row-${tagId}`);
  if (value===r.student_level) delete S.overrides[tagId];
  else S.overrides[tagId]=value;
  $(`#plan-${tagId}`).value=value;
  $(".slider-value",skill).textContent=`${value} / 5`;
  for(const b of $$("[data-level]",skill)) b.setAttribute("aria-pressed",String(Number(b.dataset.level)===value));
  $(".plan-hint",skill).textContent=levelHint(r,value);
  clearTimeout(planTimer);
  planRevision++;
  $("#plan-status").textContent="试算中…";
  $("#plan-mobile-score").textContent="试算中…";
  $("#plan-result").setAttribute("aria-busy","true");
  if (immediate) runPlan();
  else planTimer=setTimeout(()=>runPlan(),170);
}

function levelHint(r,value) {
  if (!value) return "0 表示这项能力暂不计分。";
  if (value<r.required_level) return `还差 ${r.required_level-value} 级达标。`;
  if (value===r.required_level) return "刚好达标，这项能力对该机会的贡献已满。";
  return `已超过 ${r.required_level} 级要求，继续提升不会给该机会加分。`;
}

function planControl(r,primary) {
  const value=S.overrides[r.tag_id] ?? r.student_level;
  const submitted=S.planBase.submissions.find(t=>t.tag_id===r.tag_id);
  const state=r.student_level ? `已审核 ${r.student_level} 级` : submitted ? `申报 ${submitted.level} 级${statusNames[submitted.review_status]}，暂未计分` : "暂无已审核记录";
  const choices=primary ? `<div class="level-choices" role="group" aria-label="${esc(r.tag_name)}假设等级">${[0,1,2,3,4,5].map(n=>`<button type="button" data-action="plan-level" data-id="${r.tag_id}" data-level="${n}" aria-label="假设${esc(r.tag_name)} ${n} 级" aria-pressed="${value===n}">${n}</button>`).join("")}</div>` : "";
  return `<div class="plan-skill" id="plan-row-${r.tag_id}">
    <label for="plan-${r.tag_id}">${esc(r.tag_name)}<span class="slider-value">${value} / 5</span></label>
    <p>${esc(state)} · <span>要求 ${r.required_level} 级</span> · <span>重要性 ${r.importance}</span></p>
    ${choices}<input id="plan-${r.tag_id}" type="range" min="0" max="5" value="${value}" data-plan-tag="${r.tag_id}" aria-label="假设${esc(r.tag_name)}等级">
    <p class="plan-hint">${levelHint(r,value)}</p>${primary?`<output id="plan-mobile-score">${scoreSummary(planItem(),planItem())}</output>`:""}</div>`;
}

function scoreSummary(base,trial) {
  return `${num(base.total_score)} → ${num(trial.total_score)} 分 · 第 ${trial.after_rank} 名`;
}

function planResult(target) {
  const trial=S.simulation, projected=trial?.items.find(i=>i.target_id===target.target_id) || target;
  const e=target.explanation_data;
  const changes=trial?.changes || [];
  const other=trial?.items.filter(i=>i.target_id!==target.target_id)
    .sort((a,b)=>Math.abs(b.delta)-Math.abs(a.delta)).slice(0,4) || [];
  const extra=other.length && changes.length ? `<div class="card section-space"><h4>其他机会的变化</h4>${other.map(i=>`<div class="compare-item"><div class="row"><span>${esc(i.explanation_data.headline)}</span><strong>${num(i.before_score)} → ${num(i.total_score)}</strong></div><div class="compare-bars"><i style="width:${i.total_score}%"></i><i class="before" style="width:${i.before_score}%;height:2px"></i></div><p class="hint">排名 ${i.before_rank} → ${i.after_rank}</p></div>`).join("")}</div>` : "";
  return `<div class="card">
    <div class="section-head"><div><span class="eyebrow">YOUR GROWTH SCENARIO</span><h3>${esc(e.headline)}</h3></div>
      <span class="badge amber" id="plan-status">${changes.length?"假设结果":"当前基准"}</span></div>
    <div class="score-comparison"><div><small>当前画像</small><strong>${num(target.total_score)}</strong></div>
      <span class="compare-arrow">→</span><div class="after"><small>假设调整后</small><strong>${num(projected.total_score)}</strong></div></div>
    <div class="improvement"><span>得分变化 ${projected.delta>0?"+":""}${num(projected.delta)}</span><span>机会排名 ${target.before_rank} → ${projected.after_rank}</span></div>
    ${changes.map(c=>`<div class="diff-row"><span>${esc(c.tag_name)}</span><strong>${c.before} → ${c.after} 级</strong></div>`).join("")}
    <details class="score-notes"><summary>查看分数依据</summary>
      <div class="diff-row"><span>能力贡献 · ${num(e.ability_weight*100).replace(".00","")}%</span><strong>${num(scoreParts(target).ability)} → ${num(scoreParts(projected).ability)}</strong></div>
      <div class="diff-row"><span>兴趣贡献 · ${num(e.interest_weight*100).replace(".00","")}%</span><strong>${num(scoreParts(target).interest)} → ${num(scoreParts(projected).interest)}</strong></div>
      <p class="hint">每项能力按达到要求的比例和重要性计分，超过要求后仍按满额计。试算保留当前兴趣。</p>
    </details><p class="hint">策略 ${esc(e.policy_version)} · 在你的 ${S.planBase.items.length} 个有效机会中排序，分数不代表录取概率。</p>
    ${navButton("查看材料与审核进度 →","tags")}</div>${extra}`;
}

function planPage() {
  const top=heading("成长路线试算","先看清提升的价值，再安排自己的准备。",navButton("回到真实能力材料 →","tags"));
  if (!S.planBase) return top+(S.planNotice?empty(S.planNotice)+button("重新加载","plan-retry"):`<div class="banner" role="status">正在核对最新画像、要求和策略…</div>`);
  const notice=S.planNotice ? `<div class="banner plan-notice" role="status">${esc(S.planNotice)}</div>`:"";
  const candidates=S.planBase.items;
  if (!candidates.length) return top+notice+empty("当前没有开放的机会。")+button("重新加载","plan-retry");
  const target=planItem(), skills=target?.explanation_data.requirements || [];
  const primary=skills.find(r=>r.gap>0) || skills[0];
  const rest=skills.filter(r=>r!==primary);
  const choices=candidates.map(i=>[i.target_id,i.explanation_data.headline]);
  if (!target) choices.unshift(["","请选择其他机会"]);
  const picker=select("目标机会","plan_target",choices,S.planTarget || "");
  if (!target) return top+notice+`<div class="card">${picker}</div>`;
  return top+notice+`<div class="banner">假设试算 · 使用当前已审核画像、有效机会与启用策略。调整等级不会提交审核或改动正式推荐。</div>
    <div class="planner-grid"><section class="card planner-side">
    ${picker}<div id="plan-skills">${primary ? planControl(primary,true) : ""}
      ${rest.length?`<details class="other-skills" ${rest.some(r=>r.gap>0)?"open":""}><summary>其他 ${rest.length} 项能力 · ${rest.filter(r=>!r.gap).length} 项已达标</summary>${rest.map(r=>planControl(r,false)).join("")}</details>`:""}
    </div>
    ${button("查看试算结果 →","simulate","","primary full")}
    <div class="row plan-actions">${textButton("按要求补齐","plan-fill")}${textButton("恢复当前画像","plan-reset")}</div>
    </section><section id="plan-result" aria-live="polite">${planResult(target)}</section></div>`;
}

function historyChanges(current,previous,changes,before,after) {
  if (!previous) return "";
  const groups={course:"课程基础",skill:"专业技能",competition:"竞赛实践",research:"科研素养"};
  const counts=Object.entries(groups).map(([code,name])=>{
    const count=tags=>Object.values(tags).filter(t=>t.category===code).length;
    const old=count(before), now=count(after);
    return old!==now?`${name} ${old} → ${now} 项`:"";
  }).filter(Boolean);
  const message=counts.length?`<p class="hint">${counts.join("，")}。各类均值随纳入的标签变化，不能单凭均值判断进退。</p>`:"";
  const rows=changes.map(id=>`<div class="diff-row"><span>${esc(after[id]?.tag_name || before[id].tag_name)}</span><strong>${before[id]?.level || 0} → ${after[id]?.level || 0} 级</strong></div>`).join("");
  const a=current.snapshot_data,b=previous.snapshot_data;
  const different=a.axis_version!==b.axis_version;
  const prevAxes=radarAxes(b,true);
  const axes=radarAxes(a,true).map((axis,i)=>{
    const was=prevAxes[i].value, now=axis.value;
    if (was==null || now==null || different) return "";
    const neutral=axis.key==="breadth" && a.catalog_size!==b.catalog_size || counts.length && axis.group==="ability";
    const trend=neutral?"":now>was?"up":now<was?"down":"";
    return `<div class="axis-row"><span class="${axis.group}">${axis.name}</span><span class="axis-bar"><i style="width:${now*20}%"></i><i class="was" style="width:${was*20}%"></i></span><span class="axis-delta ${trend}">${was.toFixed(1)} → <b>${now.toFixed(1)}</b></span></div>`;
  }).join("");
  const comparison=current.run_id && previous.run_id ?
    `<details class="score-notes" id="run-comparison"><summary>比较两版机会得分与策略</summary><div aria-live="polite"></div></details>`:"";
  const note=different?"两版计算口径不同，仅对照已审核标签和推荐结果。":
    !a.catalog_size || !b.catalog_size?"旧版没有保存标签库大小，能力广度不参与比较。":
    a.catalog_size!==b.catalog_size?`标签库从 ${b.catalog_size} 项变为 ${a.catalog_size} 项，覆盖比例可能变化。`:"";
  return `${rows || '<p class="hint">已审核能力等级没有变化。</p>'}${message}${comparison}
    ${axes?`<div class="axis-list">${axes}</div>`:""}${note?`<p class="hint">${note}</p>`:""}`;
}

async function compareRuns(node) {
  const current=S.data.snapshots.find(s=>s.snapshot_id===S.snapshot);
  const previous=S.data.snapshots.find(s=>s.version_no===current.version_no-1);
  const box=$("div",node);
  if (box.textContent) return;
  box.textContent="正在读取两次正式推荐…";
  try {
    const [old,latest]=await Promise.all([previous,current].map(s=>api(`/student/recommendations?run_id=${s.run_id}`)));
    const map=rec=>new Map(rec.items.map(item=>[item.target_id,item]));
    const a=map(old),b=map(latest),ids=new Set([...b.keys(),...a.keys()]);
    const policies=old.run.version_code===latest.run.version_code ? `共同策略 ${esc(old.run.version_code)}` :
      `策略已变更 · ${esc(old.run.version_code)} → ${esc(latest.run.version_code)}`;
    const rows=Array.from(ids).map(id=>{
      const left=a.get(id),right=b.get(id);
      const hint=!left?"本版新增":!right?"本版未参与":conditions(left)!==conditions(right)?"机会或策略有变化":"";
      return `<div class="diff-row"><span>${esc((right||left).explanation_data.headline)}${hint?`<small> · ${hint}</small>`:""}</span><strong>${left?num(left.total_score):"—"} → ${right?num(right.total_score):"—"}</strong></div>`;
    });
    box.innerHTML=`<p class="hint">V${previous.version_no} → V${current.version_no} · ${policies}</p>${rows.join("") || empty("两版均无匹配机会")}`;
  } catch(error) {
    box.textContent="";
    node.open=false;
    toast(error.message,true);
  }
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
  const comparison=historyChanges(current,previous,changes,before,after);
  return heading("画像历史","能力成长有迹可循，历史推荐也有据可查。")+
    `<div class="version-strip">${snapshots.map(s=>`<button class="timeline-item ${s.snapshot_id === current.snapshot_id ? "active" : ""}" data-action="snapshot" data-id="${s.snapshot_id}"><span class="version">画像版本 V${s.version_no}</span>${s===snapshots[0] ? "<b>最新保存</b>" : ""}<time>${dateText(s.created_at)}</time><p>${s.snapshot_data.approved_tags.length} 项已审核能力 · ${s.snapshot_data.course_count} 门课程</p></button>`).join("")}</div>`+
    `<div class="history-grid"><section class="card history-portrait"><div class="section-head"><div><h3>V${current.version_no} · ${esc(p.display_name)}</h3><p>${dateText(current.created_at)} 保存 · ${esc(p.major)} · ${p.cohort} 级</p></div>${current.run_id ? button("查看当时的推荐","history-recs",current.run_id,"soft small") : ""}</div>${radar(p,true)}<div class="chip-row">${p.approved_tags.map(t=>`<span class="chip">${esc(t.tag_name)} ${t.level}/5</span>`).join("")}</div></section>`+
    `<aside class="history-side"><div class="card"><div class="section-head"><div><h3>画像概览</h3><p>这一版保存下来的经历与兴趣</p></div></div><div class="mini-stats four"><div><strong>${p.approved_tags.length}</strong><small>已审核能力</small></div><div><strong>${p.course_count}</strong><small>课程经历</small></div><div><strong>${p.competition_count}</strong><small>竞赛经历</small></div><div><strong>${p.research_count}</strong><small>科研经历</small></div></div><p class="hint">兴趣方向：${(p.interests || []).map(t=>`${esc(t.tag_name)} ${t.priority}/5`).join("、") || "尚未设置"}</p></div>`+
    `<div class="card"><div class="section-head"><div><h3>${previous ? `相较 V${previous.version_no} 的变化` : "第一个画像版本"}</h3><p>${previous ? "标签变化与推荐依据" : "成长记录的起点"}</p></div></div>${previous ? comparison : `<p class="hint">这是成长记录的起点。后续正式推荐将保存新的版本。</p>`}<details class="section-space"><summary class="small muted">查看当时保存的经历</summary><div class="section-space">${recordsTable("course",p.courses || [])}</div><div class="section-space">${recordsTable("competition",p.competitions || [])}</div><div class="section-space">${recordsTable("research",p.research_records || p.research || [])}</div></details></div></aside></div>`;
}

function grantsPage() {
  return heading("隐私授权","由你决定，向哪位导师开放哪些资料。")+`<div class="banner">画像摘要包含基本信息、审核后的能力和兴趣；证据材料详情需另行开放对应经历范围。授权可随时撤销，也可设置到期时间。</div><div class="grant-grid">${S.data.catalog.mentors.map(m=>{
    const grants=S.data.grants.filter(g=>g.mentor_id===m.mentor_id && activeGrant(g));
    return `<article class="card grant-card"><div class="section-head"><div class="profile-summary"><span class="avatar large">${esc(m.display_name.slice(0,1))}</span><div><h3>${esc(m.display_name)}</h3><span class="small muted">${esc(m.department)} · ${esc(m.title)}</span></div></div>${badge(grants.length ? "approved" : "closed",grants.length ? "已授权" : "未授权")}</div><p>${esc(m.bio)}</p><div class="chip-row">${grants.map(g=>`<span class="chip">${scopeNames[g.scope]}</span>`).join("") || `<span class="small muted">当前没有开放任何资料</span>`}</div><div class="rec-footer"><span class="saved-time">${grants.some(g=>g.expires_at) ? `到期 ${dateText(grants.find(g=>g.expires_at).expires_at)}` : grants.length ? "长期有效，可随时撤销" : "等待你的主动授权"}</span>${textButton("管理授权 →","grant",m.mentor_id)}</div></article>`;
  }).join("")}</div>`;
}

function targetCard(target) {
  return `<article class="card rec-card" data-target="${target.target_id}" data-kind="${target.target_kind}"><div class="rec-top"><span class="kind-icon ${target.target_kind}">${icon(target.target_kind)}</span>${badge(target.status)}</div><h3>${esc(target.headline)}</h3><p>${esc(target.summary)}</p><div class="chip-row">${target.requirements.map(r=>`<span class="chip">${esc(r.tag_name)} ≥${r.required_level}级</span>`).join("")}</div><p class="saved-time">${esc(target.publisher_name)} · ${target.deadline ? `截止 ${dateText(target.deadline)}` : "长期招募"}</p><div class="feedback-stat"><span>浏览 <b>${target.clicks}</b> 次</span><span>感兴趣 <b>${target.interested}</b> 人</span></div><div class="rec-footer"><span class="type-label">${kindNames[target.target_kind]}</span><div class="actions">${textButton("编辑","target-edit",target.target_id)}${target.status !== "closed" ? textButton("关闭","target-close",target.target_id) : ""}</div></div></article>`;
}

function targetsPage() {
  return heading(S.user.role === "mentor" ? "我的机会" : "机会管理","用清晰的能力要求，连接适合的学生。",button("新建科研课题","project-add","","soft")+button("＋ 发布机会","target-add"))+`<div class="banner">草稿不参与推荐；已发布且未过截止时间的机会参与评分。关闭或修改机会后，历史推荐仍保留原来的评分依据。</div><div class="rec-grid">${S.data.targets.map(targetCard).join("") || empty("还没有发布机会，可先建立课题，再配置招募要求。")}</div>`;
}

function mentorOverview() {
  const d=S.data, published=d.targets.filter(t=>t.status === "published");
  return heading("工作概览",`${d.profile.department} · ${d.profile.title}`)+`<div class="card hero"><div><span class="eyebrow">CONNECT WITH POTENTIAL</span><h1>${esc(S.user.display_name)}，<br>让合适的机会遇见合适的人。</h1><p>${d.students.length ? `已获 ${d.students.length} 位学生授权，可按范围查看材料。` : "暂未收到学生授权，可先维护招募方向。"}</p>${button("维护我的招募机会 →","go-targets")}</div><span class="hero-glyph">✧</span></div><div class="metrics">${metric("已发布机会",published.length,"个","recommendations")}${metric("授权学生",d.students.length,"位","grants")}${metric("机会浏览",d.targets.reduce((sum,t)=>sum+Number(t.clicks),0),"次","mentor")}</div><section class="card"><div class="section-head"><div><h3>学生主动开放的资料</h3><p>每份资料按当前有效的授权范围展示。</p></div>${navButton("查看全部 →","students")}</div>${studentsTable(d.students)}</section><section class="section-space"><div class="section-head"><h3>我的招募方向</h3>${navButton("管理机会 →","targets")}</div><div class="rec-grid">${d.targets.slice(0,3).map(targetCard).join("") || empty("还没有机会，发布第一条招募吧。")}</div></section>`;
}

function studentsTable(students) {
  return table(["学生","已开放范围","操作"], students.map(s=>`<tr><td><strong>${esc(s.display_name || `授权学生 #${s.student_id}`)}</strong><small>${s.display_name ? "已开放画像摘要" : "姓名未开放"}</small></td><td><div class="chip-row" style="margin:0">${s.scopes.map(scope=>`<span class="chip">${scopeNames[scope]}${s.expires?.[scope] ? " · "+esc(dateText(s.expires[scope]))+" 到期" : " · 长期"}</span>`).join("")}</div></td><td>${textButton("查看授权资料 →","student-detail",s.student_id)}</td></tr>`).join(""));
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

function portraitsPage() {
  const list = S.data.portraits || [];
  return heading("画像宽表","实时视图汇总每位学生的经历、已审核能力与兴趣，是推荐打分的输入。") +
    `<div class="banner">数据来自视图 <code>v_student_portrait</code>：经历计数、已审核标签与兴趣在查询时聚合，不单独落库；生成正式推荐时会另存一份画像快照。</div>` +
    '<div class="portrait-table">'+table(["学号 / 姓名","专业 · 年级","课程","竞赛","科研","已审核能力","平均等级","兴趣方向","操作"], list.map(p=>{
      const tags = p.approved_tags || [];
      const average = tags.length ? (tags.reduce((sum,t)=>sum+Number(t.level),0)/tags.length).toFixed(1) : "—";
      return `<tr><td><strong>${esc(p.display_name)}</strong><small>${esc(p.student_no)}</small></td><td>${esc(p.major)}<small>${p.cohort} 级</small></td><td>${p.course_count}</td><td>${p.competition_count}</td><td>${p.research_count}</td><td>${tags.length} 项</td><td>${average}</td><td><div class="chip-row" style="margin:0">${(p.interests||[]).map(t=>`<span class="chip">${esc(t.tag_name)} ${t.priority}</span>`).join("") || '<span class="small muted">未设置</span>'}</div></td><td>${textButton("查看画像 →","portrait-detail",p.student_id)}</td></tr>`;
    }).join(""))+"</div>";
}

function portraitDetail(id) {
  const p = (S.data.portraits || []).find(item=>item.student_id === Number(id));
  if (!p) return;
  const tags = p.approved_tags || [];
  openModal(`${p.display_name} 的画像`, `<div class="profile-summary"><span class="avatar large">${esc(p.display_name.slice(-2))}</span><div><h2>${esc(p.display_name)}</h2><p class="small muted">${esc(p.student_no)} · ${esc(p.major)} · ${p.cohort} 级</p></div></div><p class="small muted">${esc(p.bio || "尚未填写个人介绍")}</p>${radar(p)}<div class="chip-row">${tags.map(t=>`<span class="chip">${esc(t.tag_name)} ${t.level}/5 · ${t.evidence_count} 份证据</span>`).join("") || '<span class="small muted">暂无已审核能力</span>'}</div><div class="mini-stats"><div><strong>${p.course_count}</strong><small>课程经历</small></div><div><strong>${p.competition_count}</strong><small>竞赛经历</small></div><div><strong>${p.research_count}</strong><small>科研经历</small></div></div><p class="hint">兴趣方向：${(p.interests||[]).map(t=>`${esc(t.tag_name)} ${t.priority}/5`).join("、") || "尚未设置"}</p>`, button("关闭","modal-close","","soft"), true);
}

function feedbackPage() {
  const log = S.data.feedback || [];
  const tally = {click:0, interested:0, not_interested:0};
  log.forEach(item=>{ if (tally[item.action] !== undefined) tally[item.action]++; });
  const items = S.feedbackKind === "all" ? log : log.filter(item=>item.action === S.feedbackKind);
  const names = {click:"浏览", interested:"感兴趣", not_interested:"不感兴趣"};
  return heading("反馈日志",`下方统计最近 ${log.length} 条反馈事件，最多 60 条。同一人可以多次浏览。`) +
    `<div class="metrics">${metric("浏览事件",tally.click,"次","recommendations")}${metric("感兴趣",tally.interested,"次","tags")}${metric("不感兴趣",tally.not_interested,"次","reviews")}</div>` +
    `<div class="toolbar"><div class="tabs">${[["all","全部记录"],["click","浏览"],["interested","感兴趣"],["not_interested","不感兴趣"]].map(([key,name])=>`<button class="tab-button ${S.feedbackKind === key ? "active" : ""}" data-action="feedback-tab" data-id="${key}">${name}</button>`).join("")}</div><span class="small muted">展示最近 ${log.length} 条反馈</span></div>` +
    table(["时间","学生","机会","动作","说明"], items.map(item=>`<tr><td>${dateText(item.occurred_at)}</td><td>${esc(item.student_name)}</td><td><strong>${esc(item.headline)}</strong><small>${kindNames[item.target_kind] || item.target_kind}</small></td><td>${badge(item.action === "interested" ? "approved" : item.action === "not_interested" ? "rejected" : "gray", names[item.action] || item.action)}</td><td>${esc(item.reason || "—")}</td></tr>`).join(""));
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
  openModal(e.headline,`<div class="detail-score"><div><small>总匹配分</small><strong>${num(item.total_score)}</strong></div><div><small>能力匹配 · ${Math.round(e.ability_weight*100)}%</small><strong>${num(item.ability_score)}</strong></div><div><small>兴趣匹配 · ${Math.round(e.interest_weight*100)}%</small><strong>${num(item.interest_score)}</strong></div></div>${scoreCompose(item)}<p class="banner">分数反映与标签要求的匹配情况。策略 ${esc(e.policy_version)} · 第 ${item.rank_no} 名</p>${e.requirements.map(r=>`<details class="match-row"><summary><span><strong>${esc(r.tag_name)}</strong> <span class="muted">${r.student_level} / ${r.required_level} 级</span></span><span class="${r.gap ? "gap" : "met"}">${r.gap ? `还差 ${r.gap} 级` : "已满足"} · 重要性 ${r.importance} ▾</span></summary><p class="hint">兴趣优先级 ${r.interest_priority}/5；能力比例按 ${r.student_level}/${r.required_level} 计，最高为 1。</p><ul>${r.evidence.length ? r.evidence.map(v=>`<li>${esc(v.description)}</li>`).join("") : "<li>生成推荐时，没有这项已审核能力的证据。</li>"}</ul></details>`).join("")}<p class="hint">${e.summary ? esc(e.summary) : "当前简介（旧版未保存） · "+esc(item.summary)}${item.available ? "" : " · 当前已关闭、截止或暂停发布，保留历史评分。"}</p><div class="form-section"><label>反馈原因（可选）<input id="feedback-reason" placeholder="例如：方向符合兴趣，但希望先补充统计能力"></label></div>`,`${textButton("按当前要求试算 →","plan-from-rec",item.target_id)}${button(item.attitude === "not_interested" ? "已不感兴趣" : "不感兴趣","feedback-no",id,"soft small")}${button(item.attitude === "interested" ? "已感兴趣" : "感兴趣","feedback-yes",id,"primary small")}`,true);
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
  const summary=`<div class="span-2"><div class="review-heading"><div class="section-head"><div><h3>${esc(t.student_name)} · ${esc(t.tag_name)}</h3><p class="small muted">申报 ${t.level}/5 级 · ${esc(t.category_name)}</p></div>${badge(t.review_status)}</div><p class="banner"><strong>等级标准</strong><br>${esc(tagById(t.tag_id).description)}</p></div><h4>申报证据</h4>${t.evidence.map(evidenceHTML).join("")}${t.reviews.length ? `<details class="section-space"><summary class="small muted">既有审核记录（${t.reviews.length}）</summary>${t.reviews.map(r=>`<p class="review-opinion">${dateText(r.reviewed_at)} · ${esc(r.reviewer_name)} · ${esc(statusNames[r.decision])}<br>${esc(r.comment)}</p>`).join("")}</details>` : ""}</div>`;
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
      const items=S.page==="overview" ? S.data.recommendations.items : currentRecommendations().items;
      const source=items.find(item=>item.target_id===Number(id));
      if ($("#modal").open) $("#modal").close();
      navigate("plan",source); break;
    }
    case "plan-retry": await loadPlan(); break;
    case "plan-level": setAssumption(Number(id),Number(node.dataset.level),true); break;
    case "plan-fill":
    case "plan-reset": {
      clearTimeout(planTimer); planRevision++;
      S.overrides={}; S.simulation=null;
      if (action==="plan-fill") {
        for (const r of planItem().explanation_data.requirements) if (r.gap>0) S.overrides[r.tag_id]=r.required_level;
      }
      render(); await runPlan(); break;
    }
    case "simulate": await runPlan(true); break;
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
    case "portrait-detail": portraitDetail(id); break;
    case "feedback-tab": S.feedbackKind=id; render(); break;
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
  if (node.name === "plan_target" && node.value) {
    S.planTarget=Number(node.value);
    S.overrides={}; S.simulation=null; S.planNotice="";
    clearTimeout(planTimer); planRevision++;
    render(); runPlan();
  }
  if (node.name === "role" && $("#account-fields")) $("#account-fields").innerHTML=accountFields(node.value);
});

document.addEventListener("input",event=>{
  const node=event.target;
  if (node.dataset.interest) $(".slider-value",node.closest(".interest-row")).textContent=node.value;
  if (node.dataset.planTag) setAssumption(Number(node.dataset.planTag),Number(node.value),false);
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
