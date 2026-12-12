// Research Compass · 装饰层
// 只做视觉上的事：页面切换时的进场编排、图表与进度条的生长动画、弹窗与提示的出现动画、
// 鼠标经过卡片时的聚光位置。不修改任何数据、请求或交互逻辑。
//
// 进场类动画一律用 Web Animations API 驱动：全页截图会重启 CSS 动画，
// 但不会重启这里的动画，因此截图不会截到半透明的中间帧。
(() => {
  "use strict";
  try {
    const doc = document;
    const root = doc.documentElement;
    const reduce = !!(window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches);
    const forced = /[?&]motion=(1|on|always)\b/.test(location.search);
    const muted = /[?&]motion=(0|off|never)\b/.test(location.search);
    // 自动化环境（Playwright 等）默认跳过进场编排，保证截图稳定；?motion=1 可强制开启。
    const automated = navigator.webdriver === true;
    const live = !reduce && !muted && (forced || !automated);
    root.classList.toggle("motion-live", live);
    root.classList.toggle("motion-still", !live);

    const EASE = "cubic-bezier(.16,1,.3,1)";
    const SPRING = "cubic-bezier(.34,1.35,.64,1)";
    const RISE = [{opacity:0, transform:"translateY(16px)"}, {opacity:1, transform:"none"}];
    const FADE = [{opacity:0}, {opacity:1}];
    const POP = [{opacity:0, transform:"scale(.92)"}, {opacity:1, transform:"none"}];
    const GROW = [{transform:"scaleX(0)"}, {transform:"none"}];

    const play = (node, frames, options) => {
      if (!live || !node || typeof node.animate !== "function") return null;
      try { return node.animate(frames, options); } catch (error) { return null; }
    };
    const stagger = (nodes, step, base) => {
      [...nodes].forEach((node, index) => play(node, RISE, {
        duration:560, delay:base + Math.min(index, 4) * step, easing:EASE, fill:"backwards"
      }));
    };

    /* ---------- 工作台内容 ---------- */
    const CONTAINERS = ".metrics,.rec-grid,.stack,.review-grid,.grant-grid,.mini-stats,.detail-score,.interest-list,.grid-2,.grid-3,.planner-grid,.timeline,.version-strip,.history-grid,.history-side,.axis-list";
    const content = doc.getElementById("content");
    const nav = doc.getElementById("navigation");

    const animateBlocks = () => {
      if (!content) return;
      const blocks = [...content.children];
      blocks.forEach((node, index) => {
        if (node.matches(CONTAINERS) || node.matches(".table-wrap,.portrait-table")) return;
        play(node, RISE, {duration:560, delay:index * 55, easing:EASE, fill:"backwards"});
      });
      content.querySelectorAll(CONTAINERS).forEach(container => {
        let base = 0;
        for (let i = 0; i < blocks.length; i++) {
          if (blocks[i].contains(container)) { base = i * 55; break; }
        }
        if (!container.matches(".review-grid,.stack")) stagger(container.children, 55, base + 55);
      });
    };

    const animateCharts = () => {
      if (!content) return;
      content.querySelectorAll(".radar").forEach(radar => {
        // 从圆心一个点向外扩张：网格环由内到外依次放大，轴线、数据面随后展开。
        [...radar.querySelectorAll(".radar-ring")].reverse().forEach((ring, index) => play(ring,
          [{opacity:0, transform:"scale(0)"}, {opacity:1, transform:"scale(1)"}],
          {duration:640, delay:80 + index * 70, easing:EASE, fill:"backwards"}));
        radar.querySelectorAll(".radar-spoke").forEach((spoke, index) => play(spoke,
          [{opacity:0, transform:"scale(0)"}, {opacity:1, transform:"scale(1)"}],
          {duration:520, delay:160 + index * 35, easing:EASE, fill:"backwards"}));
        play(radar.querySelector(".radar-shape"),
          [{opacity:0, transform:"scale(0)"}, {opacity:1, transform:"scale(1)"}],
          {duration:920, delay:480, easing:EASE, fill:"backwards"});
        radar.querySelectorAll(".radar-label").forEach((label, index) => play(label,
          [{opacity:0, transform:"translateY(6px)"}, {opacity:1, transform:"none"}],
          {duration:420, delay:520 + index * 45, easing:EASE, fill:"backwards"}));
        radar.querySelectorAll(".radar-dot").forEach((dot, index) => play(dot,
          [{opacity:0, transform:"scale(0)"}, {opacity:1, transform:"scale(1)"}],
          {duration:420, delay:860 + index * 70, easing:SPRING, fill:"backwards"}));
      });
      content.querySelectorAll(".level").forEach(level => {
        [...level.children].forEach((bar, index) => {
          if (bar.classList.contains("on")) {
            play(bar, GROW, {duration:500, delay:120 + index * 60, easing:EASE, fill:"backwards"});
          }
        });
      });
      content.querySelectorAll(".compare-bars i").forEach(bar =>
        play(bar, GROW, {duration:900, delay:150, easing:EASE, fill:"backwards"}));
      content.querySelectorAll(".policy-weights span").forEach((bar, index) =>
        play(bar, GROW, {duration:900, delay:index * 120, easing:EASE, fill:"backwards"}));
      content.querySelectorAll(".score-comparison strong").forEach((value, index) =>
        play(value, POP, {duration:500, delay:120 + index * 140, easing:SPRING, fill:"backwards"}));
    };

    const animateNav = () => {
      if (!nav) return;
      const active = nav.querySelector(".nav-item.active");
      play(active, [{opacity:.35, transform:"translateX(-8px)"}, {opacity:1, transform:"none"}],
        {duration:500, easing:EASE, fill:"backwards"});
    };

    /* ---------- 页面切换：旧页淡出 → 新页淡入 ----------
       app.js 的 navigate() 把"换页"这件事交给这里：先让当前内容淡出，再换内容并淡入。
       未开启动效（自动化环境、?motion=0、系统减少动态效果）时直接同步切换，不改变原有行为。 */
    const EXIT = [{opacity:1, transform:"none"}, {opacity:0, transform:"translateY(-12px)"}];
    const ENTER = [{opacity:0}, {opacity:1}];
    let switching = false, queued = null;
    const runTransition = next => {
      if (!live || !content || typeof content.animate !== "function") { next(); return; }
      if (switching) { queued = next; return; }
      switching = true;
      let settled = false;
      let exit;
      const finish = () => {
        if (settled) return;
        settled = true;
        try { exit.cancel(); } catch (error) { /* 已结束 */ }
        next();
        play(content, ENTER, {duration:240, easing:"ease-out"});
        switching = false;
        if (queued) { const run = queued; queued = null; runTransition(run); }
      };
      try {
        exit = content.animate(EXIT, {duration:170, easing:"cubic-bezier(.4,0,1,1)", fill:"forwards"});
      } catch (error) { switching = false; next(); return; }
      exit.finished.then(finish, finish);
    };
    window.compassPageTransition = runTransition;

    const crumb = doc.getElementById("breadcrumb");
    if (crumb) {
      new MutationObserver(() => play(crumb,
        [{opacity:0, transform:"translateX(-8px)"}, {opacity:1, transform:"none"}],
        {duration:360, easing:EASE})).observe(crumb, {childList:true, characterData:true, subtree:true});
    }

    let lastKey = null;
    const pageKey = () => {
      const crumb = doc.getElementById("breadcrumb");
      const role = doc.getElementById("role-label");
      return (role ? role.textContent : "") + "/" + (crumb ? crumb.textContent : "");
    };
    const onContent = () => {
      animateCharts();
      const key = pageKey();
      if (key === lastKey) return;   // 同一页面内的刷新（搜索、筛选、试算）不重播进场
      lastKey = key;
      animateBlocks();
      animateNav();
    };

    if (content) {
      new MutationObserver(onContent).observe(content, {childList:true});
      onContent();
    }

    /* ---------- 登录页 ---------- */
    const login = doc.getElementById("login-screen");
    const animateLogin = () => {
      stagger(doc.querySelectorAll(".login-copy > *"), 90, 60);
      stagger(doc.querySelectorAll(".login-box > *"), 60, 80);
      play(doc.querySelector(".login-footer"), FADE, {duration:1000, delay:450, easing:"ease", fill:"backwards"});
    };
    if (login) {
      new MutationObserver(() => {
        if (!login.classList.contains("hidden")) animateLogin();
      }).observe(login, {attributes:true, attributeFilter:["class"]});
      animateLogin();
    }

    /* ---------- 弹窗、提示、折叠面板 ---------- */
    const modal = doc.getElementById("modal");
    if (modal) {
      new MutationObserver(() => {
        if (!modal.open) return;
        play(modal, [{opacity:0, transform:"translateY(14px) scale(.975)"}, {opacity:1, transform:"none"}],
          {duration:360, easing:EASE});
        play(modal, FADE, {duration:320, easing:"ease", pseudoElement:"::backdrop"});
      }).observe(modal, {attributes:true, attributeFilter:["open"]});
    }

    const toast = doc.getElementById("toast");
    if (toast) {
      new MutationObserver(() => {
        if (toast.classList.contains("hidden")) return;
        play(toast, [{opacity:0, transform:"translate(-50%,16px) scale(.95)"}, {opacity:1, transform:"translate(-50%,0)"}],
          {duration:420, easing:SPRING});
      }).observe(toast, {attributes:true, attributeFilter:["class"]});
    }

    doc.addEventListener("toggle", event => {
      const details = event.target;
      if (!details || !details.open || details.tagName !== "DETAILS") return;
      [...details.children].forEach(child => {
        if (child.tagName !== "SUMMARY") {
          play(child, [{opacity:0, transform:"translateY(-4px)"}, {opacity:1, transform:"none"}],
            {duration:320, easing:EASE});
        }
      });
    }, true);

    /* ---------- 卡片聚光 ---------- */
    let frame = 0;
    let latest = null;
    doc.addEventListener("pointermove", event => {
      if (event.pointerType === "touch") return;
      latest = event;
      if (frame) return;
      frame = requestAnimationFrame(() => {
        frame = 0;
        const point = latest;
        latest = null;
        if (!point || !point.target || !point.target.closest) return;
        const card = point.target.closest(".card");
        if (!card) return;
        const box = card.getBoundingClientRect();
        card.style.setProperty("--mx", Math.round(point.clientX - box.left) + "px");
        card.style.setProperty("--my", Math.round(point.clientY - box.top) + "px");
      });
    }, {passive:true});
  } catch (error) {
    /* 装饰层失败时保持页面原样 */
  }
})();
