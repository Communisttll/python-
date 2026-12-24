// Research Compass · 校园插画与动效层
// 只做视觉：登录页与工作台的深圳大学元素插画、指针视差、进场编排与数字滚动。
// 不修改任何数据、请求或交互逻辑。
// 进场动画一律用 Web Animations API 驱动：全页截图会重启 CSS 动画，但不会重启这里的动画。
(() => {
  "use strict";
  try {
    const doc = document;
    const reduce = !!(window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches);
    const forced = /[?&]motion=(1|on|always)\b/.test(location.search);
    const muted = /[?&]motion=(0|off|never)\b/.test(location.search);
    const automated = navigator.webdriver === true;
    const live = !reduce && !muted && (forced || !automated);

    const EASE = "cubic-bezier(.16,1,.3,1)";
    const SPRING = "cubic-bezier(.34,1.35,.64,1)";
    const play = (node, frames, options) => {
      if (!live || !node || typeof node.animate !== "function") return null;
      try { return node.animate(frames, options); } catch (error) { return null; }
    };
    const bindTilt = (node, max) => {
      if (!live || !node || node.dataset.tilt === "1") return;
      node.dataset.tilt = "1";
      let box = null;
      node.addEventListener("pointerenter", () => { box = node.getBoundingClientRect(); });
      node.addEventListener("pointermove", event => {
        if (!box || event.pointerType === "touch") return;
        const nx = (event.clientX - box.left) / Math.max(box.width, 1) - .5;
        const ny = (event.clientY - box.top) / Math.max(box.height, 1) - .5;
        node.style.setProperty("--rx", n(-ny * max) + "deg");
        node.style.setProperty("--ry", n(nx * max) + "deg");
        node.style.setProperty("--gx", n((nx + .5) * 100) + "%");
        node.style.setProperty("--gy", n((ny + .5) * 100) + "%");
      });
      node.addEventListener("pointerleave", () => {
        box = null;
        node.style.setProperty("--rx", "0deg");
        node.style.setProperty("--ry", "0deg");
      });
    };
    const lcg = seed => () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    const n = (value, digits = 1) => Number(value).toFixed(digits);
    const quad = (p0, p1, p2, t) => {
      const u = 1 - t;
      return [u * u * p0[0] + 2 * u * t * p1[0] + t * t * p2[0], u * u * p0[1] + 2 * u * t * p1[1] + t * t * p2[1]];
    };

    /* ---------- 复用图形 ---------- */
    const stars = (count, width, height, seed) => {
      const r = lcg(seed); let out = "";
      for (let i = 0; i < count; i++) {
        out += `<circle class="star" cx="${n(r() * width)}" cy="${n(r() * height)}" r="${n(0.7 + r() * 1.3, 2)}" style="--d:${n(r() * 5, 2)}s"/>`;
      }
      return out;
    };
    const windows = (x, y, cols, rows, w, h, gx, gy, seed, cls) => {
      const r = lcg(seed); let out = "";
      for (let row = 0; row < rows; row++) for (let col = 0; col < cols; col++) {
        const on = r() > 0.42;
        out += `<rect class="${cls || "win"}${on ? " on" : ""}" x="${x + col * (w + gx)}" y="${y + row * (h + gy)}" width="${w}" height="${h}" rx="1" style="--d:${n(r() * 4.5, 2)}s"/>`;
      }
      return out;
    };
    const lychee = (x, y, r, fill, hi, stem) =>
      `<g class="lychee" transform="translate(${x} ${y})"><g class="lychee-body"><circle r="${r}" fill="${fill}"/><circle cx="${n(-r * 0.3)}" cy="${n(-r * 0.34)}" r="${n(r * 0.34, 2)}" fill="${hi}"/><circle cx="${n(r * 0.26)}" cy="${n(r * 0.3)}" r="${n(r * 0.52, 2)}" fill="#000000" opacity=".14"/></g><path class="lychee-stem" d="M0 ${n(-r)} q${n(r * 0.4)} ${n(-r * 0.7)} ${n(r * 0.9)} ${n(-r * 0.9)}" fill="none" stroke="${stem}" stroke-width="1.5" stroke-linecap="round"/><circle class="lychee-hit" r="${n(r * 1.4, 2)}" fill="none"/></g>`;
    const cluster = (x, y, count, spread, r, seed, palette) => {
      const p = palette || {fill:"#cf3350", hi:"#f27c8b", stem:"#707a89"};
      const cx = Number(x), cy = Number(y);   // 调用方可能传入已格式化的字符串，这里统一成数值
      const rnd = lcg(seed); let out = `<g class="cluster"><path d="M${n(cx)} ${n(cy - r * 2.3)} L${n(cx)} ${n(cy)}" stroke="${p.stem}" stroke-width="1.7" stroke-linecap="round"/>`;
      for (let i = 0; i < count; i++) {
        const a = (i / count) * Math.PI * 2 + rnd();
        const d = spread * (0.55 + rnd() * 0.45);
        out += lychee(n(cx + Math.cos(a) * d), n(cy + Math.sin(a) * d * 0.7), n(r * (0.86 + rnd() * 0.22), 2), p.fill, p.hi, p.stem);
      }
      return out + "</g>";
    };
    const leaf = (x, y, rot, size, fill) =>
      `<ellipse cx="0" cy="0" rx="${n(19 * size)}" ry="${n(7.5 * size)}" fill="${fill}" transform="translate(${x} ${y}) rotate(${rot})"/>`;
    const shimmer = (count, x0, x1, y0, y1, seed) => {
      const r = lcg(seed); let out = "";
      for (let i = 0; i < count; i++) {
        const w = 40 + r() * 110;
        out += `<rect class="shimmer" x="${n(x0 + r() * (x1 - x0 - w))}" y="${n(y0 + r() * (y1 - y0))}" width="${n(w)}" height="2" rx="1" style="--d:${n(r() * 6, 2)}s"/>`;
      }
      return out;
    };
    const fireflies = (count, seed) => {
      const r = lcg(seed); let out = "";
      for (let i = 0; i < count; i++) {
        out += `<circle class="firefly" cx="${n(30 + r() * 660)}" cy="${n(480 + r() * 380)}" r="${n(1.5 + r() * 1.8, 2)}" style="--d:${n(r() * 8, 2)}s;--t:${n(6 + r() * 5, 2)}s"/>`;
      }
      return out;
    };
    const branch = (p0, p1, p2, o) => {
      const r = lcg(o.seed);
      let out = `<path d="M${p0[0]} ${p0[1]} Q${p1[0]} ${p1[1]} ${p2[0]} ${p2[1]}" fill="none" stroke="${o.stem}" stroke-width="${o.width || 3}" stroke-linecap="round"/>`;
      for (let i = 0; i < o.leaves; i++) {
        const t = 0.12 + (i / (o.leaves - 1)) * 0.86;
        const [x, y] = quad(p0, p1, p2, t);
        const [x2, y2] = quad(p0, p1, p2, Math.min(1, t + 0.02));
        const angle = Math.atan2(y2 - y, x2 - x) * 180 / Math.PI;
        const side = i % 2 ? 1 : -1;
        out += leaf(n(x), n(y), n(angle + side * (46 + r() * 24)), n(0.7 + r() * 0.5, 2), i % 3 ? o.leafA : o.leafB);
        if (i === o.leaves - 1) out += leaf(n(x2), n(y2), n(angle), n(0.85, 2), o.leafA);
      }
      for (let i = 0; i < (o.clusters || 0); i++) {
        const t = 0.42 + i * 0.3;
        const [x, y] = quad(p0, p1, p2, t);
        out += cluster(x, y + (o.drop || 14), 4, o.spread || 15, o.fruit || 8, o.seed + 7 + i, o.palette);
      }
      return out;
    };

    /* ---------- 照片：真实照片放进 app/static/img/photos/，换格式只改 PHOTO_EXT ---------- */
    const PHOTO_DIR = "/static/img/photos";
    const PHOTO_EXT = "svg";
    const USER_BY_NAME = {
      "王唯卓": "student_wang", "陈知行": "student_chen", "周亦宁": "student_zhou",
      "许星河": "student_xu", "苏沐": "student_su",
      "张老师": "mentor_zhang", "杜老师": "mentor_du", "顾老师": "mentor_gu",
      "学业中心管理员": "admin"
    };
    // 图案取自原有封面。标题会被编辑，目标编号不会随改名变化。
    const COVER_OWNERS = {
      101:"mentor_zhang",102:"mentor_du",103:"mentor_gu",
      201:"mentor_zhang",202:"mentor_du",203:"mentor_gu",
      301:"admin",302:"admin",303:"admin"
    };
    const COVER_KIND = {mentor:[101,"导师招募"], project:[201,"科研课题"], competition:[301,"竞赛机会"]};
    const userPhoto = login => (login ? `${PHOTO_DIR}/user-${login}.${PHOTO_EXT}` : "");
    const targetPhoto = id => (id ? `${PHOTO_DIR}/target-${id}.${PHOTO_EXT}` : "");
    const namePhoto = name => userPhoto(USER_BY_NAME[(name || "").trim()]);
    const initialSvg = label => {
      const text = (label || "?").trim().slice(0, 1) || "?";
      const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 160"><rect width="160" height="160" fill="#273473"/><text x="80" y="98" text-anchor="middle" font-family="'Microsoft YaHei',sans-serif" font-size="62" font-weight="700" fill="#ffffff">${text}</text></svg>`;
      return "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
    };
    const photo = (src, label, cls) => {
      const img = doc.createElement("img");
      if (cls) img.className = cls;
      img.alt = label || "";
      img.loading = "lazy";
      img.decoding = "async";
      img.addEventListener("error", () => { img.src = initialSvg(label); }, { once: true });
      img.src = src;
      return img;
    };
    const currentName = () => ((doc.getElementById("user-name") || {}).textContent || "").trim();
    /* ---------- 登录页：荔园黄昏 ---------- */
    const skyline = () => {
      const towers = [[18,24,96],[50,16,138],[74,28,84],[110,20,118],[138,32,70],[178,18,152],[204,26,94],[238,20,58],[268,30,112],
                      [470,22,88],[500,18,128],[526,28,74],[604,26,98],[638,18,122],[664,30,82],[700,22,108]];
      let out = "";
      for (const [x, w, h] of towers) out += `<rect x="${x}" y="${640 - h}" width="${w}" height="${h}" fill="#ffffff" opacity=".07"/>`;
      return out + `<path d="M556 640 L566 498 Q572 476 578 498 L588 640 Z" fill="#ffffff" opacity=".09"/><rect x="0" y="636" width="720" height="8" fill="#ffffff" opacity=".05"/>`;
    };
    const columns = (x, y, count, step, w, h, fill) => {
      let out = "";
      for (let i = 0; i < count; i++) out += `<rect x="${x + i * step}" y="${y}" width="${w}" height="${h}" fill="${fill}"/>`;
      return out;
    };

    const loginScene = () => `
<svg class="campus" viewBox="0 0 720 960" preserveAspectRatio="xMidYMax slice" aria-hidden="true" focusable="false">
  <defs>
    <linearGradient id="lg-sky" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#070a1c"/><stop offset=".36" stop-color="#101635"/>
      <stop offset=".6" stop-color="#1d2552"/><stop offset=".8" stop-color="#3a3f7a"/><stop offset="1" stop-color="#6f6796"/>
    </linearGradient>
    <radialGradient id="lg-sun" cx=".5" cy=".5" r=".5">
      <stop offset="0" stop-color="#ffe9b8" stop-opacity=".95"/><stop offset=".28" stop-color="#f6c27f" stop-opacity=".55"/>
      <stop offset=".62" stop-color="#e89b63" stop-opacity=".2"/><stop offset="1" stop-color="#e89b63" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="lg-water" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#313c6c"/><stop offset="1" stop-color="#0c1025"/>
    </linearGradient>
    <linearGradient id="lg-stone" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#e9dfd0"/><stop offset=".55" stop-color="#d3c7b4"/><stop offset="1" stop-color="#b6a994"/>
    </linearGradient>
    <linearGradient id="lg-canopy" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#364277"/><stop offset="1" stop-color="#151c3e"/>
    </linearGradient>
  </defs>

  <g class="scene-layer"><g class="scene-par" style="--depth:.04">
    <rect width="720" height="960" fill="url(#lg-sky)"/>
    ${stars(28, 720, 430, 11)}
    <circle class="sun" cx="404" cy="642" r="300" fill="url(#lg-sun)"/>
  </g></g>

  <g class="scene-layer"><g class="scene-par" style="--depth:.09">
    <g class="compass" transform="translate(588 236)">
      <g class="compass-spin">
        <circle r="150" fill="none" stroke="#ffffff" stroke-opacity=".12"/>
        <circle r="150" fill="none" stroke="#ffffff" stroke-opacity=".2" stroke-width="6" stroke-dasharray="1.6 21.4"/>
        <circle r="112" fill="none" stroke="#ffffff" stroke-opacity=".1"/>
        <path d="M0 -150 L8 -118 L0 -126 L-8 -118 Z" fill="#f0c27a" opacity=".85"/>
      </g>
      <g class="compass-needle">
        <path d="M0 -98 L14 0 L0 98 L-14 0 Z" fill="#f0c27a" opacity=".5"/>
        <path d="M0 -98 L14 0 L-14 0 Z" fill="#ffffff" opacity=".55"/>
        <circle r="8" fill="#0e132b"/>
      </g>
      <circle class="compass-hit" r="150" fill="none"/>
    </g>
    <g transform="translate(664 392)">
      <g class="badge-1983">
        <circle r="42" fill="#0d1129" fill-opacity=".55" stroke="#f0c27a" stroke-opacity=".6" stroke-width="1.2"/>
        <circle r="35" fill="none" stroke="#f0c27a" stroke-opacity=".32" stroke-dasharray="3 4"/>
        <text y="4" text-anchor="middle" class="badge-year">1983</text>
        <text y="22" text-anchor="middle" class="badge-sub">荔园</text>
        <circle class="badge-hit" r="44" fill="none"/>
      </g>
    </g>
  </g></g>

  <g class="scene-layer"><g class="scene-par" style="--depth:.14">${skyline()}</g></g>

  <g class="scene-layer"><g class="scene-par" style="--depth:.2">
    <path d="M0 642 C 80 598, 150 562, 240 574 S 380 614, 470 590 S 610 550, 720 574 L720 716 L0 716 Z" fill="#141a39"/>
    <path d="M0 672 C 120 644, 240 624, 360 644 S 600 614, 720 632 L720 716 L0 716 Z" fill="#101632"/>
  </g></g>

  <g class="scene-layer"><g class="scene-par" style="--depth:.28">
    <g>
      <rect x="40" y="628" width="150" height="82" fill="#192143"/>
      <rect x="34" y="618" width="162" height="12" rx="2" fill="#252f5a"/>
      ${windows(48, 638, 5, 3, 12, 12, 12, 12, 21)}
    </g>
    <g>
      <rect x="215" y="614" width="260" height="96" fill="#1c2348"/>
      <rect x="226" y="624" width="238" height="76" fill="#f6d28f" opacity=".16"/>
      ${columns(232, 624, 10, 24, 7, 76, "#2e3869")}
      <rect x="205" y="602" width="280" height="14" rx="2" fill="#27315f"/>
      <rect x="290" y="568" width="110" height="36" fill="#212a52"/>
      <rect x="282" y="560" width="126" height="10" rx="2" fill="#2d3768"/>
      ${windows(300, 578, 5, 1, 14, 12, 6, 0, 33)}
      <rect x="205" y="708" width="280" height="8" fill="#161c3b"/>
    </g>
    <g>
      <rect x="548" y="488" width="92" height="222" fill="#1a2145"/>
      <rect x="540" y="480" width="108" height="12" rx="2" fill="#242f5e"/>
      <rect x="592" y="452" width="4" height="30" fill="#242f5e"/>
      <circle class="beacon" cx="594" cy="450" r="3.2" fill="#f6d28f"/>
      ${windows(556, 502, 6, 11, 8, 9, 4, 5, 47)}
    </g>
  </g></g>

  <g class="scene-layer"><g class="scene-par" style="--depth:.36">
    <rect x="0" y="708" width="720" height="96" fill="url(#lg-water)"/>
    <rect x="230" y="712" width="230" height="60" fill="#f6d28f" opacity=".07"/>
    <rect x="552" y="712" width="84" height="70" fill="#f6d28f" opacity=".06"/>
    ${shimmer(9, 10, 710, 718, 792, 5)}
    <path d="M0 794 C 160 772, 340 808, 520 788 S 700 772, 720 778 L720 960 L0 960 Z" fill="#0c1024"/>
    <path d="M0 834 C 200 816, 420 846, 720 822 L720 960 L0 960 Z" fill="#090c1d"/>
  </g></g>

  <g class="scene-layer"><g class="scene-par" style="--depth:.5">
    <g>
      <rect x="60" y="732" width="300" height="150" rx="5" fill="url(#lg-stone)"/>
      <rect x="60" y="732" width="300" height="9" rx="5" fill="#f4ecdf" opacity=".78"/>
      <rect x="52" y="876" width="316" height="13" rx="3" fill="#8b7e6b"/>
      <text x="210" y="786" text-anchor="middle" class="motto-text">自立 · 自律 · 自强</text>
      <g class="seal">
        <rect x="166" y="804" width="88" height="46" rx="6" fill="#c2304c"/>
        <text x="210" y="823" text-anchor="middle" class="seal-text">脚踏实地</text>
        <text x="210" y="841" text-anchor="middle" class="seal-sub">SZU · 1983</text>
      </g>
      <text x="210" y="868" text-anchor="middle" class="wall-caption">深圳大学校训墙</text>
    </g>
    <g>
      <path d="M-8 962 C 2 880, -10 800, 4 744 L 26 744 C 14 800, 28 880, 20 962 Z" fill="#1b2036"/>
      <g class="sway sway-b">
        <ellipse cx="12" cy="678" rx="92" ry="64" fill="url(#lg-canopy)"/>
        <ellipse cx="58" cy="714" rx="58" ry="40" fill="#1c244d"/>
        <ellipse cx="4" cy="642" rx="62" ry="44" fill="#2e3a6c"/>
        ${cluster(40, 702, 4, 18, 9, 8)}${cluster(8, 668, 4, 18, 9, 9)}${cluster(64, 744, 3, 16, 9, 10)}
      </g>
    </g>
    <g>
      <path d="M596 962 C 604 880, 588 800, 606 714 L 632 714 C 616 800, 634 880, 626 962 Z" fill="#1c2138"/>
      <g class="sway">
        <ellipse cx="612" cy="642" rx="118" ry="78" fill="url(#lg-canopy)"/>
        <ellipse cx="558" cy="680" rx="76" ry="52" fill="#1c244d"/>
        <ellipse cx="676" cy="676" rx="72" ry="50" fill="#181f43"/>
        <ellipse cx="614" cy="606" rx="84" ry="56" fill="#2e3a6c"/>
        <ellipse cx="588" cy="596" rx="46" ry="30" fill="#404e87" opacity=".5"/>
        ${cluster(566, 672, 5, 20, 10, 3)}${cluster(642, 656, 5, 20, 10, 4)}${cluster(612, 630, 4, 18, 9, 5)}
        ${cluster(678, 694, 4, 18, 9, 6)}${cluster(540, 704, 4, 18, 9, 7)}
      </g>
    </g>
  </g></g>

  <g class="scene-layer"><g class="scene-par" style="--depth:.62">
    <g class="roc"><path transform="translate(430 150)" d="M-42 -2 C -28 -18, -8 -20, 8 -8 C 24 -20, 44 -18, 60 -4 C 44 -10, 26 -8, 12 4 C 26 10, 42 10, 56 6 C 40 18, 18 16, 4 8 C -10 14, -28 12, -42 -2 Z" fill="#f3f0ec" opacity=".82"/></g>
    <g class="roc roc-b"><path transform="translate(430 176) scale(.62)" d="M-42 -2 C -28 -18, -8 -20, 8 -8 C 24 -20, 44 -18, 60 -4 C 44 -10, 26 -8, 12 4 C 26 10, 42 10, 56 6 C 40 18, 18 16, 4 8 C -10 14, -28 12, -42 -2 Z" fill="#f3f0ec" opacity=".7"/></g>
    ${fireflies(11, 77)}
  </g></g>
  <g class="scene-debris" pointer-events="none"></g>
</svg>`;

    /* ---------- 登录页右侧：荔枝枝水印 ---------- */
    const panelArt = () => `
<svg viewBox="0 0 320 240" preserveAspectRatio="xMaxYMin meet" aria-hidden="true" focusable="false">
  <g class="sway">
    ${branch([320, 6], [248, 12], [168, 112], {
      seed: 61, stem: "#c4cad8", leafA: "#d0d5e1", leafB: "#c0c8d8", leaves: 10, clusters: 2,
      palette: {fill: "#e59aa6", hi: "#f6c6ce", stem: "#c4cad8"}, fruit: 8, spread: 15, drop: 16
    })}
  </g>
</svg>`;

    /* ---------- 侧栏：文山湖畔 ---------- */
    const sidebarArt = () => `
<svg viewBox="0 0 224 120" preserveAspectRatio="xMidYMax slice" aria-hidden="true" focusable="false">
  ${stars(10, 224, 42, 91)}
  <path d="M0 78 C 40 62, 90 56, 140 66 S 200 60, 224 70 L224 120 L0 120 Z" fill="#192043"/>
  <rect x="28" y="74" width="70" height="28" fill="#1e264d"/>
  <rect x="22" y="69" width="82" height="5" rx="2" fill="#26305f"/>
  ${columns(34, 78, 5, 13, 4, 22, "#2e3869")}
  <rect x="112" y="52" width="30" height="50" fill="#1c2348"/>
  <rect x="108" y="48" width="38" height="5" rx="2" fill="#26305f"/>
  ${windows(117, 57, 3, 5, 5, 5, 3, 4, 93)}
  <rect x="0" y="102" width="224" height="18" fill="#111732"/>
  ${shimmer(3, 6, 210, 104, 116, 9)}
  <path d="M0 112 C 60 106, 140 114, 224 108 L224 120 L0 120 Z" fill="#0c1024"/>
  <path d="M188 120 C 191 106, 186 96, 191 88 L197 88 C 192 96, 197 106, 194 120 Z" fill="#1c2138"/>
  <g class="sway">
    <ellipse cx="193" cy="76" rx="28" ry="20" fill="#212c58"/>
    <ellipse cx="180" cy="84" rx="18" ry="13" fill="#1c244d"/>
    ${cluster(188, 78, 3, 9, 5, 12)}
  </g>
</svg>`;

    /* ---------- 工作台：页面标题插画 ---------- */
    const headingArt = role => {
      const extra = role === "admin"
        ? `<rect x="150" y="96" width="40" height="22" rx="2" fill="#e6dccd"/><rect x="153" y="99" width="34" height="3" fill="#f4ecdf"/><rect x="164" y="106" width="12" height="7" rx="1.5" fill="#c2304c"/>`
        : role === "mentor"
          ? `<path d="M120 118 C 160 100, 210 96, 250 108 S 320 104, 340 100 L340 120 L120 120 Z" fill="url(#hd-ground)"/>`
          : "";
      return `
<span class="heading-art" aria-hidden="true">
<svg viewBox="0 0 340 120" preserveAspectRatio="xMaxYMax meet" focusable="false">
  <defs>
    <linearGradient id="hd-ground" gradientUnits="userSpaceOnUse" x1="60" y1="0" x2="180" y2="0">
      <stop offset="0" stop-color="#e7e3df" stop-opacity="0"/><stop offset="1" stop-color="#e7e3df"/>
    </linearGradient>
  </defs>
  <g class="sway">
    ${branch([340, 2], [252, 8], [196, 70], {
      seed: 43, stem: "#9ea8c1", leafA: "#aab4cc", leafB: "#919dbd", leaves: 9, clusters: 2,
      palette: {fill: "#d8455e", hi: "#f08b98", stem: "#919cb7"}, fruit: 7.5, spread: 14, drop: 13
    })}
  </g>
  ${extra}
  <path d="M60 120 C 140 108, 240 114, 340 102 L340 120 Z" fill="url(#hd-ground)"/>
  <rect x="196" y="92" width="76" height="22" fill="#d4d9e4"/>
  <rect x="192" y="88" width="84" height="5" rx="1.5" fill="#c3c9d8"/>
  ${columns(201, 96, 6, 11, 4, 16, "#f7f5f3")}
  <rect x="284" y="70" width="26" height="46" fill="#e5e0db"/>
  <rect x="280" y="66" width="34" height="5" rx="1.5" fill="#c3c9d8"/>
  ${windows(288, 76, 3, 5, 4, 4, 3, 3, 57, "h-win")}
</svg>
</span>`;
    };

    /* ---------- 工作台：概览主视觉 ---------- */
    const heroArt = () => `
<span class="hero-art" aria-hidden="true">
<svg viewBox="0 0 460 220" preserveAspectRatio="xMidYMax meet" focusable="false">
  <defs>
    <radialGradient id="hg-sun" cx=".5" cy=".5" r=".5">
      <stop offset="0" stop-color="#ffe6ad" stop-opacity=".95"/><stop offset=".55" stop-color="#f7d196" stop-opacity=".4"/>
      <stop offset="1" stop-color="#f7d196" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="hg-ground" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#e8e4df"/><stop offset="1" stop-color="#ced4e0"/>
    </linearGradient>
    <linearGradient id="hg-fade" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="130" y2="0">
      <stop offset="0" stop-color="#ffffff" stop-opacity="0"/><stop offset="1" stop-color="#ffffff"/>
    </linearGradient>
    <mask id="hg-mask" maskUnits="userSpaceOnUse" x="0" y="0" width="460" height="220">
      <rect width="460" height="220" fill="url(#hg-fade)"/>
    </mask>
  </defs>
  <circle cx="356" cy="72" r="60" fill="url(#hg-sun)"/>
  <circle cx="356" cy="72" r="24" fill="#fbe3b0" opacity=".85"/>
  <path d="M0 152 C 70 122, 140 108, 210 122 S 340 142, 460 116 L460 220 L0 220 Z" fill="#ebe7e3"/>
  <rect x="92" y="118" width="156" height="56" fill="#c0c7d8"/>
  <rect x="100" y="126" width="140" height="40" fill="#f6d28f" opacity=".28"/>
  ${columns(104, 126, 9, 16, 6, 40, "#f4f2f0")}
  <rect x="84" y="110" width="172" height="9" rx="2" fill="#aab4ca"/>
  <rect x="138" y="94" width="64" height="17" fill="#ccd2de"/>
  <rect x="132" y="89" width="76" height="6" rx="2" fill="#b6bed1"/>
  <rect x="300" y="62" width="52" height="112" fill="#c7cedb"/>
  <rect x="294" y="56" width="64" height="8" rx="2" fill="#b1b9cd"/>
  ${windows(306, 70, 4, 6, 7, 8, 4, 5, 67, "h-win")}
  <path d="M28 178 C 32 162, 26 148, 34 136 L42 136 C 36 148, 44 162, 40 178 Z" fill="#9ea8be"/>
  <g class="sway">
    <ellipse cx="36" cy="118" rx="44" ry="30" fill="#a9b3cb"/>
    <ellipse cx="20" cy="130" rx="28" ry="20" fill="#9aa4be"/>
    <ellipse cx="52" cy="130" rx="26" ry="18" fill="#9aa4be"/>
    ${cluster(30, 124, 4, 13, 6.5, 14, {fill:"#d8455e", hi:"#f08b98", stem:"#919cb7"})}
  </g>
  <path d="M404 178 C 408 162, 402 148, 410 134 L418 134 C 412 148, 420 162, 416 178 Z" fill="#9ea8be"/>
  <g class="sway sway-b">
    <ellipse cx="412" cy="114" rx="46" ry="32" fill="#a9b3cb"/>
    <ellipse cx="394" cy="128" rx="28" ry="20" fill="#9aa4be"/>
    <ellipse cx="430" cy="128" rx="26" ry="18" fill="#9aa4be"/>
    ${cluster(408, 122, 4, 13, 6.5, 15, {fill:"#d8455e", hi:"#f08b98", stem:"#919cb7"})}
  </g>
  <path d="M0 172 C 120 160, 300 180, 460 164 L460 220 L0 220 Z" fill="url(#hg-ground)" mask="url(#hg-mask)"/>
  <path class="path-grow" pathLength="100" d="M96 204 C 150 186, 220 194, 292 176 S 400 162, 440 144" fill="none" stroke="#6c7aa3" stroke-width="3" stroke-linecap="round"/>
  <circle class="node" cx="96" cy="204" r="6" fill="#ffffff" stroke="#6c7aa3" stroke-width="2.5" style="--d:0s"/>
  <circle class="node" cx="200" cy="188" r="6" fill="#ffffff" stroke="#6c7aa3" stroke-width="2.5" style="--d:-.8s"/>
  <circle class="node" cx="330" cy="168" r="6" fill="#ffffff" stroke="#6c7aa3" stroke-width="2.5" style="--d:-1.6s"/>
  <circle class="node" cx="440" cy="144" r="7" fill="#f0c27a" stroke="#ffffff" stroke-width="2.5" style="--d:-2.4s"/>
</svg>
</span>`;

    /* ---------- 登录页：特性标签与演示说明 ---------- */
    const storyChips = () => `<div class="story-chips"><span>证据化能力画像</span><span>可解释推荐</span><span>成长路线试算</span></div>`;
    const loginHelp = () => `<div class="login-help">
      <button type="button" class="help-toggle" data-help-toggle aria-expanded="false">演示说明<span>▾</span></button>
      <div class="help-panel" hidden>
        <p><b>三个角色</b>学生看画像与推荐，导师发机会并管理授权，管理员审核材料与策略。</p>
        <p><b>数据</b>演示资料均为构造数据，不含真实个人信息。</p>
        <p><b>密码</b>演示账户初始密码统一为 Compass2026!</p>
      </div>
    </div>`;

    /* ---------- 工作台：快捷入口（复用 app.js 的 data-nav 委托，无需改脚本） ---------- */
    const QUICK = {
      student: [["tags","完善能力画像"],["recommendations","探索适合的机会"],["plan","试算成长路线"],["grants","管理隐私授权"]],
      mentor: [["targets","维护招募机会"],["students","查看授权学生"],["mentor-profile","完善导师资料"]],
      admin: [["reviews","处理待审材料"],["catalog","标签与目录"],["policies","推荐策略"]]
    };
    const quickLinks = role => {
      const items = QUICK[role] || QUICK.student;
      return `<div class="quick-links"><span class="quick-title">快捷入口</span>${items.map(([key,label])=>`<button type="button" class="quick-link" data-nav="${key}">${label}<span>→</span></button>`).join("")}</div>`;
    };
    /* ---------- 挂载 ---------- */
    const mount = (selector, html) => {
      const host = doc.querySelector(selector);
      if (!host || host.dataset.ready) return;
      host.innerHTML = html;
      host.dataset.ready = "1";
    };

    const animateLoginScene = () => {
      const host = doc.querySelector('[data-scene="login"]');
      if (!host) return;
      host.querySelectorAll(".scene-layer").forEach((layer, index) =>
        play(layer, [{opacity:0, transform:"translateY(28px)"}, {opacity:1, transform:"none"}],
          {duration:920, delay:90 + index * 110, easing:EASE, fill:"backwards"}));
    };

    mount('[data-scene="login"]', loginScene());
    mount('[data-scene="panel"]', panelArt());
    mount('[data-scene="sidebar"]', sidebarArt());

    const copyNode = doc.querySelector(".login-copy");
    if (copyNode && !copyNode.querySelector(".story-chips")) copyNode.insertAdjacentHTML("beforeend", storyChips());
    const boxNode = doc.querySelector(".login-box");
    if (boxNode && !boxNode.querySelector(".login-help")) boxNode.insertAdjacentHTML("beforeend", loginHelp());
    const helpToggle = doc.querySelector("[data-help-toggle]");
    const helpPanel = doc.querySelector(".help-panel");
    if (helpToggle && helpPanel) {
      helpToggle.addEventListener("click", () => {
        const open = helpToggle.getAttribute("aria-expanded") === "true";
        helpToggle.setAttribute("aria-expanded", String(!open));
        helpPanel.hidden = open;
      });
    }
    bindTilt(boxNode, 5);

    const paintAvatar = () => {
      const avatar = doc.getElementById("user-avatar");
      if (!avatar || avatar.querySelector("img")) return;
      const name = currentName();
      const src = namePhoto(name);
      if (!src) return;
      avatar.classList.add("has-photo");
      avatar.appendChild(photo(src, name));
    };
    const avatarNode = doc.getElementById("user-avatar");
    if (avatarNode) {
      new MutationObserver(paintAvatar).observe(avatarNode, { childList: true });
      paintAvatar();
    }


    /* ---------- 登录页：指针视差 ---------- */
    const story = doc.querySelector(".login-story");
    const login = doc.getElementById("login-screen");
    const scene = doc.querySelector('[data-scene="login"]');
    if (story && scene && login) {
      let frame = 0, latest = null;
      doc.addEventListener("pointermove", event => {
        if (!live || event.pointerType === "touch" || login.classList.contains("hidden")) return;
        latest = event;
        if (frame) return;
        frame = requestAnimationFrame(() => {
          frame = 0;
          const point = latest;
          latest = null;
          if (!point) return;
          const box = story.getBoundingClientRect();
          const nx = (point.clientX - box.left) / Math.max(box.width, 1) - 0.5;
          const ny = (point.clientY - box.top) / Math.max(box.height, 1) - 0.5;
          scene.style.setProperty("--px", n(-nx * 30) + "px");
          scene.style.setProperty("--py", n(-ny * 18) + "px");
        });
      }, {passive:true});

      new MutationObserver(() => {
        if (!login.classList.contains("hidden")) animateLoginScene();
      }).observe(login, {attributes:true, attributeFilter:["class"]});
      if (!login.classList.contains("hidden")) animateLoginScene();
    }

    /* ---------- 登录页：小互动（点荔枝会掉，指南针、徽章、印章可点） ---------- */
    const SVG_NS = "http://www.w3.org/2000/svg";
    const bindPlay = () => {
      if (!live || !scene) return;
      const svg = scene.querySelector("svg");
      const debris = svg && svg.querySelector(".scene-debris");
      if (!svg || !debris) return;

      const toLocal = node => {
        const box = node.getBoundingClientRect();
        const ctm = svg.getScreenCTM();
        if (!ctm || !box.width) return null;
        const point = new DOMPoint(box.left + box.width / 2, box.top + box.height / 2).matrixTransform(ctm.inverse());
        return [point.x, point.y];
      };

      let hint = null;
      const dropHint = () => { if (hint) { hint.remove(); hint = null; } };
      const showHint = () => {
        const group = doc.createElementNS(SVG_NS, "g");
        group.setAttribute("class", "pluck-hint");
        const label = doc.createElementNS(SVG_NS, "text");
        label.setAttribute("x", "612");
        label.setAttribute("y", "540");
        label.setAttribute("text-anchor", "middle");
        label.textContent = "点一颗荔枝试试";
        group.appendChild(label);
        debris.appendChild(group);
        const box = label.getBBox();
        const plate = doc.createElementNS(SVG_NS, "rect");
        plate.setAttribute("class", "pluck-hint-bg");
        plate.setAttribute("x", n(box.x - 15));
        plate.setAttribute("y", n(box.y - 9));
        plate.setAttribute("width", n(box.width + 30));
        plate.setAttribute("height", n(box.height + 18));
        plate.setAttribute("rx", n((box.height + 18) / 2));
        group.insertBefore(plate, label);
        hint = group;
        const shown = play(group, [{opacity:0},{opacity:1,offset:.1},{opacity:1,offset:.8},{opacity:0}],
          {duration:9000, delay:2400, fill:"backwards"});
        if (shown) shown.onfinish = dropHint;
      };

      const pluck = fruit => {
        const body = fruit.querySelector(".lychee-body");
        if (!body || fruit.dataset.gone === "1") return;
        const at = toLocal(body);
        if (!at) return;
        fruit.dataset.gone = "1";
        dropHint();

        const drop = doc.createElementNS(SVG_NS, "g");
        drop.setAttribute("class", "lychee-drop");
        drop.appendChild(body.cloneNode(true));
        debris.appendChild(drop);
        body.style.opacity = "0";

        const [x, y] = at;
        const ground = 892;
        const fall = Math.max(80, ground - y);
        const drift = (Math.random() - 0.5) * 30;
        const spin = (Math.random() < 0.5 ? -1 : 1) * (150 + Math.random() * 190);
        const hop = 16 + Math.random() * 14;
        const falling = play(drop, [
          {transform:`translate(${n(x)}px,${n(y)}px) rotate(0deg)`, opacity:1, easing:"cubic-bezier(.5,.05,.9,.55)"},
          {transform:`translate(${n(x + drift * .55)}px,${n(ground)}px) rotate(${n(spin * .8)}deg)`, opacity:1, offset:.56, easing:"cubic-bezier(.2,.75,.4,1)"},
          {transform:`translate(${n(x + drift * .8)}px,${n(ground - hop)}px) rotate(${n(spin)}deg)`, opacity:1, offset:.72, easing:"cubic-bezier(.55,0,.9,.6)"},
          {transform:`translate(${n(x + drift)}px,${n(ground)}px) rotate(${n(spin * 1.15)}deg)`, opacity:1, offset:.86, easing:"ease-out"},
          {transform:`translate(${n(x + drift)}px,${n(ground + 4)}px) rotate(${n(spin * 1.2)}deg)`, opacity:0}
        ], {duration: 640 + Math.sqrt(fall) * 36, fill:"forwards"});
        if (falling) falling.onfinish = () => drop.remove(); else drop.remove();

        const bunch = fruit.closest(".cluster");
        if (bunch) play(bunch, [
          {transform:"rotate(0deg)"},{transform:"rotate(-3.2deg)"},{transform:"rotate(2.4deg)"},
          {transform:"rotate(-1.2deg)"},{transform:"rotate(0deg)"}
        ], {duration:680, easing:"ease-in-out"});

        const stem = fruit.querySelector(".lychee-stem");
        if (stem) play(stem, [
          {transform:"rotate(0deg)"},{transform:"rotate(9deg)"},{transform:"rotate(-6deg)"},{transform:"rotate(0deg)"}
        ], {duration:540, easing:"ease-in-out"});

        setTimeout(() => {
          body.style.opacity = "";
          play(body, [{transform:"scale(.2)", opacity:0},{transform:"scale(1)", opacity:1}], {duration:560, easing:SPRING});
          delete fruit.dataset.gone;
        }, 7000 + Math.random() * 2500);
      };

      scene.addEventListener("click", event => {
        const target = event.target;
        if (!target || typeof target.closest !== "function") return;
        const fruit = target.closest(".lychee");
        if (fruit) { pluck(fruit); return; }
        if (target.closest(".compass")) {
          play(svg.querySelector(".compass-needle"), [{transform:"rotate(0deg)"},{transform:"rotate(720deg)"}],
            {duration:1700, easing:"cubic-bezier(.25,.85,.3,1)", composite:"add"});
          return;
        }
        if (target.closest(".badge-1983")) {
          play(svg.querySelector(".badge-1983"), [
            {transform:"scale(1) rotate(0deg)"},{transform:"scale(1.14) rotate(-8deg)"},
            {transform:"scale(.96) rotate(4deg)"},{transform:"scale(1) rotate(0deg)"}
          ], {duration:760, easing:SPRING});
          return;
        }
        if (target.closest(".seal")) {
          play(svg.querySelector(".seal"), [
            {transform:"scale(1) rotate(0deg)"},{transform:"scale(.86) rotate(-3deg)"},
            {transform:"scale(1.07) rotate(1.5deg)"},{transform:"scale(1) rotate(0deg)"}
          ], {duration:620, easing:SPRING});
        }
      });

      showHint();
    };
    bindPlay();

    /* ---------- 工作台：随渲染补挂插画 ---------- */
    const roleOf = () => {
      const label = doc.getElementById("role-label");
      const text = label ? label.textContent : "";
      if (text.includes("学生")) return "student";
      if (text.includes("导师")) return "mentor";
      if (text.includes("学业")) return "admin";
      const nav = doc.getElementById("navigation");
      if (nav && nav.querySelector('[data-nav="grants"]')) return "student";
      if (nav && nav.querySelector('[data-nav="students"]')) return "mentor";
      return "admin";
    };
    const pageKey = () => {
      const crumb = doc.getElementById("breadcrumb");
      const label = doc.getElementById("role-label");
      return (label ? label.textContent : "") + "/" + (crumb ? crumb.textContent : "");
    };

    const countUp = node => {
      if (!live || !node) return;
      const textNode = [...node.childNodes].find(child => child.nodeType === 3 && /\d/.test(child.textContent));
      if (!textNode) return;
      const final = textNode.textContent;
      const match = final.match(/-?\d+(?:\.\d+)?/);
      if (!match) return;
      const target = Number(match[0]);
      const digits = (match[0].split(".")[1] || "").length;
      const start = performance.now();
      const tick = now => {
        const t = Math.min(1, (now - start) / 900);
        const eased = 1 - Math.pow(1 - t, 3);
        textNode.textContent = t < 1 ? final.replace(match[0], (target * eased).toFixed(digits)) : final;
        if (t < 1) requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
    };

    let lastKey = null;
    const decorate = () => {
      const content = doc.getElementById("content");
      if (!content) return;
      const role = roleOf();
      content.querySelectorAll(".page-heading").forEach(node => {
        if (node.querySelector(".heading-art")) return;
        const actions = node.querySelector(".actions");
        if (actions) actions.insertAdjacentHTML("beforebegin", headingArt(role));
        else node.insertAdjacentHTML("beforeend", headingArt(role));
      });
      content.querySelectorAll(".hero").forEach(node => {
        if (!node.querySelector(".hero-art")) node.insertAdjacentHTML("beforeend", heroArt());
        const next = node.nextElementSibling;
        if (!next || !next.classList.contains("quick-links")) node.insertAdjacentHTML("afterend", quickLinks(role));
        const lead = node.firstElementChild;
        const eyebrow = lead && lead.querySelector(".eyebrow");
        if (lead && eyebrow && !lead.querySelector(".hero-id")) {
          const name = currentName();
          const src = namePhoto(name);
          if (src) {
            const row = doc.createElement("div");
            row.className = "hero-id";
            row.appendChild(photo(src, name, "hero-avatar"));
            lead.insertBefore(row, eyebrow);
            row.appendChild(eyebrow);
          }
        }
      });
      content.querySelectorAll(".rec-card").forEach(node => {
        if (node.querySelector(".cover-wrap")) return;
        const id = Number(node.dataset.target);
        const kind = COVER_KIND[node.dataset.kind];
        if (!kind) return;
        const login = COVER_OWNERS[id];
        const wrap = doc.createElement("div");
        wrap.className = "cover-wrap";
        const cover = photo(targetPhoto(login ? id : kind[0]), "", "card-cover");
        cover.addEventListener("error", () => wrap.remove(), { once: true });
        const label = doc.createElement("span");
        label.className = "cover-kind";
        label.textContent = kind[1];
        wrap.append(cover, label);
        if (login) {
          const owner = photo(userPhoto(login), "", "cover-owner");
          owner.addEventListener("error", () => owner.remove(), { once: true });
          wrap.appendChild(owner);
        }
        node.insertBefore(wrap, node.firstChild);
      });
      content.querySelectorAll(".grant-card .avatar.large").forEach(node => {
        if (node.querySelector("img")) return;
        const head = node.parentElement && node.parentElement.querySelector("h3");
        const name = head ? head.textContent.trim() : "";
        const src = namePhoto(name);
        if (!src) return;
        node.classList.add("has-photo");
        node.appendChild(photo(src, name));
      });
      const note = doc.querySelector(".sidebar-note");
      if (note) {
        note.dataset.nav = role === "student" ? "history" : role === "mentor" ? "students" : "reviews";
        const small = note.querySelector("small");
        if (small) small.textContent = role === "student" ? "查看画像历史与成长轨迹" : role === "mentor" ? "查看授权学生与开放资料" : "处理待审材料与推荐策略";
      }
      content.querySelectorAll(".metric").forEach(node => bindTilt(node, 7));
      const key = pageKey();
      if (key === lastKey) return;   // 同一页面内的刷新（搜索、筛选、试算）不重播
      lastKey = key;
      content.querySelectorAll(".heading-art").forEach((node, index) =>
        play(node, [{opacity:0, transform:"translateX(20px)"}, {opacity:1, transform:"none"}],
          {duration:720, delay:80 + index * 60, easing:EASE, fill:"backwards"}));
      content.querySelectorAll(".hero-art").forEach(node => {
        play(node, [{opacity:0, transform:"scale(.94) translateY(10px)"}, {opacity:1, transform:"none"}],
          {duration:840, delay:160, easing:EASE, fill:"backwards"});
        play(node.querySelector(".path-grow"), [{strokeDashoffset:100}, {strokeDashoffset:0}],
          {duration:1500, delay:460, easing:"cubic-bezier(.4,0,.2,1)", fill:"backwards"});
        node.querySelectorAll(".node").forEach((dot, index) =>
          play(dot, [{opacity:0, transform:"scale(0)"}, {opacity:1, transform:"scale(1)"}],
            {duration:420, delay:560 + index * 240, easing:SPRING, fill:"backwards"}));
      });
      content.querySelectorAll(".metric strong, .mini-stats strong").forEach(countUp);
    };

    const content = doc.getElementById("content");
    if (content) {
      new MutationObserver(decorate).observe(content, {childList:true});
      decorate();
    }
  } catch (error) {
    /* 装饰层失败时保持页面原样 */
  }
})();
