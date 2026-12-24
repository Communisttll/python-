// 生成头像与机会封面的占位图（SVG）。
// 真实照片直接替换 app/static/img/photos/ 下的同名文件即可；换扩展名时同步改 scene.js 里的 PHOTO_EXT。
const fs = require("node:fs");
const path = require("node:path");

const OUT = path.resolve(__dirname, "..", "app", "static", "img", "photos");
fs.mkdirSync(OUT, { recursive: true });

const USERS = [
  ["student_wang", "王唯卓", "王", ["#4658a8", "#1c2450"]],
  ["student_chen", "陈知行", "陈", ["#3f5f9e", "#172a4a"]],
  ["student_zhou", "周亦宁", "周", ["#54509a", "#241f4e"]],
  ["student_xu", "许星河", "许", ["#3d6a94", "#152c46"]],
  ["student_su", "苏沐", "苏", ["#5a4a94", "#281c48"]],
  ["mentor_zhang", "张老师", "张", ["#40508f", "#1b2348"]],
  ["mentor_du", "杜老师", "杜", ["#4a4a86", "#23284f"]],
  ["mentor_gu", "顾老师", "顾", ["#386088", "#162a45"]],
  ["admin", "学业中心管理员", "管", ["#b67b32", "#6f4a22"]],
];

const TARGETS = [
  [101, "mentor", "张老师：数据工程方向招募", ["#273473", "#111633"]],
  [102, "mentor", "杜老师：机器学习方向招募", ["#2b3b7c", "#121838"]],
  [103, "mentor", "顾老师：边缘计算方向招募", ["#223a6e", "#0f1a35"]],
  [201, "project", "校园科研机会数据平台", ["#273473", "#10142f"]],
  [202, "project", "可解释学习与特征分析", ["#2f3a78", "#131836"]],
  [203, "project", "边缘设备性能实验", ["#1f3a70", "#0e1730"]],
  [301, "competition", "数学建模实践赛：队伍招募", ["#3b3272", "#161230"]],
  [302, "competition", "数据应用创新赛：项目招募", ["#273473", "#121634"]],
  [303, "competition", "嵌入式创新挑战：项目招募", ["#23376c", "#0f1630"]],
];

const KIND_NAME = { mentor: "导师招募", project: "科研课题", competition: "竞赛机会" };

const avatar = (login, name, initial, [a, b]) => `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 160" width="160" height="160" role="img" aria-label="${name}">
  <defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient></defs>
  <rect width="160" height="160" fill="url(#bg)"/>
  <circle cx="80" cy="64" r="34" fill="#ffffff" opacity=".16"/>
  <path d="M22 160c0-34 26-52 58-52s58 18 58 52z" fill="#ffffff" opacity=".16"/>
  <text x="80" y="76" text-anchor="middle" font-family="'Microsoft YaHei','PingFang SC',sans-serif" font-size="34" font-weight="700" fill="#ffffff">${initial}</text>
</svg>
`;

const motif = kind => {
  if (kind === "mentor") return `  <g opacity=".2" fill="#ffffff">
    <circle cx="690" cy="250" r="46"/><path d="M610 404c0-44 36-70 80-70s80 26 80 70z"/>
    <circle cx="836" cy="228" r="38"/><path d="M770 404c0-36 28-58 64-58s64 22 64 58z"/>
  </g>`;
  if (kind === "project") return `  <g opacity=".22" fill="none" stroke="#ffffff" stroke-width="3" stroke-linecap="round" stroke-linejoin="round">
    <path d="M600 384 L680 322 L760 344 L840 262 L904 284"/>
  </g>
  <g opacity=".3" fill="#ffffff">
    <circle cx="600" cy="384" r="7"/><circle cx="680" cy="322" r="7"/><circle cx="760" cy="344" r="7"/><circle cx="840" cy="262" r="7"/><circle cx="904" cy="284" r="7"/>
  </g>`;
  return `  <g opacity=".2" fill="#ffffff">
    <path d="M752 196h124v42c0 46-27 80-62 80s-62-34-62-80z"/>
    <rect x="800" y="318" width="28" height="42"/><rect x="768" y="360" width="92" height="14" rx="7"/>
  </g>`;
};

const dots = () => {
  let out = "";
  for (let y = 40; y < 540; y += 44) for (let x = 40; x < 960; x += 44) out += `<circle cx="${x}" cy="${y}" r="1.6"/>`;
  return `  <g fill="#ffffff" opacity=".07">${out}</g>`;
};

const cover = (id, kind, title, [a, b]) => `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 540" width="960" height="540" role="img" aria-label="${title}">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>
    <radialGradient id="glow" cx=".78" cy=".22" r=".7"><stop offset="0" stop-color="#f6d28f" stop-opacity=".28"/><stop offset="1" stop-color="#f6d28f" stop-opacity="0"/></radialGradient>
  </defs>
  <rect width="960" height="540" fill="url(#bg)"/>
  <rect width="960" height="540" fill="url(#glow)"/>
${dots()}
${motif(kind)}
  <text x="60" y="432" font-family="'Microsoft YaHei','PingFang SC',sans-serif" font-size="42" font-weight="700" fill="#ffffff">${title}</text>
  <text x="60" y="476" font-family="'Microsoft YaHei','PingFang SC',sans-serif" font-size="21" fill="#ffffff" opacity=".72">${KIND_NAME[kind]} · 封面占位图</text>
</svg>
`;

let n = 0;
for (const [login, name, initial, colors] of USERS) {
  fs.writeFileSync(path.join(OUT, `user-${login}.svg`), avatar(login, name, initial, colors), "utf8");
  n++;
}
for (const [id, kind, title, colors] of TARGETS) {
  fs.writeFileSync(path.join(OUT, `target-${id}.svg`), cover(id, kind, title, colors), "utf8");
  n++;
}
console.log(`wrote ${n} placeholders to ${OUT}`);
