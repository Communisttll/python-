// Research Compass · 账户信息页
// 点击右上角头像进入：可改姓名、头像与个人介绍，读写走 /api/account。
// 不修改 app.js：页面注入 #content，离开时由 app.js 自己的导航重绘。
(() => {
  "use strict";
  try {
    const doc = document;
    const reduce = !!(window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches);
    const forced = /[?&]motion=(1|on|always)\b/.test(location.search);
    const muted = /[?&]motion=(0|off|never)\b/.test(location.search);
    const live = !reduce && !muted && (forced || navigator.webdriver !== true);
    const EASE = "cubic-bezier(.16,1,.3,1)";
    const play = (node, frames, options) => {
      if (!live || !node || typeof node.animate !== "function") return null;
      try { return node.animate(frames, options); } catch (error) { return null; }
    };
    const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
    const ROLE_LABEL = { student: "学生", mentor: "导师", admin: "管理员" };
    const ACC = { login: "", url: "", info: null, pending: null, failed: "" };

    const notify = (message, error) => {
      try {
        if (typeof toast === "function") { toast(message, !!error); return; }
      } catch (failure) { /* 落到下面的本地提示 */ }
      const node = doc.getElementById("toast");
      if (!node) return;
      node.textContent = message;
      node.className = "toast" + (error ? " error" : "");
      clearTimeout(notify.timer);
      notify.timer = setTimeout(() => node.classList.add("hidden"), 4200);
    };

    const request = async (path, method = "GET", payload) => {
      const options = { method, headers: { Accept: "application/json" } };
      if (payload) {
        options.headers["Content-Type"] = "application/json";
        options.body = JSON.stringify(payload);
      }
      const res = await demoRequest("/api/account" + path, options);
      let data = {};
      try { data = await res.json(); } catch (error) { /* 非 JSON 响应 */ }
      if (!res.ok) throw new Error(data.error || "操作失败，请稍后重试");
      return data;
    };

    const currentName = () => ((doc.getElementById("user-name") || {}).textContent || "").trim();

    const fallbackAvatar = label => {
      const text = esc((label || "?").trim().slice(0, 1) || "?");
      const svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 160"><rect width="160" height="160" fill="#273473"/>' +
        '<text x="80" y="98" text-anchor="middle" font-family="Microsoft YaHei,sans-serif" font-size="62" font-weight="700" fill="#ffffff">' + text + "</text></svg>";
      return "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
    };

    /* ---------- 头像：把占位头像换成已上传的头像 ---------- */
    const isMine = src => !!src && !!ACC.login && src.includes("/user-" + ACC.login + ".");
    const sweep = () => {
      if (!ACC.url) return;
      doc.querySelectorAll("img").forEach(img => {
        const src = img.getAttribute("src");
        if (isMine(src) && src !== ACC.url) img.src = ACC.url;
      });
      const node = doc.getElementById("user-avatar");
      if (!node) return;
      let img = node.querySelector("img");
      if (!img) {
        node.textContent = "";
        img = doc.createElement("img");
        img.alt = "";
        node.appendChild(img);
      }
      node.classList.add("has-photo");
      if (img.getAttribute("src") !== ACC.url) img.src = ACC.url;
    };

    const applyInfo = info => {
      if (!info) return;
      ACC.info = info;
      ACC.login = info.login_name;
      ACC.url = info.avatar_url || "";
      ACC.failed = "";
      sweep();
    };

    const sync = () => {
      const name = currentName();
      if (!name || ACC.pending || ACC.failed === name) return ACC.pending;
      if (ACC.info && ACC.info.display_name === name) return ACC.pending;
      ACC.pending = request("")
        .then(info => { applyInfo(info); return info; })
        .catch(() => { ACC.failed = name; return null; })
        .finally(() => { ACC.pending = null; });
      return ACC.pending;
    };

    /* ---------- 页面 ---------- */
    const input = (label, name, value, type = "text", extra = "") =>
      `<label>${label}<input name="${name}" type="${type}" value="${esc(value ?? "")}" ${extra}></label>`;

    const section = info => {
      const p = info.profile || {};
      if (info.role === "student") {
        return {
          title: "学生档案",
          hint: "学号、专业与年级会出现在你的画像与推荐依据里。",
          html: `<div class="form-grid">${input("学号", "student_no", p.student_no, "text", 'required maxlength="32"')}${input("专业", "major", p.major, "text", "required")}${input("年级", "cohort", p.cohort, "number", 'required min="1950" max="2100" step="1"')}</div>`
        };
      }
      if (info.role === "mentor") {
        return {
          title: "导师档案",
          hint: "院系、职称与研究方向会展示给申请参与的学生。",
          html: `<div class="form-grid">${input("教师编号", "staff_no", p.staff_no, "text", 'required maxlength="32"')}${input("院系或单位", "department", p.department, "text", "required")}${input("职称", "title", p.title, "text", "required")}</div>`
        };
      }
      return {
        title: "业务档案",
        hint: "管理员账户只维护姓名与头像，不建立学生或导师档案。",
        html: '<div class="banner">需要调整学生或导师的业务档案时，请到「账户管理」中处理。</div>'
      };
    };

    const pageHTML = info => {
      const p = info.profile || {};
      const part = section(info);
      const avatar = info.avatar_url || "./static/img/photos/user-" + info.login_name + ".svg";
      const bioTitle = info.role === "mentor" ? "研究方向介绍" : "个人介绍";
      const bioHint = info.role === "mentor" ? "介绍你的研究方向、招募方式与对学生的期望。" : "介绍你的研究兴趣、方向与正在准备的事情。";
      const created = info.created_at ? new Date(info.created_at).toLocaleDateString("zh-CN") : "—";
      const bio = info.role === "admin" ? "" : `
        <div class="acc-section">
          <div class="acc-section-head"><h3>${bioTitle}</h3><p>${bioHint}</p></div>
          <label class="acc-bio"><textarea name="bio" maxlength="300" data-acc-bio ${info.role === "mentor" ? "required" : ""} placeholder="写几句话介绍自己…">${esc(p.bio || "")}</textarea></label>
          <div class="acc-count"><span data-acc-count>0</span> / 300</div>
        </div>`;
      return `<div class="page-heading"><div><span class="eyebrow">RESEARCH COMPASS</span><h1>账户信息</h1><p>更新头像、姓名与个人介绍，让画像和推荐更贴近真实的你。</p></div><div class="actions"><button type="button" class="text-button" data-nav="overview">← 返回工作台</button></div></div>
      <div class="acc-layout">
        <section class="card acc-side">
          <div class="acc-avatar" data-acc-drop>
            <img class="acc-avatar-img" src="${esc(avatar)}" alt="当前头像">
            <button type="button" class="acc-avatar-btn" data-acc-pick>更换头像</button>
            <input type="file" class="acc-file" accept="image/png,image/jpeg,image/webp" hidden data-acc-file>
          </div>
          <div class="acc-identity"><h2>${esc(info.display_name)}</h2><span class="badge green">${esc(ROLE_LABEL[info.role] || info.role)}</span></div>
          <dl class="acc-meta">
            <div><dt>登录名</dt><dd>${esc(info.login_name)}</dd></div>
            <div><dt>账户状态</dt><dd>${info.status === "active" ? "正常" : "已停用"}</dd></div>
            <div><dt>创建时间</dt><dd>${esc(created)}</dd></div>
          </dl>
          <p class="acc-tip">支持 JPG、PNG、WebP；自动裁成正方形并压缩到 256px，也可以把图片拖到头像上。</p>
        </section>
        <section class="card acc-main">
          <form id="account-form" class="acc-form">
            <div class="acc-section">
              <div class="acc-section-head"><h3>基本信息</h3><p>姓名会显示在顶栏、能力画像与推荐依据中。</p></div>
              <div class="form-grid">
                ${input("姓名", "display_name", info.display_name, "text", 'required maxlength="80"')}
                <label>登录名<input type="text" value="${esc(info.login_name)}" disabled></label>
              </div>
            </div>
            <div class="acc-section">
              <div class="acc-section-head"><h3>${part.title}</h3><p>${part.hint}</p></div>
              ${part.html}
            </div>
            ${bio}
            <div class="acc-actions">
              <button class="button primary" type="submit" data-acc-submit>保存修改</button>
              <button class="button" type="button" data-acc-reset>还原</button>
              <span class="acc-status" data-acc-status role="status"></span>
            </div>
          </form>
        </section>
      </div>`;
    };

    const readForm = (form, role) => {
      const get = name => {
        const node = form.elements[name];
        return node ? String(node.value).trim() : "";
      };
      const payload = { display_name: get("display_name") };
      if (role === "student") Object.assign(payload, { student_no: get("student_no"), major: get("major"), cohort: get("cohort"), bio: get("bio") });
      if (role === "mentor") Object.assign(payload, { staff_no: get("staff_no"), department: get("department"), title: get("title"), bio: get("bio") });
      return payload;
    };

    const bind = (root, info) => {
      const form = root.querySelector("#account-form");
      const status = root.querySelector("[data-acc-status]");
      const setStatus = (text, error) => {
        if (!status) return;
        status.textContent = text || "";
        status.classList.toggle("error", !!error);
      };
      const bio = root.querySelector("[data-acc-bio]");
      const count = root.querySelector("[data-acc-count]");
      if (bio && count) {
        const update = () => { count.textContent = String(bio.value.length); };
        bio.addEventListener("input", update);
        update();
      }

      const avatarImg = root.querySelector(".acc-avatar-img");
      const fileInput = root.querySelector("[data-acc-file]");
      const pick = root.querySelector("[data-acc-pick]");
      const drop = root.querySelector("[data-acc-drop]");
      if (avatarImg) avatarImg.addEventListener("error", () => { avatarImg.src = fallbackAvatar(info.display_name); }, { once: true });

      const upload = async dataUrl => {
        setStatus("正在上传头像…");
        if (avatarImg) avatarImg.src = dataUrl;
        try {
          const res = await request("/avatar", "POST", { data_url: dataUrl });
          ACC.url = res.avatar_url || "";
          if (ACC.info) ACC.info.avatar_url = ACC.url;
          if (avatarImg && ACC.url) avatarImg.src = ACC.url;
          sweep();
          setStatus("头像已更新");
          notify("头像已更新");
        } catch (error) {
          if (avatarImg) avatarImg.src = ACC.url || fallbackAvatar(info.display_name);
          setStatus(error.message, true);
          notify(error.message, true);
        }
      };

      const handleFile = file => {
        if (!file) return;
        if (!/^image\/(png|jpeg|jpg|webp)$/i.test(file.type || "")) { setStatus("请选择 JPG、PNG 或 WebP 图片", true); return; }
        if (file.size > 8 * 1024 * 1024) { setStatus("图片请小于 8MB", true); return; }
        const reader = new FileReader();
        reader.onerror = () => setStatus("读取图片失败，请重试", true);
        reader.onload = () => {
          const image = new Image();
          image.onerror = () => setStatus("无法解析这张图片", true);
          image.onload = () => {
            const size = 256;
            const canvas = doc.createElement("canvas");
            canvas.width = canvas.height = size;
            const ctx = canvas.getContext("2d");
            if (!ctx) { setStatus("当前浏览器不支持图片处理", true); return; }
            ctx.fillStyle = "#ffffff";
            ctx.fillRect(0, 0, size, size);
            const side = Math.min(image.width, image.height) || size;
            ctx.drawImage(image, (image.width - side) / 2, (image.height - side) / 2, side, side, 0, 0, size, size);
            let dataUrl = "";
            try { dataUrl = canvas.toDataURL("image/jpeg", 0.9); } catch (error) { dataUrl = ""; }
            if (!dataUrl) { setStatus("无法处理这张图片", true); return; }
            upload(dataUrl);
          };
          image.src = String(reader.result || "");
        };
        reader.readAsDataURL(file);
      };

      if (pick && fileInput) pick.addEventListener("click", () => fileInput.click());
      if (fileInput) fileInput.addEventListener("change", () => {
        const file = fileInput.files && fileInput.files[0];
        fileInput.value = "";
        handleFile(file);
      });
      if (drop) {
        ["dragenter", "dragover"].forEach(type => drop.addEventListener(type, event => {
          event.preventDefault();
          drop.classList.add("drag");
        }));
        ["dragleave", "drop"].forEach(type => drop.addEventListener(type, event => {
          event.preventDefault();
          drop.classList.remove("drag");
        }));
        drop.addEventListener("drop", event => {
          const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
          handleFile(file);
        });
      }

      if (form) form.addEventListener("submit", async event => {
        event.preventDefault();
        const submit = form.querySelector("[data-acc-submit]");
        if (submit) submit.disabled = true;
        setStatus("正在保存…");
        try {
          const saved = await request("", "PUT", readForm(form, info.role));
          applyInfo(saved);
          try { if (typeof S !== "undefined" && S && S.user) S.user.display_name = saved.display_name; } catch (error) { /* 忽略 */ }
          try { if (typeof refresh === "function") await refresh(); } catch (error) { /* 忽略 */ }
          render(saved);
          notify("账户信息已更新");
        } catch (error) {
          setStatus(error.message, true);
          notify(error.message, true);
          if (submit) submit.disabled = false;
        }
      });

      const reset = root.querySelector("[data-acc-reset]");
      if (reset) reset.addEventListener("click", () => { render(ACC.info || info); });
    };

    const render = info => {
      const content = doc.getElementById("content");
      if (!content || !info) return;
      const crumb = doc.getElementById("breadcrumb");
      if (crumb) crumb.textContent = "账户信息";
      doc.querySelectorAll("#navigation .nav-item").forEach(node => node.classList.remove("active"));
      content.innerHTML = pageHTML(info);
      bind(content, info);
      window.scrollTo({ top: 0, behavior: "instant" });
      content.querySelectorAll(".acc-side, .acc-main").forEach((node, index) =>
        play(node, [{ opacity: 0, transform: "translateY(14px)" }, { opacity: 1, transform: "none" }],
          { duration: 620, delay: 60 + index * 90, easing: EASE, fill: "backwards" }));
    };

    const open = async () => {
      const content = doc.getElementById("content");
      if (!content) return;
      const crumb = doc.getElementById("breadcrumb");
      if (crumb) crumb.textContent = "账户信息";
      doc.querySelectorAll("#navigation .nav-item").forEach(node => node.classList.remove("active"));
      content.innerHTML = '<div class="acc-loading"><div class="spinner"></div>正在载入账户信息…</div>';
      try {
        const info = await request("");
        applyInfo(info);
        render(info);
      } catch (error) {
        content.innerHTML = '<div class="card acc-error"><h3>无法载入账户信息</h3><p>' + esc(error.message) +
          '</p><div class="actions"><button type="button" class="button" data-acc-retry>重试</button>' +
          '<button type="button" class="button" data-nav="overview">返回工作台</button></div></div>';
        const retry = content.querySelector("[data-acc-retry]");
        if (retry) retry.addEventListener("click", () => { open(); });
      }
    };

    const trigger = doc.getElementById("user-avatar");
    if (trigger) {
      trigger.setAttribute("role", "button");
      trigger.setAttribute("tabindex", "0");
      trigger.setAttribute("title", "账户信息");
      trigger.setAttribute("aria-label", "账户信息");
      trigger.addEventListener("click", () => { open(); });
      trigger.addEventListener("keydown", event => {
        if (event.key !== "Enter" && event.key !== " ") return;
        event.preventDefault();
        open();
      });
    }

    new MutationObserver(() => { sweep(); sync(); }).observe(doc.body, { childList: true, subtree: true });
    sweep();
    sync();
  } catch (error) {
    /* 账户页失败时保持页面原样 */
  }
})();
