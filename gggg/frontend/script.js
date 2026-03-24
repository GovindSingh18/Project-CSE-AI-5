/**
 * VeriFace — Forensic AI Platform
 * Standalone frontend logic (no backend required)
 */

// ===================== STATE =====================
let currentUser = { name: "Agent", contact: "" };
let scanHistory = [];
let stats = { total: 0, threats: 0, totalConf: 0 };
let scannerState = "idle";
let currentImageData = null;

// ===================== AUTHENTICATION =====================
function toggleAuthMode(mode) {
  const login = document.getElementById("loginForm");
  const signup = document.getElementById("signupForm");
  const title = document.getElementById("auth-title");
  if (mode === "signup") {
    login.classList.add("hidden");
    signup.classList.remove("hidden");
    title.innerText = "Create Your Account";
  } else {
    signup.classList.add("hidden");
    login.classList.remove("hidden");
    title.innerText = "Forensic AI Platform";
  }
}

function handleAuth(e, type) {
  e.preventDefault();
  const btnId = type === "login" ? "loginBtn" : "signupBtn";
  const btn = document.getElementById(btnId);
  const originalHTML = btn.innerHTML;
  btn.innerHTML = `<i class="fa-solid fa-spinner spinner"></i> &nbsp;Verifying...`;
  btn.disabled = true;

  if (type === "login") {
    const val = document.getElementById("loginId").value.trim();
    currentUser.contact = val;
    currentUser.name = val.includes("@") ? capitalize(val.split("@")[0]) : "Operator";
  } else {
    currentUser.name = capitalize(document.getElementById("signupName").value.trim());
    currentUser.contact = document.getElementById("signupContact").value.trim();
  }

  setTimeout(() => {
    document.getElementById("auth-overlay").style.display = "none";
    const app = document.getElementById("main-app");
    app.style.display = "flex";
    app.style.animation = "fadeIn 0.4s ease";
    updateUserProfile();
    btn.innerHTML = originalHTML;
    btn.disabled = false;
  }, 900);
}

function updateUserProfile() {
  document.getElementById("userNameDisplay").innerText = currentUser.name;
  document.getElementById("userContactDisplay").innerText = currentUser.contact;
  document.getElementById("userAvatar").innerText = currentUser.name.charAt(0).toUpperCase();
  const c = document.getElementById("setting-contact");
  if (c) c.value = currentUser.contact;
  const n = document.getElementById("setting-name");
  if (n) n.value = currentUser.name;
}

function logout() { location.reload(); }

// ===================== NAVIGATION =====================
function showPage(pageId) {
  ["dashboard", "scanner", "history", "settings"].forEach(id => {
    document.getElementById("page-" + id).classList.add("hidden");
    document.getElementById("nav-" + id).classList.remove("active");
  });
  document.getElementById("page-" + pageId).classList.remove("hidden");
  document.getElementById("nav-" + pageId).classList.add("active");

  const titles = {
    dashboard: "DASHBOARD OVERVIEW",
    scanner: "FORENSIC ENGINE",
    history: "SCAN ARCHIVES",
    settings: "SYSTEM SETTINGS",
  };
  document.getElementById("page-title").innerText = titles[pageId] || pageId.toUpperCase();

  if (pageId === "dashboard") refreshDashboard();
  if (pageId === "history") renderArchives();
}

// ===================== SCANNER =====================
function handleDragOver(e) {
  e.preventDefault();
  document.getElementById("dropZone").classList.add("dragging");
}
function handleDragLeave() {
  document.getElementById("dropZone").classList.remove("dragging");
}
function handleDrop(e) {
  e.preventDefault();
  document.getElementById("dropZone").classList.remove("dragging");
  const file = e.dataTransfer.files[0];
  if (file && file.type.startsWith("image/")) loadImageFile(file);
  else showToast("Please drop a valid image file.", "error");
}
function handleFile(input) {
  if (input.files?.[0]) loadImageFile(input.files[0]);
}

function loadImageFile(file) {
  const reader = new FileReader();
  reader.onload = function (e) {
    currentImageData = { src: e.target.result, name: file.name, size: file.size };
    document.getElementById("uploadUI").classList.add("hidden");
    const preview = document.getElementById("previewUI");
    preview.classList.remove("hidden");
    preview.style.display = "flex";
    document.getElementById("imagePreview").src = e.target.result;
    setScannerState("ready");
  };
  reader.readAsDataURL(file);
}

function setScannerState(state) {
  scannerState = state;
  const btn = document.getElementById("scanBtn");
  const resetBtn = document.getElementById("resetBtn");

  if (state === "idle") {
    btn.innerHTML = `<i class="fa-solid fa-magnifying-glass-chart"></i> Upload an Image First`;
    btn.className = "scan-btn";
    btn.disabled = true;
    btn.classList.remove("hidden");
    resetBtn.classList.add("hidden");
  } else if (state === "ready") {
    btn.innerHTML = `<i class="fa-solid fa-magnifying-glass-chart"></i> Run Forensic Analysis`;
    btn.className = "scan-btn ready";
    btn.disabled = false;
    btn.onclick = startScan;
    btn.classList.remove("hidden");
    resetBtn.classList.add("hidden");
    resetResultPanel("Ready to Analyse", "Image Loaded");
  } else if (state === "scanning") {
    btn.innerHTML = `<i class="fa-solid fa-spinner spinner"></i> Analysing...`;
    btn.className = "scan-btn scanning";
    btn.disabled = true;
    resetBtn.classList.add("hidden");
  } else if (state === "done") {
    btn.classList.add("hidden");
    resetBtn.classList.remove("hidden");
  }
}

function resetResultPanel(statusText, badgeText) {
  document.getElementById("resultVerdict").className = "result-verdict verdict-pending";
  document.getElementById("resultVerdict").innerHTML = `
    <div class="verdict-icon">🔍</div>
    <div><div class="verdict-label">Status</div>
    <div class="verdict-text" style="color:var(--text-secondary)">${statusText}</div></div>`;
  document.getElementById("result-badge").innerText = badgeText;
  document.getElementById("result-badge").style.background = "";
  document.getElementById("result-badge").style.color = "";
  document.getElementById("confidenceCircle").style.display = "none";
  document.getElementById("metricsBlock").style.display = "none";
}

function startScan() {
  if (scannerState !== "ready") return;
  setScannerState("scanning");

  const overlay = document.getElementById("scanOverlay");
  overlay.classList.remove("hidden");

  const statusMessages = [
    "INITIALIZING...", "LOADING MODEL...", "DETECTING FACES...",
    "ANALYSING LANDMARKS...", "CHECKING GAN PATTERNS...",
    "COMPRESSION FORENSICS...", "GENERATING REPORT...",
  ];
  let progress = 0, msgIdx = 0;

  const interval = setInterval(() => {
    progress += Math.random() * 4 + 1;
    if (progress > 90) progress = 90; // Wait at 90% for server response
    document.getElementById("scanPercent").innerText = Math.floor(progress) + "%";

    const newIdx = Math.min(Math.floor((progress / 100) * statusMessages.length), statusMessages.length - 1);
    if (newIdx !== msgIdx) {
      msgIdx = newIdx;
      document.getElementById("scanStatusText").innerText = statusMessages[msgIdx];
    }
  }, 80);

  // Send request to Flask backend
  fetch("http://localhost:5000/scan", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image: currentImageData.src })
  })
    .then(res => res.json())
    .then(data => {
      clearInterval(interval);
      document.getElementById("scanPercent").innerText = "100%";
      document.getElementById("scanStatusText").innerText = "GENERATING REPORT...";
      setTimeout(() => {
        overlay.classList.add("hidden");
        completeScan(data);
      }, 400);
    })
    .catch(err => {
      clearInterval(interval);
      overlay.classList.add("hidden");
      showToast("Backend Server Error: Failed to connect to Flask.", "error");
      setScannerState("ready");
    });
}

function completeScan(data) {
  const { isThreat, isSuspicious, confidence, deepfakePct, faces, gan, compression, timestamp } = data;

  const verdictEl = document.getElementById("resultVerdict");
  const badgeEl = document.getElementById("result-badge");

  if (isThreat) {
    verdictEl.className = "result-verdict verdict-positive";
    verdictEl.innerHTML = `<div class="verdict-icon">⚠️</div><div><div class="verdict-label">Verdict</div><div class="verdict-text" style="color:var(--danger-light)">DEEPFAKE DETECTED</div></div>`;
    badgeEl.innerText = "⚠ Threat";
    badgeEl.style.background = "rgba(239,68,68,0.15)";
    badgeEl.style.color = "var(--danger-light)";
  } else if (isSuspicious) {
    verdictEl.className = "result-verdict";
    verdictEl.style.background = "rgba(245,158,11,0.1)";
    verdictEl.style.border = "1px solid rgba(245,158,11,0.2)";
    verdictEl.innerHTML = `<div class="verdict-icon">🟡</div><div><div class="verdict-label">Verdict</div><div class="verdict-text" style="color:#fbbf24">SUSPICIOUS</div></div>`;
    badgeEl.innerText = "⚡ Review";
    badgeEl.style.background = "rgba(245,158,11,0.15)";
    badgeEl.style.color = "#fbbf24";
  } else {
    verdictEl.className = "result-verdict verdict-negative";
    verdictEl.innerHTML = `<div class="verdict-icon">✅</div><div><div class="verdict-label">Verdict</div><div class="verdict-text" style="color:#34d399">AUTHENTIC</div></div>`;
    badgeEl.innerText = "✓ Safe";
    badgeEl.style.background = "rgba(16,185,129,0.15)";
    badgeEl.style.color = "#34d399";
  }

  // Confidence circle
  document.getElementById("confidenceCircle").style.display = "block";
  animateCircle(confidence, isThreat ? "threat" : isSuspicious ? "suspicious" : "safe");

  // Metrics
  document.getElementById("metricsBlock").style.display = "block";
  document.getElementById("m-deepfake").innerText = deepfakePct + "%";
  document.getElementById("m-deepfake").style.color = deepfakePct > 50 ? "var(--danger)" : deepfakePct > 30 ? "#fbbf24" : "var(--success)";
  document.getElementById("m-faces").innerText = faces + " detected";
  document.getElementById("m-gan").innerText = gan;
  document.getElementById("m-gan").style.color = gan === "DETECTED" ? "var(--danger)" : gan === "TRACE" ? "#fbbf24" : "var(--success)";
  document.getElementById("m-compress").innerText = compression + "/100";
  document.getElementById("m-time").innerText = timestamp;

  // Save to in-memory history
  scanHistory.unshift({
    id: Date.now(),
    name: currentImageData?.name || "unknown.jpg",
    size: formatBytes(currentImageData?.size),
    src: currentImageData?.src || null,
    verdict: isThreat ? "threat" : isSuspicious ? "suspicious" : "safe",
    confidence,
    deepfakePct,
    faces,
    timestamp: new Date().toLocaleString("en-GB", { dateStyle: "short", timeStyle: "short" }),
    rawTime: Date.now(),
  });

  stats.total++;
  if (isThreat) stats.threats++;
  if (isSuspicious) stats.threats += 0.5;
  stats.totalConf += confidence;

  setScannerState("done");
  showToast(
    isThreat ? "⚠ Threat detected — deepfake confirmed!" :
      isSuspicious ? "⚡ Suspicious content flagged." :
        "✓ Image verified as authentic.",
    isThreat ? "error" : isSuspicious ? "warn" : "success"
  );
  refreshDashboard();
}

function animateCircle(pct, verdict) {
  const fill = document.getElementById("confCircleFill");
  const label = document.getElementById("confPct");
  const color = verdict === "threat" ? "#ef4444" : verdict === "suspicious" ? "#f59e0b" : "#10b981";
  fill.style.stroke = color;
  label.innerText = pct + "%";
  label.style.color = color;
  requestAnimationFrame(() => {
    fill.style.strokeDashoffset = 251.2 - (pct / 100) * 251.2;
  });
}

function resetScanner() {
  currentImageData = null;
  document.getElementById("uploadUI").classList.remove("hidden");
  document.getElementById("previewUI").classList.add("hidden");
  document.getElementById("imagePreview").src = "";
  document.getElementById("fileInput").value = "";
  document.getElementById("scanOverlay").classList.add("hidden");
  document.getElementById("scanBtn").classList.remove("hidden");
  document.getElementById("resetBtn").classList.add("hidden");
  resetResultPanel("No Image Loaded", "Awaiting Input");
  setScannerState("idle");
}

// ===================== DASHBOARD =====================
function refreshDashboard() {
  document.getElementById("stat-total").innerText = stats.total;
  document.getElementById("stat-total-sub").innerText = stats.total === 1 ? "1 image analysed" : `${stats.total} images analysed`;
  document.getElementById("stat-confidence").innerText = stats.total > 0 ? Math.round(stats.totalConf / stats.total) + "%" : "—";
  document.getElementById("stat-threats").innerText = Math.floor(stats.threats);
  document.getElementById("stat-threats-sub").innerText = `${Math.floor(stats.threats)} deepfake${Math.floor(stats.threats) !== 1 ? "s" : ""} found`;
  document.getElementById("stat-rate").innerText = stats.total > 0 ? Math.round((Math.floor(stats.threats) / stats.total) * 100) + "%" : "—";

  if (stats.total > 0) {
    const avgDeepfake = avg(scanHistory.map(r => r.deepfakePct));
    animateBar("fill-auth", "bar-auth", Math.round(100 - avgDeepfake));
    animateBar("fill-deep", "bar-deep", Math.round(avgDeepfake));
    animateBar("fill-manip", "bar-manip", Math.round(Math.min(100, avgDeepfake * 0.7)));
    animateBar("fill-gan", "bar-gan", Math.round(Math.min(100, avgDeepfake * 0.5)));
    document.getElementById("dash-last-time").innerText = scanHistory[0]?.timestamp || "—";
  }

  renderActivityFeed();
}

function animateBar(fillId, labelId, pct) {
  document.getElementById(labelId).innerText = pct + "%";
  setTimeout(() => { document.getElementById(fillId).style.width = pct + "%"; }, 100);
}

function renderActivityFeed() {
  const feed = document.getElementById("activity-feed");
  const badge = document.getElementById("activity-count");

  if (!scanHistory.length) {
    feed.innerHTML = `<div class="empty-archives" style="padding:30px 0;"><i class="fa-solid fa-inbox"></i><p>No scans yet. Run your first analysis.</p></div>`;
    badge.innerText = "0 events";
    return;
  }

  badge.innerText = scanHistory.length + " event" + (scanHistory.length > 1 ? "s" : "");
  feed.innerHTML = scanHistory.slice(0, 6).map(r => {
    const dotCls = { threat: "threat", suspicious: "warn", safe: "safe" }[r.verdict];
    const badgeCls = { threat: "badge-threat", suspicious: "badge-warn", safe: "badge-safe" }[r.verdict];
    const badgeTxt = { threat: "THREAT", suspicious: "SUSPICIOUS", safe: "SAFE" }[r.verdict];
    return `<div class="activity-item">
      <div class="activity-dot ${dotCls}"></div>
      <div class="activity-info">
        <div class="activity-name">${escapeHtml(r.name)}</div>
        <div class="activity-meta">${r.timestamp} · ${r.confidence}% confidence</div>
      </div>
      <span class="activity-badge ${badgeCls}">${badgeTxt}</span>
    </div>`;
  }).join("");
}

// ===================== ARCHIVES =====================
function renderArchives() {
  const tbody = document.getElementById("archivesBody");
  const empty = document.getElementById("emptyArchives");
  const table = document.getElementById("archivesTable");
  const clearBtn = document.getElementById("clearBtn");
  const countLabel = document.getElementById("archives-count-label");

  const search = document.getElementById("archiveSearch").value.toLowerCase();
  const verdict = document.getElementById("verdictFilter").value;
  const sort = document.getElementById("sortFilter").value;

  let filtered = scanHistory.filter(r => {
    return r.name.toLowerCase().includes(search) && (verdict === "all" || r.verdict === verdict);
  });

  if (sort === "oldest") filtered.sort((a, b) => a.rawTime - b.rawTime);
  else if (sort === "confidence") filtered.sort((a, b) => b.confidence - a.confidence);

  countLabel.innerText = `${filtered.length} record${filtered.length !== 1 ? "s" : ""} found`;

  if (!filtered.length) {
    table.style.display = "none";
    empty.style.display = "block";
    clearBtn.style.display = "none";
    return;
  }

  table.style.display = "table";
  empty.style.display = "none";
  clearBtn.style.display = "inline-flex";

  const colors = { threat: "var(--danger)", suspicious: "#f59e0b", safe: "var(--success)" };
  const pillClass = { threat: "pill-threat", suspicious: "pill-suspicious", safe: "pill-safe" };
  const labels = { threat: "⚠ Threat", suspicious: "⚡ Suspicious", safe: "✓ Safe" };

  tbody.innerHTML = filtered.map(r => {
    const color = colors[r.verdict];
    const pill = pillClass[r.verdict];
    const label = labels[r.verdict];
    const thumbHTML = r.src
      ? `<img class="file-thumb" src="${r.src}" alt="thumb" />`
      : `<div class="file-thumb-placeholder"><i class="fa-solid fa-image"></i></div>`;

    return `<tr>
      <td>
        <div class="file-cell">
          ${thumbHTML}
          <div>
            <div class="file-name">${escapeHtml(r.name)}</div>
            <div class="file-size">${r.size}</div>
          </div>
        </div>
      </td>
      <td><span class="verdict-pill ${pill}">${label}</span></td>
      <td>
        <div class="conf-bar">
          <span class="mono" style="color:${color};font-size:13px;font-weight:700;">${r.confidence}%</span>
          <div class="conf-mini-bar"><div class="conf-mini-fill" style="width:${r.confidence}%;background:${color};"></div></div>
        </div>
      </td>
      <td style="color:${r.deepfakePct > 50 ? 'var(--danger)' : r.deepfakePct > 30 ? '#fbbf24' : 'var(--success)'};font-weight:700;font-family:'JetBrains Mono',monospace;">${r.deepfakePct}%</td>
      <td style="color:var(--text-secondary);">${r.faces}</td>
      <td style="color:var(--text-muted);font-size:12px;">${r.timestamp}</td>
      <td>
        <button class="action-btn" onclick="deleteRecord(${r.id})" title="Delete"><i class="fa-solid fa-trash"></i></button>
      </td>
    </tr>`;
  }).join("");
}

function filterArchives() { renderArchives(); }

function deleteRecord(id) {
  scanHistory = scanHistory.filter(r => r.id !== id);
  recalcStats();
  renderArchives();
  refreshDashboard();
  showToast("Record deleted.", "warn");
}

function clearArchives() {
  scanHistory = [];
  recalcStats();
  renderArchives();
  refreshDashboard();
  showToast("All archives cleared.", "warn");
}

function recalcStats() {
  stats.total = scanHistory.length;
  stats.threats = scanHistory.filter(r => r.verdict === "threat").length
    + scanHistory.filter(r => r.verdict === "suspicious").length * 0.5;
  stats.totalConf = scanHistory.reduce((s, r) => s + r.confidence, 0);
}

function resetStats() {
  scanHistory = [];
  stats = { total: 0, threats: 0, totalConf: 0 };
  refreshDashboard();
  showToast("Statistics reset.", "warn");
}

// ===================== SETTINGS =====================
function showSettingsTab(tab) {
  ["profile", "engine", "notifications", "danger"].forEach(t => {
    document.getElementById("stab-" + t).classList.remove("active");
    document.getElementById("stab-content-" + t).classList.remove("active");
  });
  document.getElementById("stab-" + tab).classList.add("active");
  document.getElementById("stab-content-" + tab).classList.add("active");
}

function toggleSetting(btn) { btn.classList.toggle("on"); }

function saveProfile() {
  const newName = document.getElementById("setting-name").value.trim();
  if (!newName) { showToast("Name cannot be empty.", "error"); return; }
  currentUser.name = newName;
  updateUserProfile();
  showToast("Profile updated.", "success");
}

// ===================== TOAST =====================
let toastTimer;
function showToast(msg, type = "success") {
  const toast = document.getElementById("toast");
  const icons = { success: "✅", error: "❌", warn: "⚠️", info: "ℹ️" };
  const colors = { success: "var(--success)", error: "var(--danger)", warn: "#f59e0b", info: "var(--accent-cyan)" };
  document.getElementById("toast-icon").innerText = icons[type] || "ℹ️";
  document.getElementById("toast-msg").innerText = msg;
  toast.style.borderColor = colors[type] || "var(--border-color)";
  toast.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove("show"), 3500);
}

// ===================== UTILITIES =====================
function capitalize(str) { return str ? str.charAt(0).toUpperCase() + str.slice(1) : "Agent"; }
function rand(min, max) { return Math.random() * (max - min) + min; }
function avg(arr) { return arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : 0; }
function formatBytes(bytes) {
  if (!bytes) return "?";
  if (bytes < 1024) return bytes + " B";
  if (bytes < 1048576) return (bytes / 1024).toFixed(1) + " KB";
  return (bytes / 1048576).toFixed(2) + " MB";
}
function escapeHtml(str = "") {
  return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}
