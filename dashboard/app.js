const state = {
  raw: null,
  filters: {
    eventType: "all",
    cameraId: "all",
    severity: "all",
  },
  autoRefreshTimer: null,
  autoRefreshMs: 30000,
};

function initDashboard() {
  bindControls();
  setupLightbox();
  loadDashboard().catch(handleLoadError);
}

function bindControls() {
  document.getElementById("refresh-button").addEventListener("click", () => {
    loadDashboard().catch(handleLoadError);
  });

  document.getElementById("filter-event").addEventListener("change", (event) => {
    state.filters.eventType = event.target.value;
    renderAll();
  });

  document.getElementById("filter-camera").addEventListener("change", (event) => {
    state.filters.cameraId = event.target.value;
    renderAll();
  });

  document.getElementById("filter-severity").addEventListener("change", (event) => {
    state.filters.severity = event.target.value;
    renderAll();
  });

  document.getElementById("reset-filters").addEventListener("click", () => {
    state.filters = { eventType: "all", cameraId: "all", severity: "all" };
    syncFilterSelections();
    renderAll();
  });

  document.getElementById("export-json").addEventListener("click", () => {
    exportFilteredAlerts("json");
  });

  document.getElementById("export-csv").addEventListener("click", () => {
    exportFilteredAlerts("csv");
  });

  document.getElementById("auto-refresh").addEventListener("change", (event) => {
    if (event.target.checked) {
      startAutoRefresh();
      return;
    }
    stopAutoRefresh();
  });
}

async function loadDashboard() {
  const response = await fetch("/api/summary", { cache: "no-store" });
  if (!response.ok) {
    throw new Error(`API request failed: ${response.status}`);
  }

  const payload = await response.json();
  state.raw = normalizePayload(payload);
  syncFilterOptions();
  renderStats(state.raw.totals);
  renderAll();

  const refreshTime = new Date().toLocaleString("zh-CN");
  document.getElementById("refresh-time").textContent = `最近刷新: ${refreshTime}`;
}

function normalizePayload(payload) {
  return {
    totals: payload.totals || {},
    alerts: Array.isArray(payload.alerts) ? payload.alerts : [],
    daily_summaries: Array.isArray(payload.daily_summaries) ? payload.daily_summaries : [],
    detection_images: Array.isArray(payload.detection_images) ? payload.detection_images : [],
    alert_images: Array.isArray(payload.alert_images) ? payload.alert_images : [],
    runs: Array.isArray(payload.runs) ? payload.runs : [],
    event_breakdown: Array.isArray(payload.event_breakdown) ? payload.event_breakdown : [],
  };
}

function renderAll() {
  if (!state.raw) {
    return;
  }

  const filteredAlerts = applyFilters(state.raw.alerts);
  renderEventBreakdown(state.raw.event_breakdown);
  renderRunHistory(state.raw.runs);
  renderAlerts(filteredAlerts);
  renderDailySummaries(state.raw.daily_summaries);
  renderImageGrid("alert-images", filteredAlerts.map((item) => item.alert_image_path).filter(Boolean));
  renderImageGrid("detection-images", deriveDetectionImages(filteredAlerts, state.raw.detection_images));
  renderCaption(filteredAlerts);
}

function renderStats(totals) {
  const stats = [
    ["告警总数", totals.alerts],
    ["日报天数", totals.days],
    ["报告记录", totals.report_records],
    ["检测图数", totals.detection_images],
    ["告警图数", totals.alert_images],
    ["历史运行", totals.runs],
    ["接入相机", totals.cameras],
  ];

  const root = document.getElementById("stats");
  const template = document.getElementById("stat-card-template");
  root.innerHTML = "";

  for (const [label, value] of stats) {
    const node = template.content.cloneNode(true);
    node.querySelector(".stat-label").textContent = label;
    node.querySelector(".stat-value").textContent = value ?? 0;
    root.appendChild(node);
  }
}

function syncFilterOptions() {
  fillSelect("filter-event", "全部事件", uniqueValues(state.raw.alerts, "event_type"));
  fillSelect("filter-camera", "全部相机", uniqueValues(state.raw.alerts, "camera_id"));
  fillSelect("filter-severity", "全部级别", uniqueValues(state.raw.alerts, "severity"));
  ensureFilterValue("filter-event", "eventType");
  ensureFilterValue("filter-camera", "cameraId");
  ensureFilterValue("filter-severity", "severity");
}

function ensureFilterValue(elementId, filterKey) {
  const select = document.getElementById(elementId);
  const currentValue = state.filters[filterKey];
  const hasValue = Array.from(select.options).some((option) => option.value === currentValue);
  if (!hasValue) {
    state.filters[filterKey] = "all";
  }
  select.value = state.filters[filterKey];
}

function syncFilterSelections() {
  document.getElementById("filter-event").value = state.filters.eventType;
  document.getElementById("filter-camera").value = state.filters.cameraId;
  document.getElementById("filter-severity").value = state.filters.severity;
}

function fillSelect(id, defaultLabel, values) {
  const select = document.getElementById(id);
  select.innerHTML = "";

  const defaultOption = document.createElement("option");
  defaultOption.value = "all";
  defaultOption.textContent = defaultLabel;
  select.appendChild(defaultOption);

  values.forEach((value) => {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = value;
    select.appendChild(option);
  });
}

function renderEventBreakdown(items) {
  const root = document.getElementById("event-breakdown");
  root.innerHTML = "";

  if (!items.length) {
    root.appendChild(renderEmpty("当前没有可展示的事件分布。"));
    return;
  }

  const maxCount = Math.max(...items.map((item) => Number(item.count) || 0), 1);
  items.forEach((item) => {
    const card = document.createElement("article");
    card.className = "breakdown-item";

    const row = document.createElement("div");
    row.className = "breakdown-row";

    const label = document.createElement("span");
    label.className = "breakdown-label";
    label.textContent = item.event_type || "unknown_event";

    const count = document.createElement("strong");
    count.className = "breakdown-count";
    count.textContent = `${item.count ?? 0}`;

    row.append(label, count);

    const bar = document.createElement("div");
    bar.className = "breakdown-bar";
    const fill = document.createElement("span");
    fill.style.width = `${Math.max(10, ((Number(item.count) || 0) / maxCount) * 100)}%`;
    bar.appendChild(fill);

    card.append(row, bar);
    root.appendChild(card);
  });
}

function renderRunHistory(items) {
  const root = document.getElementById("run-history");
  root.innerHTML = "";

  if (!items.length) {
    root.appendChild(renderEmpty("当前还没有历史运行记录。"));
    return;
  }

  items.forEach((item) => {
    const card = document.createElement("article");
    card.className = "run-card";

    const header = document.createElement("div");
    header.className = "run-row";

    const title = document.createElement("strong");
    title.className = "run-title";
    title.textContent = item.run_id || "unknown_run";

    const backend = document.createElement("span");
    backend.className = "pill";
    backend.textContent = item.detector_backend || "unknown_backend";

    header.append(title, backend);

    const meta = document.createElement("p");
    meta.className = "run-meta";
    meta.textContent = `${formatDate(item.started_at)} -> ${formatDate(item.finished_at)}`;

    const summary = document.createElement("p");
    summary.className = "run-summary";
    summary.textContent = `输入: ${item.source_type || "unknown"}，处理 ${item.frames_processed ?? 0} 帧，生成 ${item.alerts_generated ?? 0} 条告警。`;

    const pills = document.createElement("div");
    pills.className = "run-pills";
    [
      `detections ${item.detections_generated ?? 0}`,
      `reports ${item.reports_generated ?? 0}`,
      item.stream_path || "",
    ]
      .filter(Boolean)
      .forEach((value) => {
        const chip = document.createElement("span");
        chip.className = "pill";
        chip.textContent = value;
        pills.appendChild(chip);
      });

    card.append(header, meta, summary, pills);
    root.appendChild(card);
  });
}

function renderAlerts(alerts) {
  const root = document.getElementById("alerts");
  const template = document.getElementById("alert-card-template");
  root.innerHTML = "";

  if (!alerts.length) {
    root.appendChild(renderEmpty("当前筛选条件下没有告警记录。"));
    return;
  }

  alerts.forEach((alert) => {
    const node = template.content.cloneNode(true);
    const card = node.querySelector(".alert-card");
    const media = node.querySelector(".alert-media");
    const meta = node.querySelector(".alert-meta");
    const title = node.querySelector(".alert-title");
    const summary = node.querySelector(".alert-summary");
    const tags = node.querySelector(".alert-tags");
    const links = node.querySelector(".alert-links");

    if (alert.alert_image_path) {
      media.appendChild(buildPreviewImage(alert.alert_image_path, alert.alert_id || "alert"));
    } else {
      media.appendChild(renderEmpty("没有告警图片"));
    }

    meta.textContent = `${formatDate(alert.timestamp)} / ${alert.severity || "unknown"}`;
    title.textContent = `${alert.event_type || "unknown event"} @ ${alert.camera_id || "unknown camera"}`;
    summary.textContent = alert.summary || "No summary available.";

    if (typeof alert.detection_score === "number") {
      const score = document.createElement("span");
      score.className = "alert-score";
      score.textContent = `score ${alert.detection_score.toFixed(2)}`;
      tags.appendChild(score);
    }

    [alert.event_type, alert.camera_id, alert.severity].filter(Boolean).forEach((value) => {
      const chip = document.createElement("span");
      chip.className = "tag";
      chip.textContent = value;
      tags.appendChild(chip);
    });

    appendLink(links, "告警图", alert.alert_image_path);
    appendLink(links, "检测图", alert.detection_image_path);
    appendLink(links, "报告 JSON", alert.record_path);
    appendLink(links, "快照 TXT", alert.snapshot_path);

    root.appendChild(card);
  });
}

function renderDailySummaries(items) {
  const root = document.getElementById("daily-summaries");
  root.innerHTML = "";

  if (!items.length) {
    root.appendChild(renderEmpty("当前没有日报摘要。"));
    return;
  }

  items.forEach((item) => {
    const card = document.createElement("article");
    card.className = "summary-card";

    const title = document.createElement("h3");
    title.textContent = item.daily_summary_key || item.file_name || "daily summary";

    const text = document.createElement("p");
    const byEvent = Object.entries(item.by_event_type || {})
      .map(([key, value]) => `${key}: ${value}`)
      .join(" / ");
    const cameras = Array.isArray(item.cameras) ? item.cameras.join(", ") : "";
    text.textContent = `告警数 ${item.alerts || 0}${cameras ? `，相机 ${cameras}` : ""}${byEvent ? `，事件 ${byEvent}` : ""}`;

    card.append(title, text);
    root.appendChild(card);
  });
}

function renderImageGrid(id, items) {
  const root = document.getElementById(id);
  root.innerHTML = "";

  if (!items.length) {
    root.appendChild(renderEmpty("当前筛选条件下没有图片资源。"));
    return;
  }

  items.forEach((src) => {
    const wrapper = document.createElement("button");
    wrapper.className = "image-tile image-button";
    wrapper.type = "button";
    wrapper.dataset.src = src;
    wrapper.dataset.caption = src.split("/").pop();
    wrapper.appendChild(buildPreviewImage(src, src.split("/").pop()));
    wrapper.addEventListener("click", openLightboxFromButton);
    root.appendChild(wrapper);
  });
}

function renderCaption(filteredAlerts) {
  const caption = document.getElementById("alerts-caption");
  const total = filteredAlerts.length;
  const allAlerts = state.raw?.alerts?.length || 0;

  if (total === allAlerts) {
    caption.textContent = `当前展示全部 ${total} 条告警记录。`;
    return;
  }

  caption.textContent = `当前筛选后剩余 ${total} 条告警记录。`;
}

function deriveDetectionImages(filteredAlerts, fallbackImages) {
  const fromAlerts = filteredAlerts.map((item) => item.detection_image_path).filter(Boolean);
  return fromAlerts.length ? uniqueValuesFromArray(fromAlerts) : fallbackImages;
}

function applyFilters(alerts) {
  return alerts.filter((alert) => {
    if (state.filters.eventType !== "all" && alert.event_type !== state.filters.eventType) return false;
    if (state.filters.cameraId !== "all" && alert.camera_id !== state.filters.cameraId) return false;
    if (state.filters.severity !== "all" && alert.severity !== state.filters.severity) return false;
    return true;
  });
}

function uniqueValues(items, key) {
  return [...new Set(items.map((item) => item[key]).filter(Boolean))].sort();
}

function uniqueValuesFromArray(items) {
  return [...new Set(items)];
}

function buildPreviewImage(src, alt) {
  const image = document.createElement("img");
  image.src = src;
  image.alt = alt;
  image.addEventListener("click", (event) => {
    event.stopPropagation();
    openLightbox(src, alt);
  });
  return image;
}

function appendLink(root, label, href) {
  if (!href) {
    return;
  }

  const link = document.createElement("a");
  link.href = href;
  link.target = "_blank";
  link.rel = "noreferrer";
  link.textContent = label;
  root.appendChild(link);
}

function renderEmpty(text) {
  const div = document.createElement("div");
  div.className = "empty";
  div.textContent = text;
  return div;
}

function setupLightbox() {
  const lightbox = document.getElementById("lightbox");
  const closeButton = document.getElementById("lightbox-close");

  closeButton.addEventListener("click", () => lightbox.close());
  lightbox.addEventListener("click", (event) => {
    if (event.target === lightbox) {
      lightbox.close();
    }
  });
}

function openLightboxFromButton(event) {
  const button = event.currentTarget;
  openLightbox(button.dataset.src, button.dataset.caption);
}

function openLightbox(src, caption) {
  const lightbox = document.getElementById("lightbox");
  document.getElementById("lightbox-image").src = src;
  document.getElementById("lightbox-caption").textContent = caption || "";
  if (!lightbox.open) {
    lightbox.showModal();
  }
}

function startAutoRefresh() {
  stopAutoRefresh();
  state.autoRefreshTimer = window.setInterval(() => {
    loadDashboard().catch(handleLoadError);
  }, state.autoRefreshMs);
}

function stopAutoRefresh() {
  if (state.autoRefreshTimer !== null) {
    window.clearInterval(state.autoRefreshTimer);
    state.autoRefreshTimer = null;
  }
}

function exportFilteredAlerts(format) {
  if (!state.raw) {
    return;
  }

  const rows = applyFilters(state.raw.alerts);
  const timestamp = new Date().toISOString().replaceAll(":", "-");

  if (format === "json") {
    downloadFile(
      JSON.stringify(rows, null, 2),
      `alerts-export-${timestamp}.json`,
      "application/json;charset=utf-8",
    );
    return;
  }

  const headers = [
    "alert_id",
    "run_id",
    "timestamp",
    "event_type",
    "camera_id",
    "severity",
    "detection_score",
    "summary",
    "alert_image_path",
    "detection_image_path",
    "record_path",
  ];
  const csv = [
    headers.join(","),
    ...rows.map((row) =>
      headers
        .map((header) => escapeCsvCell(row[header]))
        .join(","),
    ),
  ].join("\n");
  downloadFile(csv, `alerts-export-${timestamp}.csv`, "text/csv;charset=utf-8");
}

function escapeCsvCell(value) {
  const text = value == null ? "" : String(value);
  return `"${text.replaceAll('"', '""')}"`;
}

function downloadFile(content, fileName, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = fileName;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

function formatDate(value) {
  if (!value) {
    return "unknown time";
  }

  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return value;
  }
  return date.toLocaleString("zh-CN");
}

function handleLoadError(error) {
  stopAutoRefresh();
  document.getElementById("auto-refresh").checked = false;
  const root = document.getElementById("alerts");
  root.innerHTML = "";
  root.appendChild(renderEmpty(`加载失败: ${error.message}`));
  document.getElementById("refresh-time").textContent = "加载失败";
}

initDashboard();
