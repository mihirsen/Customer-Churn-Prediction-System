const API = window.location.origin;
let currentPage = 1;
let searchTerm = "";
let searchTimer = null;
let charts = {};
let healthData = {};

const CHURN_COLORS = { No: "#3b82f6", Yes: "#ef4444" };

function formatNum(value, fallback = "0") {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return fallback;
  }
  return Number(value).toLocaleString();
}

function formatPct(value, fallback = "—") {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return fallback;
  }
  return `${value}%`;
}

async function fetchJSON(path) {
  const res = await fetch(`${API}${path}`);
  const contentType = res.headers.get("content-type") || "";
  if (!contentType.includes("application/json")) {
    throw new Error("Backend returned invalid response. Restart run_app.bat and refresh the page.");
  }
  const data = await res.json();
  if (!res.ok) {
    throw new Error(typeof data.detail === "string" ? data.detail : "Request failed");
  }
  return data;
}

function showError(containerId, message) {
  const el = document.getElementById(containerId);
  if (el) el.innerHTML = `<div class="error-banner">${message}</div>`;
}

function clearError(containerId) {
  const el = document.getElementById(containerId);
  if (el) el.innerHTML = "";
}

function tagHtml(value) {
  const cls = value === "Yes" ? "yes" : "no";
  return `<span class="tag ${cls}">${value}</span>`;
}

function correctIcon(isCorrect) {
  return isCorrect
    ? '<span class="correct" title="Correct">✓</span>'
    : '<span class="wrong" title="Incorrect">✗</span>';
}

function initNavigation() {
  const titles = {
    overview: ["Overview", "End-to-end churn prediction powered by Scikit-learn & XGBoost"],
    data: ["Customer Data", "Browse records from your data folder"],
    models: ["Model Performance", "Random Forest vs XGBoost evaluation metrics"],
    eda: ["EDA Insights", "Matplotlib & Seaborn visualizations from the pipeline"],
    predictions: ["Live Predictions", "Compare model outputs on real customers"],
  };

  const loaders = {
    overview: loadOverview,
    data: () => loadCustomers(1),
    models: loadModels,
    eda: loadEda,
    predictions: loadPredictions,
  };

  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const section = btn.dataset.section;
      document.querySelectorAll(".nav-item").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".section").forEach((s) => s.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`section-${section}`).classList.add("active");
      document.getElementById("page-title").textContent = titles[section][0];
      document.getElementById("page-subtitle").textContent = titles[section][1];
      try {
        await loaders[section]();
      } catch (err) {
        showError(`${section}-error`, err.message);
      }
    });
  });
}

async function checkHealth() {
  try {
    healthData = await fetchJSON("/api/health");
    document.getElementById("backend-status").textContent = `Online · ${healthData.data_file || "data ready"}`;
    document.getElementById("status-dot").classList.remove("offline");
  } catch {
    document.getElementById("backend-status").textContent = "Backend offline";
    document.getElementById("status-dot").classList.add("offline");
  }
}

async function loadOverview() {
  clearError("overview-error");
  const data = await fetchJSON("/api/overview");

  document.getElementById("kpi-grid").innerHTML = `
    <div class="kpi-card highlight">
      <div class="label">Total Customers</div>
      <div class="value">${formatNum(data.total_customers)}</div>
      <div class="sub">Source: ${data.data_file || "data/customer_data.csv"}</div>
    </div>
    <div class="kpi-card">
      <div class="label">Churn Rate</div>
      <div class="value">${formatPct(data.churn_rate_pct)}</div>
      <div class="sub">${formatNum(data.churn_count)} churned · ${formatNum(data.no_churn_count)} retained</div>
    </div>
    <div class="kpi-card">
      <div class="label">Features Used</div>
      <div class="value">${formatNum(data.total_features)}</div>
      <div class="sub">${formatNum(data.duplicates_removed)} duplicates removed · ${formatNum(data.clean_customers ?? data.total_customers)} clean rows</div>
    </div>
    <div class="kpi-card">
      <div class="label">Best Model</div>
      <div class="value">${data.best_model || "Run pipeline"}</div>
      <div class="sub">${data.best_f1_pct != null ? `F1 Score: ${data.best_f1_pct}%` : "Metrics not generated yet"}</div>
    </div>
  `;

  const [churn, contract, tenure] = await Promise.all([
    fetchJSON("/api/churn-distribution"),
    fetchJSON("/api/contract-churn"),
    fetchJSON("/api/tenure-stats"),
  ]);

  renderChurnChart(churn);
  renderContractChart(contract);
  renderTenureChart(tenure);
}

function chartDefaults() {
  Chart.defaults.color = "#8b9cb3";
  Chart.defaults.borderColor = "#2d3a4f";
  Chart.defaults.font.family = "Inter, sans-serif";
}

function renderChurnChart(data) {
  const ctx = document.getElementById("churnChart");
  if (!ctx || !data?.labels?.length) return;
  if (charts.churn) charts.churn.destroy();
  charts.churn = new Chart(ctx, {
    type: "doughnut",
    data: {
      labels: data.labels.map((l) => (l === "Yes" ? "Churned" : "Retained")),
      datasets: [{
        data: data.values,
        backgroundColor: data.labels.map((l) => CHURN_COLORS[l] || "#888"),
        borderWidth: 0,
      }],
    },
    options: {
      plugins: { legend: { position: "bottom" } },
      cutout: "65%",
    },
  });
}

function renderContractChart(data) {
  const ctx = document.getElementById("contractChart");
  if (!ctx || !data?.labels?.length) return;
  if (charts.contract) charts.contract.destroy();
  charts.contract = new Chart(ctx, {
    type: "bar",
    data: {
      labels: data.labels,
      datasets: [{
        label: "Churn Rate %",
        data: data.churn_rates,
        backgroundColor: "#6366f1",
        borderRadius: 6,
      }],
    },
    options: {
      plugins: { legend: { display: false } },
      scales: { y: { beginAtZero: true, max: 100, ticks: { callback: (v) => v + "%" } } },
    },
  });
}

function renderTenureChart(data) {
  const ctx = document.getElementById("tenureChart");
  if (!ctx || !data?.labels?.length) return;
  if (charts.tenure) charts.tenure.destroy();
  charts.tenure = new Chart(ctx, {
    type: "line",
    data: {
      labels: data.labels,
      datasets: [
        { label: "Churned", data: data.churned, borderColor: "#ef4444", backgroundColor: "rgba(239,68,68,0.1)", tension: 0.3, fill: true },
        { label: "Retained", data: data.stayed, borderColor: "#10b981", backgroundColor: "rgba(16,185,129,0.1)", tension: 0.3, fill: true },
      ],
    },
    options: { plugins: { legend: { position: "bottom" } }, scales: { y: { beginAtZero: true } } },
  });
}

async function loadCustomers(page = 1) {
  clearError("data-error");
  currentPage = page;
  const filter = document.getElementById("churn-filter").value;
  const params = new URLSearchParams({
    page: String(page),
    page_size: "15",
    churn_filter: filter,
    search: searchTerm,
  });

  const data = await fetchJSON(`/api/customers?${params}`);
  const thead = document.querySelector("#data-table thead");
  const tbody = document.querySelector("#data-table tbody");

  if (!data.rows.length) {
    thead.innerHTML = "";
    tbody.innerHTML = `<tr><td class="loading-cell">No records found for this filter.</td></tr>`;
  } else {
    thead.innerHTML = `<tr>${data.columns.map((c) => `<th>${c}</th>`).join("")}</tr>`;
    tbody.innerHTML = data.rows
      .map(
        (row) =>
          `<tr>${data.columns
            .map((c) => {
              const val = row[c] ?? "";
              return c === "Churn" ? `<td>${tagHtml(val)}</td>` : `<td>${val}</td>`;
            })
            .join("")}</tr>`
      )
      .join("");
  }

  document.getElementById("page-info").textContent =
    `Page ${data.page || 1} of ${data.total_pages || 1} · ${formatNum(data.total_rows)} records`;
  document.getElementById("prev-page").disabled = data.page <= 1;
  document.getElementById("next-page").disabled = data.page >= data.total_pages;
}

async function loadModels() {
  clearError("models-error");
  const data = await fetchJSON("/api/model-metrics");
  if (!data?.models?.length) {
    throw new Error("No model metrics available. Run run_pipeline.bat first.");
  }
  const bestF1 = Math.max(...data.models.map((m) => m.f1 ?? 0));

  document.getElementById("model-cards").innerHTML = data.models
    .map(
      (m) => `
    <div class="model-card ${m.f1 === bestF1 ? "best" : ""}">
      <h4>${m.model} ${m.f1 === bestF1 ? '<span class="best-badge">Best F1</span>' : ""}</h4>
      <div class="metric-row"><span>Accuracy</span><strong>${m.accuracy}%</strong></div>
      <div class="metric-row"><span>Precision</span><strong>${m.precision}%</strong></div>
      <div class="metric-row"><span>Recall</span><strong>${m.recall}%</strong></div>
      <div class="metric-row"><span>F1 Score</span><strong>${m.f1}%</strong></div>
      <div class="metric-row"><span>ROC AUC</span><strong>${m.roc_auc}%</strong></div>
    </div>`
    )
    .join("");

  const ctx = document.getElementById("metricsChart");
  if (charts.metrics) charts.metrics.destroy();
  charts.metrics = new Chart(ctx, {
    type: "radar",
    data: {
      labels: ["Accuracy", "Precision", "Recall", "F1", "ROC AUC"],
      datasets: data.models.map((m, i) => ({
        label: m.model,
        data: [m.accuracy, m.precision, m.recall, m.f1, m.roc_auc],
        borderColor: i === 0 ? "#3b82f6" : "#10b981",
        backgroundColor: i === 0 ? "rgba(59,130,246,0.15)" : "rgba(16,185,129,0.15)",
      })),
    },
    options: { scales: { r: { beginAtZero: true, max: 100, ticks: { stepSize: 20 } } } },
  });

  try {
    const evalData = await fetchJSON("/api/evaluation-images");
    const roc = evalData.images.find((img) => img.name.toLowerCase().includes("roc"));
    if (roc) {
      document.getElementById("eval-chart-card").style.display = "block";
      document.getElementById("roc-image").src = `${roc.url}?t=${Date.now()}`;
    }
  } catch {
    document.getElementById("eval-chart-card").style.display = "none";
  }
}

async function loadEda() {
  clearError("eda-error");
  const data = await fetchJSON("/api/eda-images");
  const grid = document.getElementById("eda-grid");

  if (!data.images.length) {
    grid.innerHTML = `<div class="error-banner">No EDA plots found. Run <strong>run_pipeline.bat</strong> to generate Matplotlib charts.</div>`;
    return;
  }

  grid.innerHTML = data.images
    .map(
      (img) => `
    <div class="eda-item">
      <img src="${img.url}?t=${Date.now()}" alt="${img.name}" loading="lazy" />
      <p>${img.name}</p>
    </div>`
    )
    .join("");
}

async function loadPredictions() {
  clearError("predictions-error");
  const tbody = document.querySelector("#predict-table tbody");
  tbody.innerHTML = `<tr><td colspan="9" class="loading-cell">Loading predictions...</td></tr>`;

  const data = await fetchJSON("/api/predict?limit=10");
  if (!data?.predictions?.length) {
    tbody.innerHTML = `<tr><td colspan="9" class="loading-cell">No predictions available. Run run_pipeline.bat first.</td></tr>`;
    return;
  }

  tbody.innerHTML = data.predictions
    .map(
      (p) => `
    <tr>
      <td><code>${p.customer_id}</code></td>
      <td>${p.contract}</td>
      <td>${p.tenure} mo</td>
      <td>$${p.monthly_charges}</td>
      <td>${tagHtml(p.actual_churn)}</td>
      <td>${tagHtml(p.rf_prediction)} ${correctIcon(p.rf_correct)}</td>
      <td>${p.rf_probability}%</td>
      <td>${tagHtml(p.xgb_prediction)} ${correctIcon(p.xgb_correct)}</td>
      <td>${p.xgb_probability}%</td>
    </tr>`
    )
    .join("");
}

function bindEvents() {
  document.getElementById("prev-page").addEventListener("click", () => {
    if (currentPage > 1) loadCustomers(currentPage - 1).catch((e) => showError("data-error", e.message));
  });
  document.getElementById("next-page").addEventListener("click", () => {
    loadCustomers(currentPage + 1).catch((e) => showError("data-error", e.message));
  });
  document.getElementById("churn-filter").addEventListener("change", () => {
    loadCustomers(1).catch((e) => showError("data-error", e.message));
  });
  document.getElementById("search-input").addEventListener("input", (e) => {
    searchTerm = e.target.value;
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => {
      loadCustomers(1).catch((err) => showError("data-error", err.message));
    }, 350);
  });
  document.getElementById("refresh-predictions").addEventListener("click", () => {
    loadPredictions().catch((e) => showError("predictions-error", e.message));
  });
}

async function loadSectionSafe(name, loader) {
  try {
    await loader();
  } catch (err) {
    showError(`${name}-error`, err.message);
  }
}

async function init() {
  chartDefaults();
  initNavigation();
  bindEvents();
  await checkHealth();

  await loadSectionSafe("overview", loadOverview);
  await loadSectionSafe("data", () => loadCustomers(1));
  await loadSectionSafe("models", loadModels);
  await loadSectionSafe("eda", loadEda);
  await loadSectionSafe("predictions", loadPredictions);
}

init();
