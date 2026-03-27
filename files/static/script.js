/* ════════════════════════════════════════════
   CardioSense AI — Frontend v2
════════════════════════════════════════════ */

const FEATURE_DESC = {
  HRV_SDNN:       "Std. deviation of RR intervals — overall heart rate variability",
  HRV_RMSSD:      "Root mean square of successive RR differences — short-term HRV",
  HRV_pNN50:      "% of successive RR intervals differing by more than 50 ms",
  HRV_SampEn:     "Sample Entropy — measures signal irregularity and complexity",
  HRV_ApEn:       "Approximate Entropy — measure of regularity in the RR signal",
  HRV_DFA_alpha1: "Detrended Fluctuation Analysis α₁ — short-range scaling exponent",
  HRV_DFA_alpha2: "Detrended Fluctuation Analysis α₂ — long-range scaling exponent",
  HRV_SD1:        "Poincaré SD1 — short-term beat-to-beat variability",
  HRV_SD2:        "Poincaré SD2 — long-term beat-to-beat variability",
  HRV_SD1SD2:     "SD1/SD2 ratio — index of autonomic nervous system balance",
};

/* ── DOM refs ── */
const fileInput     = document.getElementById("fileInput");
const dropZone      = document.getElementById("dropZone");
const fileNameEl    = document.getElementById("fileName");
const analyzeBtn    = document.getElementById("analyzeBtn");
const spinner       = document.getElementById("spinner");
const btnText       = analyzeBtn.querySelector(".btn-text");
const uploadSection = document.getElementById("uploadSection");
const resultSection = document.getElementById("resultSection");
const errorBox      = document.getElementById("errorBox");
const errorMsg      = document.getElementById("errorMsg");

let ecgChartInst   = null;
let gaugeChartInst = null;

/* ── File handling ── */
fileInput.addEventListener("change", () => {
  const f = fileInput.files[0];
  if (f) { fileNameEl.textContent = f.name; analyzeBtn.disabled = false; }
});

dropZone.addEventListener("click", () => fileInput.click());

dropZone.addEventListener("dragover", e => {
  e.preventDefault(); dropZone.classList.add("drag-over");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
dropZone.addEventListener("drop", e => {
  e.preventDefault(); dropZone.classList.remove("drag-over");
  const f = e.dataTransfer.files[0];
  if (f) {
    // Assign dropped file to input
    const dt = new DataTransfer();
    dt.items.add(f);
    fileInput.files = dt.files;
    fileNameEl.textContent = f.name;
    analyzeBtn.disabled = false;
  }
});

/* ── Analyze ── */
analyzeBtn.addEventListener("click", async () => {
  const file = fileInput.files[0];
  if (!file) return;

  btnText.textContent = "Analyzing…";
  spinner.style.display = "inline-block";
  analyzeBtn.disabled = true;
  errorBox.style.display = "none";
  resultSection.style.display = "none";

  const formData = new FormData();
  formData.append("file", file);

  try {
    const res  = await fetch("/predict", { method: "POST", body: formData });
    const data = await res.json();

    if (!res.ok || data.error) {
      showError(data.message || data.error || "Unknown error");
      return;
    }

    renderResults(data);
    uploadSection.style.display = "none";
    resultSection.style.display = "flex";
    window.scrollTo({ top: 0, behavior: "smooth" });

  } catch (err) {
    showError("Network error: " + err.message);
  } finally {
    btnText.textContent = "Analyze ECG";
    spinner.style.display = "none";
    analyzeBtn.disabled = false;
  }
});

/* ── Reset ── */
document.getElementById("resetBtn").addEventListener("click", () => {
  resultSection.style.display = "none";
  uploadSection.style.display = "flex";
  fileInput.value = "";
  fileNameEl.textContent = "No file selected";
  analyzeBtn.disabled = true;
  errorBox.style.display = "none";
  window.scrollTo({ top: 0, behavior: "smooth" });
});

/* ══════════════════════════════════════════════
   RENDER RESULTS
══════════════════════════════════════════════ */
function renderResults(data) {
  const { prediction, risk_score, risk_tier, risk_color,
          features, ecg_data, normal_prob, anomaly_prob } = data;

  /* Banner */
  const banner = document.getElementById("resultBanner");
  banner.className = "result-banner " + risk_color;

  const iconEl = document.getElementById("resultIconCircle");
  iconEl.textContent = risk_color === "green" ? "✓" : risk_color === "orange" ? "!" : "✕";
  iconEl.style.fontFamily = "var(--font-head)";
  iconEl.style.fontWeight = "700";
  iconEl.style.fontSize   = "1.4rem";

  document.getElementById("resultLabel").textContent    = prediction;
  document.getElementById("resultRiskTier").textContent = risk_tier;
  document.getElementById("resultScore").textContent    = (risk_score * 100).toFixed(1) + "%";
  document.getElementById("gaugeLabel").textContent     = risk_tier;

  /* Gauge */
  renderGauge(risk_score, risk_color);

  /* Confidence bars — animate after brief delay */
  const np = (normal_prob * 100).toFixed(1);
  const ap = (anomaly_prob * 100).toFixed(1);
  document.getElementById("normalProbVal").textContent  = np + "%";
  document.getElementById("anomalyProbVal").textContent = ap + "%";
  setTimeout(() => {
    document.getElementById("normalBar").style.width  = np + "%";
    document.getElementById("anomalyBar").style.width = ap + "%";
  }, 120);

  /* Interpretation */
  let interpret;
  if (risk_score < 0.30) {
    interpret = "<strong>Low anomaly probability.</strong> ECG rhythm appears normal. No immediate clinical concern indicated.";
  } else if (risk_score < 0.60) {
    interpret = "<strong>Moderate irregularity detected.</strong> Some HRV features deviate from normal range. Continued monitoring is recommended.";
  } else {
    interpret = "<strong>High likelihood of abnormal rhythm.</strong> Significant nonlinear dynamics anomaly detected. Clinical evaluation is strongly advised.";
  }
  document.getElementById("interpretationText").innerHTML = interpret;

  /* ECG chart */
  if (ecg_data && ecg_data.length > 0) renderECG(ecg_data);

  /* HRV table */
  renderHRVTable(features);
}

/* ── Gauge (half-doughnut) ── */
function renderGauge(value, color) {
  const ctx = document.getElementById("gaugeChart").getContext("2d");
  if (gaugeChartInst) gaugeChartInst.destroy();

  const fillColor = color === "green" ? "#00dfa0" : color === "orange" ? "#ff9f1c" : "#ff3d5a";

  gaugeChartInst = new Chart(ctx, {
    type: "doughnut",
    data: {
      datasets: [{
        data: [value, 1 - value, 1],
        backgroundColor: [fillColor, "#1a2840", "transparent"],
        borderWidth: 0,
        borderRadius: 3,
      }]
    },
    options: {
      rotation: -90,
      circumference: 180,
      cutout: "74%",
      plugins: { tooltip: { enabled: false }, legend: { display: false } },
      animation: { duration: 900, easing: "easeOutQuart" },
    },
    plugins: [{
      id: "centerText",
      afterDraw(chart) {
        const { ctx: c, chartArea: { left, right, bottom } } = chart;
        const cx = (left + right) / 2;
        c.save();
        c.font = "600 22px 'DM Mono', monospace";
        c.fillStyle = "#ffffff";
        c.textAlign = "center";
        c.textBaseline = "bottom";
        c.fillText((value * 100).toFixed(0) + "%", cx, bottom - 4);
        c.restore();
      }
    }]
  });
}

/* ── ECG line chart ── */
function renderECG(samples) {
  const ctx = document.getElementById("ecgChart").getContext("2d");
  if (ecgChartInst) ecgChartInst.destroy();

  ecgChartInst = new Chart(ctx, {
    type: "line",
    data: {
      labels: samples.map((_, i) => i),
      datasets: [{
        data: samples,
        borderColor: "#00d4ff",
        borderWidth: 1.4,
        pointRadius: 0,
        tension: 0.25,
        fill: {
          target: "origin",
          above: "rgba(0,212,255,0.04)",
          below: "rgba(0,212,255,0.02)",
        },
      }]
    },
    options: {
      responsive: true,
      animation: { duration: 700 },
      plugins: { legend: { display: false }, tooltip: { enabled: false } },
      scales: {
        x: { display: false },
        y: {
          grid: { color: "rgba(26,40,64,0.8)" },
          ticks: { color: "#4e6e8a", font: { family: "'DM Mono'", size: 10 }, maxTicksLimit: 5 },
          border: { color: "transparent" },
        }
      }
    }
  });
}

/* ── HRV table ── */
function renderHRVTable(features) {
  const tbody = document.getElementById("hrvTableBody");
  tbody.innerHTML = Object.entries(features).map(([key, val]) => `
    <tr>
      <td>${key}</td>
      <td>${typeof val === "number" ? val.toFixed(4) : val}</td>
      <td>${FEATURE_DESC[key] || "—"}</td>
    </tr>
  `).join("");
}

/* ── Error ── */
function showError(msg) {
  errorBox.style.display = "block";
  errorMsg.textContent = msg;
}