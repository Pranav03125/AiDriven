/* ════════════════════════════════════════════
   CardioSense AI — Enhanced Frontend
   NEW: Window breakdown, Poincaré, Frequency,
   Radar chart, RR tachogram, ECG playback,
   Zoom/pan, Risk history, PDF export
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
const themeToggle   = document.getElementById("themeToggle");
const exportPdfBtn  = document.getElementById("exportPdfBtn");

/* ── Chart instances ── */
let ecgChartInst = null;
let gaugeChartInst = null;
let windowChartInst = null;
let rrTachogramChartInst = null;
let poincareChartInst = null;
let frequencyChartInst = null;
let radarChartInst = null;
let historyChartInst = null;

/* ── Global data ── */
let currentData = null;
let currentWindowIndex = 0;
let ecgAnimationFrame = null;

/* ════════════════════════════════════════════
   THEME TOGGLE
════════════════════════════════════════════ */
const html     = document.documentElement;
const iconMoon = themeToggle.querySelector(".icon-moon");
const iconSun  = themeToggle.querySelector(".icon-sun");

const savedTheme = localStorage.getItem("cardiosense-theme") || "dark";
html.setAttribute("data-theme", savedTheme);
updateThemeIcon(savedTheme);

themeToggle.addEventListener("click", () => {
  const current = html.getAttribute("data-theme");
  const next    = current === "dark" ? "light" : "dark";
  html.setAttribute("data-theme", next);
  localStorage.setItem("cardiosense-theme", next);
  updateThemeIcon(next);
  if (resultSection.style.display !== "none") {
    redrawChartColors();
  }
});

function updateThemeIcon(theme) {
  if (theme === "dark") {
    iconMoon.style.display = "block";
    iconSun.style.display  = "none";
  } else {
    iconMoon.style.display = "none";
    iconSun.style.display  = "block";
  }
}

function getCSSVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

/* ── File handling ── */
fileInput.addEventListener("change", () => {
  const f = fileInput.files[0];
  if (f) { fileNameEl.textContent = f.name; analyzeBtn.disabled = false; }
});

dropZone.addEventListener("click", () => fileInput.click());
dropZone.addEventListener("dragover",  e => { e.preventDefault(); dropZone.classList.add("drag-over"); });
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
dropZone.addEventListener("drop", e => {
  e.preventDefault(); dropZone.classList.remove("drag-over");
  const f = e.dataTransfer.files[0];
  if (f) {
    const dt = new DataTransfer(); dt.items.add(f);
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

    currentData = data;
    currentWindowIndex = 0;
    renderResults(data);
    uploadSection.style.display = "none";
    resultSection.style.display = "flex";
    window.scrollTo({ top: 0, behavior: "smooth" });

    // Load history
    loadHistory();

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
  currentData = null;
  currentWindowIndex = 0;
  if (ecgAnimationFrame) cancelAnimationFrame(ecgAnimationFrame);
  window.scrollTo({ top: 0, behavior: "smooth" });
});

/* ════════════════════════════════════════════
   RENDER RESULTS
════════════════════════════════════════════ */
function renderResults(data) {
  const { prediction, risk_score, risk_tier, risk_color,
          features, ecg_data, normal_prob, anomaly_prob,
          pipeline_stats, window_analysis, poincare_data,
          frequency_data, rpeak_locations } = data;

  /* Banner */
  const banner = document.getElementById("resultBanner");
  banner.className = "result-banner " + risk_color;
  const iconEl = document.getElementById("resultIconCircle");
  iconEl.textContent = risk_color === "green" ? "✓" : risk_color === "orange" ? "!" : "✕";
  iconEl.style.fontFamily = "'Syne', sans-serif";
  iconEl.style.fontWeight = "700";
  iconEl.style.fontSize   = "1.4rem";
  document.getElementById("resultLabel").textContent    = prediction;
  document.getElementById("resultRiskTier").textContent = risk_tier;
  document.getElementById("resultScore").textContent    = (risk_score * 100).toFixed(1) + "%";
  document.getElementById("gaugeLabel").textContent     = risk_tier;

  /* Gauge */
  renderGauge(risk_score, risk_color);

  /* Confidence bars */
  const np = (normal_prob  * 100).toFixed(1);
  const ap = (anomaly_prob * 100).toFixed(1);
  document.getElementById("normalProbVal").textContent  = np + "%";
  document.getElementById("anomalyProbVal").textContent = ap + "%";
  setTimeout(() => {
    document.getElementById("normalBar").style.width  = np + "%";
    document.getElementById("anomalyBar").style.width = ap + "%";
  }, 120);

  /* Interpretation */
  let interpret;
  if (risk_score < 0.30)
    interpret = "<strong>Low anomaly probability.</strong> ECG rhythm appears normal. No immediate clinical concern indicated.";
  else if (risk_score < 0.60)
    interpret = "<strong>Moderate irregularity detected.</strong> Some HRV features deviate from normal range. Continued monitoring is recommended.";
  else
    interpret = "<strong>High likelihood of abnormal rhythm.</strong> Significant nonlinear dynamics anomaly detected. Clinical evaluation is strongly advised.";
  document.getElementById("interpretationText").innerHTML = interpret;

  /* Pipeline stats */
  if (pipeline_stats) renderPipelineStats(pipeline_stats);

  /* Window-by-window analysis */
  if (window_analysis && window_analysis.length > 0) {
    renderWindowChart(window_analysis);
    updateWindowDetails(window_analysis[currentWindowIndex]);
    document.getElementById("windowIndicator").textContent = 
      `Window ${currentWindowIndex + 1} of ${window_analysis.length}`;
  }

  /* ECG chart with R-peaks */
  if (ecg_data && ecg_data.length > 0) {
    renderECG(ecg_data, rpeak_locations);
  }

  /* RR Tachogram */
  if (pipeline_stats && pipeline_stats.rr_tachogram) {
    renderRRTachogram(pipeline_stats.rr_tachogram);
  }

  /* Poincaré Plot */
  if (poincare_data) renderPoincareePlot(poincare_data);

  /* Frequency Domain */
  if (frequency_data) renderFrequencyDomain(frequency_data);

  /* HRV Radar Chart */
  if (features) renderRadarChart(features);

  /* HRV table */
  renderHRVTable(features);
}

/* ════════════════════════════════════════════
   PIPELINE STATS
════════════════════════════════════════════ */
function renderPipelineStats(ps) {
  document.getElementById("ps-duration").textContent = ps.total_duration_sec ?? "—";
  document.getElementById("ps-fs").textContent       = ps.sampling_rate_hz   ?? "—";
  document.getElementById("ps-samples").textContent  = (ps.total_samples ?? 0).toLocaleString();
  document.getElementById("ps-windows").textContent  = ps.windows_processed  ?? "—";
  document.getElementById("ps-rpeaks").textContent  = (ps.r_peak_count ?? 0).toLocaleString();
  document.getElementById("ps-bpm").textContent     = ps.mean_bpm ?? "—";
  document.getElementById("ps-bpm-min").textContent = ps.min_bpm  ?? "—";
  document.getElementById("ps-bpm-max").textContent = ps.max_bpm  ?? "—";
  document.getElementById("ps-rrcount").textContent = (ps.rr_count ?? 0).toLocaleString();
  document.getElementById("ps-rr-mean").textContent = ps.rr_mean_ms ?? "—";
  document.getElementById("ps-rr-min").textContent  = ps.rr_min_ms  ?? "—";
  document.getElementById("ps-rr-max").textContent  = ps.rr_max_ms  ?? "—";
}

/* ════════════════════════════════════════════
   WINDOW-BY-WINDOW ANALYSIS
════════════════════════════════════════════ */
function renderWindowChart(windows) {
  const ctx = document.getElementById("windowChart").getContext("2d");
  if (windowChartInst) windowChartInst.destroy();

  const labels = windows.map((w, i) => `W${i + 1}`);
  const risks = windows.map(w => w.risk_score * 100);
  const colors = risks.map(r => 
    r < 30 ? getCSSVar("--green") : r < 60 ? getCSSVar("--orange") : getCSSVar("--red")
  );

  windowChartInst = new Chart(ctx, {
    type: "bar",
    data: {
      labels: labels,
      datasets: [{
        label: "Risk %",
        data: risks,
        backgroundColor: colors,
        borderColor: colors,
        borderWidth: 1.5,
        borderRadius: 4,
      }]
    },
    options: {
      responsive: true,
      animation: { duration: 700 },
      onClick: (e, items) => {
        if (items.length > 0) {
          currentWindowIndex = items[0].index;
          updateWindowDetails(windows[currentWindowIndex]);
          document.getElementById("windowIndicator").textContent = 
            `Window ${currentWindowIndex + 1} of ${windows.length}`;
        }
      },
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: ctx => `${ctx.parsed.y.toFixed(1)}% risk`
          }
        }
      },
      scales: {
        x: {
          grid: { display: false },
          ticks: { color: getCSSVar("--text-dim"), font: { family: "'DM Mono'" } },
        },
        y: {
          grid: { color: "rgba(100,130,160,0.1)" },
          ticks: { 
            color: getCSSVar("--text-dim"), 
            font: { family: "'DM Mono'" },
            callback: v => v + "%"
          },
          max: 100,
        }
      }
    }
  });
}

function updateWindowDetails(window) {
  document.getElementById("windowTimeRange").textContent = 
    `${window.start_time}s – ${window.end_time}s`;
  document.getElementById("windowBeats").textContent = window.beat_count;
  document.getElementById("windowRisk").textContent = 
    `${(window.risk_score * 100).toFixed(1)}%`;
  
  const status = document.getElementById("windowStatus");
  status.textContent = window.prediction;
  status.style.color = window.prediction === "Normal" ? 
    getCSSVar("--green") : getCSSVar("--red");
}

/* Window navigation */
document.getElementById("prevWindowBtn").addEventListener("click", () => {
  if (!currentData || !currentData.window_analysis) return;
  const windows = currentData.window_analysis;
  currentWindowIndex = Math.max(0, currentWindowIndex - 1);
  updateWindowDetails(windows[currentWindowIndex]);
  document.getElementById("windowIndicator").textContent = 
    `Window ${currentWindowIndex + 1} of ${windows.length}`;
  
  // Highlight current bar
  if (windowChartInst) {
    windowChartInst.setActiveElements([{datasetIndex: 0, index: currentWindowIndex}]);
    windowChartInst.update();
  }
});

document.getElementById("nextWindowBtn").addEventListener("click", () => {
  if (!currentData || !currentData.window_analysis) return;
  const windows = currentData.window_analysis;
  currentWindowIndex = Math.min(windows.length - 1, currentWindowIndex + 1);
  updateWindowDetails(windows[currentWindowIndex]);
  document.getElementById("windowIndicator").textContent = 
    `Window ${currentWindowIndex + 1} of ${windows.length}`;
  
  if (windowChartInst) {
    windowChartInst.setActiveElements([{datasetIndex: 0, index: currentWindowIndex}]);
    windowChartInst.update();
  }
});

/* ════════════════════════════════════════════
   ECG WITH R-PEAKS & PLAYBACK
════════════════════════════════════════════ */
function renderECG(samples, rpeaks) {
  const ctx = document.getElementById("ecgChart").getContext("2d");
  if (ecgChartInst) ecgChartInst.destroy();

  // Prepare R-peak annotations
  const annotations = rpeaks ? rpeaks.map(idx => ({
    type: 'point',
    xValue: idx,
    yValue: samples[idx],
    backgroundColor: getCSSVar("--red"),
    borderColor: getCSSVar("--red"),
    borderWidth: 2,
    radius: 3,
  })) : [];

  ecgChartInst = new Chart(ctx, {
    type: "line",
    data: {
      labels: samples.map((_, i) => i),
      datasets: [{
        data: samples,
        borderColor: getCSSVar("--accent"),
        borderWidth: 1.4,
        pointRadius: 0,
        tension: 0.25,
        fill: { target: "origin", above: "rgba(0,212,255,0.04)" },
      }]
    },
    options: {
      responsive: true,
      animation: { duration: 700 },
      plugins: {
        legend: { display: false },
        tooltip: { enabled: false },
        zoom: {
          pan: { enabled: true, mode: 'x' },
          zoom: {
            wheel: { enabled: true },
            pinch: { enabled: true },
            mode: 'x',
          }
        },
        annotation: { annotations: annotations }
      },
      scales: {
        x: { display: false },
        y: {
          grid: { color: "rgba(100,130,160,0.1)" },
          ticks: { 
            color: getCSSVar("--text-dim"), 
            font: { family: "'DM Mono'", size: 10 },
            maxTicksLimit: 5
          },
        }
      }
    }
  });
}

/* ECG Playback Animation */
let playbackIndex = 0;
let isPlaying = false;

document.getElementById("playEcgBtn").addEventListener("click", () => {
  if (!currentData || !currentData.ecg_data) return;
  
  if (isPlaying) {
    isPlaying = false;
    if (ecgAnimationFrame) cancelAnimationFrame(ecgAnimationFrame);
    document.getElementById("playEcgBtn").querySelector("svg polygon").setAttribute("points", "5 3 19 12 5 21 5 3");
    return;
  }
  
  isPlaying = true;
  playbackIndex = 0;
  document.getElementById("playEcgBtn").querySelector("svg polygon").setAttribute("points", "6 4 6 20 10 20 10 4 14 4 14 20 18 20 18 4");
  
  const samples = currentData.ecg_data;
  const chunkSize = 20; // samples per frame
  
  function animate() {
    if (!isPlaying || playbackIndex >= samples.length) {
      isPlaying = false;
      playbackIndex = 0;
      document.getElementById("playEcgBtn").querySelector("svg polygon").setAttribute("points", "5 3 19 12 5 21 5 3");
      if (ecgChartInst) {
        ecgChartInst.data.datasets[0].data = samples;
        ecgChartInst.update('none');
      }
      return;
    }
    
    playbackIndex += chunkSize;
    const visibleData = samples.slice(0, playbackIndex);
    
    if (ecgChartInst) {
      ecgChartInst.data.datasets[0].data = visibleData;
      ecgChartInst.data.labels = visibleData.map((_, i) => i);
      ecgChartInst.update('none');
    }
    
    ecgAnimationFrame = requestAnimationFrame(animate);
  }
  
  animate();
});

/* Reset Zoom */
document.getElementById("resetZoomBtn").addEventListener("click", () => {
  if (ecgChartInst) ecgChartInst.resetZoom();
});

/* ════════════════════════════════════════════
   RR TACHOGRAM
════════════════════════════════════════════ */
function renderRRTachogram(tachogram) {
  const ctx = document.getElementById("rrTachogramChart").getContext("2d");
  if (rrTachogramChartInst) rrTachogramChartInst.destroy();

  rrTachogramChartInst = new Chart(ctx, {
    type: "line",
    data: {
      labels: tachogram.time,
      datasets: [{
        label: "RR Interval (ms)",
        data: tachogram.rr,
        borderColor: getCSSVar("--green"),
        borderWidth: 1.2,
        pointRadius: 0,
        tension: 0.3,
        fill: { target: "origin", above: "rgba(0,223,160,0.05)" },
      }]
    },
    options: {
      responsive: true,
      animation: { duration: 600 },
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            title: ctx => `Time: ${ctx[0].label}s`,
            label: ctx => `RR: ${ctx.parsed.y.toFixed(1)} ms`
          }
        }
      },
      scales: {
        x: {
          title: { display: true, text: "Time (seconds)", color: getCSSVar("--text-dim"), font: { family: "'DM Mono'" } },
          grid: { color: "rgba(100,130,160,0.08)" },
          ticks: { color: getCSSVar("--text-dim"), font: { family: "'DM Mono'", size: 9 } },
        },
        y: {
          title: { display: true, text: "RR Interval (ms)", color: getCSSVar("--text-dim"), font: { family: "'DM Mono'" } },
          grid: { color: "rgba(100,130,160,0.1)" },
          ticks: { color: getCSSVar("--text-dim"), font: { family: "'DM Mono'", size: 9 } },
        }
      }
    }
  });
}

/* ════════════════════════════════════════════
   POINCARÉ PLOT
════════════════════════════════════════════ */
function renderPoincareePlot(data) {
  const ctx = document.getElementById("poincareChart").getContext("2d");
  if (poincareChartInst) poincareChartInst.destroy();

  const scatterData = data.x.map((x, i) => ({ x: x, y: data.y[i] }));

  poincareChartInst = new Chart(ctx, {
    type: "scatter",
    data: {
      datasets: [{
        label: "RR(n) vs RR(n+1)",
        data: scatterData,
        backgroundColor: getCSSVar("--accent") + "40",
        borderColor: getCSSVar("--accent"),
        borderWidth: 1,
        pointRadius: 3,
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: true,
      aspectRatio: 1,
      animation: { duration: 700 },
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: ctx => `(${ctx.parsed.x.toFixed(1)}, ${ctx.parsed.y.toFixed(1)}) ms`
          }
        }
      },
      scales: {
        x: {
          title: { display: true, text: "RR(n) ms", color: getCSSVar("--text"), font: { family: "'DM Mono'" } },
          grid: { color: "rgba(100,130,160,0.1)" },
          ticks: { color: getCSSVar("--text-dim"), font: { family: "'DM Mono'" } },
        },
        y: {
          title: { display: true, text: "RR(n+1) ms", color: getCSSVar("--text"), font: { family: "'DM Mono'" } },
          grid: { color: "rgba(100,130,160,0.1)" },
          ticks: { color: getCSSVar("--text-dim"), font: { family: "'DM Mono'" } },
        }
      }
    }
  });

  // Update stats
  document.getElementById("sd1Val").textContent = data.SD1.toFixed(2) + " ms";
  document.getElementById("sd2Val").textContent = data.SD2.toFixed(2) + " ms";
  document.getElementById("sd1sd2Val").textContent = data.SD1_SD2_ratio.toFixed(3);
}

/* ════════════════════════════════════════════
   FREQUENCY DOMAIN
════════════════════════════════════════════ */
function renderFrequencyDomain(data) {
  const ctx = document.getElementById("frequencyChart").getContext("2d");
  if (frequencyChartInst) frequencyChartInst.destroy();

  frequencyChartInst = new Chart(ctx, {
    type: "bar",
    data: {
      labels: ["VLF", "LF", "HF"],
      datasets: [{
        label: "Power (ms²)",
        data: [data.VLF_power, data.LF_power, data.HF_power],
        backgroundColor: [
          getCSSVar("--text-dim") + "60",
          getCSSVar("--orange") + "80",
          getCSSVar("--green") + "80",
        ],
        borderColor: [
          getCSSVar("--text-dim"),
          getCSSVar("--orange"),
          getCSSVar("--green"),
        ],
        borderWidth: 1.5,
        borderRadius: 6,
      }]
    },
    options: {
      responsive: true,
      animation: { duration: 700 },
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: ctx => `${ctx.parsed.y.toFixed(2)} ms²`
          }
        }
      },
      scales: {
        x: {
          grid: { display: false },
          ticks: { color: getCSSVar("--text"), font: { family: "'DM Mono'", weight: "500" } },
        },
        y: {
          title: { display: true, text: "Power (ms²)", color: getCSSVar("--text-dim"), font: { family: "'DM Mono'" } },
          grid: { color: "rgba(100,130,160,0.1)" },
          ticks: { color: getCSSVar("--text-dim"), font: { family: "'DM Mono'" } },
        }
      }
    }
  });

  // Update stats
  document.getElementById("lfVal").textContent = data.LF_power.toFixed(2) + " ms²";
  document.getElementById("hfVal").textContent = data.HF_power.toFixed(2) + " ms²";
  document.getElementById("lfhfVal").textContent = data.LF_HF_ratio.toFixed(2);
}

/* ════════════════════════════════════════════
   RADAR CHART (HRV FEATURES)
════════════════════════════════════════════ */
function renderRadarChart(features) {
  const ctx = document.getElementById("radarChart").getContext("2d");
  if (radarChartInst) radarChartInst.destroy();

  // Normalize features to 0-100 scale for better visualization
  const featureKeys = Object.keys(features);
  const featureValues = Object.values(features);
  
  // Simple min-max normalization
  const maxVal = Math.max(...featureValues);
  const minVal = Math.min(...featureValues);
  const range = maxVal - minVal || 1;
  const normalizedValues = featureValues.map(v => ((v - minVal) / range) * 100);

  radarChartInst = new Chart(ctx, {
    type: "radar",
    data: {
      labels: featureKeys.map(k => k.replace("HRV_", "")),
      datasets: [{
        label: "HRV Features",
        data: normalizedValues,
        backgroundColor: getCSSVar("--accent") + "20",
        borderColor: getCSSVar("--accent"),
        borderWidth: 2,
        pointBackgroundColor: getCSSVar("--accent"),
        pointBorderColor: getCSSVar("--text"),
        pointRadius: 4,
        pointHoverRadius: 6,
      }]
    },
    options: {
      responsive: true,
      animation: { duration: 800 },
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: ctx => {
              const origValue = featureValues[ctx.dataIndex];
              return `${featureKeys[ctx.dataIndex]}: ${origValue.toFixed(4)}`;
            }
          }
        }
      },
      scales: {
        r: {
          beginAtZero: true,
          max: 100,
          ticks: { 
            color: getCSSVar("--text-dim"),
            font: { family: "'DM Mono'", size: 9 },
            stepSize: 25,
          },
          grid: { color: "rgba(100,130,160,0.2)" },
          pointLabels: {
            color: getCSSVar("--text"),
            font: { family: "'DM Mono'", size: 10, weight: "500" },
          },
        }
      }
    }
  });
}

/* ════════════════════════════════════════════
   GAUGE & HRV TABLE (existing functions)
════════════════════════════════════════════ */
function renderGauge(value, color) {
  const ctx = document.getElementById("gaugeChart").getContext("2d");
  if (gaugeChartInst) gaugeChartInst.destroy();

  const fillColor = color === "green" ? getCSSVar("--green") :
                    color === "orange" ? getCSSVar("--orange") : getCSSVar("--red");
  const emptyColor = getCSSVar("--border");

  gaugeChartInst = new Chart(ctx, {
    type: "doughnut",
    data: {
      datasets: [{
        data: [value, 1 - value, 1],
        backgroundColor: [fillColor, emptyColor, "transparent"],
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
        c.fillStyle = getCSSVar("--text");
        c.textAlign = "center";
        c.textBaseline = "bottom";
        c.fillText((value * 100).toFixed(0) + "%", cx, bottom - 4);
        c.restore();
      }
    }]
  });
}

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

/* ════════════════════════════════════════════
   RISK HISTORY
════════════════════════════════════════════ */
async function loadHistory() {
  try {
    const res = await fetch("/history");
    const data = await res.json();
    if (data.history && data.history.length > 0) {
      renderHistoryChart(data.history);
    }
  } catch (err) {
    console.error("Failed to load history:", err);
  }
}

function renderHistoryChart(history) {
  const ctx = document.getElementById("historyChart").getContext("2d");
  if (historyChartInst) historyChartInst.destroy();

  const labels = history.map((h, i) => `#${i + 1}`);
  const risks = history.map(h => h.risk_score * 100);
  const colors = risks.map(r => 
    r < 30 ? getCSSVar("--green") : r < 60 ? getCSSVar("--orange") : getCSSVar("--red")
  );

  historyChartInst = new Chart(ctx, {
    type: "line",
    data: {
      labels: labels,
      datasets: [{
        label: "Risk Score",
        data: risks,
        borderColor: getCSSVar("--accent"),
        backgroundColor: getCSSVar("--accent") + "20",
        borderWidth: 2,
        pointBackgroundColor: colors,
        pointBorderColor: colors,
        pointRadius: 5,
        pointHoverRadius: 7,
        tension: 0.3,
        fill: true,
      }]
    },
    options: {
      responsive: true,
      animation: { duration: 700 },
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            title: ctx => {
              const h = history[ctx[0].dataIndex];
              return h.filename;
            },
            label: ctx => `Risk: ${ctx.parsed.y.toFixed(1)}% (${history[ctx.dataIndex].risk_tier})`
          }
        }
      },
      scales: {
        x: {
          title: { display: true, text: "Analysis #", color: getCSSVar("--text-dim"), font: { family: "'DM Mono'" } },
          grid: { display: false },
          ticks: { color: getCSSVar("--text-dim"), font: { family: "'DM Mono'" } },
        },
        y: {
          title: { display: true, text: "Risk %", color: getCSSVar("--text-dim"), font: { family: "'DM Mono'" } },
          grid: { color: "rgba(100,130,160,0.1)" },
          ticks: { 
            color: getCSSVar("--text-dim"),
            font: { family: "'DM Mono'" },
            callback: v => v + "%"
          },
          max: 100,
        }
      }
    }
  });
}

document.getElementById("clearHistoryBtn").addEventListener("click", async () => {
  if (!confirm("Clear all analysis history?")) return;
  
  try {
    await fetch("/history", { method: "DELETE" });
    if (historyChartInst) {
      historyChartInst.destroy();
      historyChartInst = null;
    }
  } catch (err) {
    console.error("Failed to clear history:", err);
  }
});

/* ════════════════════════════════════════════
   PDF EXPORT
════════════════════════════════════════════ */
exportPdfBtn.addEventListener("click", async () => {
  if (!currentData) return;
  
  exportPdfBtn.disabled = true;
  exportPdfBtn.style.opacity = "0.5";
  
  try {
    const res = await fetch("/export-pdf", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(currentData)
    });
    
    if (!res.ok) throw new Error("PDF generation failed");
    
    const blob = await res.blob();
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `CardioSense_Report_${new Date().toISOString().slice(0,10)}.pdf`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    window.URL.revokeObjectURL(url);
  } catch (err) {
    showError("PDF export failed: " + err.message);
  } finally {
    exportPdfBtn.disabled = false;
    exportPdfBtn.style.opacity = "1";
  }
});

/* ════════════════════════════════════════════
   REDRAW ON THEME CHANGE
════════════════════════════════════════════ */
function redrawChartColors() {
  // Update all chart colors when theme changes
  const charts = [
    ecgChartInst, windowChartInst, rrTachogramChartInst,
    poincareChartInst, frequencyChartInst, radarChartInst, historyChartInst
  ];
  
  charts.forEach(chart => {
    if (chart) chart.update();
  });
}

/* ════════════════════════════════════════════
   ERROR HANDLING
════════════════════════════════════════════ */
function showError(msg) {
  errorBox.style.display = "block";
  errorMsg.textContent = msg;
}