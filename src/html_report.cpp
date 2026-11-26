#include "inferpeak/report.hpp"

#include <sstream>
#include <string>

namespace inferpeak {
namespace {

std::string html_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        switch (c) {
            case '&': out += "&amp;"; break;
            case '<': out += "&lt;"; break;
            case '>': out += "&gt;"; break;
            case '"': out += "&quot;"; break;
            default: out.push_back(c);
        }
    }
    return out;
}

// Escape `</` so embedded JSON inside <script> cannot prematurely close the tag.
std::string script_safe_json(const std::string& raw) {
    std::string out;
    out.reserve(raw.size() + 16);
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '/' && i > 0 && raw[i - 1] == '<') {
            out.push_back('\\');
        }
        out.push_back(raw[i]);
    }
    return out;
}

std::string render_rooflines_json(const RunReport& report) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < report.rooflines.size(); ++i) {
        const auto& r = report.rooflines[i];
        if (i > 0) oss << ",";
        oss << "{\"backend\":\"" << to_string(r.backend) << "\""
            << ",\"device_index\":" << r.device_index
            << ",\"tag\":\"" << to_string(r.backend) << ":" << r.device_index << "\""
            << ",\"name\":\"" << html_escape(r.device_name) << "\""
            << ",\"peak_bw\":" << r.measured_peak_bw_gbps
            << ",\"peak_fp16\":" << r.measured_peak_tflops_fp16
            << ",\"peak_fp32\":" << r.measured_peak_tflops_fp32
            << ",\"ridge_fp16\":" << r.ridge_point_fp16
            << ",\"ridge_fp32\":" << r.ridge_point_fp32
            << ",\"dma_t0\":" << r.dma_startup_latency_us
            << ",\"dma_bw\":" << r.dma_asymp_bw_gbps
            << ",\"launch_us\":" << r.launch_floor_us
            << "}";
    }
    oss << "]";
    return oss.str();
}

std::string render_diff_json(const DiffReport* diff) {
    if (!diff) return "null";
    std::ostringstream oss;
    oss << "{\"base_label\":\"" << html_escape(diff->base_label) << "\""
        << ",\"target_label\":\"" << html_escape(diff->target_label) << "\""
        << ",\"improved\":" << diff->improved_count
        << ",\"regressed\":" << diff->regressed_count
        << ",\"neutral\":" << diff->neutral_count
        << ",\"geomean_speedup\":" << diff->geomean_speedup
        << ",\"rows\":[";
    for (size_t i = 0; i < diff->rows.size(); ++i) {
        const auto& r = diff->rows[i];
        if (i > 0) oss << ",";
        oss << "{\"id\":\"" << html_escape(r.id) << "\""
            << ",\"device\":\"" << html_escape(r.device_tag) << "\""
            << ",\"suite\":\"" << html_escape(r.suite) << "\""
            << ",\"name\":\"" << html_escape(r.name) << "\""
            << ",\"base_us\":" << (r.base_median_us ? std::to_string(*r.base_median_us) : "null")
            << ",\"curr_us\":" << (r.target_median_us ? std::to_string(*r.target_median_us) : "null")
            << ",\"delta_pct\":" << (r.delta_pct ? std::to_string(*r.delta_pct) : "null")
            << ",\"speedup\":" << (r.speedup ? std::to_string(*r.speedup) : "null")
            << ",\"status\":\"" << html_escape(r.status) << "\""
            << ",\"shift\":\"" << html_escape(r.bottleneck_shift) << "\"}";
    }
    oss << "]}";
    return oss.str();
}

} // namespace

std::string render_html_report(const RunReport& report, const DiffReport* opt_diff) {
    std::string report_json = script_safe_json(render_bench_report_v1_json(report));
    std::string rooflines_json = script_safe_json(render_rooflines_json(report));
    std::string diff_json = script_safe_json(render_diff_json(opt_diff));

    std::ostringstream html;
    html << R"HTML(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>inferpeak Roofline & Microarchitecture Report</title>
<style>
  :root {
    --bg: #0d1117; --card: #161b22; --border: #30363d; --text: #e6edf3;
    --muted: #8b949e; --accent: #58a6ff; --green: #3fb950; --amber: #d29922;
    --red: #f85149; --purple: #bc8cff; --cyan: #39c5cf;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, monospace, sans-serif;
         background: var(--bg); color: var(--text); line-height: 1.45; }
  header { padding: 20px 28px; border-bottom: 1px solid var(--border); background: #11161d; }
  h1 { margin: 0 0 6px 0; font-size: 20px; }
  .sub { color: var(--muted); font-size: 13px; }
  main { max-width: 1400px; margin: 0 auto; padding: 20px 24px 48px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 14px; margin-bottom: 18px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 14px 16px; }
  .card h3 { margin: 0 0 8px 0; font-size: 14px; color: var(--accent); }
  .kv { font-size: 12px; color: var(--muted); }
  .kv b { color: var(--text); }
  .controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin: 16px 0; }
  .pill { background: var(--card); border: 1px solid var(--border); color: var(--text);
          padding: 6px 12px; border-radius: 999px; cursor: pointer; font-size: 12px; }
  .pill.active { background: var(--accent); color: #081018; border-color: var(--accent); font-weight: 600; }
  select, input[type=search] {
    background: var(--card); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 10px; font-size: 12px;
  }
  .charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(560px, 1fr)); gap: 16px; margin-bottom: 20px; }
  .chart-card { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 14px; position: relative; }
  .chart-card h2 { margin: 0 0 6px 0; font-size: 14px; }
  .chart-desc { color: var(--muted); font-size: 11px; margin-bottom: 8px; }
  canvas { width: 100%; height: 320px; display: block; background: #0b0f14; border-radius: 6px; }
  .tooltip {
    position: fixed; pointer-events: none; background: rgba(13,17,23,0.95);
    border: 1px solid var(--accent); border-radius: 6px; padding: 7px 10px;
    font-size: 11px; color: var(--text); display: none; z-index: 100; max-width: 300px;
  }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { padding: 7px 9px; border-bottom: 1px solid var(--border); text-align: left; }
  th { color: var(--muted); cursor: pointer; position: sticky; top: 0; background: var(--card); }
  td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
  .badge { padding: 2px 7px; border-radius: 4px; font-size: 11px; font-weight: 600; }
  .b-compute { background: rgba(88,166,255,0.18); color: var(--accent); }
  .b-bw { background: rgba(63,185,80,0.18); color: var(--green); }
  .b-launch { background: rgba(210,153,34,0.18); color: var(--amber); }
  .b-reg { background: rgba(248,81,73,0.18); color: var(--red); }
  .table-wrap { max-height: 520px; overflow: auto; border: 1px solid var(--border); border-radius: 8px; background: var(--card); }
</style>
</head>
<body>
<header>
  <h1>inferpeak v)HTML" << html_escape(kVersion) << R"HTML( — Roofline &amp; Microarchitecture Diagnostic Report</h1>
  <div class="sub" id="hdrSub"></div>
</header>
<main>
  <div class="grid" id="devCards"></div>
  <div class="controls">
    <span class="sub">Device Filter:</span>
    <div id="devPills" style="display:flex;gap:6px;flex-wrap:wrap;"></div>
    <select id="suiteSel">
      <option value="all">All Suites</option>
      <option value="transfer">transfer</option>
      <option value="cache">cache</option>
      <option value="launch">launch</option>
      <option value="gemm">gemm</option>
      <option value="gemv">gemv</option>
      <option value="context">context</option>
    </select>
    <input id="searchBox" type="search" placeholder="Filter case name / dtype...">
  </div>

  <div class="charts">
    <div class="chart-card">
      <h2>1. Multi-Device Roofline (Log-Log AI vs TFLOP/s)</h2>
      <div class="chart-desc">Dashed ceilings show measured BW slope &amp; FP16 compute peak; points mark GEMM/GEMV/Context kernels.</div>
      <canvas id="cRoofline"></canvas>
    </div>
    <div class="chart-card">
      <h2>2. Transfer Ladder (4KB &rarr; 512MB)</h2>
      <div class="chart-desc">Host/Device transfer bandwidth (GB/s) across payload sizes exposing DMA startup latency vs asymptotic link speed.</div>
      <canvas id="cTransfer"></canvas>
    </div>
    <div class="chart-card">
      <h2>3. Cache &amp; Memory Hierarchy Knees</h2>
      <div class="chart-desc">Working-set bandwidth sweep exposing L1, L2/L3, and VRAM/DDR5 effective bandwidth cliffs.</div>
      <canvas id="cCache"></canvas>
    </div>
    <div class="chart-card">
      <h2>4. Context-Scaling Probe (512 &rarr; 64K)</h2>
      <div class="chart-desc">GQA KV-cache scan latency growth (us) vs fixed-state GatedDeltaNet recurrent update cost.</div>
      <canvas id="cContext"></canvas>
    </div>
  </div>

  <div id="diffSection" style="display:none; margin-bottom: 22px;">
    <h2 style="font-size:15px;">Baseline Comparison Delta</h2>
    <div id="diffSummary" class="sub" style="margin-bottom:8px;"></div>
    <div class="table-wrap"><table id="diffTable"><thead><tr>
      <th>Device</th><th>Suite</th><th>Case</th><th class="num">Base (us)</th><th class="num">Curr (us)</th>
      <th class="num">Delta %</th><th class="num">Speedup</th><th>Status</th><th>Bottleneck Shift</th>
    </tr></thead><tbody></tbody></table></div>
  </div>

  <h2 style="font-size:15px;">Benchmark Measurements</h2>
  <div class="table-wrap">
    <table id="benchTable">
      <thead><tr>
        <th>Device</th><th>Suite</th><th>Case</th><th>Dtype</th>
        <th class="num">Median (us)</th><th class="num">IQR (us)</th><th class="num">P95 (us)</th>
        <th class="num">BW (GB/s)</th><th class="num">TFLOP/s</th><th class="num">AI</th><th class="num">Decode tok/s</th><th>Diagnosis</th>
      </tr></thead>
      <tbody></tbody>
    </table>
  </div>
</main>
<div class="tooltip" id="tip"></div>

<script>
const REPORT = )HTML" << report_json << R"HTML(;
const ROOFLINES = )HTML" << rooflines_json << R"HTML(;
const DIFF = )HTML" << diff_json << R"HTML(;

const PALETTE = {
  "cuda:0": "#3fb950",
  "vulkan:0": "#58a6ff",
  "vulkan:1": "#bc8cff",
  "cpu:0": "#d29922"
};
function devColor(tag, idx) {
  if (PALETTE[tag]) return PALETTE[tag];
  const fallback = ["#39c5cf", "#f778ba", "#ffa657", "#79c0ff"];
  return fallback[idx % fallback.length];
}

let activeDevice = "all";
let activeSuite = "all";
let searchQuery = "";
const tip = document.getElementById("tip");

function devTag(b) { return b.backend + ":" + (b.device_index ?? 0); }

function initHeader() {
  const h = REPORT.hardware.host;
  const nv = REPORT.hardware.nvml_telemetry;
  let txt = `Generated: ${REPORT.generated_at} | Host: ${h.cpu_model} (${h.cpu_cores} threads, ${(h.ram_mb/1024).toFixed(1)} GB RAM)`;
  if (nv && nv.available) {
    txt += ` | NVML: ${nv.gpu_name} (${nv.temp_c_start ?? "-"}C -> ${nv.temp_c_end ?? "-"}C, ${nv.sm_clock_mhz_start ?? "-"} -> ${nv.sm_clock_mhz_end ?? "-"} MHz)`;
  }
  document.getElementById("hdrSub").textContent = txt;

  const cards = document.getElementById("devCards");
  const pills = document.getElementById("devPills");
  const tags = ["all"];
  REPORT.hardware.devices.forEach((d, i) => {
    const tag = d.backend + ":" + d.index;
    tags.push(tag);
    const rf = ROOFLINES.find(r => r.tag === tag);
    const card = document.createElement("div");
    card.className = "card";
    card.innerHTML = `<h3 style="color:${devColor(tag, i)}">[${tag}] ${d.name}</h3>
      <div class="kv">Vendor: <b>${d.vendor || "-"}</b> | Driver: <b>${d.driver_version || "-"}</b><br>
      Mem: <b>${Math.round(d.vram_total_mb || 0)} MB</b> | L2: <b>${((d.l2_cache_bytes||0)/1048576).toFixed(1)} MB</b><br>
      Peak BW: <b>${(rf?.peak_bw || d.peak_bandwidth_gbps || 0).toFixed(1)} GB/s</b> | Peak FP16: <b>${(rf?.peak_fp16 || d.peak_tflops_fp16 || 0).toFixed(2)} TFLOP/s</b><br>
      Ridge AI: <b>${(rf?.ridge_fp16 || 0).toFixed(1)} FLOP/B</b> | Launch Floor: <b>${(rf?.launch_us || 0).toFixed(2)} us</b></div>`;
    cards.appendChild(card);
  });

  tags.forEach(tag => {
    const btn = document.createElement("button");
    btn.className = "pill" + (tag === "all" ? " active" : "");
    btn.textContent = tag === "all" ? "All Devices" : tag;
    btn.onclick = () => {
      activeDevice = tag;
      document.querySelectorAll("#devPills .pill").forEach(p => p.classList.remove("active"));
      btn.classList.add("active");
      renderAll();
    };
    pills.appendChild(btn);
  });
}

function setupCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = Math.max(300, Math.floor(rect.width * dpr));
  canvas.height = Math.max(240, Math.floor(rect.height * dpr));
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: rect.width, h: rect.height };
}

function attachHover(canvas, points) {
  canvas.onmousemove = (e) => {
    const r = canvas.getBoundingClientRect();
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    let best = null, bestD = 144;
    for (const p of points) {
      const dx = p.x - mx, dy = p.y - my;
      const d = dx*dx + dy*dy;
      if (d < bestD) { bestD = d; best = p; }
    }
    if (best) {
      tip.style.display = "block";
      tip.style.left = (e.clientX + 12) + "px";
      tip.style.top = (e.clientY + 12) + "px";
      tip.innerHTML = best.label;
    } else {
      tip.style.display = "none";
    }
  };
  canvas.onmouseleave = () => { tip.style.display = "none"; };
}

function drawAxes(ctx, w, h, pad, xTicks, yTicks, xLabel, yLabel) {
  ctx.strokeStyle = "#21262d";
  ctx.fillStyle = "#8b949e";
  ctx.font = "11px monospace";
  ctx.lineWidth = 1;
  xTicks.forEach(t => {
    ctx.beginPath(); ctx.moveTo(t.pos, pad.t); ctx.lineTo(t.pos, h - pad.b); ctx.stroke();
    ctx.fillText(t.text, t.pos - 12, h - pad.b + 14);
  });
  yTicks.forEach(t => {
    ctx.beginPath(); ctx.moveTo(pad.l, t.pos); ctx.lineTo(w - pad.r, t.pos); ctx.stroke();
    ctx.fillText(t.text, 6, t.pos + 4);
  });
  ctx.strokeStyle = "#484f58";
  ctx.strokeRect(pad.l, pad.t, w - pad.l - pad.r, h - pad.t - pad.b);
  ctx.fillStyle = "#c9d1d9";
  ctx.fillText(xLabel, (w - pad.l - pad.r)/2 + pad.l - 40, h - 6);
  ctx.fillText(yLabel, 6, 14);
}

function visibleBenchmarks() {
  return REPORT.benchmarks.filter(b => {
    if (b.status === "skip") return false;
    if (activeDevice !== "all" && devTag(b) !== activeDevice) return false;
    return true;
  });
}

function drawRoofline() {
  const c = document.getElementById("cRoofline");
  const { ctx, w, h } = setupCanvas(c);
  const pad = { l: 54, r: 18, t: 24, b: 36 };
  const minX = Math.log10(0.25), maxX = Math.log10(2048);
  const minY = Math.log10(0.01), maxY = Math.log10(120);
  const sx = v => pad.l + ((Math.log10(Math.max(0.25, v)) - minX) / (maxX - minX)) * (w - pad.l - pad.r);
  const sy = v => h - pad.b - ((Math.log10(Math.max(0.01, v)) - minY) / (maxY - minY)) * (h - pad.t - pad.b);

  const xT = [0.5, 2, 8, 32, 128, 512].map(v => ({ pos: sx(v), text: String(v) }));
  const yT = [0.02, 0.1, 1, 10, 50].map(v => ({ pos: sy(v), text: String(v) }));
  drawAxes(ctx, w, h, pad, xT, yT, "AI (FLOP/B)", "TFLOP/s");

  const rfs = ROOFLINES.filter(r => activeDevice === "all" || r.tag === activeDevice);
  rfs.forEach((r, idx) => {
    const col = devColor(r.tag, idx);
    const peak = Math.max(r.peak_fp16, r.peak_fp32, 0.05);
    const bw = Math.max(r.peak_bw, 1);
    ctx.strokeStyle = col;
    ctx.setLineDash([5, 4]);
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    for (let i = 0; i <= 60; ++i) {
      const ai = Math.pow(10, minX + (maxX - minX) * (i / 60));
      const p = Math.min(peak, (ai * bw) / 1000.0);
      const px = sx(ai), py = sy(p);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.setLineDash([]);
    if (r.ridge_fp16 > 0) {
      ctx.fillStyle = col;
      ctx.beginPath(); ctx.arc(sx(r.ridge_fp16), sy(peak), 4.5, 0, Math.PI*2); ctx.fill();
    }
  });

  const pts = [];
  visibleBenchmarks().forEach((b, idx) => {
    const ai = b.metrics?.arithmetic_intensity_flops_per_byte;
    const tf = b.metrics?.achieved_tflops;
    if (!ai || !tf || ai <= 0 || tf <= 0) return;
    const tag = devTag(b);
    const col = devColor(tag, idx);
    const px = sx(ai), py = sy(tf);
    ctx.fillStyle = col;
    ctx.beginPath(); ctx.arc(px, py, 3.8, 0, Math.PI*2); ctx.fill();
    pts.push({ x: px, y: py, label: `<b>[${tag}] ${b.name}</b><br>AI: ${ai.toFixed(1)} FLOP/B<br>Perf: ${tf.toFixed(3)} TFLOP/s<br>Med: ${b.timing?.median?.toFixed(2)} us` });
  });
  attachHover(c, pts);
}

function drawTransfer() {
  const c = document.getElementById("cTransfer");
  const { ctx, w, h } = setupCanvas(c);
  const pad = { l: 54, r: 18, t: 24, b: 36 };
  const minX = Math.log10(4096), maxX = Math.log10(512*1024*1024);
  const data = visibleBenchmarks().filter(b => b.suite === "transfer" && b.shape?.bytes && b.metrics?.achieved_bandwidth_gbps);
  const maxBW = Math.max(10, ...data.map(b => b.metrics.achieved_bandwidth_gbps));
  const minY = Math.log10(0.05), maxY = Math.log10(maxBW * 1.4);
  const sx = v => pad.l + ((Math.log10(Math.max(4096, v)) - minX) / (maxX - minX)) * (w - pad.l - pad.r);
  const sy = v => h - pad.b - ((Math.log10(Math.max(0.05, v)) - minY) / (maxY - minY)) * (h - pad.t - pad.b);

  const xT = [[4096,"4K"],[65536,"64K"],[1048576,"1M"],[16777216,"16M"],[268435456,"256M"]].map(p => ({pos: sx(p[0]), text: p[1]}));
  const yT = [0.1, 1, 10, 100, 500].filter(v => v <= maxBW * 1.3).map(v => ({pos: sy(v), text: String(v)}));
  drawAxes(ctx, w, h, pad, xT, yT, "Payload Size", "GB/s");

  const groups = {};
  data.forEach(b => {
    const kind = b.id.split(".").slice(0,3).join(".");
    if (!groups[kind]) groups[kind] = [];
    groups[kind].push(b);
  });
  const pts = [];
  Object.entries(groups).forEach(([k, arr], gi) => {
    arr.sort((a,b) => a.shape.bytes - b.shape.bytes);
    const col = devColor(devTag(arr[0]), gi);
    ctx.strokeStyle = col;
    ctx.lineWidth = k.includes("vram") ? 2.2 : 1.4;
    ctx.globalAlpha = k.includes("pageable") ? 0.5 : 0.92;
    ctx.beginPath();
    arr.forEach((b, i) => {
      const px = sx(b.shape.bytes), py = sy(b.metrics.achieved_bandwidth_gbps);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      pts.push({ x: px, y: py, label: `<b>[${devTag(b)}] ${b.name}</b><br>BW: ${b.metrics.achieved_bandwidth_gbps.toFixed(2)} GB/s<br>Med: ${b.timing.median.toFixed(2)} us` });
    });
    ctx.stroke();
    ctx.globalAlpha = 1;
  });
  attachHover(c, pts);
}

function drawCache() {
  const c = document.getElementById("cCache");
  const { ctx, w, h } = setupCanvas(c);
  const pad = { l: 54, r: 18, t: 24, b: 36 };
  const data = visibleBenchmarks().filter(b => b.suite === "cache" && b.shape?.working_set_bytes && b.metrics?.achieved_bandwidth_gbps);
  const minX = Math.log10(4096), maxX = Math.log10(512*1024*1024);
  const maxBW = Math.max(100, ...data.map(b => b.metrics.achieved_bandwidth_gbps));
  const minY = Math.log10(10), maxY = Math.log10(maxBW * 1.3);
  const sx = v => pad.l + ((Math.log10(Math.max(4096, v)) - minX) / (maxX - minX)) * (w - pad.l - pad.r);
  const sy = v => h - pad.b - ((Math.log10(Math.max(10, v)) - minY) / (maxY - minY)) * (h - pad.t - pad.b);

  const xT = [[4096,"4K"],[65536,"64K"],[1048576,"1M"],[16777216,"16M"],[268435456,"256M"]].map(p => ({pos: sx(p[0]), text: p[1]}));
  const yT = [20, 100, 500, 2000, 8000].filter(v => v <= maxBW * 1.2).map(v => ({pos: sy(v), text: String(v)}));
  drawAxes(ctx, w, h, pad, xT, yT, "Working Set", "GB/s");

  const byDev = {};
  data.forEach(b => {
    const tag = devTag(b);
    if (!byDev[tag]) byDev[tag] = [];
    byDev[tag].push(b);
  });
  const pts = [];
  Object.entries(byDev).forEach(([tag, arr], idx) => {
    arr.sort((a,b) => a.shape.working_set_bytes - b.shape.working_set_bytes);
    const col = devColor(tag, idx);
    ctx.strokeStyle = col;
    ctx.lineWidth = 2;
    ctx.beginPath();
    arr.forEach((b, i) => {
      const px = sx(b.shape.working_set_bytes), py = sy(b.metrics.achieved_bandwidth_gbps);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      ctx.fillStyle = col; ctx.fillRect(px - 2.5, py - 2.5, 5, 5);
      pts.push({ x: px, y: py, label: `<b>[${tag}] ${b.name}</b><br>BW: ${b.metrics.achieved_bandwidth_gbps.toFixed(1)} GB/s<br>Med: ${b.timing.median.toFixed(2)} us` });
    });
    ctx.stroke();
  });
  attachHover(c, pts);
}

function drawContext() {
  const c = document.getElementById("cContext");
  const { ctx, w, h } = setupCanvas(c);
  const pad = { l: 54, r: 18, t: 24, b: 36 };
  const data = visibleBenchmarks().filter(b => b.suite === "context" && b.shape?.seq_len && b.timing?.median);
  const minX = Math.log10(512), maxX = Math.log10(65536);
  const maxUs = Math.max(100, ...data.map(b => b.timing.median));
  const minY = Math.log10(10), maxY = Math.log10(maxUs * 1.4);
  const sx = v => pad.l + ((Math.log10(Math.max(512, v)) - minX) / (maxX - minX)) * (w - pad.l - pad.r);
  const sy = v => h - pad.b - ((Math.log10(Math.max(10, v)) - minY) / (maxY - minY)) * (h - pad.t - pad.b);

  const xT = [[512,"512"],[2048,"2K"],[8192,"8K"],[32768,"32K"],[65536,"64K"]].map(p => ({pos: sx(p[0]), text: p[1]}));
  const yT = [20, 100, 500, 2500, 10000].filter(v => v <= maxUs * 1.3).map(v => ({pos: sy(v), text: String(v)}));
  drawAxes(ctx, w, h, pad, xT, yT, "Sequence Length", "Med (us)");

  const groups = {};
  data.forEach(b => {
    const kind = devTag(b) + (b.id.includes("gqa_kv") ? " GQA" : " GDN");
    if (!groups[kind]) groups[kind] = [];
    groups[kind].push(b);
  });
  const pts = [];
  Object.entries(groups).forEach(([k, arr], gi) => {
    arr.sort((a,b) => a.shape.seq_len - b.shape.seq_len);
    const isGdn = k.endsWith("GDN");
    const col = devColor(devTag(arr[0]), gi);
    ctx.strokeStyle = col;
    ctx.setLineDash(isGdn ? [4, 3] : []);
    ctx.lineWidth = 2;
    ctx.beginPath();
    arr.forEach((b, i) => {
      const px = sx(b.shape.seq_len), py = sy(b.timing.median);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      pts.push({ x: px, y: py, label: `<b>${k} seq=${b.shape.seq_len}</b><br>Med: ${b.timing.median.toFixed(2)} us<br>BW: ${(b.metrics?.achieved_bandwidth_gbps||0).toFixed(1)} GB/s` });
    });
    ctx.stroke();
    ctx.setLineDash([]);
  });
  attachHover(c, pts);
}

function renderTables() {
  const tbody = document.querySelector("#benchTable tbody");
  tbody.innerHTML = "";
  const q = searchQuery.toLowerCase();
  const rows = visibleBenchmarks().filter(b => {
    if (activeSuite !== "all" && b.suite !== activeSuite) return false;
    if (q && !(b.name.toLowerCase().includes(q) || (b.dtype||"").toLowerCase().includes(q))) return false;
    return true;
  });
  rows.forEach(b => {
    const tr = document.createElement("tr");
    const bn = b.metrics?.bottleneck || b.status;
    let bcls = "b-bw";
    if (bn === "compute_bound") bcls = "b-compute";
    else if (bn === "launch_bound") bcls = "b-launch";
    tr.innerHTML = `<td>${devTag(b)}</td><td>${b.suite}</td><td>${b.name}</td><td>${b.dtype||"-"}</td>
      <td class="num">${b.timing ? b.timing.median.toFixed(2) : "-"}</td>
      <td class="num">${b.timing ? b.timing.iqr.toFixed(2) : "-"}</td>
      <td class="num">${b.timing ? b.timing.p95.toFixed(2) : "-"}</td>
      <td class="num">${b.metrics?.achieved_bandwidth_gbps != null ? b.metrics.achieved_bandwidth_gbps.toFixed(2) : "-"}</td>
      <td class="num">${b.metrics?.achieved_tflops != null ? b.metrics.achieved_tflops.toFixed(3) : "-"}</td>
      <td class="num">${b.metrics?.arithmetic_intensity_flops_per_byte != null ? b.metrics.arithmetic_intensity_flops_per_byte.toFixed(1) : "-"}</td>
      <td class="num">${b.metrics?.decode_tok_per_s != null ? b.metrics.decode_tok_per_s.toFixed(1) : "-"}</td>
      <td><span class="badge ${bcls}">${bn}</span></td>`;
    tbody.appendChild(tr);
  });

  if (DIFF) {
    document.getElementById("diffSection").style.display = "block";
    document.getElementById("diffSummary").textContent =
      `Improved: ${DIFF.improved} | Regressed: ${DIFF.regressed} | Neutral: ${DIFF.neutral} | Geomean Speedup: ${DIFF.geomean_speedup.toFixed(3)}x`;
    const dtbody = document.querySelector("#diffTable tbody");
    dtbody.innerHTML = "";
    DIFF.rows.forEach(r => {
      if (activeDevice !== "all" && r.device !== activeDevice) return;
      if (activeSuite !== "all" && r.suite !== activeSuite) return;
      const tr = document.createElement("tr");
      const cls = r.status === "improved" ? "b-bw" : (r.status === "regressed" ? "b-reg" : "b-launch");
      tr.innerHTML = `<td>${r.device}</td><td>${r.suite}</td><td>${r.name}</td>
        <td class="num">${r.base_us != null ? r.base_us.toFixed(2) : "-"}</td>
        <td class="num">${r.curr_us != null ? r.curr_us.toFixed(2) : "-"}</td>
        <td class="num">${r.delta_pct != null ? ((r.delta_pct>=0?"+":"")+r.delta_pct.toFixed(1)+"%") : "-"}</td>
        <td class="num">${r.speedup != null ? r.speedup.toFixed(2)+"x" : "-"}</td>
        <td><span class="badge ${cls}">${r.status}</span></td><td>${r.shift}</td>`;
      dtbody.appendChild(tr);
    });
  }
}

function renderAll() {
  drawRoofline();
  drawTransfer();
  drawCache();
  drawContext();
  renderTables();
}

document.getElementById("suiteSel").onchange = e => { activeSuite = e.target.value; renderTables(); };
document.getElementById("searchBox").oninput = e => { searchQuery = e.target.value; renderTables(); };
window.onresize = renderAll;

initHeader();
renderAll();
</script>
</body>
</html>
)HTML";
    return html.str();
}

} // namespace inferpeak
