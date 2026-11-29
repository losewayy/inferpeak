#include "inferpeak/report.hpp"
#include "report_format.hpp"

#include <cmath>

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

// Keep report text out of the HTML parser, including script end tags and comment delimiters.
std::string script_safe_json(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (char c : raw) {
        if (c == '<') out += "\\u003c";
        else out += c;
    }
    return out;
}

std::string json_number(std::optional<double> value) {
    return value && std::isfinite(*value) ? std::to_string(*value) : "null";
}

std::string render_diff_json(const DiffReport* diff) {
    if (!diff) return "null";
    std::ostringstream oss;
    oss << "{\"base_label\":\"" << json_escape(diff->base_label) << "\""
        << ",\"target_label\":\"" << json_escape(diff->target_label) << "\""
        << ",\"improved\":" << diff->improved_count
        << ",\"regressed\":" << diff->regressed_count
        << ",\"neutral\":" << diff->neutral_count
        << ",\"ambiguous\":" << diff->ambiguous_count
        << ",\"unavailable\":" << diff->unavailable_count
        << ",\"geomean_speedup\":" << json_number(diff->geomean_speedup)
        << ",\"rows\":[";
    for (size_t i = 0; i < diff->rows.size(); ++i) {
        const auto& r = diff->rows[i];
        if (i > 0) oss << ",";
        oss << "{\"id\":\"" << json_escape(r.id) << "\""
            << ",\"device\":\"" << json_escape(r.device_tag) << "\""
            << ",\"suite\":\"" << json_escape(r.suite) << "\""
            << ",\"name\":\"" << json_escape(r.name) << "\""
            << ",\"base_us\":" << json_number(r.base_median_us)
            << ",\"curr_us\":" << json_number(r.target_median_us)
            << ",\"delta_pct\":" << json_number(r.delta_pct)
            << ",\"speedup\":" << json_number(r.speedup)
            << ",\"status\":\"" << json_escape(r.status) << "\""
            << ",\"shift\":\"" << json_escape(r.bottleneck_shift) << "\"}";
    }
    oss << "]}";
    return oss.str();
}

} // namespace

std::string render_html_report(const RunReport& report, const DiffReport* opt_diff) {
    std::string report_json = script_safe_json(render_bench_report_v1_json(report));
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
    font-size: 11px; color: var(--text); display: none; z-index: 100; max-width: 300px; white-space: pre-line; overflow-wrap: anywhere;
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
      <h2>1. Multi-Device Roofline (Log-Log)</h2>
      <div class="chart-desc">Points show measured kernels. Dashed lines show the available FP16, FP32 and BF16 ceilings.</div>
      <div class="chart-desc" id="rooflineStatus"></div>
      <canvas id="cRoofline"></canvas>
    </div>
    <div class="chart-card">
      <h2>2. Transfer Ladder</h2>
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
        <th class="num">BW (GB/s)</th><th class="num">TFLOP/s or TOP/s</th><th class="num">AI</th><th class="num">Decode tok/s</th><th>Diagnosis</th>
      </tr></thead>
      <tbody></tbody>
    </table>
  </div>
</main>
<div class="tooltip" id="tip"></div>

<script>
const REPORT = )HTML" << report_json << R"HTML(;
const DIFF = )HTML" << diff_json << R"HTML(;

const PALETTE = {
  "cuda:0": "#3fb950",
  "vulkan:0": "#58a6ff",
  "vulkan:1": "#bc8cff",
  "cpu:0": "#d29922"
};
const fallbackColors = ["#39c5cf", "#f778ba", "#ffa657", "#79c0ff"];
const deviceColors = new Map(REPORT.hardware.devices.map((device, i) => {
  const tag = device.backend + ":" + device.index;
  return [tag, PALETTE[tag] ?? fallbackColors[i % fallbackColors.length]];
}));
function devColor(tag) { return deviceColors.get(tag) ?? fallbackColors[0]; }

let activeDevice = "all";
let activeSuite = "all";
let searchQuery = "";
const tip = document.getElementById("tip");

function timingUs(timing, field = "median") {
  const value = timing?.[field];
  if (!Number.isFinite(value) || value < 0) return null;
  const us = timing.unit === "ns" ? value / 1000 :
             timing.unit === "ms" ? value * 1000 :
             timing.unit === "us" ? value : NaN;
  return Number.isFinite(us) ? us : null;
}
function devTag(b) { return b.backend + ":" + (b.device_index ?? 0); }

function textElement(tag, value, className = "") {
  const element = document.createElement(tag);
  element.className = className;
  element.textContent = value;
  return element;
}

function appendCells(row, values, className = "") {
  for (const value of values) row.appendChild(textElement("td", value, className));
}

function positive(value) { return Number.isFinite(value) && value > 0; }
function fixed(value, digits) { return Number.isFinite(value) ? value.toFixed(digits) : "-"; }
function measured(value, digits, unit) {
  return positive(value) ? value.toFixed(digits) + " " + unit : "unavailable";
}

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
  REPORT.hardware.devices.forEach(d => {
    const tag = d.backend + ":" + d.index;
    tags.push(tag);
    const rf = REPORT.roofline_by_device.find(r => devTag(r) === tag);
    const card = document.createElement("div");
    card.className = "card";
    const title = textElement("h3", `[${tag}] ${d.name}`);
    title.style.color = devColor(tag);
    card.appendChild(title);
    const details = document.createElement("div");
    details.className = "kv";
    for (const fields of [
      [["Vendor", d.vendor || "-"], ["Driver", d.driver_version || "-"]],
      [["Mem", measured(d.vram_total_mb, 0, "MiB")],
       ["L2", measured(rf?.l2_size_bytes / 1048576, 1, rf?.l2_size_source && rf.l2_size_source !== "unavailable" ? "MiB (" + rf.l2_size_source + ")" : "MiB")]],
      [[d.backend === "cpu" ? "RAM BW" : "HBM BW", measured(rf?.hbm_bw_gbs, 1, "GB/s")], ["L2 BW", measured(rf?.l2_bw_gbs, 1, "GB/s")]],
      [["Peak FP16", measured(rf?.fp16_tflops, 2, "TFLOP/s")], ["Peak FP32", measured(rf?.fp32_tflops, 2, "TFLOP/s")]],
      [["Launch Floor", measured(rf?.launch_floor_us, 2, "us")], ["Memory model", rf?.memory_model ?? "unavailable"]]
    ]) {
      const line = document.createElement("div");
      fields.forEach(([label, value], index) => {
        line.append((index ? " | " : "") + label + ": ", textElement("b", value));
      });
      details.appendChild(line);
    }
    card.appendChild(details);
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
      tip.replaceChildren(textElement("b", best.title), document.createTextNode("\n" + best.details));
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

function paddedDomain(logValues) {
  if (!logValues.length) return null;
  let min = Infinity, max = -Infinity;
  for (const value of logValues) {
    min = Math.min(min, value);
    max = Math.max(max, value);
  }
  const padding = Math.max(0.10, (max - min) * 0.06);
  return [min - padding, max + padding];
}

function logScale(domain, start, end) {
  return value => start + (value - domain[0]) * (end - start) / (domain[1] - domain[0]);
}

function logTicks(domain, scale, format) {
  return [0.12, 0.31, 0.5, 0.69, 0.88].map(fraction => {
    const logValue = domain[0] + (domain[1] - domain[0]) * fraction;
    return { pos: scale(logValue), text: format(10 ** logValue) };
  });
}

function axisNumber(value) { return Number(value.toPrecision(2)).toString(); }

function axisBytes(value) {
  for (const [size, unit] of [[2 ** 30, "GiB"], [2 ** 20, "MiB"], [2 ** 10, "KiB"]]) {
    if (value >= size) return axisNumber(value / size) + " " + unit;
  }
  return axisNumber(value) + " B";
}

function unavailable(canvas, ctx, message) {
  ctx.fillStyle = "#8b949e";
  ctx.font = "13px monospace";
  ctx.fillText(message, 18, 35);
  attachHover(canvas, []);
}

function drawRoofline() {
  const c = document.getElementById("cRoofline");
  const { ctx, w, h } = setupCanvas(c);
  const pad = { l: 68, r: 24, t: 24, b: 36 };
  const samples = visibleBenchmarks().filter(b =>
    b.status === "pass" && positive(b.metrics?.arithmetic_intensity_flops_per_byte) && positive(b.metrics?.achieved_tflops));
  const rfs = REPORT.roofline_by_device.filter(r => activeDevice === "all" || devTag(r) === activeDevice);
  const engines = [
    ["FP16", "fp16_tflops", [6, 3]],
    ["FP32", "fp32_tflops", [2, 3]],
    ["BF16", "bf16_tflops", [8, 3, 2, 3]],
    ["INT8", "int8_tops", [9, 4], "TOP/s"],
    ["DP4A", "dp4a_tops", [3, 5], "TOP/s"]
  ];
  const curves = [];
  const status = document.getElementById("rooflineStatus");
  status.replaceChildren();
  rfs.forEach(r => {
    const tag = devTag(r);
    const bandwidth = positive(r.hbm_bw_gbs) ? Math.log10(r.hbm_bw_gbs) - 3 : null;
    const rates = engines.map(([name, key, dash, unit = "TFLOP/s"]) => {
      const peak = r[key];
      if (positive(peak)) curves.push({ tag, peak: Math.log10(peak), bandwidth, dash });
      return name + " " + measured(peak, 2, unit);
    });
    status.appendChild(textElement("div", tag + " · " + rates.join(" · ")));
  });

  const xValues = samples.map(b => Math.log10(b.metrics.arithmetic_intensity_flops_per_byte));
  const yValues = samples.map(b => Math.log10(b.metrics.achieved_tflops));
  for (const curve of curves) {
    if (curve.bandwidth !== null) xValues.push(curve.peak - curve.bandwidth);
    yValues.push(curve.peak);
  }
  const computeOnly = !xValues.length && curves.length > 0;
  const xDomain = computeOnly ? [-1, 2] : paddedDomain(xValues);
  if (!xDomain || !yValues.length) {
    unavailable(c, ctx, "Roofline unavailable for the selected devices");
    return;
  }
  for (const curve of curves) {
    if (curve.bandwidth !== null) yValues.push(Math.min(curve.peak, xDomain[0] + curve.bandwidth));
  }
  const yDomain = paddedDomain(yValues);
  const sx = logScale(xDomain, pad.l, w - pad.r);
  const sy = logScale(yDomain, h - pad.b, pad.t);
  drawAxes(ctx, w, h, pad, logTicks(xDomain, sx, axisNumber), logTicks(yDomain, sy, axisNumber),
           computeOnly ? "AI (ops/B), reference range" : "AI (ops/B)", "TFLOP/s or TOP/s");

  for (const curve of curves) {
    ctx.strokeStyle = devColor(curve.tag);
    ctx.setLineDash(curve.dash);
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    const start = curve.bandwidth === null ? curve.peak : Math.min(curve.peak, xDomain[0] + curve.bandwidth);
    ctx.moveTo(sx(xDomain[0]), sy(start));
    if (curve.bandwidth !== null)
      ctx.lineTo(sx(curve.peak - curve.bandwidth), sy(curve.peak));
    ctx.lineTo(sx(xDomain[1]), sy(curve.peak));
    ctx.stroke();
  }
  ctx.setLineDash([]);
  const points = samples.map(b => {
    const ai = b.metrics.arithmetic_intensity_flops_per_byte;
    const tf = b.metrics.achieved_tflops;
    const tag = devTag(b);
    const integer = b.dtype === "int8" || b.dtype === "int8_tc" || b.dtype?.endsWith("_dp4a") ||
      ["dp4a", "mma.sync.int8"].includes(b.metrics?.compute_path);
    const x = sx(Math.log10(ai)), y = sy(Math.log10(tf));
    ctx.fillStyle = devColor(tag);
    ctx.beginPath(); ctx.arc(x, y, 3.8, 0, Math.PI * 2); ctx.fill();
    return { x, y, title: `[${tag}] ${b.name}`,
             details: `AI: ${ai.toFixed(1)} ${integer ? "ops/B" : "FLOP/B"}\nPerf: ${tf.toFixed(3)} ${integer ? "TOP/s" : "TFLOP/s"}\nMed: ${fixed(timingUs(b.timing), 2)} us` };
  });
  attachHover(c, points);
}

function drawBandwidthLadder(canvasId, suite, sizeKey, xLabel, group, emptyMessage) {
  const c = document.getElementById(canvasId);
  const { ctx, w, h } = setupCanvas(c);
  const pad = { l: 68, r: 24, t: 24, b: 36 };
  const data = visibleBenchmarks().filter(b => b.status === "pass" && b.suite === suite &&
    positive(b.shape?.[sizeKey]) && positive(b.metrics?.achieved_bandwidth_gbps));
  if (!data.length) {
    unavailable(c, ctx, emptyMessage);
    return;
  }
  const xDomain = paddedDomain(data.map(b => Math.log10(b.shape[sizeKey])));
  const yDomain = paddedDomain(data.map(b => Math.log10(b.metrics.achieved_bandwidth_gbps)));
  const sx = logScale(xDomain, pad.l, w - pad.r);
  const sy = logScale(yDomain, h - pad.b, pad.t);
  drawAxes(ctx, w, h, pad, logTicks(xDomain, sx, axisBytes), logTicks(yDomain, sy, axisNumber), xLabel, "GB/s");

  const groups = new Map();
  for (const b of data) {
    const key = group(b);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(b);
  }
  const points = [];
  for (const [key, measurements] of groups) {
    measurements.sort((a, b) => a.shape[sizeKey] - b.shape[sizeKey]);
    const color = devColor(devTag(measurements[0]));
    ctx.strokeStyle = ctx.fillStyle = color;
    ctx.lineWidth = key.includes("vram") ? 2.2 : 1.4;
    ctx.globalAlpha = key.includes("pageable") ? 0.5 : 0.92;
    ctx.beginPath();
    measurements.forEach((b, i) => {
      const bw = b.metrics.achieved_bandwidth_gbps;
      const x = sx(Math.log10(b.shape[sizeKey])), y = sy(Math.log10(bw));
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      ctx.fillRect(x - 2.5, y - 2.5, 5, 5);
      points.push({ x, y, title: `[${devTag(b)}] ${b.name}`,
                    details: `BW: ${bw.toFixed(2)} GB/s\nMed: ${fixed(timingUs(b.timing), 2)} us` });
    });
    ctx.stroke();
    ctx.globalAlpha = 1;
  }
  attachHover(c, points);
}

function drawTransfer() {
  drawBandwidthLadder("cTransfer", "transfer", "bytes", "Payload Size",
    b => devTag(b) + " " + b.id.split(".").slice(1, 3).join("."), "Transfer bandwidth unavailable");
}

function drawCache() {
  drawBandwidthLadder("cCache", "cache", "working_set_bytes", "Working Set",
    b => devTag(b) + (b.id.includes(".cache.l1.") ? " L1" : ""), "Cache bandwidth unavailable");
}

function drawContext() {
  const c = document.getElementById("cContext");
  const { ctx, w, h } = setupCanvas(c);
  const pad = { l: 54, r: 18, t: 24, b: 36 };
  const data = visibleBenchmarks().filter(b => b.suite === "context" && b.shape?.seq_len && positive(timingUs(b.timing)));
  const minX = Math.log10(512), maxX = Math.log10(65536);
  const maxUs = Math.max(100, ...data.map(b => timingUs(b.timing)));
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
  Object.entries(groups).forEach(([k, arr]) => {
    arr.sort((a,b) => a.shape.seq_len - b.shape.seq_len);
    const isGdn = k.endsWith("GDN");
    const col = devColor(devTag(arr[0]));
    ctx.strokeStyle = col;
    ctx.setLineDash(isGdn ? [4, 3] : []);
    ctx.lineWidth = 2;
    ctx.beginPath();
    arr.forEach((b, i) => {
      const px = sx(b.shape.seq_len), py = sy(timingUs(b.timing));
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      pts.push({ x: px, y: py, title: `${k} seq=${b.shape.seq_len}`,
                 details: `Med: ${timingUs(b.timing).toFixed(2)} us\nBW: ${measured(b.metrics?.achieved_bandwidth_gbps, 1, "GB/s")}` });
    });
    ctx.stroke();
    ctx.setLineDash([]);
  });
  attachHover(c, pts);
}

function renderTables() {
  const tbody = document.querySelector("#benchTable tbody");
  tbody.replaceChildren();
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
    appendCells(tr, [devTag(b), b.suite, b.name, b.dtype || "-"]);
    appendCells(tr, [
      fixed(timingUs(b.timing), 2), fixed(timingUs(b.timing, "iqr"), 2), fixed(timingUs(b.timing, "p95"), 2),
      fixed(b.metrics?.achieved_bandwidth_gbps, 2), fixed(b.metrics?.achieved_tflops, 3),
      fixed(b.metrics?.arithmetic_intensity_flops_per_byte, 1), fixed(b.metrics?.decode_tok_per_s, 1)
    ], "num");
    tr.insertCell().appendChild(textElement("span", bn, "badge " + bcls));
    tbody.appendChild(tr);
  });

  if (DIFF) {
    document.getElementById("diffSection").style.display = "block";
    document.getElementById("diffSummary").textContent =
      `Improved: ${DIFF.improved} | Regressed: ${DIFF.regressed} | Neutral: ${DIFF.neutral} | Ambiguous: ${DIFF.ambiguous} | Unavailable: ${DIFF.unavailable} | Geomean speedup: ${DIFF.geomean_speedup === null ? "—" : fixed(DIFF.geomean_speedup, 3) + "x"}`;
    const dtbody = document.querySelector("#diffTable tbody");
    dtbody.replaceChildren();
    DIFF.rows.forEach(r => {
      if (activeDevice !== "all" && r.device !== activeDevice) return;
      if (activeSuite !== "all" && r.suite !== activeSuite) return;
      const tr = document.createElement("tr");
      const cls = r.status === "improved" ? "b-bw" : (r.status === "regressed" ? "b-reg" : "b-launch");
      appendCells(tr, [r.device, r.suite, r.name]);
      const delta = r.delta_pct == null ? "-" : (r.delta_pct >= 0 ? "+" : "") + fixed(r.delta_pct, 1) + "%";
      appendCells(tr, [fixed(r.base_us, 2), fixed(r.curr_us, 2), delta,
                       r.speedup == null ? "-" : fixed(r.speedup, 2) + "x"], "num");
      tr.insertCell().appendChild(textElement("span", r.status, "badge " + cls));
      appendCells(tr, [r.shift]);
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
