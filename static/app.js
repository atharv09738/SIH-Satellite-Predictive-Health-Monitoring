// Orbital Sentinel — dashboard logic.
// Polls the real backend (/api/live/next, /api/forecast) and renders
// everything with hand-rolled SVG charts, so there is zero dependency on
// any bundled chart library — it keeps working fully offline.

const POLL_MS = 1800;
const TELEMETRY_HISTORY_LEN = 40;

const state = {
  recordsStreamed: 0,
  anomalyCount: 0,
  tempPowerHistory: [], // {temperature, power}
};

// ---------- starfield ----------
(function buildStars() {
  const host = document.getElementById('stars');
  const count = window.innerWidth < 700 ? 90 : 160;
  const frag = document.createDocumentFragment();
  for (let i = 0; i < count; i++) {
    const s = document.createElement('div');
    s.className = 'star';
    const size = Math.random() * 1.8 + 0.6;
    s.style.width = size + 'px';
    s.style.height = size + 'px';
    s.style.top = Math.random() * 100 + 'vh';
    s.style.left = Math.random() * 100 + 'vw';
    s.style.setProperty('--dur', (2.5 + Math.random() * 4).toFixed(2) + 's');
    s.style.setProperty('--delay', (Math.random() * 4).toFixed(2) + 's');
    s.style.setProperty('--min-op', (Math.random() * 0.2 + 0.05).toFixed(2));
    s.style.setProperty('--max-op', (Math.random() * 0.5 + 0.5).toFixed(2));
    frag.appendChild(s);
  }
  host.appendChild(frag);
})();

// ---------- distant blinking satellites (nav lights) ----------
(function buildNavLights() {
  const host = document.getElementById('stars');
  const colors = ['#4ee6c8', '#ff6b7a', '#ffd166'];
  const count = window.innerWidth < 700 ? 3 : 6;
  const frag = document.createDocumentFragment();
  for (let i = 0; i < count; i++) {
    const s = document.createElement('div');
    s.className = 'navlight';
    const size = Math.random() * 1.4 + 1.6;
    s.style.width = size + 'px';
    s.style.height = size + 'px';
    s.style.top = Math.random() * 90 + 'vh';
    s.style.left = Math.random() * 90 + 'vw';
    s.style.color = colors[i % colors.length];
    s.style.background = colors[i % colors.length];
    s.style.setProperty('--bdur', (3 + Math.random() * 3).toFixed(2) + 's');
    s.style.setProperty('--bdelay', (Math.random() * 4).toFixed(2) + 's');
    frag.appendChild(s);
  }
  host.appendChild(frag);
})();

// ---------- clock ----------
function tickClock() {
  const el = document.getElementById('clock');
  if (!el) return;
  const now = new Date();
  el.textContent = now.toLocaleTimeString('en-GB', { hour12: false });
}
tickClock();
setInterval(tickClock, 1000);

// ---------- helpers ----------
function fmt(n, digits = 1) {
  if (n === null || n === undefined || Number.isNaN(n)) return '—';
  return Number(n).toFixed(digits);
}

// Updates a number element's text, and briefly flashes it only when the
// value actually changed — so the glow reads as "new data arrived", not
// as random noise.
function setNum(el, text) {
  if (!el) return;
  text = String(text);
  if (el.textContent === text) return;
  el.textContent = text;
  el.classList.remove('pulsing');
  void el.offsetWidth; // force reflow so the transition can restart
  el.classList.add('pulsing');
  clearTimeout(el._pulseTimer);
  el._pulseTimer = setTimeout(() => el.classList.remove('pulsing'), 550);
}

function riskFromRul(rul) {
  if (rul === null || rul === undefined) return 'safe';
  if (rul < 50) return 'critical';
  if (rul < 150) return 'watch';
  return 'safe';
}

function applyBadge(el, risk, label) {
  el.className = 'badge ' + risk;
  el.innerHTML = '<span class="dot"></span>' + (label || risk.toUpperCase());
}

function riskFromSeverity(severity) {
  const s = String(severity || 'NORMAL').toUpperCase();
  if (s === 'CRITICAL') return 'critical';
  if (s === 'HIGH' || s === 'WARNING') return 'watch';
  return 'safe';
}

function formatDetectionMethod(method) {
  if (!method || method === 'NONE') return 'NONE';
  return String(method)
    .replaceAll('_', ' ')
    .replace(/\b\w/g, c => c.toUpperCase());
}

function renderDiagnostic(anomaly, xai, recommendation, telemetry) {
  const result = anomaly || {};
  const severity = String(result.severity || 'NORMAL').toUpperCase();
  const risk = riskFromSeverity(severity);

  applyBadge(
    document.getElementById('diagnostic-badge'),
    risk,
    severity
  );

  const title = document.getElementById('diagnostic-title');
  const severityEl = document.getElementById('diag-severity');
  const scoreEl = document.getElementById('diag-score');
  const methodEl = document.getElementById('diag-method');
  const excursionEl = document.getElementById('diag-excursion');
  const evidenceEl = document.getElementById('diag-evidence');
  const xaiEl = document.getElementById('diag-xai');
  const actionEl = document.getElementById('operator-action');

  if (title) {
    title.textContent = result.anomaly
      ? 'Anomaly detected — diagnostic evidence updated'
      : 'Telemetry within the learned normal envelope';
  }

  if (severityEl) severityEl.textContent = severity;
  if (scoreEl) scoreEl.textContent = fmt(result.score, 4);
  if (methodEl) methodEl.textContent = formatDetectionMethod(result.detection_method);
  if (excursionEl) {
    excursionEl.textContent = result.max_excursion != null
      ? fmt(result.max_excursion, 3)
      : '—';
  }

  if (evidenceEl) {
    const violations = Array.isArray(result.violations)
      ? result.violations
      : [];
    const physical = Array.isArray(result.physical_violations)
      ? result.physical_violations
      : [];

    const evidence = [
      ...violations.map(formatEvidenceItem),
      ...physical.map(formatEvidenceItem)
    ];

    if (result.ml_anomaly === true) {
      evidence.unshift('Isolation Forest flagged an unusual telemetry pattern.');
    }

    if (!evidence.length) {
      evidenceEl.innerHTML = '<li>No abnormal evidence in the current sample.</li>';
    } else {
      evidenceEl.innerHTML = evidence
        .slice(0, 5)
        .map(v => `<li>${escapeHtml(v)}</li>`)
        .join('');
    }
  }

  if (xaiEl) {
    const features = Array.isArray(xai?.top_features)
      ? xai.top_features
      : [];

    if (!features.length) {
      xaiEl.innerHTML = '<div class="feed-empty" style="padding:8px 0;text-align:left;">No SHAP explanation required for this record.</div>';
    } else {
      xaiEl.innerHTML = features
        .slice(0, 3)
        .map(item => {
          const feature = String(item.feature || 'feature')
            .replaceAll('_', ' ')
            .replace(/\b\w/g, c => c.toUpperCase());
          const contribution = Number(item.contribution);
          const sign = contribution < 0 ? '−' : '+';
          return `<div class="xai-item"><span class="xai-feature">${escapeHtml(feature)}</span><span class="xai-contrib">${sign}${Math.abs(contribution).toFixed(4)}</span></div>`;
        })
        .join('');
    }
  }

  if (actionEl) {
    actionEl.textContent = recommendation || (
      result.anomaly
        ? `${severity}: Review the highlighted telemetry evidence and continue operator assessment.`
        : 'SAFE: Continue standard monitoring cadence.'
    );
  }
}

function formatEvidenceItem(item) {
  if (item === null || item === undefined) return '';
  if (typeof item === 'string') return item;
  if (typeof item !== 'object') return String(item);

  // The backend returns structured violation objects. Never render the
  // object directly (which produces the unhelpful "[object Object]").
  const feature = item.feature || item.parameter || item.name;
  const message = item.message || item.reason || item.description;
  const value = item.value;
  const lower = item.lower ?? item.min ?? item.q01;
  const upper = item.upper ?? item.max ?? item.q99;
  const excursion = item.excursion ?? item.max_excursion;

  if (message) return feature ? `${feature}: ${message}` : String(message);
  if (feature && value !== undefined && lower !== undefined && upper !== undefined) {
    let text = `${feature}: ${Number(value).toFixed(3)} (normal ${Number(lower).toFixed(3)}–${Number(upper).toFixed(3)})`;
    if (excursion !== undefined && Number.isFinite(Number(excursion))) {
      text += ` · excursion ${Number(excursion).toFixed(3)}`;
    }
    return text;
  }
  if (feature && value !== undefined) {
    return `${feature}: ${Number(value).toFixed(3)}`;
  }

  return Object.entries(item)
    .slice(0, 5)
    .map(([k, v]) => `${k.replaceAll('_', ' ')}=${typeof v === 'number' ? Number(v).toFixed(3) : String(v)}`)
    .join(' · ');
}

function escapeHtml(value) {
  return String(value)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#039;');
}

function setConn(text, ok) {
  const el = document.getElementById('conn');
  const foot = document.getElementById('footer-status');
  if (el) el.textContent = text;
  if (foot) foot.textContent = text;
  document.querySelector('.pulse').style.background = ok ? 'var(--mint)' : 'var(--coral)';
}

// ---------- SVG line chart (generic, dependency-free) ----------
// series: [{points:[{x,y}], color, dashed, axis:'left'|'right'}]
// opts: xMin/xMax, yMin/yMax (left axis), yMinR/yMaxR (right axis, dual-axis charts),
//       xTicks (count), yTicks (count), xFormat/yFormat/yFormatR (functions)
function drawLineChart(svgEl, series, opts = {}) {
  const vb = svgEl.viewBox.baseVal;
  const W = vb.width || 460;
  const H = vb.height || 130;
  const hasRight = series.some(s => s.axis === 'right');
  const padL = opts.padL ?? 30;
  const padR = opts.padR ?? (hasRight ? 30 : 8);
  const padT = opts.padT ?? 10;
  const padB = opts.padB ?? 16;

  const leftSeries = series.filter(s => s.axis !== 'right');
  const rightSeries = series.filter(s => s.axis === 'right');
  let allPoints = series.flatMap(s => s.points);
  if (allPoints.length === 0) {
    svgEl.innerHTML = '';
    return;
  }
  const xs = allPoints.map(p => p.x);
  const xMin = opts.xMin ?? Math.min(...xs);
  const xMax = opts.xMax ?? Math.max(...xs);

  function domainFor(list, fixedMin, fixedMax) {
    if (fixedMin !== undefined && fixedMax !== undefined) return [fixedMin, fixedMax];
    const ys = list.flatMap(s => s.points.map(p => p.y));
    if (!ys.length) return [0, 1];
    let lo = Math.min(...ys), hi = Math.max(...ys);
    if (lo === hi) { lo -= 1; hi += 1; }
    const pad = (hi - lo) * 0.15;
    return [lo - pad, hi + pad];
  }
  const [yMin, yMax] = domainFor(leftSeries, opts.yMin, opts.yMax);
  const [yMinR, yMaxR] = hasRight ? domainFor(rightSeries, opts.yMinR, opts.yMaxR) : [0, 1];

  const sx = x => padL + ((x - xMin) / (xMax - xMin || 1)) * (W - padL - padR);
  const syLeft = y => padT + (1 - (y - yMin) / (yMax - yMin || 1)) * (H - padT - padB);
  const syRight = y => padT + (1 - (y - yMinR) / (yMaxR - yMinR || 1)) * (H - padT - padB);
  const syFor = s => (s.axis === 'right' ? syRight : syLeft);

  const yTickCount = opts.yTicks ?? 4;
  const xTickCount = opts.xTicks ?? 5;
  const yFormat = opts.yFormat ?? (v => v.toFixed(0));
  const yFormatR = opts.yFormatR ?? (v => v.toFixed(0));
  const xFormat = opts.xFormat ?? (v => v.toFixed(0));

  let svg = '';

  // gridlines + left axis labels
  for (let i = 0; i <= yTickCount; i++) {
    const val = yMin + (i / yTickCount) * (yMax - yMin);
    const gy = syLeft(val);
    svg += `<line x1="${padL}" y1="${gy.toFixed(1)}" x2="${W - padR}" y2="${gy.toFixed(1)}" stroke="rgba(140,190,230,0.08)" stroke-width="1"/>`;
    svg += `<text x="${padL - 6}" y="${(gy + 3).toFixed(1)}" text-anchor="end" font-size="9" font-family="'JetBrains Mono',monospace" fill="rgba(136,146,168,0.75)">${yFormat(val)}</text>`;
  }
  // right axis labels
  if (hasRight) {
    for (let i = 0; i <= yTickCount; i++) {
      const val = yMinR + (i / yTickCount) * (yMaxR - yMinR);
      const gy = syRight(val);
      svg += `<text x="${W - padR + 6}" y="${(gy + 3).toFixed(1)}" text-anchor="start" font-size="9" font-family="'JetBrains Mono',monospace" fill="rgba(143,216,255,0.75)">${yFormatR(val)}</text>`;
    }
  }
  // x axis labels
  for (let i = 0; i <= xTickCount; i++) {
    const val = xMin + (i / xTickCount) * (xMax - xMin);
    const gx = sx(val);
    svg += `<text x="${gx.toFixed(1)}" y="${H - 2}" text-anchor="middle" font-size="9" font-family="'JetBrains Mono',monospace" fill="rgba(136,146,168,0.6)">${xFormat(val)}</text>`;
  }

  series.forEach(s => {
    if (s.points.length < 2) return;
    const sy = syFor(s);
    const d = s.points.map((p, i) => (i === 0 ? 'M' : 'L') + sx(p.x).toFixed(1) + ',' + sy(p.y).toFixed(1)).join(' ');
    svg += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width || 2}" ${s.dashed ? 'stroke-dasharray="5,5"' : ''} stroke-linecap="round" stroke-linejoin="round" opacity="${s.opacity ?? 1}"/>`;
    if (s.fill) {
      const last = s.points[s.points.length - 1];
      const first = s.points[0];
      const areaD = d + ` L${sx(last.x).toFixed(1)},${sy(yMin).toFixed(1)} L${sx(first.x).toFixed(1)},${sy(yMin).toFixed(1)} Z`;
      svg += `<path d="${areaD}" fill="${s.fill}" opacity="0.12"/>`;
    }
  });

  svgEl.innerHTML = svg;
}

// ---------- forecast chart ----------
async function refreshForecast() {
  try {
    const res = await fetch('/api/forecast');
    if (!res.ok) throw new Error('forecast fetch failed');
    const data = await res.json();

    const history = (data.history || []).map(h => ({ x: h.cycle, y: h.health }));
    const projected = (data.projected || []).map(p => ({ x: p.cycle, y: p.health }));

    const svg = document.getElementById('forecast-chart');
    const allX = history.concat(projected).map(p => p.x);
    drawLineChart(svg, [
      { points: history, color: '#3ddc97', width: 2.5 },
      { points: projected, color: '#ff6b7a', width: 2, dashed: true },
    ], {
      padT: 14, padB: 18, padL: 30, padR: 8,
      xMin: allX.length ? Math.min(...allX) : 0,
      xMax: allX.length ? Math.max(...allX) : 1,
      yMin: 0, yMax: 100,
      yTicks: 5,
      xTicks: 6,
      yFormat: v => v.toFixed(0),
      xFormat: v => v.toFixed(0),
    });

    const risk = data.risk || riskFromRul(data.latest_rul);
    applyBadge(document.getElementById('forecast-badge'), risk);
    setNum(document.getElementById('forecast-rul'), data.latest_rul != null ? fmt(data.latest_rul, 0) : '—');
    document.getElementById('forecast-rec').textContent = data.recommendation || 'Awaiting telemetry…';
  } catch (e) {
    // Backend not reachable — leave last-known values, will retry.
  }
}

// ---------- live telemetry ----------
function renderTelemetryBars(telemetry) {
  const host = document.getElementById('live-telemetry-cols');
  if (!telemetry) return;
  const ranges = {
    voltage: [0, 5], current: [-10, 10], power: [-200, 200],
    temperature: [0, 60], capacity: [0, 3], health: [0, 100],
    temp_rate_of_change: [-5, 5], voltage_rate_of_change: [-1, 1], cycle_percentage: [0, 100],
  };
  const units = {
    voltage: 'V', current: 'A', power: 'W', temperature: '°C',
    capacity: 'Ah', health: '%', temp_rate_of_change: '°C/s',
    voltage_rate_of_change: 'V/s', cycle_percentage: '%',
  };
  const entries = Object.entries(telemetry);
  host.innerHTML = entries.map(([key, val]) => {
    const [lo, hi] = ranges[key] || [0, Math.max(1, Math.abs(val) * 1.5)];
    const pct = Math.min(100, Math.max(0, ((val - lo) / (hi - lo)) * 100));
    const label = key.replace(/_/g, ' ');
    return `<div class="telemetry-bar">
      <div class="top"><span class="name">${label}</span><span class="val">${fmt(val, 2)}${units[key] || ''}</span></div>
      <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
    </div>`;
  }).join('');
}

function pushFeedRow(entry) {
  const feed = document.getElementById('feed');
  const empty = feed.querySelector('.feed-empty');
  if (empty) empty.remove();

  const t = new Date().toLocaleTimeString('en-GB', { hour12: false });
  const row = document.createElement('div');
  row.className = 'feed-row';
  const severity = String(entry.severity || 'ANOMALY').toUpperCase();
  const method = formatDetectionMethod(entry.method || 'UNKNOWN');
  row.innerHTML = `<span class="t">${t}</span><span class="desc"><b>${escapeHtml(entry.source || 'LIVE')}</b> record ${entry.index} — <b>${severity}</b> · ${method} · score ${fmt(entry.score, 3)}</span>`;
  feed.insertBefore(row, feed.firstChild);
  while (feed.children.length > 40) feed.removeChild(feed.lastChild);
}

async function pollLive() {
  try {
    const res = await fetch('/api/live/next');
    if (!res.ok) throw new Error('live fetch failed');
    const data = await res.json();
    setConn('Telemetry link nominal', true);

    state.recordsStreamed += 1;
    setNum(document.getElementById('records-count'), state.recordsStreamed);

    const t = data.telemetry || {};
    setDemoUI(
      !!data.demo_mode && !!data.demo_fault_active,
      data.demo_fault_type,
      data.demo_progress || 0
    );
    const rul = data.rul?.rul ?? null;
    const isAnomaly = !!(data.anomaly && (data.anomaly.anomaly ?? data.anomaly.is_anomaly));
    const score = data.anomaly?.score;

    // health gauge
    const health = t.health ?? 0;
    const ring = document.getElementById('health-ring');
    const circumference = 264;
    const offset = circumference - (Math.min(100, Math.max(0, health)) / 100) * circumference;
    ring.style.strokeDashoffset = offset;
    const rulRisk = riskFromRul(rul);
    const anomalySeverity = String(data.anomaly?.severity || 'NORMAL').toUpperCase();
    const statusRisk = riskFromSeverity(anomalySeverity);
    const ringColor = statusRisk === 'critical' ? '#ff6b7a' : statusRisk === 'watch' ? '#ffb454' : '#3ddc97';
    ring.setAttribute('stroke', ringColor);
    setNum(document.getElementById('health-val'), fmt(health, 1));

    applyBadge(
      document.getElementById('status-badge'),
      statusRisk,
      isAnomaly ? anomalySeverity : 'NOMINAL'
    );
    document.getElementById('source-val').textContent = data.source || '—';
    document.getElementById('cycle-val').textContent = data.cycle_percentage != null ? fmt(data.cycle_percentage, 1) + '%' : '—';
    document.getElementById('ref-val').textContent = [data.true_fault_type, data.true_severity].filter(Boolean).join(' / ') || 'Normal / Normal';

    renderDiagnostic(
      data.anomaly,
      data.xai,
      data.recommendation,
      t
    );

    // RUL panel
    setNum(document.getElementById('rul-num'), rul != null ? fmt(rul, 0) : '—');
    document.getElementById('rul-bar').style.width = Math.min(100, ((rul ?? 0) / 700) * 100) + '%';
    document.getElementById('rul-bar').style.background = rulRisk === 'critical'
      ? 'linear-gradient(90deg,#ff6b7a,#ffb454)'
      : rulRisk === 'watch'
        ? 'linear-gradient(90deg,#ffb454,#ffd166)'
        : 'linear-gradient(90deg,#3ddc97,#4ee6c8)';

    // anomaly stats
    if (isAnomaly) {
      state.anomalyCount += 1;
      pushFeedRow({
        source: data.source,
        index: data.index,
        score,
        severity: data.anomaly?.severity,
        method: data.anomaly?.detection_method
      });
    }
    setNum(document.getElementById('anomaly-count'), state.anomalyCount);
    setNum(document.getElementById('anomaly-rate-num'), fmt((state.anomalyCount / state.recordsStreamed) * 100, 1));

    // component status (derived from telemetry, for a HUD-style readout)
    const battery = t.health ?? 0;
    const thermal = t.temperature ?? 0;
    const powerBus = t.power ?? 0;
    document.getElementById('comp-battery').textContent = fmt(battery, 1) + '%';
    document.getElementById('comp-battery-bar').style.width = Math.min(100, battery) + '%';
    document.getElementById('comp-thermal').textContent = fmt(thermal, 1) + '°C';
    document.getElementById('comp-thermal-bar').style.width = Math.min(100, (thermal / 60) * 100) + '%';
    document.getElementById('comp-power').textContent = fmt(powerBus, 1) + 'W';
    document.getElementById('comp-power-bar').style.width = Math.min(100, Math.max(0, ((powerBus + 200) / 400) * 100)) + '%';

    // live telemetry bars
    renderTelemetryBars(t);

    // temp/power rolling chart
    state.tempPowerHistory.push({ temperature: t.temperature, power: t.power });
    if (state.tempPowerHistory.length > TELEMETRY_HISTORY_LEN) state.tempPowerHistory.shift();
    const tempSeries = state.tempPowerHistory.map((p, i) => ({ x: i, y: p.temperature }));
    const powerSeries = state.tempPowerHistory.map((p, i) => ({ x: i, y: p.power }));
    drawLineChart(document.getElementById('temp-chart'), [
      { points: tempSeries, color: '#ffb454', width: 2, axis: 'left' },
      { points: powerSeries, color: '#8fd8ff', width: 2, axis: 'right' },
    ], {
      padT: 10, padB: 16, padL: 26, padR: 26,
      yTicks: 3, xTicks: 4,
      yFormat: v => v.toFixed(0),
      yFormatR: v => v.toFixed(0),
    });

  } catch (e) {
    setConn('Telemetry link lost — retrying…', false);
  }
}

// ---------- judge demo controls ----------
async function resetDashboardSession() {
  state.recordsStreamed = 0;
  state.anomalyCount = 0;
  state.tempPowerHistory = [];
  setNum(document.getElementById('records-count'), '0');
  setNum(document.getElementById('anomaly-count'), '0');
  setNum(document.getElementById('anomaly-rate-num'), '0.0');
  const feed = document.getElementById('feed');
  if (feed) feed.innerHTML = '<div class="feed-empty">No anomalies flagged yet this session.</div>';
}

function setDemoUI(active, faultType = null, progress = 0) {
  const badge = document.getElementById('demo-status-badge');
  const text = document.getElementById('demo-status-text');
  const fill = document.getElementById('demo-progress-fill');
  if (!badge || !text || !fill) return;

  if (active) {
    const label = String(faultType || 'FAULT').replaceAll('_', ' ').toUpperCase();
    applyBadge(badge, 'critical', `DEMO: ${label}`);
    text.textContent = `Controlled demo active — ${label.toLowerCase()} is being injected into the live telemetry stream.`;
    fill.style.width = `${Math.min(100, Math.max(0, Number(progress) * 100))}%`;
  } else {
    applyBadge(badge, 'safe', 'NORMAL LIVE');
    text.textContent = 'Normal simulated telemetry active — no fault is injected until you choose one.';
    fill.style.width = '0%';
  }
}

async function startDemoFault(faultType) {
  const buttons = [...document.querySelectorAll('[data-demo-fault], #demo-stop')];
  buttons.forEach(b => b.disabled = true);
  try {
    await resetDashboardSession();
    const reset = await fetch('/api/live/reset', { method: 'POST' });
    if (!reset.ok) throw new Error('live reset failed');

    const res = await fetch('/api/demo/fault', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ fault_type: faultType, duration: 12 })
    });
    if (!res.ok) throw new Error('demo fault start failed');

    setDemoUI(true, faultType, 0);
    await pollLive();
    await refreshForecast();
  } catch (e) {
    setDemoUI(false);
    setConn('Demo control failed — retrying…', false);
  } finally {
    buttons.forEach(b => b.disabled = false);
  }
}

async function stopDemo() {
  const buttons = [...document.querySelectorAll('[data-demo-fault], #demo-stop')];
  buttons.forEach(b => b.disabled = true);
  try {
    const res = await fetch('/api/demo/reset', { method: 'POST' });
    if (!res.ok) throw new Error('demo reset failed');
    await resetDashboardSession();
    setDemoUI(false);
    await pollLive();
    await refreshForecast();
  } catch (e) {
    setConn('Normal reset failed — retrying…', false);
  } finally {
    buttons.forEach(b => b.disabled = false);
  }
}

document.querySelectorAll('[data-demo-fault]').forEach(btn => {
  btn.addEventListener('click', () => startDemoFault(btn.dataset.demoFault));
});
const stopDemoBtn = document.getElementById('demo-stop');
if (stopDemoBtn) stopDemoBtn.addEventListener('click', stopDemo);

// ---------- boot ----------
pollLive();
refreshForecast();
setInterval(pollLive, POLL_MS);
setInterval(refreshForecast, POLL_MS * 4);
