import {
  CALIBRATED_BETAS,
  PRESET_SCENARIOS,
  computeCounterfactualLevers,
  runForecastSimulation,
} from "./engine.js";

const state = { ...PRESET_SCENARIOS.friendsToLovers };

const sliderFields = [
  { id: "monthsTogether", fmt: (v) => `${Math.round(v)} mo` },
  { id: "tPreMonths", fmt: (v) => `${Number(v).toFixed(1)} mo` },
  { id: "attr", fmt: (v) => `${Number(v).toFixed(1)} / 10` },
  { id: "fun", fmt: (v) => `${Number(v).toFixed(1)} / 10` },
  { id: "shar", fmt: (v) => `${Number(v).toFixed(1)} / 10` },
  { id: "sinc", fmt: (v) => `${Number(v).toFixed(1)} / 10` },
  { id: "prob", fmt: (v) => `${Number(v).toFixed(1)} / 10` },
  { id: "selectivityPct", fmt: (v) => `${Math.round(v)}%` },
  { id: "r_s", fmt: (v) => Number(v).toFixed(2) },
  { id: "v_s", fmt: (v) => Number(v).toFixed(2) },
  { id: "lambda_s", fmt: (v) => Number(v).toFixed(2) },
  { id: "d_s", fmt: (v) => Number(v).toFixed(2) },
];

function formatDuration(months, enduringBeyond5Y) {
  if (enduringBeyond5Y || months >= 60) {
    return "5.0+ yrs";
  }
  if (months < 1) {
    return "< 1 mo";
  }
  if (months >= 24) {
    return `${(months / 12).toFixed(1)} yrs`;
  }
  return `${months.toFixed(1)} mo`;
}

function syncControlsFromState() {
  document.getElementById("partnerA").value = state.partnerA;
  document.getElementById("partnerB").value = state.partnerB;
  document.getElementById("attachmentA").value = state.attachmentA;
  document.getElementById("attachmentB").value = state.attachmentB;

  const btnTogether = document.getElementById("modeTogetherBtn");
  const btnSpark = document.getElementById("modeSparkBtn");
  const monthsRow = document.getElementById("monthsTogetherRow");

  btnTogether.classList.toggle("active", state.isTogether);
  btnSpark.classList.toggle("active", !state.isTogether);
  monthsRow.classList.toggle("hidden", !state.isTogether);

  for (const sf of sliderFields) {
    const inputEl = document.getElementById(sf.id);
    const valEl = document.getElementById(`${sf.id}Val`);
    if (inputEl && valEl) {
      inputEl.value = String(state[sf.id]);
      valEl.textContent = sf.fmt(state[sf.id]);
    }
  }
}

function setupCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(280, rect.width);
  const height = Math.max(200, rect.height);
  if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, width, height };
}

function drawSurvivalChart(result) {
  const canvas = document.getElementById("survivalCanvas");
  const { ctx, width, height } = setupCanvas(canvas);
  ctx.clearRect(0, 0, width, height);

  const pad = { left: 42, right: 16, top: 16, bottom: 28 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const xOf = (m) => pad.left + (m / 60) * plotW;
  const yOf = (pct) => pad.top + (1 - pct / 100) * plotH;

  // Gridlines
  ctx.strokeStyle = "#ebe6dc";
  ctx.lineWidth = 1;
  ctx.font = "11px 'JetBrains Mono', monospace";
  ctx.fillStyle = "#857f75";

  for (const pct of [0, 25, 50, 75, 100]) {
    const y = yOf(pct);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(width - pad.right, y);
    ctx.stroke();
    ctx.fillText(`${pct}%`, 6, y + 4);
  }

  for (const m of [0, 6, 12, 24, 36, 48, 60]) {
    const x = xOf(m);
    ctx.fillText(`${m}m`, x - 9, height - 8);
  }

  // Month-6 Shift & Month-12 Cliff reference lines
  ctx.save();
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = "#9d968b";
  ctx.beginPath();
  ctx.moveTo(xOf(6), pad.top);
  ctx.lineTo(xOf(6), pad.top + plotH);
  ctx.stroke();

  ctx.strokeStyle = "#c85a32";
  ctx.beginPath();
  ctx.moveTo(xOf(12), pad.top);
  ctx.lineTo(xOf(12), pad.top + plotH);
  ctx.stroke();
  ctx.restore();

  // Current month marker
  if (state.isTogether && state.monthsTogether > 0 && state.monthsTogether <= 60) {
    const cx = xOf(state.monthsTogether);
    ctx.save();
    ctx.strokeStyle = "#2c4c63";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(cx, pad.top);
    ctx.lineTo(cx, pad.top + plotH);
    ctx.stroke();
    ctx.restore();
  }

  // Area fill under survival curve
  const surv = result.series.survival;
  ctx.beginPath();
  ctx.moveTo(xOf(0), yOf(0));
  for (let m = 0; m <= 60; m++) {
    ctx.lineTo(xOf(m), yOf(surv[m] * 100));
  }
  ctx.lineTo(xOf(60), yOf(0));
  ctx.closePath();
  const grad = ctx.createLinearGradient(0, pad.top, 0, pad.top + plotH);
  grad.addColorStop(0, "rgba(29, 107, 87, 0.24)");
  grad.addColorStop(1, "rgba(29, 107, 87, 0.02)");
  ctx.fillStyle = grad;
  ctx.fill();

  // Survival curve stroke
  ctx.beginPath();
  for (let m = 0; m <= 60; m++) {
    const x = xOf(m);
    const y = yOf(surv[m] * 100);
    if (m === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.strokeStyle = "#1d6b57";
  ctx.lineWidth = 2.6;
  ctx.stroke();
}

function drawNeuroChart(result) {
  const canvas = document.getElementById("neuroCanvas");
  const { ctx, width, height } = setupCanvas(canvas);
  ctx.clearRect(0, 0, width, height);

  const pad = { left: 38, right: 16, top: 16, bottom: 28 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const xOf = (m) => pad.left + (m / 60) * plotW;
  const yOf = (val) => pad.top + (1 - Math.max(-0.1, Math.min(1.05, val)) / 1.05) * plotH;

  ctx.strokeStyle = "#ebe6dc";
  ctx.lineWidth = 1;
  ctx.font = "11px 'JetBrains Mono', monospace";
  ctx.fillStyle = "#857f75";

  for (const v of [0.0, 0.25, 0.5, 0.75, 1.0]) {
    const y = yOf(v);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(width - pad.right, y);
    ctx.stroke();
    ctx.fillText(v.toFixed(2), 4, y + 4);
  }
  for (const m of [0, 12, 24, 36, 48, 60]) {
    ctx.fillText(`${m}m`, xOf(m) - 9, height - 8);
  }

  // Breakup threshold theta_a line
  const thetaY = yOf(result.presentStatus.theta);
  ctx.save();
  ctx.setLineDash([5, 4]);
  ctx.strokeStyle = "#7a3b2e";
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  ctx.moveTo(pad.left, thetaY);
  ctx.lineTo(width - pad.right, thetaY);
  ctx.stroke();
  ctx.fillStyle = "#7a3b2e";
  ctx.fillText(`θ_a=${result.presentStatus.theta.toFixed(2)}`, width - pad.right - 68, thetaY - 5);
  ctx.restore();

  const lines = [
    { arr: result.series.P, color: "#c85a32", width: 2.0 },
    { arr: result.series.I, color: "#2c4c63", width: 2.2 },
    { arr: result.series.C, color: "#b5423d", width: 1.8 },
    { arr: result.series.U, color: "#1d6b57", width: 2.6 },
  ];

  for (const ln of lines) {
    ctx.beginPath();
    for (let m = 0; m <= 60; m++) {
      const x = xOf(m);
      const y = yOf(ln.arr[m]);
      if (m === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = ln.color;
    ctx.lineWidth = ln.width;
    ctx.stroke();
  }
}

function buildDiagnosticItems(result) {
  const items = [];
  const ps = result.presentStatus;

  // 1. Regime & Trauma-Bond Check (Finding F6)
  if (result.regime.code === "IR") {
    items.push({
      title: "Trauma-Bond Passion Paradox Detected (Finding F6)",
      body: `Passion is elevated (P = ${ps.P.toFixed(2)}), but high hot-cold volatility (λ_s = ${state.lambda_s.toFixed(2)}) is starving oxytocin intimacy (I = ${ps.I.toFixed(2)}) and driving conflict (C = ${ps.C.toFixed(2)}) toward breakup threshold θ_a = ${ps.theta.toFixed(2)}.`,
    });
  } else {
    items.push({
      title: `Regime Review: ${result.regime.name}`,
      body: result.regime.summary,
    });
  }

  // 2. Partial Suppressor Check (Finding F3)
  if (state.sinc >= 7.5 && state.fun < 5.8) {
    items.push({
      title: "Seriousness Suppressor Imbalance (Stage 1 Finding F3)",
      body: `Perceived sincerity is high (${state.sinc.toFixed(1)}/10) while playful humor is low (${state.fun.toFixed(1)}/10). In Columbia's N=6,962 regressions, earnestness without playfulness acts as a negative suppressor (β_sinc = −0.259).`,
    });
  } else {
    items.push({
      title: `Acquaintance Gate Calibration (t_pre = ${state.tPreMonths.toFixed(1)} mo)`,
      body: `Pre-dating acquaintance retains ${result.looksRetainedPct.toFixed(1)}% of initial physical-looks gating weight (γ = 0.22), yielding a ${(result.entryProbP0 * 100).toFixed(1)}% calibrated Month-0 entry probability.`,
    });
  }

  // 3. Over-Pacing & Attachment Pairing Check
  if (state.d_s > 0.55) {
    const excess = (state.d_s - 0.55).toFixed(2);
    items.push({
      title: `Early Over-Pacing Reactance Active (d_s = ${state.d_s.toFixed(2)} > 0.55)`,
      body: `Pacing exceeds optimal 0.55 by +${excess}, activating attachment reactance κ_pace = ${result.blendedAttachment.kappa_pace.toFixed(2)} (${state.attachmentA} × ${state.attachmentB}) which penalizes early intimacy.`,
    });
  } else {
    items.push({
      title: `Attachment Dyad (${state.attachmentA} × ${state.attachmentB})`,
      body: `Blended intimacy gain g_resp = ${result.blendedAttachment.g_resp.toFixed(2)}, breakup threshold θ_a = ${ps.theta.toFixed(2)}, current utility safety margin U − θ_a = ${ps.margin >= 0 ? "+" : ""}${ps.margin.toFixed(2)}.`,
    });
  }

  return items;
}

function renderAll() {
  const res = runForecastSimulation(state, { nTrajectories: 900, horizonMonths: 60, seed: 20261205 });
  const levers = computeCounterfactualLevers(state, res);

  const nameA = (state.partnerA || "Partner A").trim();
  const nameB = (state.partnerB || "Partner B").trim();

  document.getElementById("coupleHeadlineEyebrow").textContent =
    `${nameA.toUpperCase()} & ${nameB.toUpperCase()} · 900 SEEDED MONTE CARLO TRAJECTORIES`;

  const badgeEl = document.getElementById("verdictBadge");
  badgeEl.textContent = res.regime.name;
  badgeEl.className = `verdict-badge tone-${res.regime.tone}`;

  document.getElementById("verdictHeadline").textContent = res.verdict.title;
  document.getElementById("verdictSubtitle").textContent = res.verdict.subtitle;

  document.getElementById("looksDecayBadge").textContent = `Looks wt: ${res.looksRetainedPct.toFixed(1)}%`;
  document.getElementById("thetaBadge").textContent = `θ_a = ${res.presentStatus.theta.toFixed(2)}`;

  document.getElementById("kpiLoveScore").textContent = `${res.loveScore.toFixed(1)} / 100`;
  document.getElementById("kpiEntryFoot").textContent = `M0 Entry Odds: ${(res.entryProbP0 * 100).toFixed(1)}%`;

  document.getElementById("kpiMedianDuration").textContent = formatDuration(
    res.forecast.medDur,
    res.forecast.enduringBeyond5Y
  );
  const q25Txt = res.forecast.q25Dur >= 60 ? "60+" : Math.round(res.forecast.q25Dur).toString();
  const q75Txt = res.forecast.q75Dur >= 60 ? "60+" : Math.round(res.forecast.q75Dur).toString();
  document.getElementById("kpiIqrFoot").textContent = `IQR: ${q25Txt} – ${q75Txt} mo`;

  document.getElementById("kpiStay24").textContent = `${(res.forecast.surv24 * 100).toFixed(1)}%`;
  document.getElementById("kpiStay60Foot").textContent =
    `+24m ahead · 5yr: ${(res.forecast.surv60 * 100).toFixed(1)}%`;

  // Present Status Box
  const ps = res.presentStatus;
  document.getElementById("presentStatusHeading").textContent = state.isTogether
    ? `Present Status Review (Month ${ps.month})`
    : "Projected Month-0 Starting State";

  const marginEl = document.getElementById("marginPill");
  marginEl.textContent = `U − θ_a: ${ps.margin >= 0 ? "+" : ""}${ps.margin.toFixed(2)}`;

  document.getElementById("valPassion").textContent = ps.P.toFixed(2);
  document.getElementById("barPassion").style.width = `${Math.round(ps.P * 100)}%`;

  document.getElementById("valIntimacy").textContent = ps.I.toFixed(2);
  document.getElementById("barIntimacy").style.width = `${Math.round(ps.I * 100)}%`;

  document.getElementById("valConflict").textContent = ps.C.toFixed(2);
  document.getElementById("barConflict").style.width = `${Math.round(ps.C * 100)}%`;

  const uClamped = Math.max(0, Math.min(1, ps.U));
  document.getElementById("valUtility").textContent = ps.U.toFixed(2);
  document.getElementById("barUtility").style.width = `${Math.round(uClamped * 100)}%`;

  document.getElementById("thresholdExplain").textContent = `Breakup Gate θ_a = ${ps.theta.toFixed(2)}`;
  document.getElementById("hazardWindowNote").textContent =
    res.forecast.peakHazardRate > 0.005
      ? `Peak Hazard Window: Month ${res.forecast.peakHazardMonth}`
      : "Hazard Window: Minimal (<0.5%/mo)";

  // Render Diagnostic List safely with textContent
  const diagList = document.getElementById("diagnosticList");
  diagList.replaceChildren();
  for (const item of buildDiagnosticItems(res)) {
    const li = document.createElement("li");
    li.className = "review-item";
    const tDiv = document.createElement("div");
    tDiv.className = "review-item-title";
    tDiv.textContent = item.title;
    const bDiv = document.createElement("div");
    bDiv.textContent = item.body;
    li.append(tDiv, bDiv);
    diagList.appendChild(li);
  }

  // Render Counterfactual Levers
  const leverList = document.getElementById("leverList");
  leverList.replaceChildren();
  for (const lv of levers) {
    const li = document.createElement("li");
    li.className = "lever-item";
    const left = document.createElement("div");
    const title = document.createElement("div");
    title.className = "review-item-title";
    title.textContent = lv.title;
    const sub = document.createElement("div");
    sub.style.fontSize = "11.8px";
    sub.style.color = "#57534d";
    sub.textContent = lv.detail;
    left.append(title, sub);

    const pill = document.createElement("span");
    pill.className = "lever-delta";
    if (Math.abs(lv.deltaSurv24) >= 0.5) {
      const sign = lv.deltaSurv24 >= 0 ? "+" : "";
      pill.textContent = `${sign}${lv.deltaSurv24.toFixed(1)}% M24`;
    } else if (Math.abs(lv.deltaMonths) >= 0.5) {
      const sign = lv.deltaMonths >= 0 ? "+" : "";
      pill.textContent = `${sign}${lv.deltaMonths.toFixed(1)} mo`;
    } else {
      const sign = lv.deltaScore >= 0 ? "+" : "";
      pill.textContent = `${sign}${lv.deltaScore.toFixed(1)} pts`;
    }
    li.append(left, pill);
    leverList.appendChild(li);
  }

  // Render Live Formula Boxes
  const fg = document.getElementById("formulaGrid");
  fg.replaceChildren();
  const z = res.zScores;
  const formulaCards = [
    {
      label: "1. Hybrid Bridge Entry Gate P_0",
      eq: `w_looks(${state.tPreMonths}) = ${CALIBRATED_BETAS.beta_attr.toFixed(3)}·e^(−0.22×${state.tPreMonths}) = ${res.w_looks.toFixed(3)}\nS_sync = ${res.socialBlock >= 0 ? "+" : ""}${res.socialBlock.toFixed(3)} | P_0 = ${(res.entryProbP0 * 100).toFixed(2)}%`,
    },
    {
      label: "2. Monthly Neuro-State Updates",
      eq: `ΔP = −h_t + 0.055(${state.v_s.toFixed(2)}) + (${res.blendedAttachment.alpha_vol.toFixed(2)})(${state.lambda_s.toFixed(2)})m_t\nΔI = ${res.blendedAttachment.g_resp.toFixed(2)}(${state.r_s.toFixed(2)}) − 0.12(${state.lambda_s.toFixed(2)}) − 0.5Φ_pace`,
    },
    {
      label: "3. Utility Survival Gate U_t ≥ θ_a",
      eq: `${ps.month <= 6 ? "U_t = 0.65·P + 0.35·I − 0.60·C" : "U_t = 0.30·P + 0.70·I − 0.60·C"}\nCurrent: ${ps.U.toFixed(3)} vs θ_a = ${ps.theta.toFixed(3)} (${ps.margin >= 0 ? "SAFE" : "AT RISK"})`,
    },
    {
      label: "4. Columbia Z-Score Inputs",
      eq: `z_attr=${z.z_attr >= 0 ? "+" : ""}${z.z_attr.toFixed(2)}, z_fun=${z.z_fun >= 0 ? "+" : ""}${z.z_fun.toFixed(2)}, z_shar=${z.z_shar >= 0 ? "+" : ""}${z.z_shar.toFixed(2)}\nz_sinc=${z.z_sinc >= 0 ? "+" : ""}${z.z_sinc.toFixed(2)}, z_prob=${z.z_prob >= 0 ? "+" : ""}${z.z_prob.toFixed(2)}, z_LOO=${z.z_LOO >= 0 ? "+" : ""}${z.z_LOO.toFixed(2)}`,
    },
  ];
  for (const fc of formulaCards) {
    const box = document.createElement("div");
    box.className = "formula-box";
    const lbl = document.createElement("div");
    lbl.className = "formula-label";
    lbl.textContent = fc.label;
    const body = document.createElement("div");
    body.style.whiteSpace = "pre-line";
    body.textContent = fc.eq;
    box.append(lbl, body);
    fg.appendChild(box);
  }

  drawSurvivalChart(res);
  drawNeuroChart(res);
}

function bindEvents() {
  for (const sf of sliderFields) {
    const el = document.getElementById(sf.id);
    const valEl = document.getElementById(`${sf.id}Val`);
    el.addEventListener("input", () => {
      state[sf.id] = Number(el.value);
      valEl.textContent = sf.fmt(state[sf.id]);
      clearActivePresetPill();
      renderAll();
    });
  }

  for (const textId of ["partnerA", "partnerB"]) {
    document.getElementById(textId).addEventListener("input", (e) => {
      state[textId] = e.target.value;
      renderAll();
    });
  }

  for (const selId of ["attachmentA", "attachmentB"]) {
    document.getElementById(selId).addEventListener("change", (e) => {
      state[selId] = e.target.value;
      clearActivePresetPill();
      renderAll();
    });
  }

  document.getElementById("modeTogetherBtn").addEventListener("click", () => {
    state.isTogether = true;
    if (state.monthsTogether === 0) state.monthsTogether = 4;
    syncControlsFromState();
    renderAll();
  });

  document.getElementById("modeSparkBtn").addEventListener("click", () => {
    state.isTogether = false;
    syncControlsFromState();
    renderAll();
  });

  document.querySelectorAll(".preset-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.getAttribute("data-preset");
      if (PRESET_SCENARIOS[key]) {
        Object.assign(state, PRESET_SCENARIOS[key]);
        document.querySelectorAll(".preset-pill").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        syncControlsFromState();
        renderAll();
      }
    });
  });

  window.addEventListener("resize", () => renderAll());
}

function clearActivePresetPill() {
  document.querySelectorAll(".preset-pill").forEach((b) => b.classList.remove("active"));
}

syncControlsFromState();
bindEvents();
renderAll();
