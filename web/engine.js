/**
 * SyncLab Mathematical Engine (Path A Columbia Speed Dating Logit + Hybrid Bridge + Path B 60-Month ABM)
 * Exact parameters calibrated on N_clean = 6,962 Columbia Speed Dating dyads (551 participant clusters).
 * Runs 100% locally in the browser — zero network requests, zero user data transmission.
 */

export const CALIBRATED_BETAS = Object.freeze({
  beta_0: -0.322638,
  beta_attr: 1.057444,
  beta_fun: 0.464652,
  beta_shar: 0.456594,
  beta_sinc: -0.259429,
  beta_prob: 0.431231,
  beta_LOO: -0.183226,
  beta_LOO2: -0.011294,
  beta_gender: -0.289396,
});

export const COLUMBIA_MOMENTS = Object.freeze({
  attr_o: { mean: 6.191985, std: 1.948175 },
  fun_o: { mean: 6.395863, std: 1.956091 },
  shar_o: { mean: 5.458130, std: 2.146247 },
  sinc_o: { mean: 7.163100, std: 1.740872 },
  prob_o: { mean: 5.254022, std: 2.142661 },
  LOO: { mean: 0.422093, std: 0.254787 },
});

export const ATTACHMENT_MATRIX = Object.freeze({
  Secure: { g_resp: 0.18, alpha_vol: -0.10, delta_vol: 0.45, kappa_pace: 0.08, theta_a: 0.42 },
  Dismissing: { g_resp: 0.10, alpha_vol: -0.05, delta_vol: 0.30, kappa_pace: 0.35, theta_a: 0.46 },
  Anxious: { g_resp: 0.20, alpha_vol: 0.34, delta_vol: 0.28, kappa_pace: 0.02, theta_a: 0.35 },
  Fearful: { g_resp: 0.12, alpha_vol: 0.15, delta_vol: 0.40, kappa_pace: 0.28, theta_a: 0.44 },
});

export const PRESET_SCENARIOS = Object.freeze({
  friendsToLovers: {
    label: "Slow-Burn Friends to Lovers",
    partnerA: "Maya",
    partnerB: "Ethan",
    isTogether: true,
    monthsTogether: 8,
    tPreMonths: 9,
    attr: 6.8,
    fun: 8.4,
    shar: 8.5,
    sinc: 8.2,
    prob: 8.0,
    selectivityPct: 38,
    attachmentA: "Secure",
    attachmentB: "Secure",
    r_s: 0.85,
    v_s: 0.68,
    lambda_s: 0.06,
    d_s: 0.52,
  },
  coldSpark: {
    label: "First-Date Chemistry Spark",
    partnerA: "Liam",
    partnerB: "Sofia",
    isTogether: false,
    monthsTogether: 0,
    tPreMonths: 0,
    attr: 8.2,
    fun: 7.8,
    shar: 6.9,
    sinc: 7.4,
    prob: 7.5,
    selectivityPct: 42,
    attachmentA: "Secure",
    attachmentB: "Anxious",
    r_s: 0.72,
    v_s: 0.70,
    lambda_s: 0.16,
    d_s: 0.54,
  },
  traumaBondIR: {
    label: "Hot & Cold Trauma-Bond (IR)",
    partnerA: "Chloe",
    partnerB: "Noah",
    isTogether: true,
    monthsTogether: 2,
    tPreMonths: 1,
    attr: 8.5,
    fun: 8.1,
    shar: 5.4,
    sinc: 4.8,
    prob: 4.6,
    selectivityPct: 32,
    attachmentA: "Anxious",
    attachmentB: "Dismissing",
    r_s: 0.24,
    v_s: 0.82,
    lambda_s: 0.85,
    d_s: 0.44,
  },
  aloofHypo: {
    label: "High-Looks Aloof Drift",
    partnerA: "Ava",
    partnerB: "Julian",
    isTogether: true,
    monthsTogether: 3,
    tPreMonths: 0,
    attr: 8.8,
    fun: 5.2,
    shar: 4.8,
    sinc: 6.4,
    prob: 4.5,
    selectivityPct: 18,
    attachmentA: "Dismissing",
    attachmentB: "Secure",
    r_s: 0.25,
    v_s: 0.28,
    lambda_s: 0.42,
    d_s: 0.18,
  },
  overPacedHyper: {
    label: "Love-Bombed Over-Paced Sprint",
    partnerA: "Zoe",
    partnerB: "Kai",
    isTogether: true,
    monthsTogether: 2,
    tPreMonths: 0,
    attr: 7.0,
    fun: 6.8,
    shar: 5.8,
    sinc: 6.2,
    prob: 8.6,
    selectivityPct: 82,
    attachmentA: "Fearful",
    attachmentB: "Anxious",
    r_s: 0.46,
    v_s: 0.35,
    lambda_s: 0.68,
    d_s: 0.90,
  },
});

const GAMMA_DECAY = 0.22;

function clamp(x, lo, hi) {
  return x < lo ? lo : x > hi ? hi : x;
}

/** Deterministic Mulberry32 PRNG */
function createRng(seed) {
  let a = seed >>> 0;
  return function nextUniform() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Box-Muller normal variate */
function sampleNormal(rng, mean = 0.0, sd = 1.0) {
  let u1 = rng();
  let u2 = rng();
  if (u1 < 1e-12) u1 = 1e-12;
  const z0 = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  return mean + sd * z0;
}

function zScore(col, rawVal) {
  const m = COLUMBIA_MOMENTS[col];
  return (rawVal - m.mean) / m.std;
}

export function blendAttachment(attA, attB) {
  const pa = ATTACHMENT_MATRIX[attA] || ATTACHMENT_MATRIX.Secure;
  const pb = ATTACHMENT_MATRIX[attB] || ATTACHMENT_MATRIX.Secure;
  return {
    g_resp: 0.5 * (pa.g_resp + pb.g_resp),
    alpha_vol: 0.5 * (pa.alpha_vol + pb.alpha_vol),
    delta_vol: 0.5 * (pa.delta_vol + pb.delta_vol),
    kappa_pace: 0.65 * Math.max(pa.kappa_pace, pb.kappa_pace) + 0.35 * Math.min(pa.kappa_pace, pb.kappa_pace),
    theta_a: 0.60 * Math.max(pa.theta_a, pb.theta_a) + 0.40 * Math.min(pa.theta_a, pb.theta_a),
  };
}

export function classifyRegime(inp) {
  if (inp.lambda_s >= 0.60 && inp.v_s >= 0.60 && inp.r_s <= 0.45) {
    return {
      code: "IR",
      name: "Intermittent Reinforcement (Trauma-Bond Alert)",
      tone: "danger",
      summary: "High novelty + severe hot-cold volatility spikes short-term dopamine passion while starving intimacy and accelerating conflict burnout.",
    };
  }
  if (inp.lambda_s >= 0.50 || (inp.d_s > 0.72 && inp.selectivityPct > 70)) {
    return {
      code: "Hyper",
      name: "Hyper-Sync (Over-Paced / High Volatility)",
      tone: "warning",
      summary: "Rapid commitment pacing (d_s > 0.55) or elevated emotional volatility triggers attachment reactance and conflict accumulation.",
    };
  }
  if (inp.r_s < 0.42 && inp.v_s < 0.45) {
    return {
      code: "Hypo",
      name: "Hypo-Sync (Responsiveness Deficit)",
      tone: "warning",
      summary: "Low emotional responsiveness prevents oxytocin intimacy from compounding before the Month-6 Passion-to-Intimacy utility shift.",
    };
  }
  if (inp.r_s >= 0.65 && inp.lambda_s <= 0.25) {
    return {
      code: "Perfect",
      name: "Optimal Calibrated Synchronization",
      tone: "good",
      summary: "Consistent responsiveness, shared novelty, and low volatility compound deep intimacy that buffers passion habituation past Month 12.",
    };
  }
  return {
    code: "Mixed",
    name: "Transitional / Mixed Synchronization",
    tone: "neutral",
    summary: "Moderate synchronization signals — long-term stability hinges on building responsiveness before the Month-6 and Month-12 transitions.",
  };
}

function percentile(sortedArr, p) {
  if (sortedArr.length === 0) return 0;
  const idx = (p / 100) * (sortedArr.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) return sortedArr[lo];
  return sortedArr[lo] + (idx - lo) * (sortedArr[hi] - sortedArr[lo]);
}

export function runForecastSimulation(inp, options = {}) {
  const nTraj = options.nTrajectories || 900;
  const horizon = options.horizonMonths || 60;
  const rng = createRng(options.seed || 20261205);

  const z_attr = zScore("attr_o", inp.attr);
  const z_fun = zScore("fun_o", inp.fun);
  const z_shar = zScore("shar_o", inp.shar);
  const z_sinc = zScore("sinc_o", inp.sinc);
  const z_prob = zScore("prob_o", inp.prob);
  const z_LOO = zScore("LOO", inp.selectivityPct / 100.0);

  const b = CALIBRATED_BETAS;
  const looksRetained = Math.exp(-GAMMA_DECAY * inp.tPreMonths);
  const w_looks = b.beta_attr * looksRetained;
  const alpha_rel = clamp(inp.tPreMonths / 9.0, 0.0, 1.6);

  const socialBlock =
    b.beta_fun * z_fun +
    b.beta_shar * z_shar +
    b.beta_sinc * z_sinc +
    b.beta_prob * z_prob +
    b.beta_LOO * z_LOO +
    b.beta_LOO2 * (z_LOO * z_LOO);

  // Average gender baseline (0.5 * beta_gender) for gender-neutral dyadic gate
  const baseEta =
    b.beta_0 +
    w_looks * z_attr +
    (1.0 + 0.5 * alpha_rel) * socialBlock +
    0.5 * b.beta_gender;

  const att = blendAttachment(inp.attachmentA, inp.attachmentB);
  const tCurr = inp.isTogether ? Math.max(0, Math.round(inp.monthsTogether)) : 0;
  const maxMonth = Math.max(horizon, tCurr + 36);

  const active = new Uint8Array(nTraj);
  const P = new Float64Array(nTraj);
  const I = new Float64Array(nTraj);
  const C = new Float64Array(nTraj);
  const breakupMonth = new Float64Array(nTraj);

  let sumP0 = 0.0;
  for (let i = 0; i < nTraj; i++) {
    const epsRel = sampleNormal(rng, 0.0, 1.0);
    const eta = clamp(baseEta + 0.65 * alpha_rel * epsRel, -20.0, 20.0);
    const p0 = 1.0 / (1.0 + Math.exp(-eta));
    sumP0 += p0;

    if (inp.isTogether) {
      active[i] = 1;
    } else {
      active[i] = rng() < p0 ? 1 : 0;
    }
    breakupMonth[i] = active[i] ? maxMonth + 1 : 0;
    P[i] = clamp(0.55 + 0.15 * z_attr + sampleNormal(rng, 0.0, 0.08), 0.10, 1.0);
    I[i] = 0.20;
    C[i] = 0.15;
  }

  const entryProbP0 = sumP0 / nTraj;
  const survivalCurve = new Float64Array(maxMonth + 1);
  const meanP = new Float64Array(maxMonth + 1);
  const meanI = new Float64Array(maxMonth + 1);
  const meanC = new Float64Array(maxMonth + 1);
  const meanU = new Float64Array(maxMonth + 1);
  const monthlyBreakups = new Float64Array(maxMonth + 1);

  let initAlive = 0;
  let sumPInit = 0;
  for (let i = 0; i < nTraj; i++) {
    initAlive += active[i];
    sumPInit += P[i];
  }
  survivalCurve[0] = initAlive / nTraj;
  meanP[0] = sumPInit / nTraj;
  meanI[0] = 0.20;
  meanC[0] = 0.15;
  meanU[0] = 0.65 * meanP[0] + 0.35 * meanI[0] - 0.60 * meanC[0];

  const paceExcess = Math.max(0.0, inp.d_s - 0.55);

  for (let t = 1; t <= maxMonth; t++) {
    const h_t = t <= 12 ? 0.045 : 0.070;
    const m_t = t <= 6 ? 1.0 : 0.25;
    const paceMult = t <= 4 ? 1.0 : 0.20;
    const phiPace = att.kappa_pace * paceExcess * paceMult;
    const wP = t <= 6 ? 0.65 : 0.30;
    const wI = t <= 6 ? 0.35 : 0.70;
    const wC = -0.60;

    let aliveCount = 0;
    let brokeThisMonth = 0;
    let sP = 0;
    let sI = 0;
    let sC = 0;
    let sU = 0;

    for (let i = 0; i < nTraj; i++) {
      const nextP = clamp(
        P[i] - h_t + 0.055 * inp.v_s + att.alpha_vol * inp.lambda_s * m_t + sampleNormal(rng, 0.0, 0.04),
        0.0,
        1.0
      );
      const nextI = clamp(
        I[i] + att.g_resp * inp.r_s - 0.12 * inp.lambda_s - 0.50 * phiPace + sampleNormal(rng, 0.0, 0.03),
        0.0,
        1.0
      );
      const nextC = clamp(
        C[i] + att.delta_vol * inp.lambda_s + phiPace - 0.10 * nextI + sampleNormal(rng, 0.0, 0.03),
        0.0,
        1.0
      );
      P[i] = nextP;
      I[i] = nextI;
      C[i] = nextC;

      const uVal = wP * nextP + wI * nextI + wC * nextC;
      sP += nextP;
      sI += nextI;
      sC += nextC;
      sU += uVal;

      if (inp.isTogether && t <= tCurr) {
        active[i] = 1;
      } else if (active[i] === 1 && uVal < att.theta_a) {
        active[i] = 0;
        breakupMonth[i] = t;
        brokeThisMonth++;
      }
      aliveCount += active[i];
    }

    survivalCurve[t] = aliveCount / nTraj;
    monthlyBreakups[t] = brokeThisMonth / nTraj;
    meanP[t] = sP / nTraj;
    meanI[t] = sI / nTraj;
    meanC[t] = sC / nTraj;
    meanU[t] = sU / nTraj;
  }

  const idxNow = Math.min(tCurr, maxMonth);
  const idx12Ahead = Math.min(tCurr + 12, maxMonth);
  const idx24Ahead = Math.min(tCurr + 24, maxMonth);
  const idx60 = Math.min(60, maxMonth);

  const surv12 = survivalCurve[idx12Ahead];
  const surv24 = survivalCurve[idx24Ahead];
  const surv60 = survivalCurve[idx60];

  // Expected duration distribution among couples that enter dating (or are together now)
  const activeDurs = [];
  for (let i = 0; i < nTraj; i++) {
    if (inp.isTogether || breakupMonth[i] > 0) {
      activeDurs.push(Math.min(breakupMonth[i], 61));
    }
  }
  activeDurs.sort((a, b) => a - b);
  const q25Dur = percentile(activeDurs, 25);
  const medDur = percentile(activeDurs, 50);
  const q75Dur = percentile(activeDurs, 75);

  // Find peak hazard month after current month
  let peakHazardMonth = tCurr + 1;
  let peakHazardVal = -1;
  for (let t = Math.max(1, tCurr + 1); t <= Math.min(36, maxMonth); t++) {
    if (monthlyBreakups[t] > peakHazardVal) {
      peakHazardVal = monthlyBreakups[t];
      peakHazardMonth = t;
    }
  }

  const currU = meanU[idxNow];
  const safetyMargin = currU - att.theta_a;
  const utilityNorm = clamp((currU - 0.15) / 0.70, 0.0, 1.0);
  const loveScore = clamp(
    100.0 * (0.28 * entryProbP0 + 0.47 * surv24 + 0.25 * utilityNorm),
    1.0,
    99.4
  );

  let verdictTitle = "High Breakup Risk";
  let verdictTone = "danger";
  let verdictSub = "Mathematical utility falls below attachment breakup thresholds without recalibration.";
  if (!inp.isTogether && entryProbP0 < 0.30) {
    verdictTitle = "Low Initial Entry Odds — Build Acquaintance";
    verdictTone = "warning";
    verdictSub = "Cold-date gating penalizes initial entry; extending social acquaintance decays looks filtering.";
  } else if (surv24 >= 0.65) {
    verdictTitle = "Likely Together Long-Term";
    verdictTone = "good";
    verdictSub = "Intimacy compounds fast enough to clear both the Month-6 shift and Month-12 habituation cliff.";
  } else if (surv24 >= 0.30) {
    verdictTitle = "Conditional Stability — Calibration Sensitive";
    verdictTone = "warning";
    verdictSub = "Viable bond, but stochastic conflict or habituation shocks can tip utility near θ_a.";
  }

  return {
    loveScore,
    entryProbP0,
    looksRetainedPct: 100.0 * looksRetained,
    w_looks,
    socialBlock,
    zScores: { z_attr, z_fun, z_shar, z_sinc, z_prob, z_LOO },
    blendedAttachment: att,
    regime: classifyRegime(inp),
    verdict: { title: verdictTitle, tone: verdictTone, subtitle: verdictSub },
    presentStatus: {
      month: idxNow,
      P: meanP[idxNow],
      I: meanI[idxNow],
      C: meanC[idxNow],
      U: currU,
      theta: att.theta_a,
      margin: safetyMargin,
    },
    forecast: {
      surv12,
      surv24,
      surv60,
      medDur,
      q25Dur,
      q75Dur,
      enduringBeyond5Y: medDur > 60,
      peakHazardMonth,
      peakHazardRate: Math.max(0, peakHazardVal),
    },
    series: {
      horizon: 60,
      survival: Array.from(survivalCurve.slice(0, 61)),
      P: Array.from(meanP.slice(0, 61)),
      I: Array.from(meanI.slice(0, 61)),
      C: Array.from(meanC.slice(0, 61)),
      U: Array.from(meanU.slice(0, 61)),
    },
  };
}

export function computeCounterfactualLevers(inp, baseResult) {
  const candidates = [
    {
      title: "Elevate Daily Emotional Responsiveness (+0.22 r_s)",
      detail: "Accelerates oxytocin intimacy growth g_resp·r_s prior to the Month-6 utility shift.",
      patch: { r_s: clamp(inp.r_s + 0.22, 0, 1) },
    },
    {
      title: "De-Escalate Hot-Cold Volatility (−0.30 λ_s)",
      detail: "Cuts conflict accumulation δ_vol·λ_s and stops intimacy erosion (−0.12·λ_s).",
      patch: { lambda_s: clamp(inp.lambda_s - 0.30, 0, 1) },
    },
    {
      title: "Add Weekly Shared Novelty Rituals (+0.22 v_s)",
      detail: "Offsets the Month-12 dopamine habituation cliff (h_t = 0.070) via +0.055·v_s.",
      patch: { v_s: clamp(inp.v_s + 0.22, 0, 1) },
    },
    {
      title: "Moderate Early Commitment Pacing (d_s → 0.50)",
      detail: "Eliminates early over-pacing reactance penalty Φ_pace during Months 1–4.",
      patch: { d_s: Math.min(inp.d_s, 0.50) },
    },
    {
      title: "Dual Repair Protocol (r_s → 0.78 & λ_s → 0.12)",
      detail: "Simultaneously stabilizes conflict swings and restores consistent responsiveness.",
      patch: { r_s: Math.max(inp.r_s, 0.78), lambda_s: Math.min(inp.lambda_s, 0.12), d_s: Math.min(inp.d_s, 0.54) },
    },
  ];

  const scored = candidates.map((c) => {
    const sim = runForecastSimulation({ ...inp, ...c.patch }, { nTrajectories: 450, seed: 20261205 });
    const deltaSurv24 = 100.0 * (sim.forecast.surv24 - baseResult.forecast.surv24);
    const deltaMonths = sim.forecast.medDur - baseResult.forecast.medDur;
    const deltaScore = sim.loveScore - baseResult.loveScore;
    return {
      title: c.title,
      detail: c.detail,
      deltaSurv24,
      deltaMonths,
      deltaScore,
    };
  });

  scored.sort(
    (a, b) =>
      b.deltaSurv24 - a.deltaSurv24 ||
      b.deltaMonths - a.deltaMonths ||
      b.deltaScore - a.deltaScore
  );
  return scored.slice(0, 3);
}
