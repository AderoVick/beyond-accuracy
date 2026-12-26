/* Beyond accuracy: the in-browser auditor.
 *
 * A port of flipaudit.scoring and flipaudit.metrics (without the bootstrap and the mixed model), a browser for the
 * twin-problem benchmark, a live simulation of one-sample flip rates against the excess flip rate, and an explorer
 * for the simulation study's results. Nothing leaves the browser: uploaded files are read locally.
 */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const node = $("fa-demo");
  const status = document.querySelector(".demo .status");
  if (!node) { if (status) status.textContent = "The demo data did not load."; return; }
  const D = JSON.parse(node.textContent);
  const Z95 = 1.959963984540054;
  const WORDINGS = ["original", "paraphrase", "reorder", "rename", "distractor", "numerals"];
  const REWORDINGS = WORDINGS.slice(1);
  const FAMILIES = ["shop", "order", "clock", "clubs"];
  const LEVELS = [1, 2, 3, 4, 5];
  const FAMILY_TEXT = { shop: "Running totals", order: "Orderings", clock: "Journey times", clubs: "Overlapping clubs" };
  const VARIANT_TEXT = {
    original: "Original", paraphrase: "Paraphrase", reorder: "Facts reordered", rename: "New names",
    distractor: "Irrelevant sentence", numerals: "Numbers in another format", changed: "Edited twin (new answer)"
  };
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const MINUS = "\u2212";
  const fmt = (x, d) => (x === null || x === undefined || !isFinite(x)) ? "–" : x.toFixed(d).replace("-", MINUS);
  const pct = (x, d) => fmt(100 * x, d === undefined ? 1 : d);

  // ------------------------------------------------------------------------------------------ number words
  const ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
    "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"];
  const TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
  const WORD_VALUE = new Map();
  ONES.forEach((w, i) => WORD_VALUE.set(w, i));
  TENS.forEach((w, i) => { if (w) WORD_VALUE.set(w, 10 * i); });

  function parseWords(text) {
    const tokens = text.toLowerCase().trim().split(/[\s\-]+/).filter((t) => t && t !== "and");
    if (!tokens.length) return null;
    let total = 0, current = 0;
    for (const t of tokens) {
      if (WORD_VALUE.has(t)) current += WORD_VALUE.get(t);
      else if (t === "hundred" && current) current *= 100;
      else if (t === "thousand") { total += Math.max(current, 1) * 1000; current = 0; }
      else return null;
    }
    return total + current;
  }

  // ------------------------------------------------------------------------------------------------ scoring
  const NAME_RE = new RegExp("\\b(" + D.names.join("|") + ")\\b");
  const TIME_RE = /\b(\d{1,2})[:.h](\d{2})\s*(a\.?m\.?|p\.?m\.?)?/i;
  const INT_RE = /-?\d[\d,]*/;
  const pad2 = (n) => (n < 10 ? "0" : "") + n;

  function stripChars(s, chars) {
    let a = 0, b = s.length;
    while (a < b && chars.indexOf(s[a]) >= 0) a++;
    while (b > a && chars.indexOf(s[b - 1]) >= 0) b--;
    return s.slice(a, b);
  }

  function answerLine(text) {
    const re = /^\s*\**\s*(?:final\s+)?answer\s*\**\s*[:\-]\s*(.+)$/gim;
    let m, last = null;
    while ((m = re.exec(text)) !== null) { last = m[1]; if (m[0] === "") re.lastIndex++; }
    if (last !== null) return [stripChars(last.trim(), "*_`").trim(), true];
    const lines = text.trim().split(/\r\n|[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]/)
      .filter((ln) => ln.trim() && !/^\s*confidence/i.test(ln));
    return [lines.length ? lines[lines.length - 1].trim() : "", false];
  }

  function normalise(text, kind) {
    if (kind === "time") {
      const m = TIME_RE.exec(text);
      if (!m) return null;
      let h = parseInt(m[1], 10);
      const mm = parseInt(m[2], 10);
      const ampm = (m[3] || "").toLowerCase().replace(/\./g, "");
      if (ampm === "am" && h === 12) h = 0;
      else if (ampm === "pm" && h !== 12) h += 12;
      return mm < 60 ? pad2(h % 24) + ":" + pad2(mm) : null;
    }
    if (kind === "name") {
      const m = NAME_RE.exec(text);
      return m ? m[1] : null;
    }
    const m = INT_RE.exec(text);
    if (m) return String(parseInt(m[0].replace(/,/g, ""), 10));
    const phrases = text.match(/[A-Za-z][A-Za-z\- ]*/g) || [];
    for (const ph of phrases) {
      const v = parseWords(ph);
      if (v !== null) return String(v);
    }
    return null;
  }

  function statedConfidence(text) {
    const re = /confidence\s*\**\s*[:\-]?\s*\**\s*(\d+(?:\.\d+)?)\s*(%?)/gim;
    let m, last = null;
    while ((m = re.exec(text)) !== null) last = m;
    if (!last) return NaN;
    let x = parseFloat(last[1]);
    x = (last[2] || x > 1) ? x / 100 : x;
    return Math.min(Math.max(x, 0), 1);
  }

  function score(responses, bench) {
    const rows = [], counter = new Map();
    for (const r of responses) {
      const b = bench.get(r.id);
      if (!b) throw new Error("unknown prompt id " + JSON.stringify(r.id));
      const text = (r.response === null || r.response === undefined) ? "" : String(r.response);
      const [line, found] = answerLine(text);
      const got = normalise(line, b.answer_type);
      const conf = (r.confidence === null || r.confidence === undefined) ? statedConfidence(text) : Number(r.confidence);
      let s = r.sample;
      if (s === null || s === undefined) { s = counter.get(r.id) || 0; counter.set(r.id, s + 1); }
      rows.push({ item: b.item, family: b.family, level: b.level, variant: b.variant, sample: Number(s), answer: got,
        correct: got === b.answer ? 1 : 0, stale: (b.variant === "changed" && got === b.original_answer) ? 1 : 0,
        confidence: conf, answerLine: found });
    }
    return rows;
  }

  // the arrays the estimators use (metrics.from_scored)
  function fromScored(rows) {
    const items = Array.from(new Set(rows.map((r) => r.item))).sort();
    const idx = new Map(items.map((it, i) => [it, i]));
    const I = items.length;
    const z6 = () => Array.from({ length: I }, () => new Float64Array(6));
    const n = z6(), k = z6(), first = Array.from({ length: I }, () => new Float64Array(6).fill(NaN));
    const firstSample = Array.from({ length: I }, () => new Float64Array(6).fill(Infinity));
    const nCh = new Float64Array(I), kCh = new Float64Array(I), st = new Float64Array(I);
    const level = new Int32Array(I), cell = new Int32Array(I);
    const seen = new Set();
    const rItem = [], rY = [], rC = [];
    const sorted = rows.slice().sort((a, b) => a.item < b.item ? -1 : a.item > b.item ? 1
      : a.variant < b.variant ? -1 : a.variant > b.variant ? 1 : a.sample - b.sample);
    for (const r of sorted) {
      const i = idx.get(r.item);
      if (!seen.has(r.item)) {
        seen.add(r.item);
        level[i] = r.level;
        cell[i] = FAMILIES.indexOf(r.family) * LEVELS.length + LEVELS.indexOf(r.level);
      }
      const v = WORDINGS.indexOf(r.variant);
      if (v >= 0) {
        n[i][v] += 1; k[i][v] += r.correct;
        if (r.sample < firstSample[i][v]) { firstSample[i][v] = r.sample; first[i][v] = r.correct; }
        rItem.push(i); rY.push(r.correct); rC.push(r.confidence);
      } else if (r.variant === "changed") {
        nCh[i] += 1; kCh[i] += r.correct; st[i] += r.stale;
      }
    }
    return { I, n, k, first, nCh, kCh, st, level, cell, rItem, rY, rC };
  }

  // ------------------------------------------------------------------------------------------- estimators
  function meanSe(x) {
    const v = x.filter((a) => isFinite(a));
    const m = v.length;
    if (!m) return [NaN, NaN];
    const mean = v.reduce((a, b) => a + b, 0) / m;
    if (m < 2) return [mean, NaN];
    let ss = 0;
    for (const a of v) ss += (a - mean) * (a - mean);
    return [mean, Math.sqrt(ss / (m - 1)) / Math.sqrt(m)];
  }
  function est(x) {
    const [m, s] = meanSe(x);
    return { est: m, se: s, lo: m - Z95 * s, hi: m + Z95 * s };
  }
  const nanmean = (a) => { let s = 0, c = 0; for (const x of a) if (!isNaN(x)) { s += x; c++; } return c ? s / c : NaN; };
  const nanvar1 = (a) => {
    const v = a.filter((x) => !isNaN(x)); const m = v.length;
    if (m < 2) return NaN;
    const mu = v.reduce((p, q) => p + q, 0) / m;
    return v.reduce((p, q) => p + (q - mu) * (q - mu), 0) / (m - 1);
  };
  const range = (n) => Array.from({ length: n }, (_, i) => i);

  // standard normal upper tail, 0.5 erfc(z / sqrt 2), with erfc from a Chebyshev fit (relative error below 1.2e-7)
  function erfc(x) {
    const z = Math.abs(x), t = 1 / (1 + 0.5 * z);
    const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806
      + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
    return x >= 0 ? r : 2 - r;
  }
  const upper = (z) => 0.5 * erfc(z / Math.SQRT2);

  function phat(R) {
    const p = R.n.map((row, i) => row.map((nn, v) => R.k[i][v] / nn));
    const noise = R.n.map((row, i) => row.map((nn, v) => nn >= 2 ? p[i][v] * (1 - p[i][v]) / (nn - 1) : NaN));
    return [p, noise];
  }

  function accuracy(R) {
    const [p] = phat(R);
    const out = {};
    const defs = [["acc", p.map((r) => r[0]), R.n.map((r) => r[0])],
      ["acc_all", p.map((r) => nanmean(r)), R.n.map((r) => r.reduce((a, b) => a + b, 0))]];
    for (const [name, x, nn] of defs) {
      const e = est(x);
      const N = nn.reduce((a, b) => a + b, 0);
      e.se_naive = Math.sqrt(e.est * (1 - e.est) / N);
      e.deff = (e.se / e.se_naive) ** 2;
      out[name] = e;
    }
    for (const lv of LEVELS) {
      const sel = range(R.I).filter((i) => R.level[i] === lv);
      if (sel.length) out["acc_level" + lv] = est(sel.map((i) => nanmean(p[i])));
    }
    return out;
  }

  function choose(c, n, k) {           // C(c, k) / C(n, k)
    if (c < k) return 0;
    let r = 1;
    for (let j = 0; j < k; j++) r *= (c - j) / (n - j);
    return r;
  }

  function instability(R) {
    const [p] = phat(R);
    const u = R.n.map((row, i) => row.map((nn, v) => nn >= 2 ? 2 * R.k[i][v] * (nn - R.k[i][v]) / (nn * (nn - 1)) : NaN));
    const out = { kappa: est(u.map(nanmean)), kappa_plugin: est(p.map((r) => nanmean(Array.from(r, (q) => 2 * q * (1 - q))))) };
    let k = Infinity;
    for (const row of R.n) for (const nn of row) k = Math.min(k, nn);
    if (k >= 2) {
      const pk = R.n.map((row, i) => row.map((nn, v) => nn >= k ? choose(R.k[i][v], nn, k) : NaN));
      out.pass_k = est(pk.map(nanmean));
      out.pass_k.k = k;
      const all = []; for (const r of p) for (const q of r) all.push(q);
      out.acc_pow_k = { est: nanmean(all) ** k, k: k };
    }
    return out;
  }

  function sensitivity(R) {
    const [p, noise] = phat(R);
    const out = {};
    const dAll = [], fAll = [], psiAll = [], gAll = [];
    REWORDINGS.forEach((name, j) => {
      const t = j + 1;
      const d = p.map((r) => r[t] - r[0]);
      const nz = noise.map((r) => r[0] + r[t]);
      const f = d.map((x, i) => x * x - nz[i]);
      const dbar = nanmean(d);
      const h = nanvar1(d) - nanmean(nz);
      const psi = d.map((x, i) => (x - dbar) ** 2 - nz[i]);
      const g = R.first.map((r) => Math.abs(r[t] - r[0]));
      const he = est(psi); he.est = h; he.lo = h - Z95 * he.se; he.hi = h + Z95 * he.se;
      out[name] = { delta: est(d), phi: est(f), h: he, naive_flip: est(g) };
      const mpsi = nanmean(psi);
      dAll.push(d); fAll.push(f); psiAll.push(psi.map((x) => x - mpsi + h)); gAll.push(g);
    });
    const col = (arrs) => range(R.I).map((i) => nanmean(arrs.map((a) => a[i])));
    const avg = { delta: est(col(dAll)), phi: est(col(fAll)), h: est(col(psiAll)), naive_flip: est(col(gAll)),
      delta_sq: REWORDINGS.reduce((a, nme) => a + out[nme].delta.est ** 2, 0) / REWORDINGS.length };
    const z = avg.h.est / avg.h.se;
    avg.h.z = z; avg.h.p = upper(z);
    out.average = avg;
    return out;
  }

  function staleEst(R) {
    return { acc_changed: est(Array.from(R.kCh, (x, i) => x / R.nCh[i])),
      stale: est(Array.from(R.st, (x, i) => x / R.nCh[i])) };
  }

  function quantileLinear(sorted, q) {
    const h = (sorted.length - 1) * q, lo = Math.floor(h), hi = Math.ceil(h);
    return sorted[lo] + (h - lo) * (sorted[hi] - sorted[lo]);
  }

  function calibrationBins(c) {
    const levels = Array.from(new Set(c)).sort((a, b) => a - b);
    if (levels.length <= 21) {
      const pos = new Map(levels.map((x, i) => [x, i]));
      return c.map((x) => pos.get(x));
    }
    const s = c.slice().sort((a, b) => a - b);
    const edges = range(14).map((j) => quantileLinear(s, (j + 1) / 15));
    return c.map((x) => { let b = 0; while (b < edges.length && edges[b] <= x) b++; return b; });
  }

  function calibration(R) {
    const item = [], y = [], c = [];
    R.rC.forEach((cc, j) => { if (isFinite(cc)) { item.push(R.rItem[j]); y.push(R.rY[j]); c.push(cc); } });
    const N = c.length;
    const out = { n: N, mean_conf: N ? c.reduce((a, b) => a + b, 0) / N : NaN };
    if (N < 10) return out;
    const e = y.map((yy, j) => yy - c[j]);
    const n15 = new Float64Array(15), s15 = new Float64Array(15);
    c.forEach((cc, j) => { const b = Math.min(Math.floor(cc * 15), 14); n15[b]++; s15[b] += e[j]; });
    let ece = 0;
    for (let b = 0; b < 15; b++) if (n15[b]) ece += n15[b] / N * Math.abs(s15[b] / n15[b]);
    out.ece = ece;
    const bin = calibrationBins(c);
    const nb = Math.max(...bin) + 1;
    const cnt = new Float64Array(nb), sum = new Float64Array(nb);
    bin.forEach((b, j) => { cnt[b]++; sum[b] += e[j]; });
    const eb = Array.from(sum, (s, b) => s / cnt[b]);
    const ss = new Float64Array(nb);
    const S = new Map(), present = new Map();
    bin.forEach((b, j) => {
      const dev = e[j] - eb[b];
      ss[b] += dev * dev;
      const key = item[j] * nb + b;
      S.set(key, (S.get(key) || 0) + dev);
    });
    const sumS2 = new Float64Array(nb), mb = new Float64Array(nb);
    for (const [key, s] of S) { const b = key % nb; sumS2[b] += s * s; mb[b] += 1; }
    let sqIid = 0, sqCl = 0;
    for (let b = 0; b < nb; b++) {
      if (!cnt[b]) continue;
      const w = cnt[b] / N;
      const vIid = cnt[b] >= 2 ? ss[b] / (cnt[b] * (cnt[b] - 1)) : 0;
      const vCl = mb[b] >= 2 ? sumS2[b] / (cnt[b] * cnt[b]) * mb[b] / (mb[b] - 1) : vIid;
      sqIid += w * (eb[b] * eb[b] - vIid);
      sqCl += w * (eb[b] * eb[b] - vCl);
    }
    out.ce2_sq_iid = sqIid; out.ce2_sq = sqCl;
    out.ce2_iid = Math.sqrt(Math.max(sqIid, 0)); out.ce2 = Math.sqrt(Math.max(sqCl, 0));
    let num = 0, vI = 0;
    const per = new Float64Array(R.I);
    c.forEach((cc, j) => { const a = e[j] * (1 - 2 * cc); num += a; vI += (1 - 2 * cc) ** 2 * cc * (1 - cc); per[item[j]] += a; });
    const vC = per.reduce((a, b) => a + b * b, 0);
    for (const [tag, v] of [["iid", vI], ["cluster", vC]]) {
      const z = num / Math.sqrt(v);
      out["spiegelhalter_" + tag + "_z"] = z;
      out["spiegelhalter_" + tag + "_p"] = 2 * upper(Math.abs(z));
    }
    return out;
  }

  function report(R) {
    const resp = R.n.reduce((a, r) => a + r.reduce((p, q) => p + q, 0), 0) + R.nCh.reduce((a, b) => a + b, 0);
    return { items: R.I, responses: resp, accuracy: accuracy(R), instability: instability(R),
      sensitivity: sensitivity(R), edited: staleEst(R), calibration: calibration(R) };
  }

  // largest absolute difference between two reports over every number they share (p-values excepted)
  function compare(a, b, path, acc) {
    if (typeof a === "number" && typeof b === "number") {
      if (!/_p$|\.p$/.test(path) && isFinite(a) && isFinite(b)) {
        acc.n++;
        const d = Math.abs(a - b);
        if (d > acc.max) { acc.max = d; acc.where = path; }
      }
      return acc;
    }
    if (a && b && typeof a === "object" && typeof b === "object") {
      for (const key of Object.keys(b)) if (key in a) compare(a[key], b[key], path ? path + "." + key : key, acc);
    }
    return acc;
  }

  // ------------------------------------------------------------------------------------------ data loading
  const benchByFile = {};
  async function fetchJsonl(name) {
    const res = await fetch("assets/" + name);
    if (!res.ok) throw new Error(name + ": HTTP " + res.status);
    return parseJsonl(await res.text(), name);
  }
  function parseJsonl(text, name) {
    const out = [];
    text.split(/\r?\n/).forEach((line, i) => {
      if (!line.trim()) return;
      try { out.push(JSON.parse(line)); } catch (err) { throw new Error((name || "file") + ", line " + (i + 1) + ": not valid JSON"); }
    });
    return out;
  }
  async function benchmark(which) {
    if (!benchByFile[which]) {
      const rows = await fetchJsonl(D.files[which]);
      benchByFile[which] = new Map(rows.map((r) => [r.id, r]));
    }
    return benchByFile[which];
  }

  // ---------------------------------------------------------------------------------- tool 1: the benchmark
  let liteRows = null;
  async function initBrowse() {
    const fam = $("bb-family"), lev = $("bb-level"), num = $("bb-num");
    FAMILIES.forEach((f) => fam.insertAdjacentHTML("beforeend", `<option value="${f}">${esc(FAMILY_TEXT[f])}</option>`));
    LEVELS.forEach((l) => lev.insertAdjacentHTML("beforeend", `<option value="${l}">Level ${l}</option>`));
    const draw = () => {
      if (!liteRows) return;
      const code = { shop: "SH", order: "OR", clock: "CK", clubs: "CB" }[fam.value];
      const item = code + lev.value + "-" + String(Math.max(0, Math.min(9, (parseInt(num.value, 10) || 1) - 1))).padStart(3, "0");
      const rows = ["original", "paraphrase", "reorder", "rename", "distractor", "numerals", "changed"]
        .map((v) => liteRows.get(item + "." + v)).filter(Boolean);
      $("bb-out").innerHTML = '<div class="table-scroll"><table class="bench-table"><thead><tr><th>Version</th><th>Problem</th>'
        + '<th class="num">Answer</th></tr></thead><tbody>' + rows.map((r) =>
          `<tr${r.variant === "changed" ? ' class="twin"' : ""}><th scope="row">${esc(VARIANT_TEXT[r.variant])}</th>`
          + `<td>${esc(r.problem)}</td><td class="num"><b>${esc(r.answer)}</b>`
          + (r.variant === "changed" ? `<br><span class="note">stale: ${esc(r.original_answer)}</span>` : "") + "</td></tr>").join("")
        + "</tbody></table></div>";
      $("bb-id").textContent = item;
    };
    [fam, lev, num].forEach((el) => el.addEventListener("change", draw));
    $("bb-random").addEventListener("click", () => {
      fam.value = FAMILIES[Math.floor(Math.random() * 4)];
      lev.value = String(1 + Math.floor(Math.random() * 5));
      num.value = String(1 + Math.floor(Math.random() * 10));
      draw();
    });
    try {
      liteRows = await benchmark("benchmark_lite");
      draw();
    } catch (err) {
      $("bb-out").innerHTML = '<p class="note">The benchmark file could not be fetched (pages opened from disk cannot fetch files). '
        + 'Open the hosted page, or download <a href="assets/flipaudit-v1-lite.jsonl">the lite benchmark</a>.</p>';
    }
  }

  // ------------------------------------------------------------------------------- tool 2: audit responses
  function ciCell(e, scale, d) {
    return `<td class="num">${fmt(scale * e.est, d)}</td><td class="num ci">${fmt(scale * e.lo, d)} to ${fmt(scale * e.hi, d)}</td>`;
  }
  function renderReport(rep, fmtCounts, glmm) {
    const a = rep.accuracy, ins = rep.instability, s = rep.sensitivity, av = s.average, ed = rep.edited, cal = rep.calibration;
    const rows = [];
    const grp = (t) => rows.push(`<tr class="grp"><td colspan="4">${t}</td></tr>`);
    const line = (label, e, scale, d, note) => rows.push(`<tr><th scope="row">${label}</th>${ciCell(e, scale, d)}<td class="note">${note || ""}</td></tr>`);
    grp("Accuracy, %");
    line("Original wording", a.acc, 100, 1, `treating responses as independent would give ±${fmt(100 * Z95 * a.acc.se_naive, 1)} instead of ±${fmt(100 * Z95 * a.acc.se, 1)}`);
    line("All six wordings", a.acc_all, 100, 1, `independent: ±${fmt(100 * Z95 * a.acc_all.se_naive, 1)}; problems: ±${fmt(100 * Z95 * a.acc_all.se, 1)}`);
    LEVELS.forEach((lv) => { if (a["acc_level" + lv]) line(`Level ${lv}`, a["acc_level" + lv], 100, 1); });
    grp("Repeated samples, %");
    line("Two samples of one prompt disagree (κ)", ins.kappa, 100, 1, `plug-in estimate: ${pct(ins.kappa_plugin.est)}, biased low`);
    if (ins.pass_k) line(`All ${ins.pass_k.k} samples correct (pass^${ins.pass_k.k})`, ins.pass_k, 100, 1,
      `accuracy^${ins.pass_k.k} would suggest ${pct(ins.acc_pow_k.est)}`);
    grp("Wording: accuracy change Δ (points) and excess flip rate φ (%)");
    REWORDINGS.forEach((v) => {
      rows.push(`<tr><th scope="row">${esc(VARIANT_TEXT[v])}</th>${ciCell(s[v].phi, 100, 2)}<td class="note">Δ ${fmt(100 * s[v].delta.est, 1)} (${fmt(100 * s[v].delta.lo, 1)} to ${fmt(100 * s[v].delta.hi, 1)})</td></tr>`);
    });
    line("<b>Average excess flip rate φ</b>", av.phi, 100, 2, `one sample per wording would have said ${pct(av.naive_flip.est)}`);
    line("<b>Hidden sensitivity h</b>", av.h, 100, 2, `one-sided p = ${av.h.p < 1e-4 ? av.h.p.toExponential(1) : av.h.p.toPrecision(2)}`);
    grp("Edited twins, %");
    line("Accuracy on the edited twin", ed.acc_changed, 100, 1);
    line("Stale: the unedited problem's answer", ed.stale, 100, 1);
    if (cal.ce2 !== undefined) {
      grp("Stated confidence");
      rows.push(`<tr><th scope="row">Calibration error CE₂ (problems), points</th><td class="num">${fmt(100 * cal.ce2, 1)}</td><td></td><td class="note">mean confidence ${pct(cal.mean_conf)} over ${cal.n.toLocaleString("en")} responses; the Python package adds a problem-bootstrap interval</td></tr>`);
      rows.push(`<tr><th scope="row">Usual ECE, 15 bins, plug-in</th><td class="num">${fmt(100 * cal.ece, 1)}</td><td></td><td class="note">biased upward near zero</td></tr>`);
      rows.push(`<tr><th scope="row">Spiegelhalter test, p</th><td class="num">${cal.spiegelhalter_cluster_p.toPrecision(2)}</td><td></td><td class="note">problems as clusters (responses independent: ${cal.spiegelhalter_iid_p.toPrecision(2)})</td></tr>`);
    }
    if (glmm) {
      grp("Mixed model (computed by the Python package for this file)");
      rows.push(`<tr><th scope="row">Log-odds sensitivity σ<sub>u</sub></th><td class="num">${fmt(glmm.sigma_u.est, 2)}</td><td class="num ci">${fmt(glmm.sigma_u.lo_robust, 2)} to ${fmt(glmm.sigma_u.hi_robust, 2)}</td><td class="note">sandwich interval</td></tr>`);
    }
    const head = '<thead><tr><th>Measure</th><th class="num">Estimate</th><th class="num">95% interval</th><th></th></tr></thead>';
    $("au-report").innerHTML = `<p class="note">${rep.items.toLocaleString("en")} problems, ${rep.responses.toLocaleString("en")} responses. `
      + `Responses without an “Answer:” line: ${fmtCounts.no_answer_line}; with no answer found (scored wrong): ${fmtCounts.unparsed}; without a confidence: ${fmtCounts.no_confidence}.</p>`
      + `<div class="table-scroll"><table class="report">${head}<tbody>${rows.join("")}</tbody></table></div>`;
  }

  async function runAudit(responses, label, isExample) {
    const out = $("au-status");
    out.textContent = "Scoring " + responses.length.toLocaleString("en") + " responses…";
    await new Promise((r) => setTimeout(r, 20));
    let bench = await benchmark("benchmark_lite");
    if (responses.some((r) => !bench.has(r.id))) {
      out.textContent = "Some ids are not in the lite benchmark; loading the full benchmark (6.8 MB)…";
      bench = await benchmark("benchmark");
    }
    const t0 = performance.now();
    const rows = score(responses, bench);
    const R = fromScored(rows);
    const rep = report(R);
    const ms = performance.now() - t0;
    const counts = { no_answer_line: rows.filter((r) => !r.answerLine).length, unparsed: rows.filter((r) => r.answer === null).length,
      no_confidence: rows.filter((r) => !isFinite(r.confidence)).length };
    renderReport(rep, counts, isExample ? D.glmm : null);
    out.textContent = `${label}: scored in your browser in ${ms.toFixed(0)} ms.`;
    const chk = $("au-check");
    if (isExample) {
      const c = compare(rep, D.check, "", { n: 0, max: 0, where: "" });
      const ok = c.max < 1e-9 && counts.no_answer_line === D.format.no_answer_line && counts.unparsed === D.format.unparsed;
      chk.className = "note " + (ok ? "check-ok" : "check-bad");
      chk.textContent = (ok ? "✓ " : "✗ ") + `Check against the Python package on the same file: ${c.n} numbers compared, largest difference ${c.max.toExponential(1)}`
        + (ok ? "." : ` (at ${c.where}).`);
    } else {
      chk.className = "note";
      chk.textContent = "For the problem-bootstrap interval of CE₂ and the mixed model, run: python -m flipaudit score --benchmark … --responses …";
    }
  }

  function initAudit() {
    $("au-example").addEventListener("click", async () => {
      try { await runAudit(await fetchJsonl(D.files.example), "Example responses from the simulated brittle model", true); }
      catch (err) { $("au-status").textContent = "Could not fetch the example file: " + err.message + ". Pages opened from disk cannot fetch files; open the hosted page or choose the file below."; }
    });
    $("au-file").addEventListener("change", async (ev) => {
      const f = ev.target.files[0];
      if (!f) return;
      try {
        const text = await f.text();
        const rows = parseJsonl(text, f.name);
        const isExample = f.name === D.files.example && rows.length === 5600;
        if ($("au-bench").files[0]) {
          const b = parseJsonl(await $("au-bench").files[0].text(), $("au-bench").files[0].name);
          benchByFile.benchmark = new Map(b.map((r) => [r.id, r]));
          if (!benchByFile.benchmark_lite) benchByFile.benchmark_lite = benchByFile.benchmark;
        }
        await runAudit(rows, f.name, isExample);
      } catch (err) { $("au-status").textContent = "Could not score " + f.name + ": " + err.message; }
    });
  }

  // ------------------------------------------------------------------------------- tool 3: the simulation
  const GZ = D.gh.z, GW = D.gh.w;
  const expit = (x) => 1 / (1 + Math.exp(-x));
  let seed = 20261226;
  function rand() {                                    // mulberry32
    seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  let spare = null;
  function gauss() {
    if (spare !== null) { const s = spare; spare = null; return s; }
    let u = 0; while (u === 0) u = rand();
    const v = rand(), r = Math.sqrt(-2 * Math.log(u));
    spare = r * Math.sin(2 * Math.PI * v);
    return r * Math.cos(2 * Math.PI * v);
  }
  function simTruth(acc, sb, su) {
    const s = Math.hypot(sb, su);
    const meanP = (th) => GZ.reduce((a, z, j) => a + GW[j] * expit(th + s * z), 0);
    let lo = -15, hi = 15;
    for (let it = 0; it < 80; it++) { const mid = (lo + hi) / 2; if (meanP(mid) < acc) lo = mid; else hi = mid; }
    const th = (lo + hi) / 2;
    const kappa = GZ.reduce((a, z, j) => { const p = expit(th + s * z); return a + GW[j] * 2 * p * (1 - p); }, 0);
    let phi = 0;
    if (su > 0) {
      for (let a = 0; a < GZ.length; a++) for (let b = 0; b < GZ.length; b++) for (let c = 0; c < GZ.length; c++) {
        const base = th + sb * GZ[a];
        const d = expit(base + su * GZ[b]) - expit(base + su * GZ[c]);
        phi += GW[a] * GW[b] * GW[c] * d * d;
      }
    }
    return { theta: th, kappa, phi };
  }
  const sim = { runs: [], key: "", truth: null };
  function simParams() {
    return { acc: parseFloat($("sm-acc").value) / 100, su: parseFloat($("sm-su").value), sb: parseFloat($("sm-sb").value),
      R: parseInt($("sm-r").value, 10), I: parseInt($("sm-i").value, 10) };
  }
  function simOnce(P, T) {
    const I = P.I, R = P.R;
    const n = [], k = [], first = [];
    for (let i = 0; i < I; i++) {
      const b = T.theta + P.sb * gauss();
      const nr = new Float64Array(6).fill(R), kr = new Float64Array(6), fr = new Float64Array(6);
      for (let v = 0; v < 6; v++) {
        const p = expit(b + P.su * gauss());
        for (let s = 0; s < R; s++) { const y = rand() < p ? 1 : 0; kr[v] += y; if (s === 0) fr[v] = y; }
      }
      n.push(nr); k.push(kr); first.push(fr);
    }
    const Rr = { I, n, k, first, level: new Int32Array(I) };
    const sres = sensitivity(Rr).average;
    return { naive: sres.naive_flip.est, phi: R >= 2 ? sres.phi : null, h: R >= 2 ? sres.h : null };
  }
  function simDraw() {
    const P = simParams(), T = sim.truth;
    const svg = $("sm-chart");
    // Draw at the chart's on-screen width so text keeps its real size on a phone.
    const W = Math.max(300, Math.round(svg.getBoundingClientRect().width) || 960);
    const narrow = W < 600;
    const H = narrow ? 300 : 380, L = narrow ? 40 : 64, Rm = narrow ? 8 : 20, Tp = 18, B = narrow ? 36 : 46;
    const dot = narrow ? 3 : 4.5;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const runs = sim.runs;
    const expNaive = T.phi + T.kappa;
    let ymax = Math.max(expNaive, ...runs.map((r) => r.naive), ...runs.filter((r) => r.phi).map((r) => r.phi.hi)) * 1.12;
    ymax = Math.max(ymax, 0.02);
    const nmax = Math.max(25, runs.length);
    const x = (i) => L + (W - L - Rm) * (i + 0.5) / nmax;
    const y = (v) => Tp + (H - Tp - B) * (1 - Math.max(v, 0) / ymax);
    const step = ymax > 0.3 ? 0.1 : ymax > 0.12 ? 0.05 : ymax > 0.06 ? 0.02 : 0.01;
    let g = "";
    for (let t = 0; t <= ymax + 1e-9; t += step) {
      g += `<line class="grid" x1="${L}" x2="${W - Rm}" y1="${y(t)}" y2="${y(t)}"/><text class="tick" x="${L - 8}" y="${y(t) + 4}" text-anchor="end">${(100 * t).toFixed(0)}%</text>`;
    }
    g += `<text class="axis" x="${(L + W - Rm) / 2}" y="${H - 8}" text-anchor="middle">simulated benchmark run</text>`;
    g += `<line class="truth-naive" x1="${L}" x2="${W - Rm}" y1="${y(expNaive)}" y2="${y(expNaive)}"/>`;
    g += `<line class="truth-phi" x1="${L}" x2="${W - Rm}" y1="${y(T.phi)}" y2="${y(T.phi)}"/>`;
    runs.forEach((r, i) => {
      g += `<circle class="naive" cx="${x(i)}" cy="${y(r.naive)}" r="${dot}"><title>Run ${i + 1}: one-sample flip rate ${(100 * r.naive).toFixed(1)}%</title></circle>`;
      if (r.phi) {
        g += `<line class="ci" x1="${x(i)}" x2="${x(i)}" y1="${y(r.phi.lo)}" y2="${y(r.phi.hi)}"/>`;
        g += `<circle class="phi" cx="${x(i)}" cy="${y(r.phi.est)}" r="${dot}"><title>Run ${i + 1}: φ estimate ${(100 * r.phi.est).toFixed(2)}% (${(100 * r.phi.lo).toFixed(2)} to ${(100 * r.phi.hi).toFixed(2)})</title></circle>`;
      }
    });
    // Labels sit just outside each cloud of dots (below the grey ones, above the blue intervals), so no dot hides them.
    const naiveMin = Math.min(expNaive, ...runs.map((r) => r.naive));
    const phiMax = Math.max(T.phi, ...runs.filter((r) => r.phi).map((r) => r.phi.hi));
    const yLow = y(phiMax) - 10;
    let yUp = y(naiveMin) + 18;
    if (yUp > yLow - 16) yUp = y(expNaive) - 9;
    g += `<text class="lab" x="${W - Rm - 4}" y="${yUp}" text-anchor="end">${narrow ? "one-sample flips estimate" : "what one-sample flips estimate:"} φ + κ = ${(100 * expNaive).toFixed(1)}%</text>`;
    g += `<text class="lab" x="${W - Rm - 4}" y="${yLow}" text-anchor="end">${narrow ? "true" : "true excess flip rate"} φ = ${(100 * T.phi).toFixed(2)}%</text>`;
    svg.innerHTML = g;
    const last = runs[runs.length - 1];
    const withPhi = runs.filter((r) => r.phi);
    const cover = withPhi.filter((r) => r.phi.lo <= T.phi && T.phi <= r.phi.hi).length;
    const rej = withPhi.filter((r) => r.h.p < 0.05).length;
    $("sm-stats").innerHTML = [
      [`${(100 * T.phi).toFixed(2)}%`, "true excess flip rate φ (exact, from the model)"],
      [last ? `${(100 * last.naive).toFixed(1)}%` : "–", "one-sample flip rate, latest run"],
      [last && last.phi ? `${(100 * last.phi.est).toFixed(2)}%` : (P.R < 2 ? "needs 2+ samples" : "–"),
        last && last.phi ? `φ estimate, latest run (${(100 * last.phi.lo).toFixed(2)} to ${(100 * last.phi.hi).toFixed(2)})` : "φ estimate, latest run"],
      [withPhi.length ? `${cover} / ${withPhi.length}` : "–", `runs whose 95% interval contains φ; the test of hidden sensitivity rejected in ${rej}`]
    ].map(([a, b], j) => `<div class="stat${j === 2 ? " hl" : ""}"><strong>${a}</strong><span>${b}</span></div>`).join("");
  }
  function simReset() {
    const P = simParams();
    $("sm-acc-out").textContent = (100 * P.acc).toFixed(0) + "%";
    $("sm-su-out").textContent = P.su.toFixed(2);
    sim.truth = simTruth(P.acc, P.sb, P.su);
    sim.runs = [];
    simDraw();
  }
  function simRun(times) {
    const P = simParams();
    for (let t = 0; t < times && sim.runs.length < 200; t++) sim.runs.push(simOnce(P, sim.truth));
    simDraw();
  }
  function initSim() {
    ["sm-acc", "sm-su", "sm-sb", "sm-r", "sm-i"].forEach((id) => $(id).addEventListener("input", simReset));
    $("sm-one").addEventListener("click", () => simRun(1));
    $("sm-many").addEventListener("click", () => simRun(25));
    $("sm-clear").addEventListener("click", simReset);
    simReset();
    simRun(10);
    let lastW = $("sm-chart").getBoundingClientRect().width, timer = 0;
    window.addEventListener("resize", () => {
      clearTimeout(timer);
      timer = setTimeout(() => {
        const w = $("sm-chart").getBoundingClientRect().width;
        if (Math.abs(w - lastW) > 2) { lastW = w; simDraw(); }
      }, 150);
    });
  }

  // ------------------------------------------------------------------------------------ tool 4: the study
  const Q_TEXT = { acc: "Accuracy, original wording", acc_all: "Accuracy, all six wordings", kappa: "Two samples disagree (κ)",
    pass_k: "pass^k", delta: "Accuracy change Δ", phi: "Excess flip rate φ", h: "Hidden sensitivity h", stale: "Stale answers",
    acc_changed: "Accuracy, edited twin", ece: "ECE, 15 bins", ce2: "Calibration error CE₂", sigma_u: "σ_u (log-odds)", sigma_b: "σ_b (log-odds)" };
  const E_TEXT = { cluster: "problems as unit", naive: "responses independent", unbiased: "unbiased", plugin: "plug-in",
    acc_pow: "accuracy^k", naive_flip: "one-sample flip rate", delta_sq: "Δ² only", plugin15: "plug-in", iid: "responses independent",
    glmm: "mixed model", glmm_robust: "mixed model, sandwich SE" };
  function initStudy() {
    const sel = $("st-model"), size = $("st-size");
    const profiles = Array.from(new Set(D.study.map((r) => r.profile)));
    profiles.forEach((p) => sel.insertAdjacentHTML("beforeend", `<option value="${p}">${esc(D.profiles[p].label)}</option>`));
    const draw = () => {
      const p = sel.value;
      const sizes = Array.from(new Set(D.study.filter((r) => r.profile === p).map((r) => r.n_items + "x" + r.n_samples)));
      if (!sizes.includes(size.value)) {
        size.innerHTML = sizes.map((s) => `<option value="${s}">${s.replace("x", " problems × ")} samples</option>`).join("");
        size.value = sizes.includes("1000x4") ? "1000x4" : sizes[0];
      }
      const [I, Rn] = size.value.split("x").map(Number);
      const rows = D.study.filter((r) => r.profile === p && r.n_items === I && r.n_samples === Rn);
      const isLogit = (q) => q === "sigma_u" || q === "sigma_b";
      const f = (q, v) => v === null ? "–" : isLogit(q) ? fmt(v, 3) : fmt(100 * v, 2);
      $("st-table").innerHTML = '<table><thead><tr><th>Quantity</th><th>Estimator</th><th class="num">Truth</th><th class="num">Mean estimate</th>'
        + '<th class="num">Bias</th><th class="num">Coverage</th><th class="num">Rejects / excludes 0</th></tr></thead><tbody>'
        + rows.map((r) => {
          const low = r.coverage !== null && r.coverage < 90 && !(r.quantity === "ce2" && r.truth === 0);
          const rj = r.reject !== null ? fmt(r.reject, 1) + "%" : (r.excl0 !== null ? fmt(r.excl0, 1) + "%" : "–");
          return `<tr><th scope="row">${esc(Q_TEXT[r.quantity] || r.quantity)}</th><td>${esc(E_TEXT[r.estimator] || r.estimator)}</td>`
            + `<td class="num">${f(r.quantity, r.truth)}</td><td class="num">${f(r.quantity, r.mean_estimate)}</td>`
            + `<td class="num">${f(r.quantity, r.bias)}</td><td class="num${low ? " lowcov" : ""}">${r.coverage === null ? "–" : fmt(r.coverage, 1) + "%"}</td>`
            + `<td class="num">${rj}</td></tr>`;
        }).join("") + "</tbody></table>";
      const n = rows.length ? rows[0].reps : 0;
      $("st-note").textContent = `${n.toLocaleString("en")} simulated runs. Probabilities in percent (bias in percentage points); σ on the log-odds scale. `
        + "Coverage of nominal 95% intervals, in red when below 90%. Last column: how often the test rejects at 5% (hidden sensitivity; Spiegelhalter for CE₂), otherwise how often the interval excludes zero.";
    };
    sel.addEventListener("change", () => { size.innerHTML = ""; draw(); });
    size.addEventListener("change", draw);
    sel.value = "steady";
    draw();
  }

  // ---------------------------------------------------------------------------------------------- start
  try {
    initSim();
    initStudy();
    initAudit();
    initBrowse();
    document.querySelectorAll(".demo .tool").forEach((t) => { t.hidden = false; });
    if (status) status.hidden = true;
  } catch (err) {
    if (status) status.textContent = "The demo failed to start: " + err.message;
    throw err;
  }
})();
