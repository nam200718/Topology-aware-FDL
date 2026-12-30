/* Front-end only: reads window.REPORT_DATA (data.js) and draws plain SVG. */
(function () {
  "use strict";
  const D = window.REPORT_DATA;
  const F = D.fedhep, A = D.attnn;
  const NS = "http://www.w3.org/2000/svg";
  const C = {
    accent: "#257de0", undef: "#f47230", base: "#9c9c9c", ink: "#191919", ink2: "#666666",
    grid: "#e7e7e7", axis: "#c2c2c2", s1: "#257de0", s2: "#f47230", bad: "#dc3c3d", ignore: "#e3e3e3",
  };
  const METHODS = ["topo_v51_bal_dl_counter_asym", "topo_v51_bal_dl", "topo_v4_counter_asym", "topo_v4",
                   "fedbabu", "fedrod", "ditto", "ifca", "multikrum"];
  const MNAME = {
    topo_v51_bal_dl_counter_asym: "FedHEP v5 + counter", topo_v51_bal_dl: "FedHEP v5",
    topo_v4_counter_asym: "FedHEP v4 + counter", topo_v4: "FedHEP v4",
    fedbabu: "FedBABU", fedrod: "FedRoD", ditto: "Ditto", ifca: "IFCA", multikrum: "Multi-Krum",
  };
  const WHY = {
    topo_v51_bal_dl_counter_asym: "this work on the best FedHEP version",
    topo_v51_bal_dl: "FedHEP v5.1 (balanced softmax, detached local), no defense",
    topo_v4_counter_asym: "this work on FedHEP v4",
    topo_v4: "FedHEP v4 as in the paper, no defense",
    fedbabu: "strongest personalised baseline in the master benchmark",
    fedrod: "shared + personal head: closest to Root + Local",
    ditto: "personalisation designed for robustness and fairness",
    ifca: "one model per cluster: closest to the Parent tier",
    multikrum: "robust aggregation; told the true attacker count",
  };
  const ATTACKS = ["alie", "ipm", "minmax", "minsum", "label_flip", "sign_flip", "gradient_ascent", "random_noise"];
  const ANAME = {
    clean: "No attack", alie: "ALIE", ipm: "IPM", minmax: "Min-Max", minsum: "Min-Sum", label_flip: "Label flip",
    sign_flip: "Sign flip", gradient_ascent: "Gradient ascent", random_noise: "Gaussian noise", honest: "Honest",
  };
  const isOurs = (m) => m.endsWith("_counter_asym");
  const isTopo = (m) => m.startsWith("topo");
  const colorOf = (m) => (isOurs(m) ? C.accent : isTopo(m) ? C.undef : C.base);
  const fmt = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toFixed(d));
  const sgn = (v, d = 1) => (v === null || v === undefined ? "–" : (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(d));
  const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
  const $ = (id) => document.getElementById(id);

  // ---------------------------------------------------------------- svg + tooltip helpers
  function s(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) if (attrs[k] !== undefined && attrs[k] !== null) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function txt(parent, x, y, str, attrs = {}) {
    const t = s("text", Object.assign({ x, y, "font-size": 12, fill: C.ink2 }, attrs), parent);
    t.textContent = str;
    return t;
  }
  function clear(svg) { while (svg.firstChild) svg.removeChild(svg.firstChild); }
  const tip = $("tip");
  function showTip(evt, html) {
    tip.innerHTML = html; tip.style.display = "block";
    const x = Math.min(evt.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
    const y = Math.min(evt.clientY + 14, window.innerHeight - tip.offsetHeight - 8);
    tip.style.left = x + "px"; tip.style.top = y + "px";
  }
  function hideTip() { tip.style.display = "none"; }
  function hover(el, html) {
    el.addEventListener("mousemove", (e) => showTip(e, typeof html === "function" ? html() : html));
    el.addEventListener("mouseleave", hideTip);
    el.style.cursor = "default";
  }
  function seg(parent, options, value, onChange, label) {
    const wrap = document.createElement("label");
    if (label) wrap.append(label + " ");
    const box = document.createElement("span"); box.className = "seg";
    options.forEach(([v, name]) => {
      const b = document.createElement("button"); b.type = "button"; b.textContent = name;
      if (v === value) b.classList.add("on");
      b.onclick = () => { box.querySelectorAll("button").forEach((x) => x.classList.remove("on")); b.classList.add("on"); onChange(v); };
      box.appendChild(b);
    });
    wrap.appendChild(box); parent.appendChild(wrap);
    return box;
  }
  function select(parent, options, value, onChange, label) {
    const wrap = document.createElement("label"); wrap.append(label + " ");
    const sel = document.createElement("select");
    options.forEach(([v, name]) => { const o = document.createElement("option"); o.value = v; o.textContent = name; sel.appendChild(o); });
    sel.value = value; sel.onchange = () => onChange(sel.value);
    wrap.appendChild(sel); parent.appendChild(wrap);
    return sel;
  }
  function yAxis(svg, x0, x1, y, lo, hi, ticks, fmtT, title) {
    ticks.forEach((v) => {
      const yy = y(v);
      s("line", { x1: x0, x2: x1, y1: yy, y2: yy, stroke: C.grid, "stroke-width": 1 }, svg);
      txt(svg, x0 - 6, yy + 4, fmtT(v), { "text-anchor": "end", "font-size": 11 });
    });
    if (title) txt(svg, x0, 14, title, { "font-size": 11 });
  }

  // ---------------------------------------------------------------- data lookups
  const row = (m, a, r) => F.summary.find((x) => x.method === m && x.attack === a && x.rate === r);
  const cleanAcc = (m) => row(m, "clean", 0).acc;
  const attacked = (m) => F.summary.filter((x) => x.method === m && x.attack !== "clean");
  const meanDrop = (m, r) => mean(attacked(m).filter((x) => x.rate === r).map((x) => x.drop));
  const worst = (m) => Math.min(...attacked(m).map((x) => x.acc));
  const metric = (m, g) => A.metrics.find((x) => x.method === m && x.group === g);

  // ---------------------------------------------------------------- headline numbers
  function headline() {
    const v5 = "topo_v51_bal_dl", v5c = "topo_v51_bal_dl_counter_asym";
    $("k-v5-u").textContent = sgn(meanDrop(v5, 0.3));
    $("k-v5-c").textContent = sgn(meanDrop(v5c, 0.3));
    $("k-v5-worst-u").textContent = fmt(worst(v5));
    $("k-v5-worst-c").textContent = fmt(worst(v5c));
    $("k-v5-clean").textContent = fmt(cleanAcc(v5));
    $("k-att-auroc").textContent = fmt(metric("attnn", "main").auroc, 4);
    $("k-att-tpr").textContent = fmt(100 * metric("attnn", "main").tpr5, 1) + "%";
    $("k-att-q5").textContent = fmt(metric("attnn", "q0.5").auroc, 2);
    const ever = A.belief_summary.filter((x) => x.method === "attnn").map((x) => x.honest_ever);
    $("k-att-ever").textContent = fmt(100 * mean(ever), 0) + "%";
    $("k-mk-clean").textContent = fmt(cleanAcc("multikrum"));
    const tb = $("setup-methods");
    METHODS.forEach((m) => {
      const tr = document.createElement("tr"); if (isOurs(m)) tr.className = "ours";
      tr.innerHTML = `<td><i style="display:inline-block;width:10px;height:10px;border-radius:3px;background:${colorOf(m)};margin-right:7px"></i>${MNAME[m]}</td><td>${WHY[m]}</td><td class="num">${fmt(cleanAcc(m))}</td>`;
      tb.appendChild(tr);
    });
    const d = (m, r) => sgn(meanDrop(m, r));
    $("res-lede").textContent =
      `Averaged over the 8 attacks at rate 0.3, FedHEP v5 loses ${d("topo_v51_bal_dl", 0.3)} points without a defense and ` +
      `${d("topo_v51_bal_dl_counter_asym", 0.3)} with the counter (v4: ${d("topo_v4", 0.3)} → ${d("topo_v4_counter_asym", 0.3)}). ` +
      `The clean run costs nothing: ${fmt(cleanAcc("topo_v51_bal_dl"), 2)}% without, ${fmt(cleanAcc("topo_v51_bal_dl_counter_asym"), 2)}% with.`;
  }

  // ---------------------------------------------------------------- detector playground
  function detector() {
    const names = ["e_dir", "e_norm", "e_dup"];
    const cohort = F.cohort.slice(0, 14);
    const maxV = [2, 2, 1.05];
    const presets = {
      "Typical honest": [median(cohort.map((r) => r[0])), median(cohort.map((r) => r[1])), median(cohort.map((r) => r[2]))],
      "Colluder (ALIE)": firstAttacker("topo_v51_bal_dl_counter_asym|alie|0.3"),
      "Sign flip": firstAttacker("topo_v51_bal_dl_counter_asym|sign_flip|0.3"),
      "Large update": [0.8, 1.2, 0.05],
    };
    let cur = presets["Colluder (ALIE)"].slice();
    const pre = $("det-presets");
    pre.append("Preset: ");
    seg(pre, Object.keys(presets).map((k) => [k, k]), "Colluder (ALIE)", (k) => { cur = presets[k].slice(); sync(); draw(); });
    const box = $("det-sliders"); const inputs = [];
    names.forEach((n, k) => {
      const lab = document.createElement("label"); lab.className = "controls"; lab.style.margin = "2px 0";
      lab.innerHTML = `<span style="width:64px;display:inline-block" class="mono">${n}</span>`;
      const inp = document.createElement("input"); inp.type = "range"; inp.min = 0; inp.max = maxV[k]; inp.step = 0.005;
      inp.style.width = "260px";
      const out = document.createElement("span"); out.className = "mono";
      inp.oninput = () => { cur[k] = +inp.value; out.textContent = (+inp.value).toFixed(3); draw(); };
      lab.append(inp, out); box.appendChild(lab); inputs.push([inp, out]);
    });
    function sync() { inputs.forEach(([i, o], k) => { i.value = cur[k]; o.textContent = cur[k].toFixed(3); }); }
    function firstAttacker(key) {
      const r = (F.telemetry[key] || []).find((x) => x[3] && x[0] === 5);
      return r ? [r[7], r[8], r[9]] : [0.1, 0.3, 1];
    }
    const svg = $("det-svg");
    function draw() {
      clear(svg);
      const all = cohort.concat([cur]);
      const z = [], meds = [];
      for (let k = 0; k < 3; k++) {
        const col = all.map((r) => r[k]);
        const med = median(col); const mad = median(col.map((v) => Math.abs(v - med)));
        meds.push(med);
        z.push(Math.max(0, (cur[k] - med) / Math.max(1.4826 * mad, 0.02)));
      }
      const D2 = z.reduce((a, b) => a + b * b, 0);
      const p = 1 / (1 + Math.exp(-(D2 - 9.837) / 2));
      const flagged = p > 0.5;
      const X0 = 90, X1 = 540;
      names.forEach((n, k) => {
        const y = 30 + k * 55;
        const xs = (v) => X0 + (Math.min(v, maxV[k]) / maxV[k]) * (X1 - X0);
        s("line", { x1: X0, x2: X1, y1: y, y2: y, stroke: C.axis }, svg);
        txt(svg, X0 - 10, y + 4, n, { "text-anchor": "end", fill: C.ink, "font-family": "monospace" });
        txt(svg, X0, y + 20, "0", { "font-size": 10 }); txt(svg, X1, y + 20, String(maxV[k]), { "font-size": 10, "text-anchor": "end" });
        s("line", { x1: xs(meds[k]), x2: xs(meds[k]), y1: y - 12, y2: y + 12, stroke: C.ink2, "stroke-dasharray": "3 2" }, svg);
        cohort.forEach((r, i) => {
          const c = s("circle", { cx: xs(r[k]), cy: y - 4 + (i % 3) * 4, r: 4.5, fill: C.base, stroke: "#fff", "stroke-width": 1.5 }, svg);
          hover(c, `honest client ${i}: <b>${r[k].toFixed(3)}</b>`);
        });
        const c = s("circle", { cx: xs(cur[k]), cy: y, r: 7, fill: flagged ? C.bad : C.accent, stroke: "#fff", "stroke-width": 2 }, svg);
        hover(c, `test client ${n} = <b>${cur[k].toFixed(3)}</b><br>robust z = ${z[k].toFixed(2)}`);
      });
      txt(svg, X1, 186, "dashed: median of the 15 clients", { "text-anchor": "end", "font-size": 10 });
      $("det-readout").innerHTML =
        `<span>z = (${z.map((v) => v.toFixed(1)).join(", ")})</span>` +
        `<span>D² <b>${D2.toFixed(1)}</b></span><span>p <b style="color:${flagged ? C.bad : C.ink}">${p.toFixed(3)}</b></span>` +
        `<span>${flagged ? "flagged: counter 3 → 1, <b>Ignored</b> this round" : "not flagged: counter +1, <b>Accepted</b>"}</span>`;
    }
    sync(); draw();
  }
  function median(xs) { const a = xs.slice().sort((x, y) => x - y); const n = a.length; return n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2; }

  // ---------------------------------------------------------------- counter simulator
  function counter() {
    const R = 25;
    const st = { scen: "onoff", down: 2, bits: 2, cut: false, run: "topo_v51_bal_dl_counter_asym|minsum|0.3", cid: null };
    const ctl = $("ctr-controls");
    seg(ctl, [["always", "Always attacks"], ["onoff", "On-off (1 in 4)"], ["late", "Starts at round 13"], ["noisy", "Honest, 2 noisy rounds"], ["real", "Replay a real run"]],
      st.scen, (v) => { st.scen = v; realBox.style.display = v === "real" ? "" : "none"; draw(); }, "");
    const realBox = document.createElement("span"); realBox.style.display = "none"; realBox.className = "controls"; realBox.style.margin = "0";
    const runKeys = Object.keys(F.telemetry).filter((k) => !k.includes("|clean|")).sort();
    runKeys.unshift("topo_v51_bal_dl_counter_asym|clean|0.0");
    const runOpts = runKeys.map((k) => { const [, a, r] = k.split("|"); return [k, a === "clean" ? "clean run" : `${ANAME[a]} · rate ${r}`]; });
    select(realBox, runOpts, st.run, (v) => { st.run = v; fillClients(); draw(); }, "FedHEP v5 run");
    const cidSel = select(realBox, [], "", (v) => { st.cid = +v; draw(); }, "client");
    ctl.appendChild(realBox);
    const p2 = document.createElement("div"); p2.className = "controls"; ctl.after(p2);
    seg(p2, [[1, "−1"], [2, "−2"], [3, "−3"]], 2, (v) => { st.down = v; draw(); }, "penalty per flagged round");
    seg(p2, [[1, "1 bit"], [2, "2 bits"], [3, "3 bits"]], 2, (v) => { st.bits = v; draw(); }, "counter size");
    const cutLab = document.createElement("label"); const cut = document.createElement("input"); cut.type = "checkbox";
    cut.onchange = () => { st.cut = cut.checked; draw(); }; cutLab.append(cut, " instant cut if p > 0.9"); p2.appendChild(cutLab);
    function fillClients() {
      const rows = F.telemetry[st.run]; const ids = [...new Set(rows.map((r) => r[1]))].sort((a, b) => a - b);
      cidSel.innerHTML = "";
      ids.forEach((c) => {
        const att = rows.some((r) => r[1] === c && r[2]);
        const ign = rows.filter((r) => r[1] === c && !r[5]).length;
        const o = document.createElement("option"); o.value = c;
        o.textContent = `client ${c}${att ? " (attacker)" : ""}${!att && ign ? ` (honest, ignored ${ign}×)` : ""}`;
        cidSel.appendChild(o);
      });
      // default: an honest client that was ignored at least once, else the first attacker
      const pick = ids.find((c) => !rows.some((r) => r[1] === c && r[2]) && rows.some((r) => r[1] === c && !r[5]))
        ?? ids.find((c) => rows.some((r) => r[1] === c && r[2])) ?? ids[0];
      st.cid = pick; cidSel.value = pick;
    }
    fillClients();
    $("ctr-legend").innerHTML =
      `<span><i style="background:${C.ink}"></i>suspicion score p</span><span><i style="background:${C.bad}"></i>round where the client attacks</span>` +
      `<span><i class="line" style="background:${C.accent}"></i>counter</span><span><i style="background:${C.accent}"></i>Accept</span><span><i style="background:${C.ignore}"></i>Ignore</span>`;
    const svg = $("ctr-svg");

    function series() {
      // returns [{p, attacking}] for R rounds
      if (st.scen === "real") {
        const rows = F.telemetry[st.run].filter((r) => r[1] === st.cid).sort((a, b) => a[0] - b[0]);
        return rows.map((r) => ({ p: r[4], attacking: r[3] }));
      }
      const out = [];
      for (let t = 1; t <= R; t++) {
        let att = false;
        if (st.scen === "always") att = true;
        if (st.scen === "onoff") att = t % 4 === 1;
        if (st.scen === "late") att = t >= 13;
        let p = att ? 0.97 : 0.02 + 0.03 * Math.abs(Math.sin(t * 1.7));
        if (st.scen === "noisy" && (t === 6 || t === 7 || t === 17)) p = 0.78;
        out.push({ p, attacking: att });
      }
      return out;
    }
    function draw() {
      clear(svg);
      const xs = series(); const n = xs.length;
      const cmax = 2 ** st.bits - 1; const acceptAt = (cmax + 1) / 2;
      let c = cmax; const cs = [], acc = [];
      xs.forEach((r) => {
        c = r.p > 0.5 ? Math.max(0, c - st.down) : Math.min(cmax, c + 1);
        let a = c >= acceptAt; if (st.cut && r.p > 0.9) a = false;
        cs.push(c); acc.push(a);
      });
      const X0 = 70, X1 = 585, w = (X1 - X0) / n;
      const xc = (i) => X0 + w * (i + 0.5);
      // panel 1: p
      const py = (v) => 92 - v * 72;
      [0, 0.5, 1].forEach((v) => { s("line", { x1: X0, x2: X1, y1: py(v), y2: py(v), stroke: v === 0.5 ? C.axis : C.grid, "stroke-dasharray": v === 0.5 ? "4 3" : null }, svg); txt(svg, X0 - 6, py(v) + 4, String(v), { "text-anchor": "end", "font-size": 11 }); });
      txt(svg, 4, 52, "score p", { "font-size": 11, fill: C.ink });
      txt(svg, X1, py(0.5) - 4, "threshold 0.5", { "text-anchor": "end", "font-size": 10 });
      xs.forEach((r, i) => {
        if (r.attacking) s("rect", { x: xc(i) - w / 2 + 1, y: 14, width: w - 2, height: 4, rx: 1, fill: C.bad }, svg);
        const d = s("circle", { cx: xc(i), cy: py(r.p), r: 4.5, fill: C.ink, stroke: "#fff", "stroke-width": 1.5 }, svg);
        hover(d, `round ${i + 1}<br>p = <b>${r.p.toFixed(3)}</b>${r.attacking ? "<br>client attacks this round" : ""}`);
      });
      // panel 2: counter
      const cy = (v) => 205 - (v / cmax) * 80;
      for (let v = 0; v <= cmax; v++) { s("line", { x1: X0, x2: X1, y1: cy(v), y2: cy(v), stroke: C.grid }, svg); txt(svg, X0 - 6, cy(v) + 4, String(v), { "text-anchor": "end", "font-size": 11 }); }
      s("rect", { x: X0, y: cy(cmax), width: X1 - X0, height: cy(acceptAt - 0.5) - cy(cmax), fill: C.accent, opacity: 0.07 }, svg);
      txt(svg, X1, cy(cmax) - 4, `Accept zone (c ≥ ${acceptAt})`, { "text-anchor": "end", "font-size": 10 });
      txt(svg, 4, 165, "counter", { "font-size": 11, fill: C.ink });
      let dPath = `M ${X0} ${cy(cmax)}`;
      cs.forEach((v, i) => { const x = X0 + w * i; dPath += ` L ${x} ${cy(i ? cs[i - 1] : cmax)} L ${x} ${cy(v)} L ${x + w} ${cy(v)}`; });
      s("path", { d: dPath, fill: "none", stroke: C.accent, "stroke-width": 2 }, svg);
      // panel 3: decision
      txt(svg, 4, 248, "decision", { "font-size": 11, fill: C.ink });
      acc.forEach((a, i) => {
        const r = s("rect", { x: X0 + w * i + 1, y: 232, width: w - 2, height: 24, rx: 4, fill: a ? C.accent : C.ignore }, svg);
        hover(r, `round ${i + 1}: <b>${a ? "Accept" : "Ignore"}</b><br>counter after this round = ${cs[i]}`);
      });
      for (let i = 0; i < n; i += 4) txt(svg, xc(i), 274, String(i + 1), { "text-anchor": "middle", "font-size": 10 });
      txt(svg, X1, 292, "round", { "text-anchor": "end", "font-size": 10 });
      const poison = xs.filter((r) => r.attacking).length;
      const poisonIn = xs.filter((r, i) => r.attacking && acc[i]).length;
      const honest = xs.filter((r) => !r.attacking).length;
      const honestOut = xs.filter((r, i) => !r.attacking && !acc[i]).length;
      $("ctr-readout").innerHTML =
        `<span>poisoned rounds accepted <b>${poisonIn} / ${poison}</b></span><span>clean rounds ignored <b>${honestOut} / ${honest}</b></span>`;
      $("ctr-note").textContent = st.scen === "real"
        ? "Real scores p of one client in the Kaggle run (FedHEP v5 + counter, CIFAR-100). The counter is recomputed here with the settings above; the run itself used −2 / +1, 2 bits."
        : "Synthetic scores: an attacking round scores 0.97, a normal round about 0.03. Try the penalty −1 with On-off: every poisoned round gets in.";
    }
    draw();
  }

  // ---------------------------------------------------------------- results explorer
  function results() {
    const st = { attack: "minsum", rate: 0.3, baseline: "fedbabu" };
    const ctl = $("res-controls");
    select(ctl, [["clean", "No attack"]].concat(ATTACKS.map((a) => [a, ANAME[a]])), st.attack, (v) => { st.attack = v; rateBox.style.opacity = v === "clean" ? 0.4 : 1; draw(); }, "Attack");
    const rateBox = seg(ctl, [[0.2, "rate 0.2 (3 of 15)"], [0.3, "rate 0.3 (4 of 15)"]], st.rate, (v) => { st.rate = v; draw(); }, "");
    select(ctl, ["fedbabu", "fedrod", "ditto", "ifca", "multikrum"].map((m) => [m, MNAME[m]]), st.baseline, (v) => { st.baseline = v; draw(); }, "Baseline in the curve plot");
    const bars = $("res-bars"), curves = $("res-curves");

    function draw() {
      const r = st.attack === "clean" ? 0 : st.rate;
      // ---- bars
      clear(bars);
      const X0 = 150, X1 = 500, rowH = 33, top = 18;
      const x = (v) => X0 + (v / 50) * (X1 - X0);
      [0, 10, 20, 30, 40, 50].forEach((v) => { s("line", { x1: x(v), x2: x(v), y1: top - 6, y2: top + rowH * 9, stroke: C.grid }, bars); txt(bars, x(v), top + rowH * 9 + 14, String(v), { "text-anchor": "middle", "font-size": 11 }); });
      txt(bars, X1, top + rowH * 9 + 28, "open-set accuracy after 25 rounds (%)", { "text-anchor": "end", "font-size": 11 });
      METHODS.forEach((m, i) => {
        const d = row(m, st.attack, r); const y = top + i * rowH;
        txt(bars, X0 - 8, y + 15, MNAME[m], { "text-anchor": "end", fill: C.ink, "font-size": 12, "font-weight": isOurs(m) ? 600 : 400 });
        const wv = Math.max(2, x(d.acc) - X0);
        const b = s("rect", { x: X0, y: y + 3, width: wv, height: rowH - 10, rx: 4, fill: colorOf(m) }, bars);
        s("rect", { x: X0, y: y + 3, width: Math.min(4, wv), height: rowH - 10, fill: colorOf(m) }, bars);
        const cx = x(cleanAcc(m));
        s("line", { x1: cx, x2: cx, y1: y, y2: y + rowH - 4, stroke: C.ink, "stroke-width": 2 }, bars);
        txt(bars, Math.max(x(d.acc), cx) + 6, y + 15, fmt(d.acc), { fill: C.ink, "font-size": 12 });
        hover(b, () => `<b>${MNAME[m]}</b><br>${ANAME[st.attack]}${r ? `, rate ${r}` : ""}: <b>${fmt(d.acc, 2)}%</b><br>clean: ${fmt(cleanAcc(m), 2)}% (Δ ${sgn(d.drop, 2)})` +
          (d.poison_acc !== null && isOurs(m) ? `<br>poisoned updates accepted ${fmt(d.poison_acc, 1)}%<br>honest updates ignored ${fmt(d.benign_ign, 1)}%` : ""));
      });
      // ---- curves
      clear(curves);
      const cm = ["topo_v51_bal_dl_counter_asym", "topo_v51_bal_dl", "topo_v4_counter_asym", "topo_v4", st.baseline];
      const CX0 = 44, CX1 = 450, CY0 = 300, CY1 = 20;
      const yy = (v) => CY0 - (v / 50) * (CY0 - CY1);
      const xx = (t) => CX0 + ((t - 1) / 24) * (CX1 - CX0);
      yAxis(curves, CX0, CX1, yy, 0, 50, [0, 10, 20, 30, 40, 50], (v) => v, "accuracy (%)");
      [1, 5, 10, 15, 20, 25].forEach((t) => txt(curves, xx(t), CY0 + 16, String(t), { "text-anchor": "middle", "font-size": 11 }));
      txt(curves, CX1, CY0 + 30, "round", { "text-anchor": "end", "font-size": 11 });
      const series = cm.map((m) => ({ m, v: F.curves[`${m}|${st.attack}|${r.toFixed(1)}`] || [] }));
      const style = (m) => ({ stroke: colorOf(m), "stroke-dasharray": m.startsWith("topo_v4") ? "6 4" : null });
      const ends = [];
      series.forEach(({ m, v }) => {
        if (!v.length) return;
        s("path", Object.assign({ d: v.map((a, i) => `${i ? "L" : "M"} ${xx(i + 1)} ${yy(a)}`).join(" "), fill: "none", "stroke-width": 2 }, style(m)), curves);
        ends.push({ m, y: yy(v[v.length - 1]) });
      });
      // direct end labels, nudged apart
      ends.sort((a, b) => a.y - b.y);
      for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 13) ends[i].y = ends[i - 1].y + 13;
      ends.forEach((e) => txt(curves, CX1 + 6, e.y + 4, MNAME[e.m].replace("FedHEP ", ""), { fill: C.ink, "font-size": 11 }));
      // crosshair
      const hit = s("rect", { x: CX0, y: CY1, width: CX1 - CX0, height: CY0 - CY1, fill: "transparent" }, curves);
      const vline = s("line", { y1: CY1, y2: CY0, stroke: C.ink2, "stroke-width": 1, visibility: "hidden" }, curves);
      hit.addEventListener("mousemove", (e) => {
        const pt = curves.createSVGPoint(); pt.x = e.clientX; pt.y = e.clientY;
        const loc = pt.matrixTransform(curves.getScreenCTM().inverse());
        const t = Math.max(1, Math.min(25, Math.round(1 + ((loc.x - CX0) / (CX1 - CX0)) * 24)));
        vline.setAttribute("x1", xx(t)); vline.setAttribute("x2", xx(t)); vline.setAttribute("visibility", "visible");
        showTip(e, `<b>round ${t}</b><br>` + series.filter((q) => q.v.length).map((q) => `${MNAME[q.m]}: ${fmt(q.v[t - 1])}%`).join("<br>"));
      });
      hit.addEventListener("mouseleave", () => { vline.setAttribute("visibility", "hidden"); hideTip(); });
      $("res-curve-legend").innerHTML =
        `<span><i class="line" style="background:${C.accent}"></i>+ counter</span><span><i class="line" style="background:${C.undef}"></i>no defense</span>` +
        `<span><i class="line" style="background:#666"></i>v5 solid</span><span><i class="dash" style="border-color:#666"></i>v4 dashed</span>` +
        `<span><i class="line" style="background:${C.base}"></i>${MNAME[st.baseline]}</span>`;
      const d5 = row("topo_v51_bal_dl", st.attack, r), d5c = row("topo_v51_bal_dl_counter_asym", st.attack, r);
      $("res-readout").innerHTML = st.attack === "clean"
        ? `<span>Clean run: the counter ignores <b>${fmt(d5c.benign_ign, 1)}%</b> of honest updates on v5, accuracy ${fmt(d5.acc, 2)}% → ${fmt(d5c.acc, 2)}%</span>`
        : `<span>FedHEP v5: <b>${fmt(d5.acc)}%</b> → <b style="color:${C.accent}">${fmt(d5c.acc)}%</b> with the counter</span>` +
          `<span>poisoned updates accepted <b>${fmt(d5c.poison_acc, 1)}%</b></span><span>honest updates ignored <b>${fmt(d5c.benign_ign, 1)}%</b></span>` +
          `<span>detector AUC <b>${fmt(d5c.auc, 3)}</b></span>`;
    }
    draw();

    // ---- summary table
    const t = $("res-table");
    t.innerHTML = `<thead><tr><th>Method</th><th class="num">Clean acc.</th><th class="num">Mean Δ, rate 0.2</th><th class="num">Mean Δ, rate 0.3</th>` +
      `<th class="num">Worst acc. (16 settings)</th><th class="num">Poisoned updates accepted</th><th class="num">Honest updates ignored</th></tr></thead>`;
    const tb = document.createElement("tbody");
    METHODS.forEach((m) => {
      const at = attacked(m); const tr = document.createElement("tr"); if (isOurs(m)) tr.className = "ours";
      const pa = isOurs(m) ? fmt(mean(at.map((x) => x.poison_acc)), 1) + "%" : isTopo(m) ? "100%" : "–";
      const bi = isOurs(m) ? fmt(mean(at.map((x) => x.benign_ign)), 1) + "%" : isTopo(m) ? "0%" : "–";
      tr.innerHTML = `<td>${MNAME[m]}</td><td class="num">${fmt(cleanAcc(m))}</td><td class="num">${sgn(meanDrop(m, 0.2))}</td><td class="num">${sgn(meanDrop(m, 0.3))}</td>` +
        `<td class="num">${fmt(worst(m))}</td><td class="num">${pa}</td><td class="num">${bi}</td>`;
      tb.appendChild(tr);
    });
    t.appendChild(tb);
  }

  // ---------------------------------------------------------------- AttNN
  function attnn() {
    const MN = {
      attnn: "AttNN (set Transformer)", deepset: "DeepSet (same, no attention)", logreg: "Logistic regression, 16 features",
      formula: "Formula detector (section 2)", best_feature: "Best single feature", bae: "BAE-style score (cosine only)",
    };
    const order = ["attnn", "deepset", "logreg", "formula", "best_feature", "bae"];
    const t = $("att-table");
    t.innerHTML = `<thead><tr><th>Detector</th><th class="num">AUROC, test (q ≤ 0.4)</th><th class="num">TPR at 5% FPR</th><th class="num">AUROC, n = 15 (unseen size)</th><th class="num">AUROC, q = 0.5 (stress)</th></tr></thead>`;
    const tb = document.createElement("tbody");
    order.forEach((m) => {
      const a = metric(m, "main"), b = metric(m, "n15"), c = metric(m, "q0.5");
      const tr = document.createElement("tr"); if (m === "attnn") tr.className = "ours";
      tr.innerHTML = `<td>${MN[m]}</td><td class="num">${fmt(a.auroc, 4)}</td><td class="num">${fmt(100 * a.tpr5, 1)}%</td><td class="num">${fmt(b.auroc, 4)}</td><td class="num">${fmt(c.auroc, 3)}</td>`;
      tb.appendChild(tr);
    });
    t.appendChild(tb);

    const st = { method: "attnn", attack: "ipm", q: 0.5 };
    const ctl = $("att-controls");
    select(ctl, order.map((m) => [m, MN[m]]), st.method, (v) => { st.method = v; draw(); }, "Detector");
    const heat = $("att-heat"), bel = $("att-belief");
    const atk = [...new Set(A.auroc_aq.map((x) => x.attack))].sort((a, b) => ATTACKS.indexOf(a) - ATTACKS.indexOf(b));
    const qs = [...new Set(A.auroc_aq.map((x) => x.q))].sort();
    const ramp = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"];
    const colorFor = (v) => { const u = Math.max(0, Math.min(1, (v - 0.5) / 0.5)); return ramp[Math.min(ramp.length - 1, Math.floor(u * ramp.length))]; };
    function draw() {
      clear(heat);
      const X0 = 120, cw = 82, rh = 34, top = 30;
      qs.forEach((q, j) => txt(heat, X0 + cw * j + cw / 2, top - 10, `q = ${q}`, { "text-anchor": "middle", "font-size": 11, fill: q === 0.5 ? C.bad : C.ink2 }));
      atk.forEach((a, i) => {
        txt(heat, X0 - 8, top + i * rh + rh / 2 + 4, ANAME[a], { "text-anchor": "end", fill: C.ink, "font-size": 12 });
        qs.forEach((q, j) => {
          const d = A.auroc_aq.find((x) => x.method === st.method && x.attack === a && x.q === q);
          const v = d ? d.auroc : null; const fill = v === null ? "#f3f3f3" : colorFor(v);
          const sel = a === st.attack && q === st.q;
          const r = s("rect", { x: X0 + cw * j + 1, y: top + i * rh + 1, width: cw - 2, height: rh - 2, rx: 4, fill, stroke: sel ? C.ink : "none", "stroke-width": 2 }, heat);
          const dark = v !== null && (v - 0.5) / 0.5 > 0.55;
          txt(heat, X0 + cw * j + cw / 2, top + i * rh + rh / 2 + 4, v === null ? "–" : v.toFixed(3), { "text-anchor": "middle", "font-size": 11, fill: dark ? "#fff" : C.ink, "pointer-events": "none" });
          r.style.cursor = "pointer";
          r.addEventListener("click", () => { st.attack = a; st.q = q; draw(); });
          hover(r, `${MN[st.method]}<br>${ANAME[a]}, q = ${q}: AUROC <b>${v === null ? "–" : v.toFixed(4)}</b><br>click to show belief curves`);
        });
      });
      txt(heat, X0, top + atk.length * rh + 18, "colour: AUROC from 0.5 (light) to 1.0 (dark); q = 0.5 was never seen in training", { "font-size": 10 });
      // belief curves
      clear(bel);
      const key = (y) => `${st.method}|${st.attack}|${st.q.toFixed(1)}|${y}`;
      const mal = A.belief[key(1)] || [], hon = A.belief[key(0)] || [];
      const all = mal.concat(hon).filter((v) => v !== null);
      const BX0 = 54, BX1 = 470, BY0 = 300, BY1 = 24;
      if (!all.length) { txt(bel, 280, 160, "no belief curve stored for this detector", { "text-anchor": "middle" }); }
      else {
        let lo = Math.min(0, ...all), hi = Math.max(0, ...all);
        const pad = (hi - lo) * 0.06 || 1; lo -= pad; hi += pad;
        const yy = (v) => BY0 - ((v - lo) / (hi - lo)) * (BY0 - BY1);
        const T = Math.max(mal.length, hon.length);
        const xx = (t) => BX0 + (t / Math.max(1, T - 1)) * (BX1 - BX0);
        const step = niceStep(hi - lo); const ticks = []; for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) ticks.push(v);
        yAxis(bel, BX0, BX1, yy, lo, hi, ticks, (v) => Math.round(v), "mean belief l (log-odds)");
        s("line", { x1: BX0, x2: BX1, y1: yy(0), y2: yy(0), stroke: C.axis }, bel);
        for (let t = 0; t < T; t += 4) txt(bel, xx(t), BY0 + 16, String(t + 1), { "text-anchor": "middle", "font-size": 11 });
        txt(bel, BX1, BY0 + 30, "round", { "text-anchor": "end", "font-size": 11 });
        [[hon, C.s1, "honest"], [mal, C.s2, "attackers"]].forEach(([v, col, name]) => {
          if (!v.length) return;
          s("path", { d: v.map((a, i) => `${i ? "L" : "M"} ${xx(i)} ${yy(a)}`).join(" "), fill: "none", stroke: col, "stroke-width": 2 }, bel);
          txt(bel, BX1 + 6, yy(v[v.length - 1]) + 4, name, { fill: C.ink, "font-size": 11 });
        });
        const hit = s("rect", { x: BX0, y: BY1, width: BX1 - BX0, height: BY0 - BY1, fill: "transparent" }, bel);
        hit.addEventListener("mousemove", (e) => {
          const pt = bel.createSVGPoint(); pt.x = e.clientX; pt.y = e.clientY;
          const loc = pt.matrixTransform(bel.getScreenCTM().inverse());
          const t = Math.max(0, Math.min(T - 1, Math.round(((loc.x - BX0) / (BX1 - BX0)) * (T - 1))));
          showTip(e, `<b>round ${t + 1}</b><br>attackers: ${fmt(mal[t])}<br>honest: ${fmt(hon[t])}`);
        });
        hit.addEventListener("mouseleave", hideTip);
      }
      $("att-belief-legend").innerHTML = `<span><i class="line" style="background:${C.s2}"></i>attackers (mean)</span><span><i class="line" style="background:${C.s1}"></i>honest clients in the same runs (mean)</span><span style="margin-left:auto">${ANAME[st.attack]}, q = ${st.q}</span>`;
      const bs = A.belief_summary.find((x) => x.method === st.method && x.attack === st.attack && x.q === st.q);
      $("att-readout").innerHTML = bs
        ? `<span>attackers alarmed within 5 rounds <b>${fmt(100 * bs.by5, 0)}%</b></span><span>by round 20 <b>${fmt(100 * bs.byR, 0)}%</b></span>` +
          `<span>median rounds to detect <b>${bs.rtd === null || !isFinite(bs.rtd) ? "not reached" : fmt(bs.rtd, 0)}</b></span><span>honest clients ever alarmed <b>${fmt(100 * bs.honest_ever, 0)}%</b></span>`
        : "";
    }
    draw();
  }
  function niceStep(span) { const raw = span / 5; const p = 10 ** Math.floor(Math.log10(raw)); return [1, 2, 5, 10].map((m) => m * p).find((m) => m >= raw); }

  // ---------------------------------------------------------------- navigation
  function nav() {
    const secs = [...document.querySelectorAll("section")];
    const links = [...document.querySelectorAll("nav.toc a")];
    const obs = new IntersectionObserver((es) => {
      es.forEach((e) => { if (e.isIntersecting) links.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === "#" + e.target.id)); });
    }, { rootMargin: "-45% 0px -50% 0px" });
    secs.forEach((x) => obs.observe(x));
    document.addEventListener("keydown", (e) => {
      if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
      const fwd = ["ArrowRight", "PageDown"].includes(e.key), back = ["ArrowLeft", "PageUp"].includes(e.key);
      if (!fwd && !back) return;
      e.preventDefault();
      const y = window.scrollY + 60;
      let i = secs.findIndex((x) => x.offsetTop > y) - 1; if (i < -1) i = secs.length - 1; if (i < 0) i = 0;
      const target = fwd ? Math.min(secs.length - 1, i + 1) : Math.max(0, (secs[i].offsetTop >= y - 70 ? i - 1 : i));
      secs[target].scrollIntoView({ behavior: "smooth" });
    });
  }

  headline(); detector(); counter(); results(); attnn(); nav();
})();
