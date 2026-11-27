/* dynome-view page script. DATA is injected above this script by the Python side. */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const state = { frame: 0, playing: false, timer: null, ready: false, errors: [] };
  const n = DATA.nFrames;

  const viewer = $3Dmol.createViewer($("viewer"), { backgroundColor: "white" });
  viewer.addModelsAsFrames(DATA.pdb, "pdb", { keepH: true });

  function styleSpec() {
    let color;
    if (DATA.color.kind === "values") {
      color = { colorscheme: { prop: "b", gradient: DATA.color.gradient, min: DATA.color.min, max: DATA.color.max } };
    } else if (DATA.color.kind === "spectrum") {
      color = { color: "spectrum" };
    } else if (DATA.color.kind === "chain") {
      color = { colorscheme: "chain" };
    } else {
      color = { colorscheme: "Jmol" };
    }
    const spec = {};
    if (DATA.style === "cartoon") {
      spec.cartoon = color;
    } else if (DATA.style === "stick") {
      spec.stick = Object.assign({ radius: 0.15 }, color);
    } else if (DATA.style === "sphere") {
      spec.sphere = color;
    } else {
      spec.line = color;
    }
    return spec;
  }
  viewer.setStyle({}, styleSpec());
  if (DATA.style === "cartoon" && DATA.showLigands) {
    viewer.setStyle({ hetflag: true }, { stick: { radius: 0.15, colorscheme: "Jmol" } });
  }
  viewer.zoomTo();
  viewer.render();

  /* ---- frame control ---- */
  const slider = $("slider"), label = $("label"), play = $("play");
  slider.max = Math.max(n - 1, 0);
  if (n < 2) { $("controls").classList.add("single"); }

  function describe(i) {
    let text = "frame " + (DATA.frameIndex[i] + 1) + " of " + DATA.totalFrames;
    if (DATA.time) { text += " · " + formatNumber(DATA.time[i]) + " ps"; }
    if (DATA.plot && DATA.plot.kind === "series") {
      text += " · " + DATA.plot.ylabel + " " + formatNumber(DATA.plot.y[i]);
    }
    return text;
  }
  function formatNumber(v) {
    const a = Math.abs(v);
    if (a < 1e-6) { return "0"; }
    if (a < 0.01 || a >= 100000) { return v.toExponential(2); }
    return String(Math.round(v * 1000) / 1000);
  }
  function ticks(lo, hi, count) {
    /* round tick values: steps of 1, 2 or 5 times a power of ten */
    const raw = (hi - lo) / count;
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const norm = raw / mag;
    const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
    const out = [];
    for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) {
      out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
    }
    return out;
  }
  function setFrame(i) {
    i = Math.max(0, Math.min(n - 1, Math.round(i)));
    state.frame = i;
    slider.value = i;
    label.textContent = describe(i);
    document.body.dataset.frame = String(i);
    drawPlot();
    const done = viewer.setFrame(i);
    if (done && typeof done.then === "function") {
      done.then(function () { viewer.render(); });
    } else {
      viewer.render();
    }
  }
  function setPlaying(on) {
    state.playing = on && n > 1;
    play.textContent = state.playing ? "Pause" : "Play";
    play.setAttribute("aria-pressed", state.playing ? "true" : "false");
    clearInterval(state.timer);
    if (state.playing) {
      state.timer = setInterval(function () { setFrame((state.frame + 1) % n); }, DATA.frameMs);
    }
  }
  slider.addEventListener("input", function () { setPlaying(false); setFrame(Number(slider.value)); });
  play.addEventListener("click", function () { setPlaying(!state.playing); });
  document.addEventListener("keydown", function (ev) {
    if (ev.target === slider) { return; }
    if (ev.key === "ArrowRight") { setPlaying(false); setFrame(state.frame + 1); }
    if (ev.key === "ArrowLeft") { setPlaying(false); setFrame(state.frame - 1); }
    if (ev.key === " ") { ev.preventDefault(); setPlaying(!state.playing); }
  });

  /* ---- linked plot ---- */
  const canvas = $("plot");
  let geom = null;
  function drawPlot() {
    if (!DATA.plot) { return; }
    const P = DATA.plot, ratio = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
      canvas.width = Math.round(w * ratio); canvas.height = Math.round(h * ratio);
    }
    const g = canvas.getContext("2d");
    g.setTransform(ratio, 0, 0, ratio, 0, 0);
    g.clearRect(0, 0, w, h);
    const m = { l: 58, r: 14, t: 12, b: 38 };
    const xs = P.x, ys = P.y;
    let x0 = Math.min.apply(null, xs), x1 = Math.max.apply(null, xs);
    let y0 = Math.min.apply(null, ys), y1 = Math.max.apply(null, ys);
    if (x1 === x0) { x0 -= 0.5; x1 += 0.5; }
    if (y1 === y0) { y0 -= 0.5; y1 += 0.5; }
    const py = (y1 - y0) * 0.06, px = P.kind === "scatter" ? (x1 - x0) * 0.04 : 0;
    x0 -= px; x1 += px; y0 -= py; y1 += py;
    const X = (v) => m.l + (v - x0) / (x1 - x0) * (w - m.l - m.r);
    const Y = (v) => h - m.b - (v - y0) / (y1 - y0) * (h - m.t - m.b);
    geom = { X: X, Y: Y };
    g.strokeStyle = "#8a8f98"; g.lineWidth = 1; g.fillStyle = "#3b4048";
    g.font = "12px system-ui, sans-serif";
    g.beginPath(); g.moveTo(m.l, m.t); g.lineTo(m.l, h - m.b); g.lineTo(w - m.r, h - m.b); g.stroke();
    g.textAlign = "center"; g.textBaseline = "top";
    ticks(x0, x1, 5).forEach(function (v) { g.fillText(formatNumber(v), X(v), h - m.b + 6); });
    g.fillText(P.xlabel, (m.l + w - m.r) / 2, h - 16);
    g.textAlign = "right"; g.textBaseline = "middle";
    ticks(y0, y1, 4).forEach(function (v) { g.fillText(formatNumber(v), m.l - 6, Y(v)); });
    g.save(); g.translate(13, (m.t + h - m.b) / 2); g.rotate(-Math.PI / 2);
    g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(P.ylabel, 0, 0); g.restore();
    if (P.kind === "series") {
      g.strokeStyle = "#2f6fb5"; g.lineWidth = 1.5; g.beginPath();
      for (let i = 0; i < xs.length; i++) { if (i) { g.lineTo(X(xs[i]), Y(ys[i])); } else { g.moveTo(X(xs[i]), Y(ys[i])); } }
      g.stroke();
    } else {
      g.fillStyle = "rgba(47,111,181,0.55)";
      for (let i = 0; i < xs.length; i++) { g.beginPath(); g.arc(X(xs[i]), Y(ys[i]), 3, 0, 6.2832); g.fill(); }
    }
    const i = state.frame;
    g.fillStyle = "#d1492e"; g.strokeStyle = "#ffffff"; g.lineWidth = 2;
    g.beginPath(); g.arc(X(xs[i]), Y(ys[i]), 6, 0, 6.2832); g.fill(); g.stroke();
  }
  function nearest(ev) {
    const box = canvas.getBoundingClientRect();
    const cx = ev.clientX - box.left, cy = ev.clientY - box.top;
    let best = 0, bestD = Infinity;
    for (let i = 0; i < DATA.plot.x.length; i++) {
      const dx = geom.X(DATA.plot.x[i]) - cx;
      const dy = DATA.plot.kind === "series" ? 0 : geom.Y(DATA.plot.y[i]) - cy;
      const d = dx * dx + dy * dy;
      if (d < bestD) { bestD = d; best = i; }
    }
    return best;
  }
  if (DATA.plot) {
    canvas.addEventListener("click", function (ev) { setPlaying(false); setFrame(nearest(ev)); });
    window.addEventListener("resize", function () { drawPlot(); viewer.resize(); });
  } else {
    canvas.style.display = "none";
    window.addEventListener("resize", function () { viewer.resize(); });
  }

  const hash = /frame=(\d+)/.exec(window.location.hash || "");
  setFrame(hash ? Number(hash[1]) : 0);
  state.ready = true;
  window.dynomeView = { state: state, setFrame: setFrame, setPlaying: setPlaying, viewer: viewer, data: DATA };
  document.body.dataset.ready = "true";
})();
