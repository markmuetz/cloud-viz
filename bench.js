// Benchmark mode: cost of the cloud marcher on a fixed-size offscreen target, per view, independent of the display rate and
// of EXT_disjoint_timer_query_webgl2 (which is only an extra column when present).
// Method: passes are chained (pass i+1 reads pass i's output) and ended by a 1x1 readPixels, so the GPU cannot skip or
// overlap them and the call returns only when all are done. A batch of K passes and a batch of 2K passes are timed
// alternately; (t(2K) - t(K)) / K is the cost of one pass with the fixed sync overhead cancelled. Batches are over 50 ms.
// The same is done with an empty pass (same clear, triangle, one texel read, one write) and subtracted.
(function (global) {
  "use strict";
  const App = global.App, Mat = global.Mat, $ = (id) => document.getElementById(id);
  const sleep = (ms) => new Promise(r => setTimeout(r, ms));
  const med = (a) => App.median(a);
  const FOV_DEG = 100;           // per-eye field of view of the benchmark camera (Quest 3: about 110 x 96)
  const MIN_BATCH_MS = 50;
  const results = { rows: [], throttle: null, meta: {} };
  let running = false;

  function makeTarget(gl, n) {
    const t = [0, 1].map(() => {
      const tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, n, n, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      const fbo = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error(`Cannot create a ${n} x ${n} render target (framebuffer incomplete; out of memory?)`);
      return { tex, fbo };
    });
    const err = gl.getError();
    if (err !== gl.NO_ERROR) throw new Error(err === gl.OUT_OF_MEMORY ? "GPU out of memory creating the benchmark target" : "GL error 0x" + err.toString(16));
    return t;
  }
  function freeTarget(gl, t) { for (const x of t) { gl.deleteTexture(x.tex); gl.deleteFramebuffer(x.fbo); } }

  function benchEye(preset, n) {
    const view = Mat.lookAt(preset.eye, preset.target, [0, 1, 0]), t = Math.tan(FOV_DEG * Math.PI / 360);
    const proj = Mat.frustumTan(t, t, t, t, 0.02, 50);
    const eyeToWorld = Mat.invert(view);
    return { view, proj, invProj: Mat.invert(proj), eyeToWorld, pos: [eyeToWorld[12], eyeToWorld[13], eyeToWorld[14]], vp: { x: 0, y: 0, w: n, h: n }, w: n, h: n };
  }
  function coveredFraction(eye, n = 96) {
    let c = 0;
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) if (App.marcher.coversNdc(eye, App.TABLE_CENTRE, 2 * (i + 0.5) / n - 1, 2 * (j + 0.5) / n - 1)) c++;
    return c / (n * n);
  }

  // One measurement context: target + program state for either the cloud pass or the empty pass.
  function context(n, eye, empty) {
    const gl = App.gl, m = App.marcher, tg = makeTarget(gl, n), px = new Uint8Array(4);
    gl.disable(gl.BLEND); gl.disable(gl.DEPTH_TEST); gl.disable(gl.SCISSOR_TEST);
    if (empty) { gl.useProgram(m.empty.p); gl.uniform1i(m.empty.u.uPrev, 3); gl.bindVertexArray(m.vao); }
    else { m.useCloud(); gl.uniform1f(m.cloud.u.uDep, 1); m.setEye(eye, App.TABLE_CENTRE, n); }
    let i = 0;
    const pass = () => {
      const cur = tg[i & 1], prev = tg[(i + 1) & 1]; i++;
      gl.bindFramebuffer(gl.FRAMEBUFFER, cur.fbo);
      gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, prev.tex);
      gl.viewport(0, 0, n, n); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
      m.drawTriangle();
    };
    const sync = () => { gl.bindFramebuffer(gl.FRAMEBUFFER, tg[(i + 1) & 1].fbo); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); };
    const batch = (k) => { sync(); const t0 = performance.now(); for (let j = 0; j < k; j++) pass(); sync(); return performance.now() - t0; };
    const timer = App.gl.getExtension("EXT_disjoint_timer_query_webgl2");
    const gpuTimer = timer ? async (k) => {
      const q = gl.createQuery(); sync();
      gl.beginQuery(timer.TIME_ELAPSED_EXT, q); for (let j = 0; j < k; j++) pass(); gl.endQuery(timer.TIME_ELAPSED_EXT);
      for (let tries = 0; tries < 400; tries++) {
        if (gl.getQueryParameter(q, gl.QUERY_RESULT_AVAILABLE)) {
          const bad = gl.getParameter(timer.GPU_DISJOINT_EXT), ns = gl.getQueryParameter(q, gl.QUERY_RESULT);
          gl.deleteQuery(q); return bad ? NaN : ns / 1e6 / k;
        }
        await sleep(5);
      }
      return NaN;
    } : null;
    return { batch, sync, gpuTimer, pass, free: () => freeTarget(gl, tg), warm: (np) => { for (let j = 0; j < np; j++) pass(); sync(); } };
  }

  // Cost of one pass (ms), reps of (t(2K) - t(K)) / K. Returns {per: [...], k, overheadMs}.
  async function measure(ctx, reps, kMax, warmPasses) {
    ctx.warm(warmPasses);
    const t1 = ctx.batch(1);
    let k = Math.max(1, Math.min(kMax, Math.ceil(MIN_BATCH_MS / Math.max(t1, 0.01))));
    if (t1 > 600) { k = 1; reps = Math.min(reps, 3); }
    let tk = ctx.batch(k);
    if (tk < MIN_BATCH_MS && k < kMax) { k = Math.min(kMax, Math.ceil(k * 1.3 * MIN_BATCH_MS / Math.max(tk, 0.01))); }
    const per = [], over = [];
    for (let r = 0; r < reps; r++) {
      tk = ctx.batch(k); const t2 = ctx.batch(2 * k);
      per.push((t2 - tk) / k); over.push(tk - k * (t2 - tk) / k);
      await sleep(0);
    }
    let gpu = null;
    if (ctx.gpuTimer) { const g = []; for (let r = 0; r < Math.min(reps, 5); r++) g.push(await ctx.gpuTimer(k)); gpu = med(g.filter(Number.isFinite)); }
    return { per, k, overheadMs: med(over), gpu, t1 };
  }

  function setJson(t) { $("benchjson").value = t; $("benchjson").textContent = t; }
  function render() {
    const rows = results.rows;
    const f = (x, d = 2) => Number.isFinite(x) ? x.toFixed(d) : "-";
    let h = "<table><tr><th>data</th><th>view</th><th>target</th><th>covered</th><th>ms/frame<br>median</th><th>min</th><th>max</th><th>ms per<br>covered MP</th><th>covered MP<br>in 13.9 ms</th><th>GPU timer<br>ms (if any)</th><th>K</th></tr>";
    for (const r of rows) h += `<tr><td>${r.data}</td><td>${r.view}</td><td>${r.target}</td><td>${f(100 * r.covered, 1)}%</td><td><b>${f(r.msMedian)}</b></td><td>${f(r.msMin)}</td><td>${f(r.msMax)}</td><td><b>${f(r.msPerCoveredMP, 1)}</b></td><td>${f(13.9 / r.msPerCoveredMP, 2)}</td><td>${f(r.gpuTimerMs)}</td><td>${r.k}</td></tr>`;
    $("benchtable").innerHTML = h + "</table>";
    setJson(JSON.stringify(results, null, 1));
  }

  async function runBench() {
    if (running) return; running = true; const gl = App.gl;
    $("btnBench").disabled = $("btnThrottle").disabled = true; App.selectCloud(0); App.busy = true;   // no flat redraws: they change the program
    const n = parseInt($("selRes").value, 10), reps = parseInt($("selReps").value, 10);
    const datasets = $("chkBoth").checked ? ["12p5", "25"] : [App.opts.data];
    const names = $("chkInside").checked ? ["standing", "lean", "side", "inside"] : ["standing", "lean", "side"];
    results.meta = { gpu: App.gpuString(gl), userAgent: navigator.userAgent, target: `${n}x${n}`, fovDeg: FOV_DEG, reps, warmupPasses: 30,
      method: "chained passes + 1x1 readPixels, K vs 2K batches (>= 50 ms), empty-pass baseline subtracted",
      timerQueryAvailable: !!gl.getExtension("EXT_disjoint_timer_query_webgl2"), date: new Date().toISOString(),
      note: "ms/frame is the cost of one marcher pass on the fixed target; ms per covered MP divides by the share of pixels whose ray meets the box." };
    results.rows = [];
    try {
      const orig = App.opts.data;
      for (const ds of datasets) {
        if (App.marcher.field.label !== ds) await App.loadData(ds);
        for (const name of names) {
          App.progress(`Benchmark: ${ds} m data, ${name}, ${n}x${n}...`);
          await sleep(30);
          const preset = App.PRESETS[name], eye = benchEye(preset, n), cov = coveredFraction(eye);
          const ce = context(n, App.marcher.field && eye, true);
          const base = await measure(ce, 5, 1024, 5); ce.free();
          const cc = context(n, eye, false);
          const real = await measure(cc, reps, 256, 30); cc.free();
          const net = real.per.map(x => x - med(base.per));
          const mp = cov * n * n / 1e6;
          results.rows.push({ data: ds === "25" ? "25 m" : "12.5 m", view: preset.label, target: `${n}x${n}`, covered: cov,
            msMedian: med(net), msMin: Math.min(...net), msMax: Math.max(...net), msPerCoveredMP: med(net) / mp,
            baselineMs: med(base.per), rawPassMs: med(real.per), gpuTimerMs: real.gpu, k: real.k, overheadMs: real.overheadMs });
          render();
        }
      }
      if (datasets[datasets.length - 1] !== orig) await App.loadData(orig);
      App.progress("Benchmark done.");
    } catch (e) { App.fail(e); }
    $("btnBench").disabled = $("btnThrottle").disabled = false; running = false; App.busy = false; App.dirty = true;
  }

  // 60 s of the standing view back to back: first 10 s against last 10 s (thermal throttling).
  async function runThrottle() {
    if (running) return; running = true; const gl = App.gl;
    $("btnBench").disabled = $("btnThrottle").disabled = true; App.selectCloud(0); App.busy = true;   // no flat redraws: they change the program
    try {
      const n = parseInt($("selRes").value, 10), eye = benchEye(App.PRESETS.standing, n), secs = parseInt($("selSecs").value, 10);
      const cov = coveredFraction(eye);
      const ce = context(n, eye, true); const base = await measure(ce, 5, 1024, 5); ce.free();
      const cc = context(n, eye, false);
      const cal = await measure(cc, 3, 256, 30);
      const k = Math.max(1, Math.ceil(100 / Math.max(med(cal.per), 0.01))), ovh = cal.overheadMs, b0 = med(base.per);
      const series = []; const t0 = performance.now();
      while (performance.now() - t0 < secs * 1000) {
        const t = cc.batch(k); series.push({ s: (performance.now() - t0) / 1000, ms: (t - ovh) / k - b0 });
        if (series.length % 5 === 0) App.progress(`Throttle test: ${series[series.length - 1].s.toFixed(0)} s of ${secs}, ${series[series.length - 1].ms.toFixed(2)} ms/pass`);
        await sleep(0);
      }
      cc.free();
      const win = Math.min(10, secs / 3);
      const first = series.filter(p => p.s < win).map(p => p.ms), last = series.filter(p => p.s > secs - win).map(p => p.ms);
      results.throttle = { target: `${n}x${n}`, view: "standing 1.4 m", data: App.marcher.field.label, covered: cov, seconds: secs, windowS: win,
        batches: series.length, passesPerBatch: k, firstMedianMs: med(first), lastMedianMs: med(last), ratioLastOverFirst: med(last) / med(first),
        series: series.filter((_, i) => i % Math.ceil(series.length / 60) === 0).map(p => [+p.s.toFixed(1), +p.ms.toFixed(2)]), gpu: App.gpuString(gl) };
      const t = results.throttle;
      $("throttle").textContent = `Throttle test (${secs} s, ${t.target}, standing view): first ${win.toFixed(0)} s median ${t.firstMedianMs.toFixed(2)} ms, last ${win.toFixed(0)} s median ${t.lastMedianMs.toFixed(2)} ms, ratio ${t.ratioLastOverFirst.toFixed(2)} (1.00 = no throttling; above 1.1 = slowing as it warms).`;
      setJson(JSON.stringify(results, null, 1));
      App.progress("Throttle test done.");
    } catch (e) { App.fail(e); }
    $("btnBench").disabled = $("btnThrottle").disabled = false; running = false; App.busy = false; App.dirty = true;
  }

  document.addEventListener("cf-ready", () => {
    $("btnBench").onclick = runBench; $("btnThrottle").onclick = runThrottle;
    $("copybench").onclick = () => { $("benchjson").select(); document.execCommand("copy"); };
    global.__bench = { runBench, runThrottle, results };
    const q = new URLSearchParams(location.search).get("autobench");
    if (q) { $("selRes").value = q; setTimeout(runBench, 200); }
  });
})(window);
