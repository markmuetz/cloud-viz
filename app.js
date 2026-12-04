// Quest walk-around miniature cloud field: scene, flat/orbit/stereo preview, WebXR session, frame statistics.
// The marcher is in marcher.js (reused unchanged for the benchmark in bench.js).
(function (global) {
  "use strict";
  const { Marcher, SCALE } = global.CloudMarcher;
  const Mat = global.Mat;
  const $ = (id) => document.getElementById(id);
  const params = new URLSearchParams(location.search);
  const opts = {
    scale: parseFloat(params.get("scale") || "0.7"),            // cloud buffer scale: 1, 0.7, 0.5, 0.35
    adaptive: params.get("adaptive") === "1",
    data: params.get("data") === "25" ? "25" : "12p5",
    ffr: parseFloat(params.get("ffr") || "1"),                   // fixed foveation 0..1 (XRWebGLLayer.fixedFoveation)
    fps: parseFloat(params.get("fps") || "72"),                  // requested display rate
    xrscale: parseFloat(params.get("xrscale") || "1"),           // framebufferScaleFactor
    stereo: params.get("stereo") === "1",                        // flat page: draw two offset eyes side by side
    view: params.get("view") || "standing",
    shot: params.get("shot") === "1",                            // hide the UI (screenshots)
    dpr: parseFloat(params.get("dpr") || "1"),
  };
  const SCALES = [1.0, 0.7, 0.5, 0.35];
  const TABLE_CENTRE = [0, 0.8, -1.2];     // world (y up, local-floor): the tile centre at sea level, 1.2 m ahead
  const BG = [0.58, 0.65, 0.76];

  const app = { opts, TABLE_CENTRE, SCALES, gl: null, marcher: null, xr: null, dirty: true, scaleIdx: 0 };
  global.App = app;

  // ---- presets ---------------------------------------------------------------------------------------------
  const TC = TABLE_CENTRE;
  app.PRESETS = {
    standing: { label: "Standing 1.4 m", eye: [0, 1.6, TC[2] + 1.4], target: [0, 1.0, TC[2]] },
    lean: { label: "Leaning in 0.5 m", eye: [0, 1.25, TC[2] + 0.64 + 0.5], target: [0, 1.0, TC[2]] },
    side: { label: "Eye level, side-on", eye: [1.4, 1.05, TC[2]], target: [0, 1.05, TC[2]] },
    inside: { label: "Inside the box", eye: [0, 1.1, TC[2]], target: [0, 1.05, TC[2] - 0.7] },
  };

  // ---- eyes ------------------------------------------------------------------------------------------------
  function makeEye(view, proj, vp) {
    const eyeToWorld = Mat.invert(view);
    return { view, proj, invProj: Mat.invert(proj), eyeToWorld, pos: [eyeToWorld[12], eyeToWorld[13], eyeToWorld[14]], vp, w: vp.w, h: vp.h };
  }
  function flatEyes(cam, w, h, stereo) {
    const fovV = 60 * Math.PI / 180, ty = Math.tan(fovV / 2);
    const f = cam.target.map((v, i) => v - cam.eye[i]); const fl = Math.hypot(...f); f.forEach((v, i) => f[i] = v / fl);
    const r = [f[2] * 0 - f[1] * 0 + 0, 0, 0];   // right = f x up(0,1,0) = (-f2, 0, f0), normalised
    r[0] = -f[2]; r[1] = 0; r[2] = f[0]; const rl = Math.hypot(r[0], r[2]) || 1; r[0] /= rl; r[2] /= rl;
    if (!stereo) {
      const view = Mat.lookAt(cam.eye, cam.target, [0, 1, 0]);
      return [makeEye(view, Mat.frustumTan(ty * w / h, ty * w / h, ty, ty, 0.02, 50), { x: 0, y: 0, w, h })];
    }
    const half = Math.floor(w / 2), ipd = 0.064, tx = ty * half / h, sh = 0.12;
    return [-1, 1].map((s, i) => {
      const pos = cam.eye.map((v, k) => v + s * r[k] * ipd / 2);
      const view = Mat.lookAt(pos, pos.map((v, k) => v + f[k]), [0, 1, 0]);
      // Left eye sees more to the left (outer), right eye more to the right: asymmetric frusta, as a headset has.
      const proj = i === 0 ? Mat.frustumTan(tx + sh, tx - sh, ty, ty, 0.02, 50) : Mat.frustumTan(tx - sh, tx + sh, ty, ty, 0.02, 50);
      return makeEye(view, proj, { x: i * half, y: 0, w: half, h });
    });
  }
  app.flatEyes = flatEyes;

  // ---- GL context ---------------------------------------------------------------------------------------------
  function getContext(canvas) {
    const attrs = { antialias: false, alpha: false, depth: true, stencil: false, powerPreference: "high-performance", preserveDrawingBuffer: true };
    let gl = canvas.getContext("webgl2", Object.assign({ xrCompatible: true }, attrs));
    if (!gl) gl = canvas.getContext("webgl2", attrs);
    return gl;
  }
  app.gpuString = (gl) => {
    const e = gl.getExtension("WEBGL_debug_renderer_info");
    return e ? `${gl.getParameter(e.UNMASKED_VENDOR_WEBGL)} / ${gl.getParameter(e.UNMASKED_RENDERER_WEBGL)}` : `${gl.getParameter(gl.VENDOR)} / ${gl.getParameter(gl.RENDERER)} (masked)`;
  };

  // ---- scene -------------------------------------------------------------------------------------------------
  function drawQuad(gl, u, o, U, V, col, kind) {
    gl.uniform3fv(u.uOrigin, o); gl.uniform3fv(u.uU, U); gl.uniform3fv(u.uV, V);
    gl.uniform3fv(u.uColour, col); gl.uniform1i(u.uKind, kind);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
  }
  function drawBox(gl, u, lo, hi, col) {
    const d = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    const X = [d[0], 0, 0], Y = [0, d[1], 0], Z = [0, 0, d[2]];
    const at = (a, b, c) => [lo[0] + a * d[0], lo[1] + b * d[1], lo[2] + c * d[2]];
    drawQuad(gl, u, at(0, 0, 0), X, Y, col, 3); drawQuad(gl, u, at(0, 0, 1), X, Y, col, 3);
    drawQuad(gl, u, at(0, 0, 0), X, Z, col, 3); drawQuad(gl, u, at(0, 1, 0), X, Z, col, 3);
    drawQuad(gl, u, at(0, 0, 0), Y, Z, col, 3); drawQuad(gl, u, at(1, 0, 0), Y, Z, col, 3);
  }
  function renderScene(eyes, fb) {
    const gl = app.gl, m = app.marcher, sp = m.scene, u = sp.u;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.disable(gl.BLEND); gl.disable(gl.SCISSOR_TEST); gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.depthMask(true);
    const ar = !!(app.xr && app.xr.ar);      // passthrough: transparent background, no floor
    if (ar) gl.clearColor(0, 0, 0, 0); else gl.clearColor(BG[0], BG[1], BG[2], 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.useProgram(sp.p);
    m.setFieldUniforms(sp);
    gl.uniform3fv(u.uTableCentre, TC); gl.uniform3fv(u.uFieldCentre, m.field.centre); gl.uniform1f(u.uScale, SCALE);
    gl.bindVertexArray(m.vao);
    const th = 0.8, tw = 0.9, wood = [0.40, 0.15, 0.09], leg = [0.31, 0.11, 0.07];   // mahogany
    for (const e of eyes) {
      gl.viewport(e.vp.x, e.vp.y, e.vp.w, e.vp.h);
      gl.uniformMatrix4fv(u.uVP, false, Mat.mul(e.proj, e.view));
      if (!ar) drawQuad(gl, u, [-10, 0, -10], [20, 0, 0], [0, 0, 20], [0.30, 0.32, 0.36], 1);                  // floor grid
      drawBox(gl, u, [-tw, th - 0.04, TC[2] - tw], [tw, th, TC[2] + tw], wood);                        // table top
      for (const sx of [-1, 1]) for (const sz of [-1, 1]) {                                            // legs
        const cx = sx * (tw - 0.06), cz = TC[2] + sz * (tw - 0.06);
        drawBox(gl, u, [cx - 0.03, 0, cz - 0.03], [cx + 0.03, th - 0.04, cz + 0.03], leg);
      }
      drawQuad(gl, u, [-0.64, th + 0.001, TC[2] + 0.64], [1.28, 0, 0], [0, 0, -1.28], [0.10, 0.32, 0.55], 2);  // sea plate + shadow
      drawBeams(gl, u, e);
    }
  }

  // Cloud pass for all eyes, over the scene already in `fb`. scale < 1: march into a smaller buffer, then composite.
  let low = null;
  function renderClouds(eyes, fb, scale) {
    const gl = app.gl, m = app.marcher;
    gl.disable(gl.DEPTH_TEST); gl.disable(gl.SCISSOR_TEST);
    if (scale >= 0.999) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      m.useCloud();
      for (const e of eyes) {
        gl.viewport(e.vp.x, e.vp.y, e.vp.w, e.vp.h);
        m.setEye(e, TC, e.vp.w); m.drawTriangle();
      }
      gl.disable(gl.BLEND);
      return;
    }
    const sz = eyes.map(e => ({ w: Math.max(1, Math.ceil(e.vp.w * scale)), h: Math.max(1, Math.ceil(e.vp.h * scale)) }));
    const W = sz.reduce((a, s) => a + s.w, 0), H = Math.max(...sz.map(s => s.h));
    if (!low || low.w !== W || low.h !== H) {
      if (low) { gl.deleteTexture(low.tex); gl.deleteFramebuffer(low.fbo); }
      const tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, W, H, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      const fbo = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      low = { tex, fbo, w: W, h: H };
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, low.fbo);
    gl.disable(gl.BLEND);
    gl.viewport(0, 0, W, H); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
    m.useCloud();
    let x = 0;
    eyes.forEach((e, i) => {
      gl.viewport(x, 0, sz[i].w, sz[i].h);
      m.setEye(Object.assign({}, e, { h: sz[i].h }), TC, sz[i].w); m.drawTriangle();
      x += sz[i].w;
    });
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(m.blit.p);
    gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, low.tex); gl.uniform1i(m.blit.u.uSrc, 4);
    x = 0;
    eyes.forEach((e, i) => {
      gl.viewport(e.vp.x, e.vp.y, e.vp.w, e.vp.h);
      gl.uniform4f(m.blit.u.uRect, x / W, 0, sz[i].w / W, sz[i].h / H);
      m.drawTriangle();
      x += sz[i].w;
    });
    gl.disable(gl.BLEND);
  }
  // ---- selection ------------------------------------------------------------------------------------------------
  let card = null;
  function selectCloud(id) {
    const m = app.marcher; m.sel = id; app.dirty = true;
    const c = id && m.clouds.get(id);
    $("selinfo").textContent = $("fsinfo").textContent = c ? cardLines(c).join("  |  ") : "";
    if (!c) { if (card) { app.gl.deleteTexture(card.tex); card = null; } return; }
    const gl = app.gl, cv = document.createElement("canvas"); cv.width = 512; cv.height = 224;
    const g = cv.getContext("2d");
    g.fillStyle = "rgba(16,20,28,0.88)"; g.fillRect(0, 0, 512, 224); g.fillStyle = "#FF3D9A"; g.fillRect(0, 0, 10, 224);
    cardLines(c).forEach((t, i) => { g.fillStyle = "#fff"; g.font = (i ? "34px" : "bold 40px") + " system-ui, sans-serif"; g.fillText(t, 30, 52 + i * 50); });
    if (card) gl.deleteTexture(card.tex);
    const tex = gl.createTexture(); gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, cv);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const S = m.field.size, cor = m.field.corner, mod = (v, a) => cor[a] + (((v - cor[a]) % S[a]) + S[a]) % S[a];   // clouds crossing the edge: wrap
    const at = m.fieldToWorld([mod(c.centre_m[0], 0), mod(c.centre_m[1], 1), c.bbox_max_m[2]], TC);
    card = { tex, at: [at[0], at[1] + 0.02, at[2]], w: 0.24, h: 0.105 };
  }
  app.selectCloud = selectCloud;
  function cardLines(c) {
    return [`Cloud ${c.id}`, `Base ${c.bbox_min_m[2].toFixed(0)} m, top ${c.bbox_max_m[2].toFixed(0)} m`,
      `Volume ${c.volume_km3 >= 0.01 ? c.volume_km3.toFixed(2) : c.volume_km3.toFixed(4)} km\u00b3`, `Peak liquid water ${c.qmax_gkg.toFixed(2)} g/kg`];
  }
  function renderCard(eyes, fb) {
    if (!card) return;
    const gl = app.gl, m = app.marcher, u = m.card.u, e0 = eyes[0];
    const dx = e0.pos[0] - card.at[0], dz = e0.pos[2] - card.at[2], l = Math.hypot(dx, dz) || 1;   // turned about the vertical to the viewer
    const R = [dz / l, 0, -dx / l];
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(m.card.p); gl.bindVertexArray(m.vao);
    gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, card.tex); gl.uniform1i(u.uTex, 4);
    gl.uniform3fv(u.uOrigin, card.at.map((v, i) => v - R[i] * card.w / 2)); gl.uniform3fv(u.uU, R.map(v => v * card.w)); gl.uniform3fv(u.uV, [0, card.h, 0]);
    for (const e of eyes) { gl.viewport(e.vp.x, e.vp.y, e.vp.w, e.vp.h); gl.uniformMatrix4fv(u.uVP, false, Mat.mul(e.proj, e.view)); gl.drawArrays(gl.TRIANGLES, 0, 6); }
    gl.disable(gl.BLEND);
  }
  // VR pointing beams: [{o, d}], drawn as thin quads into the scene (with depth).
  let beams = [];
  function drawBeams(gl, u, e) {
    for (const b of beams) {
      const n = [b.d[1] * (e.pos[2] - b.o[2]) - b.d[2] * (e.pos[1] - b.o[1]), b.d[2] * (e.pos[0] - b.o[0]) - b.d[0] * (e.pos[2] - b.o[2]), b.d[0] * (e.pos[1] - b.o[1]) - b.d[1] * (e.pos[0] - b.o[0])];
      const l = Math.hypot(...n) || 1, w = 0.003;
      drawQuad(gl, u, b.o.map((v, i) => v - n[i] / l * w / 2), b.d.map(v => v * 1.5), n.map(v => v / l * w), [0.95, 0.95, 0.95], 0);
    }
  }
  function pickNdc(e, x, y) {
    const ip = e.invProj, q = [0, 1, 2, 3].map(r => ip[r] * x + ip[4 + r] * y - ip[8 + r] + ip[12 + r]), v = q.map(c => c / q[3]), m = e.eyeToWorld;
    return app.marcher.pick(e.pos, [0, 1, 2].map(r => m[r] * v[0] + m[4 + r] * v[1] + m[8 + r] * v[2]), TC);
  }
  function tap(ev) {
    const c = app.canvas, r = c.getBoundingClientRect(), es = flatEyes(cam, c.width, c.height, opts.stereo);
    const px = (ev.clientX - r.left) / r.width * c.width, py = (1 - (ev.clientY - r.top) / r.height) * c.height;
    const e = es.find(k => px >= k.vp.x && px < k.vp.x + k.vp.w) || es[0];
    selectCloud(pickNdc(e, 2 * (px - e.vp.x) / e.vp.w - 1, 2 * (py - e.vp.y) / e.vp.h - 1));
  }
  app.pickNdc = pickNdc;

  app.renderFrame = function (eyes, fb, scale) { renderScene(eyes, fb); renderClouds(eyes, fb, scale); renderCard(eyes, fb); };

  // ---- flat page: orbit camera -----------------------------------------------------------------------------------
  const cam = { eye: [0, 1.6, 0.2], target: [0, 1.0, -1.2] };
  function setPreset(name) {
    const p = app.PRESETS[name]; if (!p) return;
    cam.eye = p.eye.slice(); cam.target = p.target.slice(); opts.view = name; app.dirty = true;
    document.querySelectorAll("[data-view]").forEach(b => b.classList.toggle("on", b.dataset.view === name));
  }
  function sizeCanvas() {
    const c = app.canvas, r = c.getBoundingClientRect();
    let w = Math.round(r.width * opts.dpr), h = Math.round(r.height * opts.dpr);
    const cap = 1.5e6; if (w * h > cap) { const k = Math.sqrt(cap / (w * h)); w = Math.round(w * k); h = Math.round(h * k); }
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  }
  function drawFlat() {
    if (app.xr || !app.marcher.field) return;
    sizeCanvas();
    const c = app.canvas;
    app.renderFrame(flatEyes(cam, c.width, c.height, opts.stereo), null, opts.scale);
    app.dirty = false;
  }
  app.drawFlat = drawFlat;
  function flatLoop() { if (app.dirty && !app.busy) { try { drawFlat(); } catch (e) { fail(e); return; } } requestAnimationFrame(flatLoop); }
  // Full screen: the Fullscreen API where there is one (desktop, iPad Safari); otherwise (iPhone) the stage just fills the
  // window. Added to the home screen (manifest.json), the page opens without the browser's bars anyway.
  function setupFullscreen() {
    const stage = $("stage"), btn = $("btnFS");
    const req = stage.requestFullscreen || stage.webkitRequestFullscreen;
    const fsEl = () => document.fullscreenElement || document.webkitFullscreenElement;
    const exit = () => (document.exitFullscreen || document.webkitExitFullscreen).call(document);
    const set = (on) => { stage.classList.toggle("fs", on); btn.innerHTML = on ? "&#x2715; Exit full screen" : "&#x26F6; Full screen"; app.dirty = true; };
    btn.onclick = () => {
      if (fsEl()) return exit();
      if (stage.classList.contains("fs")) return set(false);           // pseudo full screen (no API)
      if (req) { const r = req.call(stage); if (r && r.catch) r.catch(() => set(true)); } else set(true);
    };
    for (const ev of ["fullscreenchange", "webkitfullscreenchange"]) document.addEventListener(ev, () => set(!!fsEl()));
  }
  function setupMouse() {
    const c = app.canvas; let drag = null; const pts = new Map(); let pinch = null;
    const zoom = (k) => { cam.eye = cam.eye.map((v, i) => cam.target[i] + (v - cam.target[i]) * k); app.dirty = true; };
    const spread = () => { const [a, b] = [...pts.values()]; return Math.hypot(a.x - b.x, a.y - b.y); };
    c.addEventListener("pointerdown", e => {
      pts.set(e.pointerId, { x: e.clientX, y: e.clientY }); try { c.setPointerCapture(e.pointerId); } catch (_) { /* not a live pointer */ }
      if (pts.size === 2) { drag = null; pinch = spread(); }          // two fingers: pinch to zoom, no orbit, no tap
      else if (pts.size === 1) drag = { x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY };
    });
    const up = (e, isTap) => {
      if (isTap && drag && pts.size === 1 && Math.hypot(e.clientX - drag.x0, e.clientY - drag.y0) < 8) tap(e);
      pts.delete(e.pointerId); drag = null; if (pts.size < 2) pinch = null;
    };
    c.addEventListener("pointerup", e => up(e, true));
    c.addEventListener("pointercancel", e => up(e, false));
    c.addEventListener("pointermove", e => {
      if (pts.has(e.pointerId)) pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (pinch && pts.size === 2) { const d = spread(); if (d > 0) zoom(Math.min(1.5, Math.max(0.67, pinch / d))); pinch = d; return; }
      if (!drag) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY;
      const d = cam.eye.map((v, i) => v - cam.target[i]); const r = Math.hypot(...d);
      let az = Math.atan2(d[0], d[2]) - dx * 0.006, el = Math.asin(d[1] / r) + dy * 0.006;
      el = Math.max(-1.4, Math.min(1.4, el));
      cam.eye = [cam.target[0] + r * Math.cos(el) * Math.sin(az), cam.target[1] + r * Math.sin(el), cam.target[2] + r * Math.cos(el) * Math.cos(az)];
      app.dirty = true;
    });
    c.addEventListener("wheel", e => {
      e.preventDefault();
      zoom(Math.exp(e.deltaY * 0.001));
    }, { passive: false });
  }

  // ---- frame statistics ------------------------------------------------------------------------------------------
  const median = (a) => { const s = a.slice().sort((x, y) => x - y); return s.length ? (s.length % 2 ? s[(s.length - 1) / 2] : 0.5 * (s[s.length / 2 - 1] + s[s.length / 2])) : NaN; };
  app.median = median;
  const BUDGET_MS = 13.9, OVER = 1.5 * BUDGET_MS;   // 72 Hz budget; "over" = 1.5 x
  class FrameStats {
    constructor() { this.dts = []; this.byScale = {}; this.last = null; this.changes = []; }
    add(t, scale) {
      if (this.last !== null) { const dt = t - this.last; this.dts.push(dt); (this.byScale[scale] = this.byScale[scale] || []).push(dt); }
      this.last = t;
    }
    summary(extra) {
      const d = this.dts.slice(Math.min(30, Math.floor(this.dts.length / 4)));  // drop the first frames
      const s = d.slice().sort((a, b) => a - b);
      const q = (p) => s.length ? s[Math.min(s.length - 1, Math.floor(p * s.length))] : NaN;
      return Object.assign({
        frames: this.dts.length, medianMs: median(d), p95Ms: q(0.95), p99Ms: q(0.99), maxMs: s.length ? s[s.length - 1] : NaN,
        shareOver1p5xBudget: d.length ? d.filter(x => x > OVER).length / d.length : NaN, budgetMs: BUDGET_MS, overMs: OVER,
        framesPerScale: Object.fromEntries(Object.entries(this.byScale).map(([k, v]) => [k, v.length])),
        scaleChanges: this.changes,
      }, extra);
    }
  }

  // ---- adaptive cloud scale -------------------------------------------------------------------------------------
  function adapt(stats, rate) {
    if (!opts.adaptive) return;
    const n = stats.dts.length;
    if (n < 40 || n - (adapt.lastChange || 0) < 45) return;
    const m = median(stats.dts.slice(-30)), target = 1000 / rate;
    if (m > target * 1.2 && app.scaleIdx < SCALES.length - 1) { app.scaleIdx++; adapt.lastChange = n; adapt.lastDown = n; stats.changes.push({ frame: n, scale: SCALES[app.scaleIdx], medianMs: m }); }
    else if (m < target * 0.75 && app.scaleIdx > 0 && n - (adapt.lastDown || -999) > 400) { app.scaleIdx--; adapt.lastChange = n; stats.changes.push({ frame: n, scale: SCALES[app.scaleIdx], medianMs: m }); }
  }

  // Diagnostics for a headset without a console: with ?log=1, GET /log?... to the page's own server (its log shows them as 404s).
  function report(what, data) {
    if (params.get("log") !== "1") return;
    fetch("log?" + encodeURIComponent(what + " " + JSON.stringify(data))).catch(() => {});
  }

  // ---- WebXR ------------------------------------------------------------------------------------------------
  async function enterXR(ar) {
    if (!navigator.xr) return fail(new Error("navigator.xr is missing: WebXR needs a secure context (https or http://localhost) and a headset browser. See the README (adb reverse)."));
    const gl = app.gl;
    let session;
    try {
      session = await navigator.xr.requestSession(ar ? "immersive-ar" : "immersive-vr", { requiredFeatures: ["local-floor"] });
      $("armsg").textContent = `Session: ${ar ? "AR" : "VR"}, blend mode ${session.environmentBlendMode}.`;
      report("session", { ar, blend: session.environmentBlendMode, vis: session.visibilityState, xrCompatible: gl.getContextAttributes().xrCompatible });
      if (gl.makeXRCompatible && !gl.getContextAttributes().xrCompatible) await gl.makeXRCompatible();
      const layer = new XRWebGLLayer(session, gl, { antialias: false, depth: true, alpha: ar, framebufferScaleFactor: opts.xrscale });
      if ("fixedFoveation" in layer) layer.fixedFoveation = opts.ffr;
      session.updateRenderState({ baseLayer: layer });
      report("layer", { fb: [layer.framebufferWidth, layer.framebufferHeight] });
      const floor = await session.requestReferenceSpace("local-floor");
      report("floor", {});
      // Put the scene in front of the viewer: an offset space whose origin is under the head, facing the way they look.
      // Set at the first pose, and again when the grip is squeezed.
      let ref = null, frames = 0;
      const recentre = (pose) => {
        const m = pose.transform.matrix, yaw = Math.atan2(m[8], m[10]);   // the head's -z, levelled
        ref = floor.getOffsetReferenceSpace(new XRRigidTransform({ x: m[12], y: 0, z: m[14] }, { x: 0, y: Math.sin(yaw / 2), z: 0, w: Math.cos(yaw / 2) }));
        report("recentre", { head: [m[12], m[13], m[14]], yaw });
      };
      let again = false;
      session.addEventListener("squeeze", () => { again = true; });
      const info = { requestedFps: opts.fps, fixedFoveation: "fixedFoveation" in layer ? layer.fixedFoveation : "unsupported",
        framebuffer: `${layer.framebufferWidth}x${layer.framebufferHeight}`, xrscale: opts.xrscale,
        supportedFrameRates: session.supportedFrameRates ? Array.from(session.supportedFrameRates) : "API not present" };
      if (session.updateTargetFrameRate && session.supportedFrameRates) {
        const rates = Array.from(session.supportedFrameRates);
        const best = rates.reduce((a, b) => Math.abs(b - opts.fps) < Math.abs(a - opts.fps) ? b : a, rates[0]);
        // Not awaited: on the headset the promise may not settle until frames are drawn.
        info.requestedFps = best; session.updateTargetFrameRate(best).catch(e => { info.frameRateError = String(e); });
      }
      const stats = new FrameStats();
      app.scaleIdx = Math.max(0, SCALES.indexOf(opts.scale)); if (app.scaleIdx < 0) app.scaleIdx = 1;
      adapt.lastChange = 0; adapt.lastDown = -999;
      app.xr = { session, stats, info, ar };
      let err = null;
      let called = 0;
      const onFrame = (t, frame) => {
        if (app.xr?.session !== session) return;
        session.requestAnimationFrame(onFrame);
        if (++called === 1 || called === 120) report("called", { called, drawn: frames, vis: session.visibilityState });
        try {
          if (!ref || again) { const p0 = frame.getViewerPose(floor); if (!p0) return; recentre(p0); again = false; }
          const pose = frame.getViewerPose(ref); if (!pose) return;
          const lay = session.renderState.baseLayer;
          const eyes = pose.views.map(v => { const vp = lay.getViewport(v); return makeEye(v.transform.inverse.matrix, v.projectionMatrix, { x: vp.x, y: vp.y, w: vp.width, h: vp.height }); });
          beams = [];
          for (const s of session.inputSources) {
            if (s.targetRayMode !== "tracked-pointer") continue;
            const p = frame.getPose(s.targetRaySpace, ref); if (!p) continue;
            const k = p.transform.matrix; beams.push({ o: [k[12], k[13], k[14]], d: [-k[8], -k[9], -k[10]] });
          }
          const scale = opts.adaptive ? SCALES[app.scaleIdx] : opts.scale;
          app.renderFrame(eyes, lay.framebuffer, scale);
          if (++frames === 2 || frames % 300 === 0) report("frame", { n: frames, eyes: eyes.map(e => ({ pos: e.pos, fwd: [-e.eyeToWorld[8], -e.eyeToWorld[9], -e.eyeToWorld[10]], vp: e.vp, p: [e.proj[0], e.proj[5], e.proj[8], e.proj[9]] })),
            scale, gl: gl.getError(), fb: gl.checkFramebufferStatus(gl.FRAMEBUFFER), vis: session.visibilityState });
          stats.add(t, scale);
          adapt(stats, session.frameRate || opts.fps);
        } catch (e) { err = e; session.end(); }
      };
      session.addEventListener("select", (ev) => {
        if (!ref) return;
        const p = ev.frame.getPose(ev.inputSource.targetRaySpace, ref); if (!p) return;
        const k = p.transform.matrix;
        selectCloud(app.marcher.pick([k[12], k[13], k[14]], [-k[8], -k[9], -k[10]], TC));
      });
      session.addEventListener("end", () => {
        beams = [];
        const rate = session.frameRate;
        app.xr = null; app.dirty = true;
        const sum = stats.summary(Object.assign({ reportedFrameRate: rate === undefined ? "API not present" : rate, data: opts.data, scaleParam: opts.scale, adaptive: opts.adaptive, gpu: app.gpuString(gl), userAgent: navigator.userAgent }, info));
        showStats(sum);
        report("end", sum);
        if (err) fail(err);
      });
      session.requestAnimationFrame(onFrame);
      $("status").textContent = ar ? "In AR." : "In VR.";
    } catch (e) { app.xr = null; if (session) try { session.end(); } catch (_) {} fail(e); }
  }
  // Enter VR / AR buttons: only with support and with the data loaded.
  function xrButtons() {
    const ready = !!document.body.dataset.ready && !!app.marcher.field;
    $("btnVR").disabled = !(app.vrOk && ready); $("btnAR").disabled = !(app.arOk && ready);
  }
  function showStats(sum) {
    const el = $("vrstats"); el.hidden = false;
    $("vrjson").value = JSON.stringify(sum, null, 1);
    $("vrsummary").textContent = `${sum.frames} frames. Median ${sum.medianMs.toFixed(2)} ms, 95th percentile ${sum.p95Ms.toFixed(2)} ms, ` +
      `${(100 * sum.shareOver1p5xBudget).toFixed(1)}% of frames over ${sum.overMs.toFixed(1)} ms (1.5 x ${sum.budgetMs} ms). ` +
      `Display rate reported: ${sum.reportedFrameRate}. Foveation: ${sum.fixedFoveation}. Frames per cloud scale: ${JSON.stringify(sum.framesPerScale)}.`;
    $("status").textContent = "Left VR. Statistics below.";
  }

  function fail(e) {
    console.error(e);
    report("ERROR", String(e && e.message || e).slice(0, 600));
    const box = $("errors"); box.hidden = false;
    box.textContent += (box.textContent ? "\n\n" : "") + (e && e.message ? e.message : String(e));
    document.title = "ERROR " + (e && e.message ? e.message.split("\n")[0] : e);
  }
  app.fail = fail;
  app.progress = (t) => { $("status").textContent = t; };

  // ---- start-up ---------------------------------------------------------------------------------------------------
  app.loadData = async function (label) {
    opts.data = label;
    $("btnVR").disabled = $("btnAR").disabled = true;   // the field is replaced while loading: no VR until it is back
    const root = app.fieldJson || (app.fieldJson = await (async () => {
      const r = await fetch("data/field.json");
      if (!r.ok) throw new Error("data/field.json not found (HTTP " + r.status + "). Are the data files missing?.");
      return r.json();
    })());
    if (!app.marcher.labels) await app.marcher.loadLabels(root, "data/");
    await app.marcher.loadField(label, root, "data/", app.progress);
    app.dirty = true;
    xrButtons();
    app.progress(`Data loaded: ${label === "25" ? "25 m" : "12.5 m"} (${app.marcher.field.shape.join(" x ")}).`);
  };

  async function main() {
    if (opts.shot) document.body.classList.add("shot");
    const canvas = app.canvas = $("canvas");
    canvas.addEventListener("webglcontextlost", (e) => { e.preventDefault(); fail(new Error("WebGL context lost (GPU reset or out of memory). Reload the page.")); });
    const gl = app.gl = getContext(canvas);
    if (!gl) return fail(new Error("WebGL2 is not available in this browser."));
    $("gpu").textContent = app.gpuString(gl);
    $("caps").textContent = `MAX_3D_TEXTURE_SIZE ${gl.getParameter(gl.MAX_3D_TEXTURE_SIZE)}, MAX_TEXTURE_SIZE ${gl.getParameter(gl.MAX_TEXTURE_SIZE)}, ` +
      `timer query ${gl.getExtension("EXT_disjoint_timer_query_webgl2") ? "available" : "not available"}`;
    try { app.marcher = new Marcher(gl); } catch (e) { return fail(e); }
    // WebXR support message.
    if (!navigator.xr) {
      $("xrmsg").textContent = "WebXR unavailable: navigator.xr is missing. It needs https or localhost (on the headset: adb reverse, see README).";
      $("btnVR").disabled = true;
    } else {
      const arMsg = (t) => { $("armsg").textContent = t; report("ar", t); };
      navigator.xr.isSessionSupported("immersive-ar").then(ok => { app.arOk = ok; arMsg(ok ? "AR (passthrough) supported." : "AR (passthrough) is not supported by this browser."); xrButtons(); })
        .catch(e => arMsg("AR check failed: " + e));
      navigator.xr.isSessionSupported("immersive-vr").then(ok => {
        $("xrmsg").textContent = ok ? "WebXR immersive-vr supported." : "WebXR is present but immersive-vr is not supported here.";
        app.vrOk = ok; xrButtons();
      }).catch(e => { $("xrmsg").textContent = "WebXR check failed: " + e; $("btnVR").disabled = true; });
    }
    $("btnVR").onclick = () => enterXR(false); $("btnAR").onclick = () => enterXR(true);
    document.querySelectorAll("[data-view]").forEach(b => b.onclick = () => setPreset(b.dataset.view));
    $("selScale").value = String(SCALES.includes(opts.scale) ? opts.scale : 0.7);
    $("selScale").onchange = () => { opts.scale = parseFloat($("selScale").value); app.dirty = true; };
    $("chkAdaptive").checked = opts.adaptive; $("chkAdaptive").onchange = () => { opts.adaptive = $("chkAdaptive").checked; };
    $("selData").value = opts.data;
    $("selData").onchange = () => { $("selData").disabled = true; app.loadData($("selData").value).catch(fail).finally(() => { $("selData").disabled = false; }); };
    $("copyvr").onclick = () => { $("vrjson").select(); document.execCommand("copy"); };
    setupFullscreen();
    setupMouse(); setPreset(opts.view in app.PRESETS ? opts.view : "standing");
    window.addEventListener("resize", () => app.dirty = true);
    try { await app.loadData(opts.data); } catch (e) { return fail(e); }
    if (params.get("sel")) selectCloud(parseInt(params.get("sel"), 10));   // for checks
    document.dispatchEvent(new Event("cf-ready"));
    flatLoop();
    document.body.dataset.ready = "1";
    xrButtons();   // not before the data are loaded
  }
  global.addEventListener("DOMContentLoaded", () => main().catch(fail));
  global.addEventListener("error", (e) => { if (app.fail) fail(e.error || new Error(e.message)); });
})(window);
