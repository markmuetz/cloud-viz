// Cloud ray marcher and scene shaders (WebGL2 / GLSL ES 3.00). A simplified port of a desktop cloud ray marcher
// (smooth mode, static field, precomputed sun column, distance-field skip). Field metres throughout.
//
// The marcher is one GLSL function, cf_march(O, D, tEnd, jitter): ray origin and unit direction (field metres) in,
// (radiance, transmittance) out. It knows nothing about cameras. The cloud program builds D per pixel from the eye's own
// projection and view matrices, so each XR eye (asymmetric frustum) uses it unchanged.
//
// Data (generate_synthetic.py): qcl and sun are R8 3D textures (8-bit sqrt-encoded, x = max (v/255)^2, trilinear + mips);
// dist is R8UI, one texel per 4^3 voxels (voxels a ray may advance from the block without touching cloud), texelFetch.
(function (global) {
  "use strict";

  const SCALE = 5000;  // 1:5000: the 6.4 km tile is 1.28 m across, the 2.4 km window 0.48 m high

  const VERT = `#version 300 es
out vec2 vNdc;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));  // one full-screen triangle
  vNdc = p * 2.0 - 1.0;
  gl_Position = vec4(vNdc, 0.0, 1.0);
}`;

  const MARCH = `
precision highp float;
precision highp int;
precision highp sampler3D;
precision highp usampler3D;
precision highp sampler2D;

uniform sampler3D uQcl;     // 8-bit sqrt-encoded liquid water (g/kg), R8, trilinear + mips
uniform sampler3D uSun;     // 8-bit sqrt-encoded column integral of qcl towards the sun (g/kg m)
uniform usampler3D uDist;   // empty-space distance (voxels) per block
uniform vec3 uCorner;       // field corner (m)
uniform vec3 uSize;         // field size (m)
uniform float uVoxel;       // voxel size (m)
uniform vec3 uDistN;        // dist texture size
uniform float uQclMax, uSunMax;
uniform float uExt;         // extinction per m per g/kg
uniform float uPixAngle;    // radians per pixel (step size and mip)
uniform float uMaxDist;     // m
uniform vec3 uSunDir;       // towards the sun (field axes)
uniform vec3 uSunL, uSkyL;
uniform usampler3D uLab;    // cloud id per 25 m voxel (0 = clear air)
uniform uint uSel;          // selected cloud, 0 = none
const vec3 TAG = vec3(1.0, 0.24, 0.60);   // #FF3D9A, the selected cloud (docs/ui_visual_language.md)

bool cf_isSel(vec3 P) {
  ivec3 n = textureSize(uLab, 0);
  return texelFetch(uLab, clamp(ivec3(floor((P - uCorner) / uSize * vec3(n))), ivec3(0), n - 1), 0).r == uSel;
}

const float SOFTNESS = 0.001;        // g/kg: density fades in over [0, SOFTNESS]
const float FINE_STEP = 1.0;         // voxels
const float COARSE_GROW = 0.008, COARSE_MIN = 2.0;
const float TRANS_CUT = 0.003;
const float PI = 3.14159265;
const int MAX_STEPS = 512;

float cf_qcl(vec3 P, float lod) {
  vec3 uvw = (P - uCorner) / uSize;
  if (uvw.z <= 0.0 || uvw.z >= 1.0) return 0.0;
  float v = textureLod(uQcl, uvw, lod).r;
  return uQclMax * v * v;
}

float cf_sunColumn(vec3 P, float lod) {
  vec3 uvw = (P - uCorner) / uSize;
  float v = textureLod(uSun, uvw, lod).r;
  return uSunMax * v * v;
}

float cf_sigma(vec3 P, float lod) {
  float q = cf_qcl(P, lod);
  return uExt * q * clamp(q / SOFTNESS, 0.0, 1.0);
}

float cf_skip(vec3 P) {
  vec3 cell = (P - uCorner) / uSize * uDistN;
  if (cell.z < 0.0 || cell.z >= uDistN.z) return 0.0;
  ivec3 n = ivec3(uDistN);
  ivec3 i = clamp(ivec3(floor(cell)), ivec3(0), n - 1);
  return float(texelFetch(uDist, i, 0).r) * uVoxel;
}

float cf_hg(float c, float g) {
  float g2 = g * g;
  return (1.0 - g2) / (4.0 * PI * pow(1.0 + g2 - 2.0 * g * c, 1.5));
}
// Dual-lobe HG (Unreal uses a Mie fit for 10 um droplets): forward 0.8, back -0.3, weight 0.7.
float cf_phase(float c, float k) { return mix(cf_hg(c, -0.3 * k), cf_hg(c, 0.8 * k), 0.7); }

// Ray vs the field's box (finite in x, y and z): (tEnter, tExit). tEnter = 0 when O is inside.
vec2 cf_bounds(vec3 O, vec3 D) {
  vec3 lo = uCorner, hi = uCorner + uSize;
  vec3 inv = 1.0 / mix(vec3(1e-8), D, greaterThan(abs(D), vec3(1e-8)));
  vec3 a = (lo - O) * inv, b = (hi - O) * inv;
  vec3 tmin = min(a, b), tmax = max(a, b);
  return vec2(max(max(tmin.x, tmin.y), max(tmin.z, 0.0)), min(min(tmax.x, tmax.y), tmax.z));
}

// March from O along D (unit) up to tEnd; returns (in-scattered radiance, transmittance).
vec4 cf_march(vec3 O, vec3 D, float tEnd, float jitter) {
  vec2 tb = cf_bounds(O, D);
  float T0 = tb.x, T1 = min(tb.y, min(tEnd, uMaxDist));
  if (T1 <= T0) return vec4(0.0, 0.0, 0.0, 1.0);
  float cosT = dot(D, uSunDir);
  vec3 ph = vec3(cf_phase(cosT, 1.0), cf_phase(cosT, 0.5), cf_phase(cosT, 0.25));  // three octaves (a = b = c = 0.5)
  vec3 L = vec3(0.0);
  float trans = 1.0;
  bool fine = false;
  int emptyRun = 0;
  float lastStep = 0.0;
  float T = T0 + jitter * max(FINE_STEP * uVoxel, 0.5 * T0 * uPixAngle);
  for (int steps = 0; steps < MAX_STEPS; ++steps) {
    if (T >= T1) break;
    float lod = log2(max(1.0, T * uPixAngle / uVoxel));
    lod = floor(lod + fract(jitter + 0.618034 * float(steps)));   // dithered integer mip: one mip per fetch
    float dtFine = max(FINE_STEP * uVoxel, 0.5 * T * uPixAngle);
    float dtCoarse = max(max(COARSE_MIN * uVoxel, T * COARSE_GROW), dtFine);
    vec3 P = O + D * T;
    if (!fine) {
      float safe = cf_skip(P) - uVoxel * (exp2(ceil(lod)) - 1.0);   // distance field, less the mip's blur
      if (safe > dtCoarse) { T += safe; lastStep = 0.0; continue; }
    }
    float sigma = cf_sigma(P, lod);
    if (sigma > 1e-6) {
      if (!fine) {
        fine = true; emptyRun = 0;
        if (lastStep > dtFine) { T -= lastStep - dtFine; lastStep = 0.0; continue; }  // back up, resolve the surface
      }
      emptyRun = 0;
      float tau = uExt * cf_sunColumn(P, lod);
      float hf = clamp((P.z - uCorner.z) / uSize.z, 0.0, 1.0);
      float sc = ph.x * exp(-tau) + 0.5 * ph.y * exp(-0.5 * tau) + 0.25 * ph.z * exp(-0.25 * tau);
      vec3 Ls = uSunL * sc + uSkyL * mix(0.4, 1.0, hf);
      if (uSel != 0u && cf_isSel(P)) Ls = mix(Ls, Ls * TAG + 0.25 * TAG, 0.7);
      float st = exp(-sigma * dtFine);
      L += trans * Ls * (1.0 - st);
      trans *= st;
      if (trans < TRANS_CUT) { trans = 0.0; break; }
    } else if (fine && ++emptyRun >= 4) {
      fine = false;
    }
    lastStep = fine ? dtFine : dtCoarse;
    T += lastStep;
  }
  return vec4(L, trans);
}
`;

  // Cloud pass: one pixel = one ray from this eye. Output premultiplied (rgb, 1 - transmittance).
  // uDep > 0 (benchmark): also reads the previous pass's pixel, so consecutive passes depend on each other.
  const FRAG_CLOUD = `#version 300 es
${MARCH}
uniform vec3 uEye;          // eye position, field metres
uniform mat4 uInvProj;      // clip -> eye
uniform mat3 uDirMat;       // eye-space direction -> field direction
uniform sampler2D uPrev;
uniform float uDep;
in vec2 vNdc;
out vec4 outColor;

float ign(vec2 p) { return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }

void main() {
  vec4 q = uInvProj * vec4(vNdc, -1.0, 1.0);
  vec3 D = normalize(uDirMat * normalize(q.xyz / q.w));
  vec3 O = uEye;
  vec4 r = vec4(0.0, 0.0, 0.0, 1.0);
  if (O.z > 0.0) {                                    // below the sea plate: the plate hides the clouds
    float tEnd = D.z < -1e-5 ? -O.z / D.z : 1e9;      // the sea plate (z = 0) ends the ray
    r = cf_march(O, D, tEnd, ign(gl_FragCoord.xy));
  }
  vec3 col = r.rgb / (1.0 + 0.25 * r.rgb);
  col = pow(clamp(col, 0.0, 1.0), vec3(1.0 / 1.1));
  outColor = vec4(col, 1.0 - r.a);
  if (uDep > 0.5) outColor += 1e-3 * texelFetch(uPrev, ivec2(gl_FragCoord.xy), 0);
}`;

  const FRAG_EMPTY = `#version 300 es
precision highp float;
precision highp sampler2D;
uniform sampler2D uPrev;
in vec2 vNdc;
out vec4 outColor;
void main() { outColor = vec4(vNdc * 0.5 + 0.5, 0.5, 1.0) + 1e-3 * texelFetch(uPrev, ivec2(gl_FragCoord.xy), 0); }`;

  // Composite a low-resolution cloud buffer (premultiplied) over the scene.
  const FRAG_BLIT = `#version 300 es
precision highp float;
precision highp sampler2D;
uniform sampler2D uSrc;
uniform vec4 uRect;   // texture-coordinate origin and size of this eye's region
in vec2 vNdc;
out vec4 outColor;
void main() { outColor = texture(uSrc, uRect.xy + (vNdc * 0.5 + 0.5) * uRect.zw); }`;

  // Scene: a quad (origin + u U + v V, world metres, y up). kind 0 flat colour, 1 floor grid, 2 sea plate with the
  // baked cloud shadow (one sun-column lookup per pixel).
  const VERT_QUAD = `#version 300 es
uniform mat4 uVP;
uniform vec3 uOrigin, uU, uV;
out vec3 vWorld;
void main() {
  vec2 c = vec2(float((gl_VertexID == 1) || (gl_VertexID == 4) || (gl_VertexID == 5)),
                float((gl_VertexID == 2) || (gl_VertexID == 3) || (gl_VertexID == 5)));
  vWorld = uOrigin + c.x * uU + c.y * uV;
  gl_Position = uVP * vec4(vWorld, 1.0);
}`;
  const FRAG_SCENE = `#version 300 es
${MARCH}
uniform vec3 uColour;
uniform int uKind;
uniform vec3 uTableCentre;   // world position of the tile centre at sea level
uniform vec3 uFieldCentre;   // field position of the same point (x, y; z = 0)
uniform float uScale;
uniform highp usampler2D uFoot;   // cloud id per sea column
in vec3 vWorld;
out vec4 outColor;
void main() {
  vec3 col = uColour;
  if (uKind == 1) {
    vec2 g = abs(fract(vWorld.xz / 0.5 + 0.5) - 0.5);
    float line = 1.0 - smoothstep(0.0, 0.02, min(g.x, g.y) * 0.5);
    col = mix(uColour, vec3(0.45, 0.50, 0.58), line * exp(-length(vWorld.xz) / 8.0));
  } else if (uKind == 3) {                             // wood: grain along x, gently wavy
    float y = vWorld.z + 0.02 * sin(vWorld.x * 3.1 + 2.0 * sin(vWorld.z * 5.0));
    float g = 0.5 + 0.5 * sin(y * 160.0 + 2.5 * sin(y * 23.0)), h = 0.5 + 0.5 * sin(y * 37.0 + 1.5);
    col = uColour * (0.82 + 0.14 * g + 0.16 * h);
  } else if (uKind == 2) {
    vec3 d = vWorld - uTableCentre;
    vec3 F = vec3(-d.z, d.x, 0.0) * uScale + uFieldCentre;           // world -> field (sea level)
    float t = (uCorner.z + 0.5 * uVoxel - F.z) / uSunDir.z;          // sun ray up to the first layer of the slab
    vec3 Ps = F + uSunDir * t;                       // the field is periodic: wrap the lookup in x, y
    Ps.xy = uCorner.xy + fract((Ps.xy - uCorner.xy) / uSize.xy) * uSize.xy;
    float tau = uExt * cf_sunColumn(Ps, 0.0);
    col = uColour * mix(0.4, 1.0, exp(-tau));
    if (uSel != 0u) {                                // the selected cloud's footprint: filled lightly, edge solid
      ivec2 n = textureSize(uFoot, 0), c = clamp(ivec2((F.xy - uCorner.xy) / uSize.xy * vec2(n)), ivec2(0), n - 1);
      if (texelFetch(uFoot, c, 0).r == uSel) {
        bool edge = false;
        for (int k = 0; k < 4; k++) {
          ivec2 o = k == 0 ? ivec2(2, 0) : k == 1 ? ivec2(-2, 0) : k == 2 ? ivec2(0, 2) : ivec2(0, -2);
          if (texelFetch(uFoot, clamp(c + o, ivec2(0), n - 1), 0).r != uSel) edge = true;
        }
        col = mix(col, TAG, edge ? 0.95 : 0.3);
      }
    }
  }
  outColor = vec4(col, 1.0);
}`;

  // Text card: a quad with the 2D canvas's texture. uOrigin, uU, uV as in the scene quad.
  const VERT_CARD = VERT_QUAD.replace("out vec3 vWorld;", "out vec2 vUv;").replace("vWorld = uOrigin + c.x * uU + c.y * uV;", "vUv = vec2(c.x, 1.0 - c.y);")
    .replace("uVP * vec4(vWorld, 1.0)", "uVP * vec4(uOrigin + c.x * uU + c.y * uV, 1.0)");
  const FRAG_CARD = `#version 300 es
precision highp float;
uniform sampler2D uTex;
in vec2 vUv;
out vec4 outColor;
void main() { outColor = texture(uTex, vUv); }`;

  function compile(gl, type, src, label) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(s);
      gl.deleteShader(s);
      throw new Error(`Shader compile error (${label}):\n${log}`);
    }
    return s;
  }
  function program(gl, vertSrc, fragSrc, label) {
    const p = gl.createProgram();
    gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, vertSrc, label + " vertex"));
    gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, fragSrc, label + " fragment"));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(`Shader link error (${label}):\n${gl.getProgramInfoLog(p)}`);
    const u = {};
    const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) {
      const info = gl.getActiveUniform(p, i);
      u[info.name.replace(/\[0\]$/, "")] = gl.getUniformLocation(p, info.name);
    }
    return { p, u };
  }

  // Fetch a .gz (or plain) file and hand it on in slabs of `slabBytes`, decompressing with DecompressionStream.
  async function streamSlabs(url, totalBytes, slabBytes, onSlab) {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`Could not fetch ${url}: HTTP ${resp.status}. Run generate_synthetic.py first (see README).`);
    let body = resp.body;
    const already = (resp.headers.get("content-encoding") || "").includes("gzip");
    if (url.endsWith(".gz") && !already) {
      if (typeof DecompressionStream === "undefined") throw new Error("This browser has no DecompressionStream; cannot read the .gz data.");
      body = body.pipeThrough(new DecompressionStream("gzip"));
    }
    const reader = body.getReader();
    const buf = new Uint8Array(slabBytes);
    let fill = 0, got = 0, slab = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      let off = 0;
      while (off < value.length) {
        const n = Math.min(slabBytes - fill, value.length - off);
        buf.set(value.subarray(off, off + n), fill);
        fill += n; off += n; got += n;
        if (fill === slabBytes) { onSlab(buf, slab++, slabBytes); fill = 0; }
      }
    }
    if (fill > 0) onSlab(buf, slab++, fill);
    if (got !== totalBytes) throw new Error(`${url}: expected ${totalBytes} bytes, got ${got}`);
  }

  class Marcher {
    constructor(gl) {
      this.gl = gl;
      this.cloud = program(gl, VERT, FRAG_CLOUD, "cloud");
      this.empty = program(gl, VERT, FRAG_EMPTY, "empty pass");
      this.blit = program(gl, VERT, FRAG_BLIT, "blit");
      this.scene = program(gl, VERT_QUAD, FRAG_SCENE, "scene");
      this.card = program(gl, VERT_CARD, FRAG_CARD, "card");
      this.sel = 0; this.labels = null; this.clouds = null;
      this.vao = gl.createVertexArray();
      this.field = null;
      this.dummy = gl.createTexture();   // 1x1 for uPrev when unused
      gl.bindTexture(gl.TEXTURE_2D, this.dummy);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));
    }

    // meta: one entry of field.json sets plus top-level values; baseUrl: folder of the data. progress(text).
    async loadField(label, root, baseUrl, progress) {
      const gl = this.gl, set = root.sets[label];
      if (!set) throw new Error("Unknown data set " + label);
      const need = Math.max(...set.shape);
      const maxTex = gl.getParameter(gl.MAX_3D_TEXTURE_SIZE);
      if (maxTex < need) {
        throw new Error(`MAX_3D_TEXTURE_SIZE is ${maxTex}, the ${label} m data needs ${need}. Use data=25 (256 x 256 x 96).`);
      }
      this.freeField();
      const [nx, ny, nz] = set.shape, [dx, dy, dz] = set.dist_shape;
      const levels = Math.floor(Math.log2(Math.max(nx, ny, nz))) + 1;
      const tex = {};
      const make = (fmt, w, h, d, lv, filterMip) => {
        const t = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_3D, t);
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
        gl.texStorage3D(gl.TEXTURE_3D, lv, fmt, w, h, d);
        gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, filterMip ? gl.LINEAR_MIPMAP_NEAREST : gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, filterMip ? gl.LINEAR : gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);
        return t;
      };
      try {
        const slabZ = 8, slabBytes = nx * ny * slabZ;
        for (const key of ["qcl", "sun"]) {
          progress(`Loading ${key} (${(nx * ny * nz / 1e6).toFixed(0)} MB)...`);
          tex[key] = make(gl.R8, nx, ny, nz, levels, true);
          await streamSlabs(baseUrl + set[key] + ".gz", nx * ny * nz, slabBytes, (buf, i, n) => {
            const z0 = i * slabZ;
            gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, z0, nx, ny, n / (nx * ny), gl.RED, gl.UNSIGNED_BYTE, buf, 0);
          });
          gl.generateMipmap(gl.TEXTURE_3D);
        }
        progress("Loading distance field...");
        tex.dist = make(gl.R8UI, dx, dy, dz, 1, false);
        await streamSlabs(baseUrl + set.dist + ".gz", dx * dy * dz, dx * dy * dz, (buf, i, n) => {
          gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, 0, dx, dy, dz, gl.RED_INTEGER, gl.UNSIGNED_BYTE, buf, 0);
        });
        const err = gl.getError();
        if (err !== gl.NO_ERROR) throw new Error(err === gl.OUT_OF_MEMORY ? "GPU out of memory while uploading the 3D textures" : "GL error 0x" + err.toString(16) + " while uploading");
      } catch (e) {
        for (const k in tex) gl.deleteTexture(tex[k]);
        throw e;
      }
      this.field = {
        tex, label, shape: set.shape, dist_shape: set.dist_shape, spacing: set.spacing_m, qcl_max: root.qcl_max, sun_max: root.sun_max,
        corner: root.corner_m, size: set.shape.map((n, i) => n * set.spacing_m[i]), sunDir: root.sun_dir,
      };
      this.field.centre = [this.field.corner[0] + this.field.size[0] / 2, this.field.corner[1] + this.field.size[1] / 2, 0];
    }

    // Cloud ids (3D, 25 m) for picking and the tint, footprints for the sea plate, and the cloud table. Once; shared by both data sets.
    async loadLabels(root, baseUrl) {
      if (!root.labels) throw new Error("field.json has no cloud labels: run generate_synthetic.py again (see README).");
      const gl = this.gl, read = async (meta) => {
        const n = meta.shape.reduce((a, b) => a * b, 1), out = new Uint8Array(2 * n);
        await streamSlabs(baseUrl + meta.file + ".gz", 2 * n, 2 * n, (buf) => out.set(buf));
        return new Uint16Array(out.buffer);
      };
      const lab = await read(root.labels), foot = await read(root.footprint);
      const r = await fetch(baseUrl + "clouds.json"); if (!r.ok) throw new Error("clouds.json: HTTP " + r.status);
      this.clouds = new Map((await r.json()).map(c => [c.id, c]));
      const tex = (target, f) => { const t = gl.createTexture(); gl.bindTexture(target, t); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 2); f();
        for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(target, p, gl.NEAREST);
        for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(target, p, gl.CLAMP_TO_EDGE); return t; };
      const [x, y, z] = root.labels.shape, [fx, fy] = root.footprint.shape;
      gl.activeTexture(gl.TEXTURE5);
      this.labTex = tex(gl.TEXTURE_3D, () => { gl.texStorage3D(gl.TEXTURE_3D, 1, gl.R16UI, x, y, z); gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, 0, x, y, z, gl.RED_INTEGER, gl.UNSIGNED_SHORT, lab); });
      this.footTex = tex(gl.TEXTURE_2D, () => { gl.texStorage2D(gl.TEXTURE_2D, 1, gl.R16UI, fx, fy); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, fx, fy, gl.RED_INTEGER, gl.UNSIGNED_SHORT, foot); });
      this.labels = { data: lab, shape: root.labels.shape };
    }

    worldToField(p, tc) { const f = this.field; return [-(p[2] - tc[2]) * SCALE + f.centre[0], (p[0] - tc[0]) * SCALE + f.centre[1], (p[1] - tc[1]) * SCALE]; }
    fieldToWorld(p, tc) { const f = this.field; return [tc[0] + (p[1] - f.centre[1]) / SCALE, tc[1] + p[2] / SCALE, tc[2] - (p[0] - f.centre[0]) / SCALE]; }

    // First cloud along a world ray (origin, direction), or 0. The field lies above the sea plate, so the plate never hides a cloud from above.
    pick(origin, dir, tc) {
      if (!this.labels || !this.field) return 0;
      const f = this.field, O = this.worldToField(origin, tc), l = Math.hypot(...dir), D = [-dir[2] / l, dir[0] / l, dir[1] / l];
      if (O[2] <= 0) return 0;   // from below the plate the clouds are hidden
      let t0 = 0, t1 = 1e9;
      for (let a = 0; a < 3; a++) {
        const lo = f.corner[a], hi = lo + f.size[a];
        if (Math.abs(D[a]) < 1e-9) { if (O[a] < lo || O[a] > hi) return 0; continue; }
        const ta = (lo - O[a]) / D[a], tb = (hi - O[a]) / D[a]; t0 = Math.max(t0, Math.min(ta, tb)); t1 = Math.min(t1, Math.max(ta, tb));
      }
      const s = this.labels.shape;
      for (let t = t0 + 1; t < t1; t += 10) {
        const i = [0, 1, 2].map(a => Math.min(s[a] - 1, Math.max(0, Math.floor((O[a] + D[a] * t - f.corner[a]) / f.size[a] * s[a]))));
        const id = this.labels.data[i[0] + s[0] * (i[1] + s[1] * i[2])];
        if (id) return id;
      }
      return 0;
    }

    freeField() {
      if (!this.field) return;
      for (const k in this.field.tex) this.gl.deleteTexture(this.field.tex[k]);
      this.field = null;
    }

    // Set the field uniforms on a program that uses the marcher block and bind the three textures to units 0-2.
    setFieldUniforms(prog) {
      const gl = this.gl, f = this.field, u = prog.u;
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, f.tex.qcl);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_3D, f.tex.sun);
      gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_3D, f.tex.dist);
      gl.uniform1i(u.uQcl, 0); gl.uniform1i(u.uSun, 1); gl.uniform1i(u.uDist, 2);
      gl.uniform3fv(u.uCorner, f.corner);
      gl.uniform3fv(u.uSize, f.size);
      gl.uniform1f(u.uVoxel, f.spacing[0]);
      gl.uniform3fv(u.uDistN, f.dist_shape);
      gl.uniform1f(u.uQclMax, f.qcl_max);
      gl.uniform1f(u.uSunMax, f.sun_max);
      gl.uniform1f(u.uExt, 0.15);
      gl.uniform1f(u.uMaxDist, 1e5);    // 20 m at 1:5000; no distance fade (the field is a finite box)
      gl.uniform3fv(u.uSunDir, f.sunDir);
      gl.activeTexture(gl.TEXTURE5); gl.bindTexture(gl.TEXTURE_3D, this.labTex); gl.uniform1i(u.uLab, 5);
      if (u.uFoot) { gl.activeTexture(gl.TEXTURE6); gl.bindTexture(gl.TEXTURE_2D, this.footTex); gl.uniform1i(u.uFoot, 6); }
      gl.uniform1ui(u.uSel, this.sel);
      gl.uniform3f(u.uSunL, 11.0, 10.2, 8.8);     // sun radiance scale, tuned by eye (Unreal takes it from its atmosphere)
      gl.uniform3f(u.uSkyL, 0.45, 0.60, 0.85);    // sky ambient
    }

    // Bind the cloud program and the field (call once per target / frame).
    useCloud() {
      const gl = this.gl;
      gl.useProgram(this.cloud.p);
      this.setFieldUniforms(this.cloud);
      gl.uniform1i(this.cloud.u.uPrev, 3);
      gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, this.dummy);
      gl.uniform1f(this.cloud.u.uDep, 0);
      gl.bindVertexArray(this.vao);
    }

    // One eye: camera state for the cloud program. eye = {eyeToWorld, proj, invProj, pos(world), w} (see app.js).
    // World (y up, table-centred) -> field axes: x = -z, y = x, z = y, scaled by SCALE, tile centre at sea level.
    setEye(eye, tableCentre, width) {
      const gl = this.gl, u = this.cloud.u, f = this.field, m = eye.eyeToWorld;
      const d = [eye.pos[0] - tableCentre[0], eye.pos[1] - tableCentre[1], eye.pos[2] - tableCentre[2]];
      gl.uniform3f(u.uEye, -d[2] * SCALE + f.centre[0], d[0] * SCALE + f.centre[1], d[1] * SCALE);
      gl.uniformMatrix4fv(u.uInvProj, false, eye.invProj);
      const dm = new Float32Array(9);    // columns: eye-space axis i, as a world direction, then mapped to field axes
      for (let i = 0; i < 3; i++) { const w = [m[4 * i], m[4 * i + 1], m[4 * i + 2]]; dm[3 * i] = -w[2]; dm[3 * i + 1] = w[0]; dm[3 * i + 2] = w[1]; }
      gl.uniformMatrix3fv(u.uDirMat, false, dm);
      const p = eye.proj;   // tangent of a pixel's angle at the centre
      gl.uniform1f(u.uPixAngle, Math.min(2 / (p[0] * width), 2 / (p[5] * (eye.h || width))));
    }

    drawTriangle() { this.gl.drawArrays(this.gl.TRIANGLES, 0, 3); }

    // Field-space ray test, for the covered-pixel fraction: does the ray of NDC (x, y) from this eye hit the box?
    coversNdc(eye, tableCentre, nx, ny) {
      const f = this.field, m = eye.eyeToWorld, ip = eye.invProj;
      const q = [ip[0] * nx + ip[4] * ny - ip[8] + ip[12], ip[1] * nx + ip[5] * ny - ip[9] + ip[13],
                 ip[2] * nx + ip[6] * ny - ip[10] + ip[14], ip[3] * nx + ip[7] * ny - ip[11] + ip[15]];
      const v = [q[0] / q[3], q[1] / q[3], q[2] / q[3]];
      const w = [m[0] * v[0] + m[4] * v[1] + m[8] * v[2], m[1] * v[0] + m[5] * v[1] + m[9] * v[2], m[2] * v[0] + m[6] * v[1] + m[10] * v[2]];
      const D = [-w[2], w[0], w[1]];
      const d = [eye.pos[0] - tableCentre[0], eye.pos[1] - tableCentre[1], eye.pos[2] - tableCentre[2]];
      const O = [-d[2] * SCALE + f.centre[0], d[0] * SCALE + f.centre[1], d[1] * SCALE];
      let t0 = 0, t1 = 1e18;
      for (let a = 0; a < 3; a++) {
        const lo = f.corner[a], hi = f.corner[a] + f.size[a];
        if (Math.abs(D[a]) < 1e-12) { if (O[a] < lo || O[a] > hi) return false; continue; }
        let ta = (lo - O[a]) / D[a], tb = (hi - O[a]) / D[a];
        if (ta > tb) [ta, tb] = [tb, ta];
        t0 = Math.max(t0, ta); t1 = Math.min(t1, tb);
      }
      return t1 > t0 && O[2] > 0;
    }
  }

  global.CloudMarcher = { Marcher, SCALE, marchSource: MARCH };
})(window);
