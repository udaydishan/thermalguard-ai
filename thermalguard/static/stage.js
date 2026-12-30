"use strict";
/* The stage: a WebGL relief of measured temperatures.
   Height and colour both come from the same reading, on one fixed scale, so a
   colour means the same temperature everywhere in the app. */

const Heat = (() => {
  const LOW = 18, KNEE = 55, TOP = 300, SPLIT = 0.8;
  const STOPS = [[0, 27, 16, 54], [0.18, 61, 23, 104], [0.38, 138, 35, 112], [0.56, 210, 67, 79],
    [0.72, 244, 122, 43], [0.86, 251, 191, 63], [1, 255, 246, 207]];
  // Linear where motors live, logarithmic above, so 40 and 290 degrees both keep detail.
  const level = (c) => c <= KNEE ? Math.max(0, (c - LOW) / (KNEE - LOW)) * SPLIT
    : Math.min(1, SPLIT + (1 - SPLIT) * Math.log(c / KNEE) / Math.log(TOP / KNEE));
  const rgb = (t) => {
    let i = 1;
    while (i < STOPS.length - 1 && t > STOPS[i][0]) i++;
    const a = STOPS[i - 1], b = STOPS[i], k = Math.min(1, Math.max(0, (t - a[0]) / (b[0] - a[0])));
    return [1, 2, 3].map((n) => a[n] + (b[n] - a[n]) * k);
  };
  const table = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i++) table.set([...rgb(i / 255), 255], i * 4);
  return { LOW, KNEE, TOP, SPLIT, level, table, css: (c) => `rgb(${rgb(level(c)).map(Math.round).join(" ")})` };
})();

class Stage {
  static W = 160; static H = 120;

  constructor(canvas, onFrame) {
    this.canvas = canvas;
    this.onFrame = onFrame;                       // called after every drawn frame
    this.reduced = matchMedia("(prefers-reduced-motion: reduce)");
    const gl = this.gl = canvas.getContext("webgl2", { alpha: false, antialias: true, powerPreference: "high-performance" });
    if (!gl) throw new Error("WebGL 2 is not available");
    // Everything that moves is a value easing to a goal.
    this.now = { pitch: 0.2, yaw: 0, relief: 0, diff: 0, compare: 0, wipe: 0.5, show: 0 };
    this.goal = { ...this.now, relief: 1, pitch: 0.82, show: 1 };
    this.a = this.b = null; this.mix = 0;
    this.view = { x: 0, y: 0, w: 1, h: 1 };
    this.build();
    new ResizeObserver(() => this.resize()).observe(canvas);
    canvas.addEventListener("webglcontextlost", (e) => e.preventDefault());
    canvas.addEventListener("webglcontextrestored", () => { this.build(); this.a = this.b = null; this.wake(); });
    this.resize();
  }

  build() {
    const gl = this.gl;
    const common = `#version 300 es
      precision highp float; precision highp sampler2D;
      uniform sampler2D uA, uB, uD, uLut;
      uniform float uMix, uWipe, uCompare, uDiff, uRelief, uSpan;
      float level(float c) {
        return c <= ${Heat.KNEE}. ? max(0., (c - ${Heat.LOW}.) / ${Heat.KNEE - Heat.LOW}.) * ${Heat.SPLIT}
          : min(1., ${Heat.SPLIT} + ${1 - Heat.SPLIT} * log(c / ${Heat.KNEE}.) / log(${Heat.TOP}. / ${Heat.KNEE}.));
      }
      float temp(vec2 uv) {
        float a = texture(uA, uv).r, b = texture(uB, uv).r;
        return mix(mix(a, b, uMix), uv.x < uWipe ? a : b, uCompare);
      }
      float height(vec2 uv) {
        float edge = smoothstep(0., .08, uv.x) * smoothstep(0., .08, 1. - uv.x) * smoothstep(0., .1, uv.y) * smoothstep(0., .1, 1. - uv.y);
        float change = 0.;                 // softened, so the rim slopes instead of dropping
        for (int i = -1; i <= 1; i++) for (int j = -1; j <= 1; j++) {
          float d = texture(uD, uv + vec2(i, j) * vec2(1.5 / 160., 1.5 / 120.)).r;
          change += d < -900. ? 0. : clamp(d / uSpan, -1., 1.) * .3 / 9.;
        }
        return mix(level(temp(uv)) * .55, change, uDiff) * uRelief * mix(.55, 1., edge);
      }`;
    const vertex = common + `
      in vec2 uv; uniform vec3 uEye, uRight, uUp, uFwd; uniform vec4 uFit; uniform float uFocal;
      out vec2 vUv; out float vH;
      void main() {
        vUv = uv; vH = height(uv);
        vec3 p = vec3((uv.x - .5) * 1.6, (.5 - uv.y) * 1.2, vH) - uEye;
        float z = dot(p, uFwd);
        vec2 q = vec2(dot(p, uRight), dot(p, uUp)) * uFocal;
        gl_Position = vec4(q * uFit.zw + uFit.xy * z, (z - 2.) * .5 * z, z);
      }`;
    const fragment = common + `
      in vec2 vUv; in float vH; out vec4 colour; uniform float uShow;
      void main() {
        vec2 px = vec2(1.2 / 160., 1.2 / 120.);
        vec3 n = normalize(vec3(height(vUv - vec2(px.x, 0)) - height(vUv + vec2(px.x, 0)),
                                height(vUv + vec2(0, px.y)) - height(vUv - vec2(0, px.y)), .055));
        vec3 heat = texture(uLut, vec2((level(temp(vUv)) * 255. + .5) / 256., .5)).rgb;
        float d = texture(uD, vUv).r, k = clamp(d / uSpan, -1., 1.);
        vec3 change = d < -900. ? vec3(.135, .09, .24)
          : k > 0. ? mix(vec3(.36, .33, .42), vec3(1., .55, .2), k) : mix(vec3(.36, .33, .42), vec3(.35, .62, 1.), -k);
        vec3 c = mix(heat, change, uDiff);
        float light = dot(n, normalize(vec3(-.45, .65, .75)));
        c *= mix(1., .66 + .46 * light, uRelief);
        // Contours every 5 degrees make small differences on the housing readable.
        // Averaged first, or sensor noise turns every level area into scribble.
        float t = 0.;
        for (int i = -2; i <= 2; i++) for (int j = -2; j <= 2; j++) t += temp(vUv + vec2(i, j) * vec2(1.3 / 160., 1.3 / 120.)) / 25.;
        float w = fwidth(t);
        float line = 1. - smoothstep(0., 1.4 * w, abs(fract(t / 5. + .5) - .5) * 5.);
        c += line * .1 * (1. - uDiff) * step(24., t) * (1. - step(${Heat.KNEE}., t)) * step(w, 1.5) * smoothstep(.012, .04, w);
        float seam = abs(vUv.x - uWipe) / fwidth(vUv.x);
        c = mix(c, vec3(1., .97, .88), (1. - smoothstep(.8, 1.8, seam)) * uCompare * (1. - uDiff));
        vec2 e = smoothstep(vec2(0.), vec2(.08, .12), vUv) * smoothstep(vec2(0.), vec2(.08, .12), 1. - vUv);
        colour = vec4(mix(vec3(27., 16., 54.) / 255., c, e.x * e.y * uShow), 1.);
      }`;
    const compile = (type, source) => {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source); gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
      return shader;
    };
    const program = this.program = gl.createProgram();
    gl.attachShader(program, compile(gl.VERTEX_SHADER, vertex));
    gl.attachShader(program, compile(gl.FRAGMENT_SHADER, fragment));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    this.u = new Proxy({}, { get: (cache, name) => name in cache ? cache[name] : (cache[name] = gl.getUniformLocation(program, name)) });

    const nx = 240, ny = 180, points = new Float32Array((nx + 1) * (ny + 1) * 2), index = new Uint32Array(nx * ny * 6);
    for (let y = 0, k = 0; y <= ny; y++) for (let x = 0; x <= nx; x++) { points[k++] = x / nx; points[k++] = y / ny; }
    for (let y = 0, k = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
      const i = y * (nx + 1) + x;
      index.set([i, i + 1, i + nx + 1, i + 1, i + nx + 2, i + nx + 1], k); k += 6;
    }
    this.count = index.length;
    gl.bindVertexArray(gl.createVertexArray());
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, points, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, index, gl.STATIC_DRAW);
    const at = gl.getAttribLocation(program, "uv");
    gl.enableVertexAttribArray(at); gl.vertexAttribPointer(at, 2, gl.FLOAT, false, 0, 0);
    gl.enable(gl.DEPTH_TEST);

    this.textures = ["uA", "uB", "uD", "uLut"].map((name, unit) => {
      const texture = gl.createTexture();
      gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, texture);
      const filter = name === "uD" ? gl.NEAREST : gl.LINEAR;
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.uniform1i(this.u[name], unit);
      return texture;
    });
    gl.activeTexture(gl.TEXTURE3);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 256, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, Heat.table);
    this.span = 10;
    const cold = new Float32Array(Stage.W * Stage.H).fill(20);
    this.upload(0, cold); this.upload(1, cold); this.upload(2, new Float32Array(Stage.W * Stage.H).fill(-999));
    this.dataA = this.dataB = cold;
  }

  upload(unit, data) {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16F, Stage.W, Stage.H, 0, gl.RED, gl.FLOAT, data);
  }

  /** Show frames a and b (Float32Array, deg C), blended by mix. */
  frames(a, b, mix) {
    if (a !== this.a) { this.upload(0, a); this.a = this.dataA = a; }
    if (b !== this.b) { this.upload(1, b); this.b = this.dataB = b; }
    this.mix = mix;
    this.wake();
  }
  difference(field, span) { this.upload(2, field); this.span = span; this.wake(); }

  set(goal) { Object.assign(this.goal, goal); this.wake(); }
  jump(state) { Object.assign(this.goal, state); Object.assign(this.now, state); this.wake(); }

  /** Rectangle, in CSS pixels, that the picture should fill. */
  fit(rect) { this.view = rect; this.wake(); }

  resize() {
    const ratio = Math.min(devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(this.canvas.clientWidth * ratio)), h = Math.max(1, Math.round(this.canvas.clientHeight * ratio));
    if (w !== this.canvas.width || h !== this.canvas.height) { this.canvas.width = w; this.canvas.height = h; }
    this.wake();
  }

  wake() {
    if (this.running) return;
    this.running = true; this.last = performance.now();
    requestAnimationFrame((t) => this.tick(t));
  }

  tick(time) {
    const dt = Math.min(0.05, Math.max(0.001, (time - this.last) / 1000));
    this.last = time;
    const ease = this.reduced.matches ? 1 : 1 - Math.exp(-dt * 7);
    let moving = false;
    for (const key in this.goal) {
      const gap = this.goal[key] - this.now[key];
      if (Math.abs(gap) > 0.0004) { this.now[key] += gap * (key === "wipe" ? Math.min(1, ease * 2.4) : ease); moving = true; }
      else this.now[key] = this.goal[key];
    }
    const more = this.onFrame(dt);
    this.draw();
    if (moving || more) requestAnimationFrame((t) => this.tick(t));
    else this.running = false;
  }

  camera() {
    const { pitch, yaw } = this.now, distance = 3.2;
    const cp = Math.cos(pitch), sp = Math.sin(pitch), cy = Math.cos(yaw), sy = Math.sin(yaw);
    const fwd = [-sy * sp, cy * sp, -cp], right = [cy, sy, 0];
    const up = [right[1] * fwd[2] - right[2] * fwd[1], right[2] * fwd[0] - right[0] * fwd[2], right[0] * fwd[1] - right[1] * fwd[0]];
    const eye = fwd.map((v, i) => [0, 0, 0.1 * this.now.relief][i] - v * distance);
    const cw = this.canvas.clientWidth || 1, ch = this.canvas.clientHeight || 1, r = this.view;
    const size = Math.min(r.w / 1.6, r.h / 1.2);                     // CSS pixels per field unit
    return { eye, right, up, fwd, focal: distance, size, cx: r.x + r.w / 2, cy: r.y + r.h / 2, cw, ch,
      fit: [2 * (r.x + r.w / 2) / cw - 1, 1 - 2 * (r.y + r.h / 2) / ch, 2 * size / cw, 2 * size / ch] };
  }

  temperature(u, v) {
    const x = Math.min(Stage.W - 1.001, Math.max(0, u * Stage.W - 0.5)), y = Math.min(Stage.H - 1.001, Math.max(0, v * Stage.H - 0.5));
    const i = Math.floor(x), j = Math.floor(y), fx = x - i, fy = y - j, n = j * Stage.W + i;
    const read = (d) => (d[n] * (1 - fx) + d[n + 1] * fx) * (1 - fy) + (d[n + Stage.W] * (1 - fx) + d[n + Stage.W + 1] * fx) * fy;
    if (this.goal.compare) return read(u < this.now.wipe ? this.dataA : this.dataB);
    return read(this.dataA) * (1 - this.mix) + read(this.dataB) * this.mix;
  }
  height(u, v) {
    if (this.now.diff > 0.5) return 0;
    const s = (x, w) => { const t = Math.min(1, Math.max(0, x / w)); return t * t * (3 - 2 * t); };
    const edge = s(u, 0.08) * s(1 - u, 0.08) * s(v, 0.1) * s(1 - v, 0.1);
    return Heat.level(this.temperature(u, v)) * 0.55 * this.now.relief * (0.55 + 0.45 * edge);
  }

  /** Field position (0-1) to CSS pixels. */
  project(u, v, camera = this.camera()) {
    const p = [(u - 0.5) * 1.6, (0.5 - v) * 1.2, this.height(u, v)].map((c, i) => c - camera.eye[i]);
    const dot = (q) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2], z = dot(camera.fwd);
    return [camera.cx + dot(camera.right) * camera.focal / z * camera.size, camera.cy - dot(camera.up) * camera.focal / z * camera.size];
  }

  /** CSS pixels to field position, by walking the ray down onto the relief. */
  pick(x, y) {
    const c = this.camera(), a = (x - c.cx) / c.size / c.focal, b = (c.cy - y) / c.size / c.focal;
    const ray = c.fwd.map((f, i) => f + a * c.right[i] + b * c.up[i]);
    let from = (0.6 - c.eye[2]) / ray[2], to = (-0.01 - c.eye[2]) / ray[2];
    const at = (t) => [(c.eye[0] + ray[0] * t) / 1.6 + 0.5, 0.5 - (c.eye[1] + ray[1] * t) / 1.2, c.eye[2] + ray[2] * t];
    for (let i = 0; i <= 64; i++) {
      const p = at(from + (to - from) * i / 64);
      if (p[0] >= 0 && p[0] <= 1 && p[1] >= 0 && p[1] <= 1 && p[2] <= this.height(p[0], p[1]) + 0.004) return { u: p[0], v: p[1] };
    }
    return null;
  }

  draw() {
    const gl = this.gl, u = this.u, c = this.camera(), s = this.now;
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(27 / 255, 16 / 255, 54 / 255, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniform3fv(u.uEye, c.eye); gl.uniform3fv(u.uRight, c.right); gl.uniform3fv(u.uUp, c.up); gl.uniform3fv(u.uFwd, c.fwd);
    gl.uniform4fv(u.uFit, c.fit); gl.uniform1f(u.uFocal, c.focal);
    gl.uniform1f(u.uMix, this.mix); gl.uniform1f(u.uWipe, s.wipe); gl.uniform1f(u.uCompare, s.compare);
    gl.uniform1f(u.uDiff, s.diff); gl.uniform1f(u.uRelief, s.relief); gl.uniform1f(u.uShow, s.show); gl.uniform1f(u.uSpan, this.span);
    gl.drawElements(gl.TRIANGLES, this.count, gl.UNSIGNED_INT, 0);
  }
}
