"use strict";
const $ = (id) => document.getElementById(id);
const LOADS = { NL: "No load", ML: "Medium load", FL: "Full load" };
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

const state = { fleet: [], asset: null, film: null, frames: null, position: 0, target: 0, playing: false, shown: -1,
  mode: "relief", classified: "photo", compare: null, turning: null, pointer: null, request: 0 };
let stage = null;

// Everything shown is set as text, never as HTML: names come from users and files.
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "style") node.style.cssText = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  node.append(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}
const svg = (tag, attributes = {}, text) => {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attributes)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
};
const known = (v) => v !== null && v !== undefined;
const deg = (v) => (known(v) ? `${v.toFixed(Math.abs(v) >= 100 ? 0 : 1)} °C` : "–");
const signed = (v, unit = " °C") => (known(v) ? `${v > 0 ? "+" : ""}${v.toFixed(unit === " °C" ? 1 : 0)}${unit}` : "–");
const day = (t) => new Date(t).toLocaleString([], { dateStyle: "medium", timeStyle: "medium" });
const clock = (t) => new Date(t).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
const loadName = (i) => (i.load ? LOADS[i.load] + (i.load_source === "estimated" ? ", estimated" : "") : "Load unknown");

async function api(url, options, kind = "json") {
  let response;
  try { response = await fetch(url, options); }
  catch { throw new Error("The ThermalGuard server is not answering. Check that it is still running, then try again."); }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === "string" ? body.detail : `The request failed (${response.status}).`);
  }
  return response.status === 204 ? null : kind === "json" ? response.json() : response.arrayBuffer();
}
let toastTimer;
function toast(text) {
  $("toast").textContent = text; $("toast").classList.add("on");
  clearTimeout(toastTimer); toastTimer = setTimeout(() => $("toast").classList.remove("on"), 5000);
}
const guard = (fn) => async (...args) => { try { return await fn(...args); } catch (error) { console.error(error); toast(error.message); } };

// ----------------------------------------------------------------- fleet

async function loadFleet() {
  state.fleet = await api("/api/maintenance");
  $("fleet").replaceChildren(...state.fleet.map((row) => el("button",
    { class: `machine l${row.condition.level}`, "aria-current": state.asset === row.id && "true", onclick: () => selectAsset(row.id) },
    el("span", { class: "code" }, row.priority), el("strong", {}, row.name), el("span", {}, row.due))));
  $("uploadAsset").replaceChildren(...state.fleet.map((a) => el("option", { value: a.id }, a.name)));
}

function markAsset(id) {
  state.asset = id;
  document.querySelectorAll(".machine").forEach((b, i) => state.fleet[i]?.id === id ? b.setAttribute("aria-current", "true") : b.removeAttribute("aria-current"));
}
const selectAsset = guard(async (id, showInspection) => {
  const request = ++state.request;
  const before = state.film ? state.asset : null;
  stopCompare(); pause();
  markAsset(id);
  const tab = document.querySelector(".machine[aria-current]");
  if (tab) $("fleet").scrollTo({ left: tab.offsetLeft - 18, top: tab.offsetTop - 18 });
  if (!known(id)) { state.film = null; return showEmpty(); }
  stage?.set({ show: 0 });
  let film, raw;
  try { [film, raw] = await Promise.all([api(`/api/assets/${id}/film`), api(`/api/assets/${id}/film.bin`, undefined, "binary")]); }
  catch (error) {
    if (request !== state.request) return;
    if (known(before)) { markAsset(before); if (state.film.items.length) { pose(); state.shown = -1; update(); } }   // stay on the machine that is loaded
    throw error;
  }
  if (request !== state.request) return;                      // another machine was chosen meanwhile
  state.film = film; state.raw = new Uint16Array(raw); state.frames = new Map();
  state.shown = -1;
  if (!film.items.length) return showEmpty();
  $("empty").hidden = true;
  for (const part of ["readout", "controls", "film", "scale", "progression"]) $(part).hidden = false;
  drawRibbon(); drawProgression();
  const last = film.items.length - 1;
  $("film").hidden = !last;                                    // one photo has no timeline
  const wanted = known(showInspection) ? film.items.findIndex((i) => i.id === showInspection) : -1;
  state.target = wanted >= 0 ? wanted : last;
  // The one opening moment: the motor heats up from its first photo to its last.
  const replay = stage && !document.hidden && wanted < 0 && film.frames > 5 && !stage.reduced.matches;
  state.position = replay ? 0 : state.target;
  if (replay) state.playing = { from: 0, to: last, time: 0, length: 3.2, opening: true };
  pose(); layout(); update();
});

function showEmpty() {
  for (const part of ["readout", "controls", "film", "scale", "progression"]) $(part).hidden = true;
  stage?.set({ show: 0 }); $("marks").replaceChildren(); $("picture").hidden = true; $("wait").hidden = true; clearTimeout(waiting); $("picture").dataset.for = ""; $("spot").hidden = true;
  const none = !state.fleet.length;
  $("empty").hidden = false;
  $("empty").replaceChildren(el("h2", {}, none ? "Add your first machine" : "No photos yet"),
    el("p", {}, none ? "Give it a name, then upload a thermal photo to see its temperatures." : "Upload the original FLIR photo to see where this machine is hot."),
    el("button", { class: "solid", onclick: () => (none ? openAsset() : openUpload()) }, none ? "Add equipment" : "New inspection"),
    ...(none ? [] : [el("button", { class: "link", onclick: askRemove }, "Remove this equipment")]));
}

// ------------------------------------------------------------- the stage

function frame(index) {
  const n = state.film.items[index]?.frame;
  if (!known(n)) return null;
  if (!state.frames.has(n)) {
    const size = Stage.W * Stage.H, out = new Float32Array(size), from = n * size;
    for (let i = 0; i < size; i++) out[i] = state.raw[from + i] / 80 - 60;
    state.frames.set(n, out);
  }
  return state.frames.get(n);
}
// During the opening only the picture plays: the readings show the latest photo from the start.
const shownIndex = () => state.compare ? state.compare.b : state.playing?.opening ? state.playing.to : Math.round(state.position);
const item = () => state.film?.items[shownIndex()];

function onFrame(dt) {
  if (!state.film?.items.length) return false;
  let moving = false;
  if (!state.compare) {
    const last = state.film.items.length - 1;
    if (state.playing) {
      const p = state.playing; p.start ??= performance.now(); p.time = (performance.now() - p.start) / 1000;
      const t = clamp(p.time / p.length, 0, 1), eased = t * t * (3 - 2 * t);
      state.position = p.from + (p.to - p.from) * eased; state.target = p.to; moving = true;
      if (t >= 1) { state.position = p.to; pause(); }
    } else {
      const gap = state.target - state.position;
      if (Math.abs(gap) > 0.002) { state.position += gap * (stage.reduced.matches ? 1 : 1 - Math.exp(-dt * 11)); moving = true; }
      else state.position = state.target;
    }
    state.position = clamp(state.position, 0, last);
    const i = Math.floor(state.position), j = Math.min(last, i + 1), a = frame(i), b = frame(j);
    if (a || b) stage.frames(a || b, b || a, state.position - i);
  }
  update(moving);
  return moving;
}

function update(moving = false) {
  moving ||= Boolean(state.playing);
  const now = item();
  if (!now) return;
  const index = shownIndex(), count = state.film.items.length;
  place($("headB"), state.compare ? state.compare.b : state.position, count, now);
  if (state.compare) place($("headA"), state.compare.a, count, state.film.items[state.compare.a]);
  if (index !== state.shown) {
    state.shown = index;
    if (!state.compare) drawReadout(now);
    if (!moving) showPicture();
    drawModes(now);
    // A photo without temperatures has no surface to show.
    $("scale").style.visibility = known(now.frame) ? "" : "hidden";
    if (stage) stage.goal.show = state.playing || known(now.frame) ? 1 : 0;
  }
  if (!moving && $("picture").dataset.for !== pictureKey()) showPicture();
  drawMarks(moving); drawSpot();
}
function place(head, position, count, shown) {
  head.style.left = `${100 * (position + 0.5) / count}%`;
  head.setAttribute("aria-valuemax", count); head.setAttribute("aria-valuenow", Math.round(position) + 1);
  head.setAttribute("aria-valuetext", `${day(shown.captured_at)}, ${loadName(shown)}`);
}

function layout() {
  const box = $("stage").getBoundingClientRect(), r = $("surface").getBoundingClientRect(), view = { x: r.left - box.left, y: r.top - box.top, w: r.width, h: r.height };
  // The field fades at its rim, so it may run a little under the side columns.
  // Only on the left: the hot shaft end sits on the right and must stay clear of the readings.
  const lean = innerWidth > 1020 ? 0.06 : 0;
  stage?.fit({ x: view.x - view.w * lean, y: view.y, w: view.w, h: view.h });
  const size = Math.min(view.w / 1.6, view.h / 1.2) * 0.98, p = $("picture").style;
  p.width = `${size * 1.6}px`; p.height = `${size * 1.2}px`;
  p.left = `${view.x + view.w / 2 - size * 0.8}px`; p.top = `${view.y + view.h / 2 - size * 0.6}px`;
}

const MODES = { relief: "Relief", flat: "Flat", photo: "Photo" }, CLASSIFIED = { photo: "Photo", gradcam: "Grad-CAM" }, COMPARE = { wipe: "Wipe", difference: "Difference" };
function drawModes(now) {
  const set = state.compare ? COMPARE : known(now.frame) ? MODES : CLASSIFIED;
  const chosen = state.compare ? state.compare.view : known(now.frame) ? state.mode : state.classified;
  if ($("modes").dataset.set !== Object.keys(set).join()) {
    $("modes").dataset.set = Object.keys(set).join();
    $("modes").replaceChildren(el("legend", { class: "hidden" }, "View"), ...Object.entries(set).map(([key, name]) =>
      el("label", {}, el("input", { type: "radio", name: "mode", value: key, onchange: () => setMode(key) }), el("span", {}, name))));
  }
  $("modes").querySelectorAll("input").forEach((input) => { input.checked = input.value === chosen; });
  $("compare").hidden = !stage || state.film.frames < 2 || (!state.compare && !known(now.frame));
  $("compare").textContent = state.compare ? "Stop comparing" : "Compare with an earlier photo";
}
const pose = () => stage?.set({ compare: 0, diff: 0, yaw: 0, ...(state.mode === "relief" ? { relief: 1, pitch: 0.82 } : { relief: 0, pitch: 0 }) });
function setMode(mode) {
  if (state.compare) { state.compare.view = mode; return showComparison(); }
  if (item() && !known(item().frame)) { state.classified = mode; showPicture(); return drawModes(item()); }
  state.mode = mode;
  pose();
  showPicture();
  if (item()) drawModes(item());
}
function pictureKey() {
  const now = item();
  if (!now || state.compare) return "";
  const kind = !known(now.frame) ? (state.classified === "gradcam" && now.classification ? "gradcam" : "photo") : !stage ? (state.mode === "photo" ? "photo" : "overlay") : state.mode === "photo" ? "photo" : "";
  return kind && `${now.id}/image/${kind}`;
}
let waiting;
function showPicture() {
  const key = pictureKey(), image = $("picture");
  image.dataset.for = key;
  clearTimeout(waiting); $("wait").hidden = true;
  image.classList.remove("on");
  if (!key) return;
  waiting = setTimeout(() => { $("wait").textContent = key.endsWith("gradcam") ? "Drawing the Grad-CAM map…" : "Loading the photo…"; $("wait").hidden = false; }, 500);
  const done = () => { clearTimeout(waiting); $("wait").hidden = true; };
  const next = new Image();
  next.onload = () => { if (image.dataset.for === key) { done(); image.src = next.src; image.alt = "Photo from this inspection"; image.hidden = false; requestAnimationFrame(() => image.classList.add("on")); } };
  next.onerror = () => { if (image.dataset.for === key) { done(); toast("This picture could not be loaded."); } };
  // The version keeps a cached picture of a deleted inspection from coming back.
  next.src = `/api/inspections/${key}?v=${encodeURIComponent(item().captured_at + item().source_name)}`;
}

function drawMarks(moving) {
  const now = item(), s = now?.measured.shapes, marks = $("marks");
  if (!stage || moving || state.compare || !s || state.mode === "photo" || !known(now.frame)) { marks.style.opacity = 0; return; }
  marks.style.opacity = 1; marks.style.transition = "opacity .4s";
  const outer = $("stage").getBoundingClientRect(), inner = $("surface").getBoundingClientRect();
  const box = { left: inner.left - outer.left, right: inner.right - outer.left };
  const camera = stage.camera(), at = ([x, y]) => stage.project((x + 0.5) / Stage.W, (y + 0.5) / Stage.H, camera);
  const path = (points) => `M${points.map((p) => at(p).map((v) => v.toFixed(1)).join(" ")).join("L")}Z`;
  const label = (point, text, up = 56) => {
    const [x, y] = at(point), half = text.length * 4.4;
    const tx = clamp(x, box.left + half, box.right - half);     // never over the readings
    return [svg("line", { x1: x, y1: y, x2: x, y2: y - up + 6 }), svg("text", { x: tx, y: y - up, "text-anchor": "middle" }, text)];
  };
  marks.replaceChildren(
    ...(s.body ? [svg("path", { d: path(s.body) })] : []),
    ...s.hotspots.flatMap((h) => [svg("path", { class: "hot", d: path(h.outline) }), ...label(h.xy, `Hotspot ${deg(h.peak_c)}`)]),
    ...s.external.slice(0, 1).flatMap((h) => label(h.xy, `Shaft end ${deg(h.peak_c)}`)));
}

function drawSpot() {
  const p = state.pointer, spot = $("spot");
  const covered = !stage || (state.mode === "photo" && !state.compare) || !known(item()?.frame);
  const hit = p && !covered && !state.turning && stage.pick(p.x, p.y);
  spot.hidden = !hit;
  if (!hit) return;
  const [x, y] = stage.project(hit.u, hit.v);
  spot.style.transform = `translate(${x}px, ${y}px)`;
  let text = deg(stage.temperature(hit.u, hit.v));
  if (state.compare?.view === "difference") {
    const d = state.compare.field?.[Math.floor(hit.v * 119.99) * 160 + Math.floor(hit.u * 159.99)];
    text = known(d) && d > -900 ? signed(d) : "Outside the motor";
  }
  spot.firstChild.textContent = text;
}

// pointer: read, turn, wipe
const surface = $("surface");
const local = (e) => { const r = $("stage").getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top }; };
function wipeTo(e) {
  const hit = stage.pick(local(e).x, stage.view.y + stage.view.h / 2);
  if (hit) stage.set({ wipe: hit.u });
}
surface.addEventListener("pointerdown", (e) => {
  if (!stage || !state.film) return;
  state.pointer = local(e);
  if (state.compare) { if (state.compare.view === "wipe") wipeTo(e); }
  else if (state.mode === "relief") { state.turning = { x: e.clientX, y: e.clientY, yaw: stage.goal.yaw, pitch: stage.goal.pitch, moved: false }; surface.setPointerCapture(e.pointerId); }
  stage.wake();
});
surface.addEventListener("pointermove", (e) => {
  if (!stage || !state.film) return;
  state.pointer = local(e);
  const t = state.turning;
  if (t) {
    const dx = e.clientX - t.x, dy = e.clientY - t.y;
    if (t.moved || Math.hypot(dx, dy) > 5) {
      t.moved = true; surface.classList.add("turning");
      stage.set({ yaw: clamp(t.yaw - dx * 0.006, -1, 1), pitch: clamp(t.pitch - dy * 0.005, 0.1, 1.15) });
    }
  } else if (state.compare?.view === "wipe") wipeTo(e);
  stage.wake();
});
const release = () => { state.turning = null; surface.classList.remove("turning"); stage?.wake(); };
surface.addEventListener("pointerup", release);
surface.addEventListener("pointercancel", () => { state.pointer = null; release(); });
surface.addEventListener("pointerleave", () => { if (!state.turning) { state.pointer = null; stage?.wake(); } });
surface.addEventListener("dblclick", () => !state.compare && state.mode === "relief" && stage?.set({ yaw: 0, pitch: 0.82 }));
surface.addEventListener("keydown", (e) => {
  const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
  if (!step || !stage || !state.film) return;
  if (state.compare?.view === "wipe") { if (!step[0]) return; stage.set({ wipe: clamp(stage.goal.wipe + step[0] * 0.05, 0, 1) }); }
  else if (!state.compare && state.mode === "relief") stage.set({ yaw: clamp(stage.goal.yaw - step[0] * 0.12, -1, 1), pitch: clamp(stage.goal.pitch - step[1] * 0.1, 0.1, 1.15) });
  else return;
  e.preventDefault();
});

// --------------------------------------------------------------- readout

function drawReadout(now) {
  const m = now.measured, a = now.assessment, c = now.classification, row = state.fleet.find((r) => r.id === state.asset);
  const latest = now.id === state.film.condition.latest?.id, level = c ? c.level : a.level;
  const heat = (name, value) => known(value) && [el("dt", {}, name), el("dd", {}, el("i", { style: `--heat:${Heat.css(value)}` }), deg(value))];
  const plain = (name, value) => [el("dt", {}, name), el("dd", {}, value)];
  const parts = [];
  if (c) {
    parts.push(el("div", { class: "health" }, el("b", { style: "font-size:64px" }, c.predicted_class), el("span", {}, el("strong", {}, c.severity), "fault class")),
      el("p", { class: "do" }, `${c.reason}${row?.condition.classified && now === state.film.items.findLast((i) => i.classification) ? ` ${row.action}` : ""}`),
      el("dl", { class: "pairs" }, plain("Component", c.component), plain("Model confidence", `${Math.round(100 * c.confidence)}%`)),
      el("p", { class: "fine" }, a.reason));
  } else {
    parts.push(el("div", { class: "health" }, el("b", {}, a.score ?? "–"),
      el("span", {}, el("strong", {}, a.rated ? a.severity : "Not rated"), a.rated ? "health out of 100" : "no motor found")));
    if (latest && row?.why.length && !row.condition.classified) parts.push(el("p", { class: "do" }, row.action));
    parts.push(el("dl", { class: "pairs" }, heat("Housing, hottest", m.body_max_c), heat("Shaft end, hottest", m.external_peak_c), heat("Room", m.ambient_c)));
    const found = a.findings.filter((f) => f.level > 0);
    parts.push(a.rated ? (found.length ? el("ul", { class: "found" }, found.map((f) => el("li", { class: `l${f.level}` }, el("strong", {}, `${f.name}: ${LEVELS[f.level]}`), el("span", {}, f.detail))))
      : el("p", { class: "fine" }, "Every reading is in the healthy range.")) : el("p", { class: "fine" }, m.note || a.reason));
    if (now.load_source === "estimated") parts.push(el("p", { class: "fine" }, "The load is estimated from temperature. Medium and full load are easily confused, so enter the real load when you know it."));
  }
  parts.push(el("p", { class: "fine", style: "margin-top:14px" }, `${day(now.captured_at)}. ${loadName(now)}. `,
    el("button", { class: "link", onclick: () => askDelete(now) }, "Delete")));
  $("readout").className = `l${level}`;
  $("readout").replaceChildren(...parts);
}
const LEVELS = ["Normal", "Minor", "Moderate", "Serious", "Critical"];

// -------------------------------------------------------------- timeline

function drawRibbon() {
  const items = state.film.items, canvas = $("ribbon"), pen = canvas.getContext("2d");
  canvas.width = items.length; canvas.height = Stage.W;
  const image = pen.createImageData(items.length, Stage.W);
  items.forEach((_, n) => {
    const data = frame(n);
    for (let x = 0; x < Stage.W; x++) {
      let peak = -100;
      if (data) for (let y = 12; y < Stage.H - 12; y++) peak = Math.max(peak, data[y * Stage.W + x]);
      const c = data ? Math.round(Heat.level(peak) * 255) * 4 : 0, at = (x * items.length + n) * 4;
      if (!data) { image.data.set([42, 27, 77, 255], at); continue; }
      image.data.set(Heat.table.subarray(c, c + 4), at);
    }
  });
  pen.putImageData(image, 0, 0);
  const starts = items.flatMap((it, i) => (i === 0 || isGap(items[i - 1], it) ? [i] : []));
  $("runs").replaceChildren(...starts.map((s, k) => {
    const end = starts[k + 1] ?? items.length;
    return el("span", { style: `left:${100 * s / items.length}%;width:${100 * (end - s) / items.length}%` }, items[s].load ? LOADS[items[s].load] : "Load unknown", el("i", {}, `, ${clock(items[s].captured_at)}`));
  }));
}
const isGap = (a, b) => a.load !== b.load || new Date(b.captured_at) - new Date(a.captured_at) > 1.8e6;

function pause() { state.playing = false; $("playIcon").setAttribute("d", "M6 3.5v13l11-6.5z"); $("play").setAttribute("aria-label", "Play the timeline"); }
$("play").addEventListener("click", () => {
  if (!state.film?.items.length) return;
  if (state.playing) { state.target = Math.round(state.position); pause(); return; }
  stopCompare();
  const last = state.film.items.length - 1, from = state.position >= last - 0.5 ? 0 : state.position;
  if (!stage || stage.reduced.matches) { go(from === 0 && state.target === last ? 0 : Math.min(last, state.target + 1)); return; }
  state.playing = { from, to: last, time: 0, length: Math.max(1, 9 * (last - from) / Math.max(1, last)) };
  $("playIcon").setAttribute("d", "M5 3.5h3.6v13H5zM11.4 3.5H15v13h-3.6z"); $("play").setAttribute("aria-label", "Pause the timeline");
  stage.wake();
});
function go(index, which = "b") {
  const last = state.film.items.length - 1;
  index = clamp(Math.round(index), 0, last);
  if (state.compare) {
    const other = which === "a" ? state.compare.b : state.compare.a;
    if (index === other || !known(state.film.items[index].frame) || state.compare[which] === index) return;
    state.compare[which] = index; showComparison();
  } else {
    pause(); state.target = index;
    if (stage) stage.wake(); else { state.position = index; update(); }
  }
}
let dragging = null;
$("track").addEventListener("pointerdown", (e) => {
  if (!state.film?.items.length) return;
  const at = trackIndex(e);
  dragging = state.compare && Math.abs(at - state.compare.a) < Math.abs(at - state.compare.b) ? "a" : "b";
  $("track").setPointerCapture(e.pointerId); go(at, dragging);
});
$("track").addEventListener("pointermove", (e) => dragging && go(trackIndex(e), dragging));
for (const end of ["pointerup", "pointercancel"]) $("track").addEventListener(end, () => { dragging = null; });
function trackIndex(e) { const r = $("track").getBoundingClientRect(); return (e.clientX - r.left) / r.width * state.film.items.length - 0.5; }
for (const which of ["a", "b"]) $(which === "a" ? "headA" : "headB").addEventListener("keydown", (e) => {
  const last = state.film.items.length - 1, now = state.compare ? state.compare[which] : state.target;
  const next = { ArrowLeft: now - 1, ArrowDown: now - 1, ArrowRight: now + 1, ArrowUp: now + 1, PageDown: now - 10, PageUp: now + 10, Home: 0, End: last }[e.key];
  if (known(next)) { e.preventDefault(); go(next, which); }
});

// ------------------------------------------------------------ comparison

$("compare").addEventListener("click", () => {
  if (state.compare) { const b = state.compare.b; stopCompare(); state.position = state.target = b; pose(); update(); return; }
  pause();
  const items = state.film.items, usable = items.map((x, i) => i).filter((i) => known(items[i].frame));
  let b = Math.round(state.target);
  if (!known(items[b].frame)) b = usable.at(-1);
  // Like with like: the first photo at the same load, when there is one.
  let a = usable.find((i) => i !== b && i < b && items[i].load === items[b].load && items[i].measured.motor_found) ?? usable.find((i) => i !== b);
  if (a > b) [a, b] = [b, a];
  state.compare = { a, b, view: "wipe" };
  state.position = state.target = b;
  $("headA").hidden = false; $("stage").classList.add("comparing");
  if (state.mode === "photo") state.mode = "relief";
  showPicture(); showComparison();
});
function stopCompare() {
  if (!state.compare) return;
  state.compare = null; state.shown = -1; $("headA").hidden = true; $("stage").classList.remove("comparing");
  stage?.set({ compare: 0, diff: 0 });
}
let compareTimer;
function showComparison() {
  const c = state.compare;
  c.token = (c.token || 0) + 1; c.field = null;
  stage.frames(frame(c.a), frame(c.b), 1);
  stage.set({ compare: c.view === "wipe" ? 1 : 0, relief: c.view === "wipe" ? 0.5 : 1, pitch: c.view === "wipe" ? 0.3 : 0.7, yaw: 0, ...(c.view === "wipe" ? { diff: 0 } : {}) });
  update(); drawModes(item());
  clearTimeout(compareTimer);
  compareTimer = setTimeout(() => loadComparison(c, c.token), 160);
}
async function loadComparison(c, token) {
  const early = state.film.items[c.a], late = state.film.items[c.b], query = `before=${early.id}&after=${late.id}`;
  const current = () => state.compare === c && c.token === token;
  const head = [el("div", { class: "health" }, el("span", {}, el("strong", {}, "Then and now"), `${day(early.captured_at)}, ${loadName(early).toLowerCase()}`, el("br"), `${day(late.captured_at)}, ${loadName(late).toLowerCase()}`))];
  try {
    const r = await api(`/api/compare?${query}`);
    const field = c.view === "difference" ? new Float32Array(await api(`/api/compare/field?${query}`, undefined, "binary")) : null;
    if (!current()) return;
    if (field) { c.field = field; stage.difference(field, r.scale_c); stage.set({ diff: 1 }); }
    $("readout").className = `l${late.assessment.level}`;
    $("readout").replaceChildren(...head,
      el("dl", { class: "pairs" }, ...[["Housing", signed(r.housing_change_c)], ["Largest local rise", signed(r.largest_rise_c)], ["Shaft end", signed(r.shaft_end_change_c)], ["Room", signed(r.ambient_change_c)],
        ["Health", known(r.health_change) ? signed(r.health_change, " points") : "–"]].flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, v)])),
      ...r.warnings.map((w) => el("p", { class: "fine", style: "margin-bottom:10px" }, w)),
      el("p", { class: "fine" }, c.view === "wipe" ? "Move across the motor to wipe from the earlier photo (left) to the later one (right)."
        : `Raised and orange is hotter, sunken and blue is cooler, up to ${r.scale_c.toFixed(0)} °C. The room temperature of each photo is removed first.`));
  } catch (error) {
    if (!current()) return;
    stage.set({ diff: 0 });
    $("readout").replaceChildren(...head, el("p", { class: "do" }, error.message), el("p", { class: "fine" }, "Move one of the two markers to choose another photo."));
  }
}

// ----------------------------------------------------------- progression

function drawProgression() {
  const { items, progression: p } = state.film;
  $("trend").textContent = p.message + (known(p.days_to_limit) ? ` At this rate the housing reaches its surface limit in about ${p.days_to_limit} days.` : "");
  drawCharts();
  const heads = ["Taken", "Load", "Health", "Severity", "Housing", "Shaft end", "Room", ""];
  $("table").replaceChildren(el("table", {}, el("thead", {}, el("tr", {}, heads.map((h) => el("th", {}, h)))),
    el("tbody", {}, items.map((r, i) => el("tr", {}, [day(r.captured_at), loadName(r), r.assessment.score ?? "–", r.classification?.severity ?? r.assessment.severity,
      deg(r.measured.body_max_c), deg(r.measured.external_peak_c), deg(r.measured.ambient_c)].map((v) => el("td", {}, String(v))),
      el("td", {}, el("button", { class: "link", onclick: () => reveal(i) }, "Show")))))));
}
function reveal(index) { stopCompare(); pose(); go(index); scrollTo({ top: 0 }); $("headB").focus({ preventScroll: true }); }
function drawCharts() {
  $("charts").replaceChildren(
    chart("Hottest point on the housing", (i) => i.measured.body_max_c, deg, null, true),
    chart("Hottest point at the shaft end", (i) => i.measured.external_peak_c, deg, null, true),
    chart("Health score", (i) => i.assessment.score, (v) => `${v} of 100`, [0, 100], false));
}
let chartNumber = 0;
function chart(title, read, format, range, heat) {
  const rows = state.film.items.map((i, index) => ({ i, index, v: read(i) })).filter((r) => known(r.v));
  const card = el("figure", { class: "chart" }, el("h3", {}, title));
  if (rows.length < 2) { card.append(el("p", { class: "fine" }, "At least two readings are needed for a line.")); return card; }
  const W = Math.max(280, $("charts").clientWidth), H = 190, L = 46, R = 12, T = 26, B = 26, values = rows.map((r) => r.v);
  let [low, high] = range || [Math.min(...values), Math.max(...values)];
  if (!range) { const pad = Math.max(2, (high - low) * 0.08); low = Math.floor(low - pad); high = Math.ceil(high + pad); }
  const x = (n) => L + n / (rows.length - 1) * (W - L - R), y = (v) => T + (1 - (v - low) / (high - low)) * (H - T - B);
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img", tabindex: 0,
    "aria-label": `${title}. First ${format(values[0])}, last ${format(values.at(-1))}, highest ${format(Math.max(...values))}. Use the arrow keys to read values, Enter to show a photo.` });
  let stroke = "var(--l0)";
  if (heat) {                      // the line is drawn in the colour of its own temperature
    const id = `heat${chartNumber++}`, gradient = svg("linearGradient", { id, gradientUnits: "userSpaceOnUse", x1: 0, x2: 0, y1: y(low), y2: y(high) });
    for (let k = 0; k <= 10; k++) gradient.append(svg("stop", { offset: k / 10, "stop-color": Heat.css(Math.max(27, low + (high - low) * k / 10)) }));
    plot.append(gradient); stroke = `url(#${id})`;
  }
  for (const v of [low, (low + high) / 2, high]) plot.append(svg("line", { class: "grid", x1: L, x2: W - R, y1: y(v), y2: y(v) }), svg("text", { x: L - 10, y: y(v) + 5, "text-anchor": "end" }, Math.round(v)));
  let d = "", lastLabel = -200;
  rows.forEach((r, n) => {
    const start = n === 0 || isGap(rows[n - 1].i, r.i);
    if (start) {
      if (n) plot.append(svg("line", { class: "gap", x1: x(n - 0.5), x2: x(n - 0.5), y1: T, y2: H - B }));
      if (x(n) - lastLabel > 110) { plot.append(svg("text", { x: x(n) + 4, y: 15 }, r.i.load ? LOADS[r.i.load] : "Load unknown"), svg("text", { x: x(n) + 4, y: H - 6 }, clock(r.i.captured_at))); lastLabel = x(n); }
    }
    d += `${start ? "M" : "L"}${x(n).toFixed(1)} ${y(r.v).toFixed(1)}${start ? "h.01" : ""}`;
  });
  const dot = svg("circle", { r: 7, visibility: "hidden" }), hair = svg("line", { class: "gap", y1: T, y2: H - B, visibility: "hidden" }), tip = el("div", { class: "tip", hidden: true });
  plot.append(hair, svg("path", { d, stroke }), dot);
  let at = rows.length - 1;
  const point = (n) => {
    at = clamp(n, 0, rows.length - 1);
    dot.setAttribute("cx", x(at)); dot.setAttribute("cy", y(rows[at].v)); hair.setAttribute("x1", x(at)); hair.setAttribute("x2", x(at));
    dot.setAttribute("visibility", "visible"); hair.setAttribute("visibility", "visible");
    tip.replaceChildren(el("b", {}, format(rows[at].v)), `${day(rows[at].i.captured_at)}, ${loadName(rows[at].i).toLowerCase()}`);
    tip.hidden = false;
    const px = x(at) / W * plot.clientWidth;
    tip.style.left = `${clamp(px + 14 + tip.offsetWidth > card.clientWidth ? px - tip.offsetWidth - 14 : px + 14, 0, Math.max(0, card.clientWidth - tip.offsetWidth))}px`;
  };
  const leave = () => { tip.hidden = true; dot.setAttribute("visibility", "hidden"); hair.setAttribute("visibility", "hidden"); };
  const from = (e) => { const r = plot.getBoundingClientRect(); return Math.round(((e.clientX - r.left) / r.width * W - L) / (W - L - R) * (rows.length - 1)); };
  plot.addEventListener("pointermove", (e) => point(from(e)));
  plot.addEventListener("pointerleave", leave); plot.addEventListener("blur", leave);
  plot.addEventListener("focus", () => plot.matches(":focus-visible") && point(at));
  plot.addEventListener("click", (e) => { point(from(e)); reveal(rows[at].index); });
  plot.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") point(at - 1); else if (e.key === "ArrowRight") point(at + 1); else if (e.key === "Enter") reveal(rows[at].index); else return;
    e.preventDefault();
  });
  card.append(plot, tip);
  return card;
}

// --------------------------------------------------------------- dialogs

document.querySelectorAll("[data-close]").forEach((b) => b.addEventListener("click", () => b.closest("dialog").close()));
function submit(form, work) {
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = form.querySelector(".solid"), problem = form.querySelector(".error"), text = button.textContent;
    if (button.disabled) return;
    const cancel = form.querySelector("[data-close]");
    problem.hidden = true; button.disabled = cancel.disabled = true;
    try { await work(form, button); }
    catch (error) { problem.textContent = error.message; problem.hidden = false; problem.scrollIntoView({ block: "nearest" }); }
    finally { button.disabled = cancel.disabled = false; button.textContent = text; }
  });
}
// While something is being saved the dialog stays, so its answer lands where it belongs.
document.querySelectorAll("dialog").forEach((d) => d.addEventListener("cancel", (e) => { if (d.querySelector(".solid").disabled) e.preventDefault(); }));
function openDialog(id) { const d = $(id); d.querySelector(".error").hidden = true; if (!d.open) d.showModal(); }
function openAsset() { $("assetForm").reset(); openDialog("assetDialog"); }
function openUpload(files) {
  if ($("analyse").disabled) return;                           // still saving the previous photo
  if (!state.fleet.length) { toast("Add the equipment first, then its photos."); return openAsset(); }
  $("uploadForm").reset();
  if (files) $("file").files = files;
  if (known(state.asset)) $("uploadAsset").value = state.asset;
  chosen(); openDialog("uploadDialog");
}
$("openAsset").addEventListener("click", openAsset);
$("openUpload").addEventListener("click", () => openUpload());

function chosen() {
  const file = $("file").files[0], preview = $("preview");
  $("fileName").textContent = file ? file.name : "Choose the original FLIR photo, or drop it anywhere on the page";
  if (preview.src) URL.revokeObjectURL(preview.src);
  preview.removeAttribute("src"); preview.hidden = true;
  if (file) { preview.onload = () => { preview.hidden = false; }; preview.src = URL.createObjectURL(file); }
}
$("file").addEventListener("change", chosen);
let depth = 0;
const hasFiles = (e) => [...(e.dataTransfer?.types || [])].includes("Files");
addEventListener("dragenter", (e) => { if (hasFiles(e)) { depth++; document.body.classList.add("dropping"); } });
addEventListener("dragleave", (e) => { if (hasFiles(e) && --depth <= 0) { depth = 0; document.body.classList.remove("dropping"); } });
addEventListener("dragover", (e) => hasFiles(e) && e.preventDefault());
addEventListener("drop", (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault(); depth = 0; document.body.classList.remove("dropping");
  if (e.dataTransfer.files.length) openUpload(e.dataTransfer.files);
});

submit($("uploadForm"), async (form, button) => {
  button.textContent = "Reading temperatures…";
  const saved = await api("/api/inspections", { method: "POST", body: new FormData(form) });
  $("uploadDialog").close();
  await loadFleet(); await selectAsset(saved.asset_id, saved.id);
  scrollTo({ top: 0 }); toast("Inspection saved.");
});
submit($("assetForm"), async (form) => {
  const data = Object.fromEntries(new FormData(form));
  const saved = await api("/api/assets", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...data, criticality: Number(data.criticality) }) });
  $("assetDialog").close();
  await loadFleet(); await selectAsset(saved.id); toast("Equipment added.");
});
let deleting = null;                                          // an inspection, or an asset
function askRemove() {
  const row = state.fleet.find((r) => r.id === state.asset);
  deleting = { asset: row };
  $("deleteTitle").textContent = "Remove this equipment?"; $("deleteButton").textContent = "Remove equipment";
  $("deleteText").textContent = `${row.name}${row.inspections ? ` and its ${row.inspections === 1 ? "one inspection" : `${row.inspections} inspections`}` : ""} will be removed. This cannot be undone.`;
  openDialog("deleteDialog");
}
$("removeAsset").addEventListener("click", askRemove);
function askDelete(now) {
  deleting = now;
  $("deleteTitle").textContent = "Delete this inspection?"; $("deleteButton").textContent = "Delete inspection";
  $("deleteText").textContent = `${day(now.captured_at)}, ${loadName(now).toLowerCase()}. This cannot be undone.`;
  openDialog("deleteDialog");
}
submit($("deleteForm"), async () => {
  if (deleting.asset) {
    await api(`/api/assets/${deleting.asset.id}`, { method: "DELETE" });
    $("deleteDialog").close();
    await loadFleet(); await selectAsset(state.fleet[0]?.id); scrollTo({ top: 0 }); toast("Equipment removed.");
    return;
  }
  const index = state.film.items.findIndex((i) => i.id === deleting.id), next = state.film.items[index + 1] || state.film.items[index - 1];
  await api(`/api/inspections/${deleting.id}`, { method: "DELETE" });
  $("deleteDialog").close();
  await loadFleet(); await selectAsset(state.asset, next?.id); toast("Inspection deleted.");
});

// ----------------------------------------------------------------- start

try { stage = new Stage($("field"), onFrame); }
catch (error) { console.warn(error); $("field").hidden = true; delete MODES.relief; state.mode = "flat"; }

const bar = $("scale").firstElementChild;
bar.style.background = `linear-gradient(90deg, ${Array.from({ length: 21 }, (_, i) => `rgb(${[...Heat.table.subarray(Math.round(i / 20 * 255) * 4, Math.round(i / 20 * 255) * 4 + 3)].join(" ")}) ${i * 5}%`).join(", ")})`;
for (const c of [18, 30, 40, 55, 300]) $("scale").append(el("span", { style: `left:${100 * Heat.level(c)}%` }, c === 18 ? "18 °C" : String(c)));

let resizing;
new ResizeObserver(() => {
  layout(); stage?.wake();
  clearTimeout(resizing); resizing = setTimeout(() => state.film?.items.length && !$("progression").hidden && drawCharts(), 160);
}).observe($("surface"));

(async () => {
  try { await loadFleet(); await selectAsset(state.fleet[0]?.id); }
  catch (error) {
    showEmpty();
    $("empty").replaceChildren(el("h2", {}, "The data could not be loaded"), el("p", {}, error.message), el("button", { class: "solid", onclick: () => location.reload() }, "Try again"));
  }
})();
