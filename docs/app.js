{
'use strict';
const $ = id => document.getElementById(id);
const store = {
  get(k, d) { try { const v = localStorage.getItem('es.' + k); return v == null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem('es.' + k, JSON.stringify(v)); } catch {} },
};
const wrap = a => ((((a + 180) % 360) + 360) % 360) - 180;

// ------------------------------------------------------------ settings
const settings = Object.assign({ steady: 1, enhance: true, denoise: true, wb: true, contrast: 1, sharpen: 1 }, store.get('settings', {}));
const OPTS = {
  steady: [['Off', 0], ['Smooth', 1], ['Hold', 2]],
  enhance: [['Off', false], ['On', true]],
  denoise: [['Off', false], ['On', true]],
  wb: [['Off', false], ['Auto', true]],
  contrast: [['Off', 0], ['Low', 1], ['High', 2]],
  sharpen: [['Off', 0], ['Low', 1], ['High', 2], ['Focus boost', 3]],
};
function renderSettings() {
  document.querySelectorAll('.seg[data-k]').forEach(seg => {
    const k = seg.dataset.k;
    seg.innerHTML = OPTS[k].map(([label, v], i) =>
      `<button data-i="${i}" aria-pressed="${settings[k] === v}">${label}</button>`).join('');
  });
}
document.querySelectorAll('.seg[data-k]').forEach(seg => seg.addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  settings[seg.dataset.k] = OPTS[seg.dataset.k][+b.dataset.i][1];
  store.set('settings', settings); renderSettings();
}));
renderSettings();

const VIEWS = ['circle', 'fill', 'full'], VIEW_LABEL = { circle: 'Circle', fill: 'Fill', full: 'Full' };
let view = store.get('view', 'circle'); if (!VIEWS.includes(view)) view = 'circle';
// offset: your own rotation of the picture (degrees). It applies locked or not,
// and the lock keeps it, so you can level the picture first and then lock.
let offset = +store.get('offset', 0) || 0, zoom = 1, panX = 0, panY = 0, guideUntil = 0;
const rot = () => (locked ? angle : 0) + offset;

// ---------------------------------------------------------------- state
const video = document.createElement('video');
video.muted = true; video.playsInline = true; video.autoplay = true;
video.style.cssText = 'position:absolute;width:1px;height:1px;opacity:0;pointer-events:none';
document.body.append(video);
const grab = document.createElement('canvas'), gctx = grab.getContext('2d', { willReadFrequently: true });
const proc = document.createElement('canvas'), pctx = proc.getContext('2d');
const cv = $('view'), ctx = cv.getContext('2d');
const worker = new Worker('worker.js');
let stream = null, running = false, busy = false, wantLock = false, wantUnlock = false;
let locked = false, angle = 0, status = 'unlocked', flowN = 0, keyN = 0, ms = 0;
let fps = 0, nRes = 0, tFps = performance.now(), rawHeld = false, hud = true;
let haveFrame = false, recorder = null, chunks = [];
const steady = new Vision.ShiftStabilizer();
let shift = { x: 0, y: 0 }, wasLocked = false;

// ------------------------------------------------------------- drawing
function fit() {
  const r = cv.getBoundingClientRect(), d = devicePixelRatio || 1;
  cv.width = Math.round(r.width * d); cv.height = Math.round(r.height * d);
  redraw();
}
new ResizeObserver(fit).observe($('stage'));

function draw(src, w, h, rotDeg, sh) {
  const W = cv.width, H = cv.height, d = devicePixelRatio || 1;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = '#000'; ctx.fillRect(0, 0, W, H);
  let base = view === 'circle' ? Math.min(W, H) / Math.min(w, h) : Math.min(W / w, H / h);
  const s = base * zoom;
  ctx.save();
  ctx.translate(W / 2 + panX * d, H / 2 + panY * d);
  ctx.beginPath();
  if (view === 'circle') ctx.arc(0, 0, Math.min(w, h) / 2 * s, 0, Math.PI * 2);
  else if (view === 'fill') ctx.rect(-w / 2 * s, -h / 2 * s, w * s, h * s);
  else ctx.rect(-W, -H, 2 * W, 2 * H);
  ctx.clip();
  const z = (view === 'fill' ? Math.hypot(w, h) / Math.min(w, h) : 1) * (sh ? Vision.ShiftStabilizer.ZOOM : 1);
  if (sh) ctx.translate(sh.x * s * z, sh.y * s * z);
  ctx.rotate(-rotDeg * Math.PI / 180);
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(src, -w / 2 * s * z, -h / 2 * s * z, w * s * z, h * s * z);
  ctx.restore();
  // level guide while setting up (unlocked) or just after rotating
  if (!rawHeld && (!locked || performance.now() < guideUntil)) {
    const R = Math.min(w, h) / 2 * s, cx = W / 2 + panX * d, cy = H / 2 + panY * d;
    ctx.save();
    ctx.strokeStyle = 'rgba(255,79,0,.85)'; ctx.lineWidth = Math.max(1, d);
    ctx.setLineDash([10 * d, 8 * d]);
    ctx.beginPath();
    ctx.moveTo(cx - R, cy); ctx.lineTo(cx + R, cy);
    ctx.moveTo(cx, cy - R); ctx.lineTo(cx, cy + R);
    ctx.stroke();
    ctx.restore();
  }
}
function redraw() {
  if (rawHeld && video.videoWidth) draw(video, video.videoWidth, video.videoHeight, 0);
  else if (haveFrame) draw(proc, proc.width, proc.height, rot(), settings.steady ? shift : null);
}

function updateHud() {
  const h = $('hud');
  h.style.display = hud ? '' : 'none';
  const lost = status === 'lost';
  h.innerHTML = (locked
    ? `<b>Locked</b> · roll ${wrap(angle).toFixed(1)}° · <span class="${lost ? 'lost' : ''}">${lost ? 'lost, holding angle' : status}</span>`
    : `<b>Not locked</b> · twist or ⟲ ⟳ to level, then Lock`)
    + (offset ? ` · rotated ${offset > 0 ? '+' : ''}${offset.toFixed(1)}°` : '')
    + `<br>${fps.toFixed(0)} fps · ${ms.toFixed(0)} ms${rawHeld ? ' · <b>raw</b>' : ''}`;
  $('lock').setAttribute('aria-pressed', locked);
  $('lock').textContent = locked ? 'Unlock' : 'Lock level';
  const sc = $('scale');
  if (!locked || !hud) { sc.innerHTML = ''; return; }
  // roll scale: -180..180, pointer at the compensation angle
  let t = '<line x1="0" y1="11" x2="360" y2="11" stroke="#9a9ea6" stroke-width="1" vector-effect="non-scaling-stroke"/>';
  for (let a = -180; a <= 180; a += 30)
    t += `<line x1="${a + 180}" y1="${a % 90 ? 7 : 3}" x2="${a + 180}" y2="${a % 90 ? 15 : 19}" stroke="#9a9ea6" stroke-width="1" vector-effect="non-scaling-stroke"/>`;
  const p = wrap(angle + offset) + 180;
  t += `<line x1="${p}" y1="0" x2="${p}" y2="22" stroke="#ff4f00" stroke-width="3" vector-effect="non-scaling-stroke"/>`;
  sc.setAttribute('viewBox', '0 0 360 22'); sc.setAttribute('preserveAspectRatio', 'none');
  sc.innerHTML = t;
}

// ----------------------------------------------------------- pipeline
worker.onmessage = e => {
  const m = e.data;
  busy = false;
  if (proc.width !== m.w || proc.height !== m.h) { proc.width = m.w; proc.height = m.h; }
  pctx.putImageData(new ImageData(new Uint8ClampedArray(m.buf), m.w, m.h), 0, 0);
  haveFrame = true;
  ({ angle, locked, status, ms } = m); flowN = m.flow; keyN = m.key;
  if (locked !== wasLocked) { steady.reset(); wasLocked = locked; }
  steady.mode = settings.steady;
  shift = steady.update(m.motion, rot(), m.w, m.h);
  nRes++;
  const now = performance.now();
  if (now - tFps > 1000) { fps = nRes * 1000 / (now - tFps); nRes = 0; tFps = now; }
  if (!rawHeld) redraw();
  updateHud();
};

function onVideoFrame() {
  if (!running) return;
  const vw = video.videoWidth, vh = video.videoHeight;
  if (vw && !busy) {
    const k = vw > 640 ? 640 / vw : 1, w = Math.round(vw * k), h = Math.round(vh * k);
    if (grab.width !== w || grab.height !== h) { grab.width = w; grab.height = h; }
    gctx.drawImage(video, 0, 0, w, h);
    const img = gctx.getImageData(0, 0, w, h);
    busy = true;
    worker.postMessage({ type: 'frame', w, h, buf: img.data.buffer, lock: wantLock, unlock: wantUnlock, settings },
      [img.data.buffer]);
    wantLock = wantUnlock = false;
  }
  if (rawHeld) redraw();
  schedule();
}
function schedule() {
  if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(onVideoFrame);
  else requestAnimationFrame(onVideoFrame);
}

// -------------------------------------------------------------- camera
function message(title, text, button) {
  const m = $('msg');
  m.style.display = title ? '' : 'none';
  if (!title) return;
  m.querySelector('h2').textContent = title;
  m.querySelector('p').textContent = text;
  $('start').style.display = button ? '' : 'none';
  if (button) $('start').textContent = button;
}

function score(d) {
  const l = d.label.toLowerCase();
  if (/usb|uvc|external|endoscope|borescope|hd camera/.test(l)) return 3;
  if (!/front|back|facing|facetime|integrated|built-in/.test(l)) return 1;
  return 0;
}

async function listCams() {
  const devs = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === 'videoinput');
  const cur = stream?.getVideoTracks()[0]?.getSettings().deviceId;
  $('cam').innerHTML = devs.map((d, i) =>
    `<option value="${d.deviceId.replace(/"/g, '&quot;')}">${(d.label || 'Camera ' + (i + 1)).replace(/[<>&]/g, '')}</option>`).join('');
  if (cur) $('cam').value = cur;
  return devs;
}

async function openCam(deviceId) {
  stream?.getTracks().forEach(t => { t.onended = null; t.stop(); });
  stream = null;
  stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: { deviceId: deviceId ? { exact: deviceId } : undefined, width: { ideal: 640 }, height: { ideal: 480 } },
  });
  const track = stream.getVideoTracks()[0];
  track.onended = () => { running = false; message('Camera disconnected', 'Waiting for it to come back. Check the USB plug.', 'Retry'); reconnect(); };
  video.srcObject = stream;
  await video.play();
  wantUnlock = true;
  message(null);
  if (!running) { running = true; schedule(); }
  return track.getSettings().deviceId;
}

async function start() {
  if (!navigator.mediaDevices?.getUserMedia) {
    message('Camera not available', 'This page needs a browser with camera access over HTTPS (Chrome on Android works).', null);
    return;
  }
  try {
    const saved = store.get('cam', null);
    let id = await openCam(saved).catch(() => openCam(null));
    const devs = await listCams();
    // First run: prefer a USB camera over the phone's own cameras.
    if (!devs.some(d => d.deviceId === saved)) {
      const best = [...devs].sort((a, b) => score(b) - score(a))[0];
      if (best && best.deviceId !== id && score(best) > 0) id = await openCam(best.deviceId);
    }
    $('cam').value = id;
    store.set('cam', id);
    wakeLock();
  } catch (err) {
    const denied = err && err.name === 'NotAllowedError';
    message(denied ? 'Camera permission needed' : 'No camera found',
      denied ? 'Allow camera access for this site in the browser settings, then try again.'
        : 'Plug in the endoscope. If your phone does not list it, it may not support USB cameras in the browser (Android 14 or newer usually does).',
      'Try again');
  }
}

let reconnecting = false;
async function reconnect() {
  if (reconnecting) return;
  reconnecting = true;
  while (!running) {
    await new Promise(r => setTimeout(r, 2000));
    try {
      const devs = await listCams();
      const want = store.get('cam', null);
      if (devs.some(d => d.deviceId === want)) await openCam(want);
    } catch {}
  }
  reconnecting = false;
}

$('start').onclick = () => start();
$('cam').onchange = async () => {
  try { const id = await openCam($('cam').value); store.set('cam', id); } catch { message('Could not open that camera', 'Pick another one from the list.', 'Try again'); }
};
navigator.mediaDevices?.addEventListener?.('devicechange', () => { if (stream) listCams(); });

let wl = null;
async function wakeLock() { try { wl = await navigator.wakeLock?.request('screen'); } catch {} }
document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'visible' && running) wakeLock(); });

// ------------------------------------------------------------ controls
function toggleLock() { if (locked) { wantUnlock = true; locked = false; } else wantLock = true; updateHud(); }
function setOffset(v) {
  offset = Math.round(wrap(v) * 10) / 10;
  store.set('offset', offset);
  guideUntil = performance.now() + 1500;
  setTimeout(redraw, 1600);
  updateHud(); redraw();
}
function nudge(d) { setOffset(offset + d); }
function cycleView() {
  view = VIEWS[(VIEWS.indexOf(view) + 1) % VIEWS.length];
  $('viewBtn').textContent = VIEW_LABEL[view]; store.set('view', view); redraw();
}
$('viewBtn').textContent = VIEW_LABEL[view];
$('lock').onclick = toggleLock;
$('nl').onclick = () => nudge(1);
$('nr').onclick = () => nudge(-1);
$('viewBtn').onclick = cycleView;

const rawOn = e => { e.preventDefault(); rawHeld = true; redraw(); updateHud(); };
const rawOff = () => { rawHeld = false; redraw(); updateHud(); };
$('raw').addEventListener('pointerdown', rawOn);
['pointerup', 'pointerleave', 'pointercancel'].forEach(t => $('raw').addEventListener(t, rawOff));
$('raw').addEventListener('contextmenu', e => e.preventDefault());

const stamp = () => new Date().toLocaleString('sv').replace(/[: ]/g, '-');
function download(blob, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = name;
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}
$('snap').onclick = () => cv.toBlob(b => b && download(b, `endoscope-${stamp()}.png`), 'image/png');

function toggleRec() {
  if (recorder) { recorder.stop(); return; }
  const type = ['video/mp4;codecs=avc1', 'video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm']
    .find(t => window.MediaRecorder?.isTypeSupported?.(t));
  if (!type) return;
  chunks = [];
  recorder = new MediaRecorder(cv.captureStream(30), { mimeType: type, videoBitsPerSecond: 4e6 });
  recorder.ondataavailable = e => e.data.size && chunks.push(e.data);
  recorder.onstop = () => {
    download(new Blob(chunks, { type }), `endoscope-${stamp()}.${type.includes('mp4') ? 'mp4' : 'webm'}`);
    recorder = null; $('recBtn').setAttribute('aria-pressed', 'false'); $('rec').style.display = 'none';
  };
  recorder.start(1000);
  $('recBtn').setAttribute('aria-pressed', 'true'); $('rec').style.display = 'block';
}
$('recBtn').onclick = toggleRec;

function openSheet(open) {
  $('sheet').classList.toggle('open', open);
  $('settingsBtn').setAttribute('aria-expanded', open);
}
$('settingsBtn').onclick = () => openSheet(!$('sheet').classList.contains('open'));
$('closeSheet').onclick = () => openSheet(false);
$('resetRot').onclick = () => setOffset(0);

// Pinch / wheel zoom, drag to pan, double-tap to reset.
const pts = new Map();
let pinch = null, lastTap = 0;
const stage = $('stage');
stage.addEventListener('pointerdown', e => {
  if (e.target.closest('button')) return;
  stage.setPointerCapture(e.pointerId);
  pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (pts.size === 2) {
    const [a, b] = [...pts.values()];
    pinch = { d: Math.hypot(a.x - b.x, a.y - b.y), z: zoom, a: Math.atan2(b.y - a.y, b.x - a.x), o: offset };
  }
  const now = performance.now();
  if (pts.size === 1 && now - lastTap < 300) { zoom = 1; panX = panY = 0; redraw(); }
  lastTap = now;
});
stage.addEventListener('pointermove', e => {
  const p = pts.get(e.pointerId); if (!p) return;
  const dx = e.clientX - p.x, dy = e.clientY - p.y;
  p.x = e.clientX; p.y = e.clientY;
  if (pts.size === 2 && pinch) {
    const [a, b] = [...pts.values()];
    zoom = Math.min(6, Math.max(1, pinch.z * Math.hypot(a.x - b.x, a.y - b.y) / pinch.d));
    if (zoom === 1) panX = panY = 0;
    // twist: the picture turns with your fingers; snaps to 0/90/180 within 2 deg
    let o = pinch.o - wrap((Math.atan2(b.y - a.y, b.x - a.x) - pinch.a) * 180 / Math.PI);
    const near = Math.round(o / 90) * 90;
    if (Math.abs(o - near) < 2) o = near;
    if (Math.abs(o - offset) >= 0.1) setOffset(o);
  } else if (pts.size === 1 && zoom > 1) { panX += dx; panY += dy; }
  redraw();
});
const up = e => { pts.delete(e.pointerId); if (pts.size < 2) pinch = null; };
stage.addEventListener('pointerup', up);
stage.addEventListener('pointercancel', up);
stage.addEventListener('wheel', e => {
  e.preventDefault();
  zoom = Math.min(6, Math.max(1, zoom * Math.exp(-e.deltaY * 0.002)));
  if (zoom === 1) panX = panY = 0;
  redraw();
}, { passive: false });

addEventListener('keydown', e => {
  if (e.target.closest('select')) return;
  const k = e.key;
  if (k === ' ') { e.preventDefault(); toggleLock(); }
  else if (k === '[') nudge(1); else if (k === ']') nudge(-1);
  else if (k === '{') nudge(5); else if (k === '}') nudge(-5);
  else if (k === '0') setOffset(0);
  else if (k === 'v') cycleView();
  else if (k === 't') { settings.steady = (settings.steady + 1) % 3; store.set('settings', settings); renderSettings(); }
  else if (k === 'e') { settings.enhance = !settings.enhance; store.set('settings', settings); renderSettings(); }
  else if (k === 'h') { hud = !hud; updateHud(); }
  else if (k === 's') $('snap').click();
  else if (k === 'r') toggleRec();
});

updateHud();
// Start right away if camera permission was already given.
navigator.permissions?.query({ name: 'camera' }).then(p => { if (p.state === 'granted') start(); }).catch(() => {});
}
