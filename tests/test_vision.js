// Reads raw RGB 640x480 frames on stdin, true angles from argv[2].
const { RotationTracker, Enhancer, wrapDeg } = require('../docs/vision.js');
const fs = require('fs');
const W = 640, H = 480, FS = W * H * 3;
let truth = null; const truthAt = k => (truth ||= JSON.parse(fs.readFileSync(process.argv[2])))[k];
const tr = new RotationTracker(), en = new Enhancer();
en.sharpen = 3;
let buf = Buffer.alloc(0), i = 0; const errs = [], tTrack = [], tEnh = []; let lost = 0;
const rgba = new Uint8ClampedArray(W * H * 4);
function frame(b) {
  for (let p = 0, q = 0; p < FS; p += 3, q += 4) { rgba[q] = b[p]; rgba[q+1] = b[p+1]; rgba[q+2] = b[p+2]; rgba[q+3] = 255; }
  const f = { data: rgba, width: W, height: H };
  let t = performance.now(), est;
  if (i === 0) { tr.lock(f); est = 0; } else est = tr.update(f);
  tTrack.push(performance.now() - t);
  t = performance.now(); en.apply(f, tr.motion); tEnh.push(performance.now() - t);
  if (tr.status === 'lost') lost++;
  errs.push(Math.abs(wrapDeg(est - truthAt(i))));
  i++;
}
process.stdin.on('data', d => {
  buf = Buffer.concat([buf, d]);
  while (buf.length >= FS) { frame(buf.subarray(0, FS)); buf = buf.subarray(FS); }
});
process.stdin.on('end', () => {
  const s = [...errs].sort((a, b) => a - b), q = p => s[Math.floor(p * (s.length - 1))];
  const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
  console.log(`frames ${i}  angle error mean ${mean(errs).toFixed(2)} median ${q(.5).toFixed(2)} p95 ${q(.95).toFixed(2)} max ${s[s.length-1].toFixed(2)} deg  lost ${lost}`);
  console.log(`time per frame: tracker ${mean(tTrack.slice(1)).toFixed(1)} ms, enhancer ${mean(tEnh).toFixed(1)} ms`);
  const pass = q(.95) < 2;
  console.log(pass ? 'PASS' : 'FAIL'); process.exit(pass ? 0 : 1);
});
