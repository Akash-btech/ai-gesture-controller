// Dashboard logic: every gesture goes through the real Python API.
const canvas = document.getElementById('hand');
const ctx = canvas.getContext('2d');
const dot = document.getElementById('cursor-dot');
let autoTimer = null;

function drawHand(landmarks, connections) {
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const grad = ctx.createRadialGradient(W/2, H/2, 40, W/2, H/2, W/1.4);
  grad.addColorStop(0, '#12204a'); grad.addColorStop(1, '#070b18');
  ctx.fillStyle = grad; ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = 'rgba(94,234,212,.16)'; ctx.lineWidth = 1;
  for (let x = 0; x < W; x += 40) { ctx.beginPath(); ctx.moveTo(x,0); ctx.lineTo(x,H); ctx.stroke(); }
  for (let y = 0; y < H; y += 40) { ctx.beginPath(); ctx.moveTo(0,y); ctx.lineTo(W,y); ctx.stroke(); }
  ctx.strokeStyle = '#5eead4'; ctx.lineWidth = 3; ctx.lineCap = 'round';
  connections.forEach(([a, b]) => {
    ctx.beginPath();
    ctx.moveTo(landmarks[a][0] * W, landmarks[a][1] * H);
    ctx.lineTo(landmarks[b][0] * W, landmarks[b][1] * H);
    ctx.stroke();
  });
  landmarks.forEach(([x, y], i) => {
    ctx.beginPath();
    ctx.arc(x * W, y * H, i % 4 === 0 && i > 0 ? 6 : 4, 0, Math.PI * 2);
    ctx.fillStyle = (i === 4 || i === 8) ? '#facc15' : '#e0f2fe';
    ctx.fill();
  });
}

function render(data) {
  const r = data.result, s = data.state;
  document.getElementById('live-gesture').textContent =
    `${r.emoji} ${r.gesture} → ${r.action}`;
  document.getElementById('confidence').style.width =
    `${Math.round(r.confidence * 100)}%`;
  document.getElementById('result-line').textContent =
    `${r.label} · ${r.fingers_up} fingers up · pinch ratio ${r.pinch_ratio}` +
    ` · confidence ${Math.round(r.confidence * 100)}%` +
    (data.fired ? ` · fired: ${data.fired}` : '');
  dot.style.left = `${(1 - r.cursor.x) * 100}%`;   // mirrored, like a selfie cam
  dot.style.top = `${r.cursor.y * 100}%`;
  document.querySelectorAll('.slide').forEach((el, i) =>
    el.classList.toggle('active', i === s.slide - 1));
  document.getElementById('state-line').textContent =
    `Slide ${s.slide}/${s.total_slides} · clicks ${s.clicks} · ` +
    `screenshots ${s.screenshots}` +
    (s.paused ? ' · ⏸ paused' : '') + (s.started ? ' · ▶ started' : '');
  document.getElementById('log').innerHTML = s.log.length
    ? s.log.slice().reverse().map(a => `<li>⚡ ${a}</li>`).join('')
    : '<li class="muted">No actions yet…</li>';
  document.querySelectorAll('[data-card]').forEach(el =>
    el.classList.toggle('active', el.dataset.card === r.gesture));
}

async function playGesture(name) {
  const demo = await (await fetch(`/api/demo/${name}`)).json();
  drawHand(demo.landmarks, demo.connections);
  const data = await (await fetch('/api/control', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({gesture: name}),
  })).json();
  render(data);
}

document.querySelectorAll('[data-gesture]').forEach(btn =>
  btn.addEventListener('click', () => playGesture(btn.dataset.gesture)));

document.getElementById('reset').addEventListener('click', async () => {
  await fetch('/api/reset', {method: 'POST'});
  playGesture('open_palm');
});

document.getElementById('auto').addEventListener('click', (e) => {
  if (autoTimer) {
    clearInterval(autoTimer); autoTimer = null;
    e.target.textContent = '▶ Auto demo'; return;
  }
  const seq = ['thumbs_up','point','pinch','peace','peace','three',
               'rock','open_palm','fist','peace'];
  let i = 0;
  e.target.textContent = '⏹ Stop demo';
  playGesture(seq[i++ % seq.length]);
  autoTimer = setInterval(() => playGesture(seq[i++ % seq.length]), 1400);
});

playGesture('open_palm');
