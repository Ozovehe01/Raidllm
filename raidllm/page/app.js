import { el, markdown } from '/text.js';

// ---------------------------------------------------------------- basics
const $ = id => document.getElementById(id);
const id = () => [...crypto.getRandomValues(new Uint8Array(8))].map(b => b.toString(16).padStart(2, '0')).join('');
const calm = matchMedia('(prefers-reduced-motion: reduce)');
const store = { get: (k, d) => { try { return JSON.parse(localStorage['raidllm.' + k]) ?? d; } catch { return d; } }, set: (k, v) => { try { localStorage['raidllm.' + k] = JSON.stringify(v); } catch { /* private window */ } } };
const ICON = {
  drop: 'M7 10l5 5 5-5', blank: '', lock: 'M6 11h12v9H6zM8.5 11V8a3.5 3.5 0 0 1 7 0v3M12 14.5v2', people: 'M9 11a3 3 0 1 0 0-6 3 3 0 0 0 0 6zM3.5 19v-1.5a4 4 0 0 1 4-4h3a4 4 0 0 1 4 4V19M15.5 5.2a3 3 0 0 1 0 5.6M17.5 13.8a4 4 0 0 1 3 3.7V19',
  plus: 'M12 5v14M5 12h14', side: 'M4 5h16v14H4zM9 5v14', dots: 'M6 12h.01M12 12h.01M18 12h.01', up: 'M12 19V5M6 11l6-6 6 6', stop: 'M7 7h10v10H7z',
  down: 'M12 5v14M6 13l6 6 6-6', clip: 'M20 11l-8.5 8.5a5 5 0 0 1-7-7L13 4a3.4 3.4 0 0 1 4.8 4.8l-8.4 8.4a1.7 1.7 0 0 1-2.4-2.4L14.5 7.5', copy: 'M9 9h10v11H9zM5 15V4h10',
  again: 'M20 11a8 8 0 1 0-2 6M20 5v6h-6', edit: 'M4 20h4L19 9l-4-4L4 16zM13 7l4 4', left: 'M14 6l-6 6 6 6', right: 'M10 6l6 6-6 6', close: 'M6 6l12 12M18 6L6 18', words: 'M4 7h9M4 12h16M4 17h11M17 5l3 3',
  speak: 'M5 10v4h3l5 4V6L8 10zM16.5 9a4.5 4.5 0 0 1 0 6', go: 'M7 5l11 7-11 7z', trash: 'M5 7h14M10 7V4h4v3M7 7l1 13h8l1-13', pin: 'M9 4h6l-1 6 3 3H7l3-3zM12 13v7', save: 'M12 4v11M7 11l5 5 5-5M5 20h14', eye: 'M2.5 12S6 5.5 12 5.5 21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12zM12 9.5a2.5 2.5 0 1 1 0 5 2.5 2.5 0 0 1 0-5', check: 'M5 13l4 4 10-11', move: 'M4 12h14M13 7l5 5-5 5', bulb: 'M9 18h6M10 21h4M8 14a6 6 0 1 1 8 0c-.7.7-1 1.3-1 2H9c0-.7-.3-1.3-1-2z', gear: 'M4 7h10M18 7h2M4 17h2M10 17h10M14 5v4M8 15v4', file: 'M6 3h8l4 4v14H6zM14 3v4h4',
};
const icon = n => el('svg:svg', { viewBox: '0 0 24 24', 'aria-hidden': 'true', class: 'i' }, el('svg:path', { d: ICON[n] }));
const add = (e, ...kids) => e.append(...kids.flat(9).filter(x => x != null && x !== false && x !== ''));
const put = (e, ...kids) => { e.replaceChildren(); add(e, ...kids); };
const btn = (n, label, onclick, p) => el('button', { type: 'button', class: 'icon', 'aria-label': label, title: label, onclick, ...p }, icon(n));
const gb = b => (b / 1e9).toFixed(b < 1e10 ? 1 : 0) + ' GB';
const num = n => Number(n).toLocaleString();
const many = (n, w) => `${num(n)} ${w}${n === 1 ? '' : 's'}`;
const and = a => a.length < 2 ? a.join('') : a.slice(0, -1).join(', ') + ' and ' + a.at(-1);
const or = a => and(a).replace(' and ', ' or ');

// ---------------------------------------------------------------- what we know
const S = { view: {}, mine: {}, chats: new Map(), full: new Map(), cur: null, live: null, settings: '', on: false, hello: false, hits: null, busySince: 0, files: [], replace: null };
const TASTE = { exact: ['Exact', 'Always the likeliest word. Best for facts and code, and the fastest.'], balanced: ['Balanced', 'A little variety. A new answer differs from the last.'], lively: ['Lively', 'More surprising words. For stories and ideas.'] };
let taste = store.get('taste', 'balanced'), think = store.get('think', false), key = '';
if (location.hash.startsWith('#key=')) { store.set('key', location.hash.slice(5)); history.replaceState(null, '', '/'); }
key = store.get('key', '');

async function call(path, body) {
  const r = await fetch(path, { method: body ? 'POST' : 'GET', headers: { 'X-Raidllm-Key': key, ...(body && { 'Content-Type': 'application/json' }) }, body: body && JSON.stringify(body) });
  const j = await r.json().catch(() => ({ error: 'No answer from raidllm.' }));
  if (!r.ok) throw Error(j.error || 'That did not work.');
  return j;
}
const act = (what, a = {}) => call('/do', { do: what, ...a }).then(() => true, e => (toast(e instanceof TypeError ? 'raidllm is not running on this computer.' : e.message), false));

async function listen() {
  for (let wait = 300; ; wait = Math.min(wait * 1.6, 3000)) {
    try {
      const r = await fetch('/events', { headers: { 'X-Raidllm-Key': key } });
      if (r.status === 401) { S.locked = true; draw(); return; }
      const rd = r.body.pipeThrough(new TextDecoderStream()).getReader();
      let buf = '', timer;
      const alive = () => { clearTimeout(timer); timer = setTimeout(() => rd.cancel(), 12000); };
      for (alive(); ;) {
        const { value, done } = await rd.read();
        if (done) break;
        alive(); buf += value;
        const lines = buf.split('\n'); buf = lines.pop();
        for (const l of lines) if (l) hear(JSON.parse(l));
        S.on = true; wait = 300;
      }
      clearTimeout(timer);
    } catch { /* try again */ }
    if (S.on || !S.hello) { S.on = false; draw(); }
    await new Promise(f => setTimeout(f, wait));
  }
}

function hear(e) {
  if (e.t === 'hello') {
    S.hello = S.on = true; S.mine = e.mine; S.settings = e.settings?.text || ''; S.live = null;
    S.chats = new Map(e.chats.map(c => [c.id, c]));
    S.full.clear();
    const want = S.cur ?? store.get('cur'); if (want && S.chats.has(want)) open(want); else if (S.cur && !S.chats.has(S.cur)) S.cur = null;
  } else if (e.t === 'view') {
    const old = S.view, ev = e.view.event; S.view = e.view;
    for (const u of devs().map(d => d.uid).sort()) colour(u);      // the same colours on every computer
    if (e.view.busy?.nid !== old.busy?.nid) { S.busySince = Date.now(); if (!e.view.busy) S.live = null; }
    if (ev && old.phase && ev.at !== old.event?.at) happened(ev);
  } else if (e.t === 'mine') {
    if (e.mine.away && !S.mine.away) S.awaySince = Date.now();
    if (e.mine.note?.at !== S.mine.note?.at) S.noteNew = true;
    S.mine = e.mine;
  } else if (e.t === 'live') {
    if (S.live?.nid !== e.nid) S.live = { cid: e.cid, nid: e.nid, text: '' };
    S.live.text = S.live.text.slice(0, e.off) + e.add;
    if (e.add && e.off) pulse();
    return drawLive();
  } else if (e.t === 'chat') patch(e.chat);
  else if (e.t === 'note') toast(e.text);
  draw();
}

function patch(p) {
  if (p.id === 'settings') { S.settings = p.text || ''; return; }
  if (p.gone) { S.chats.delete(p.id); S.full.delete(p.id); if (S.cur === p.id) S.cur = null; return; }
  const nodes = Object.values(p.nodes || {}), c = S.chats.get(p.id) || { id: p.id, made: p.made, used: p.made };
  for (const k of ['title', 'pin', 'leaf', 'owner']) c[k] = p[k];
  c.used = Math.max(c.used || 0, ...nodes.map(n => n.at)); S.chats.set(p.id, c);
  const f = S.full.get(p.id);
  if (f) { Object.assign(f.nodes, p.nodes); f.leaf = p.leaf; }
  else if (nodes.length && nodes.some(n => n.parent == null)) S.full.set(p.id, { id: p.id, leaf: p.leaf, nodes: { ...p.nodes }, part: !S.sent?.has(p.id) });
}

async function open(cid) {
  S.cur = cid; S.replace = null; S.words = null; store.set('cur', cid); $('app').classList.remove('side-on'); $('veil').hidden = true;
  if (cid && (!S.full.has(cid) || S.full.get(cid).part)) {
    try { S.full.set(cid, await call('/chat/' + cid)); } catch (e) { if (S.cur === cid) S.cur = null; toast(e.message); }
  }
  if (S.cur === cid) { draw(); bottom(true); }
}
function fresh() { S.cur = null; S.replace = null; store.set('cur', null); $('app').classList.remove('side-on'); $('veil').hidden = true; draw(); $('ask').focus(); }

// ---------------------------------------------------------------- the tree of a conversation
const kids = (f, pid) => Object.values(f.nodes).filter(n => (n.parent ?? null) === (pid ?? null)).sort((a, b) => a.at - b.at || (a.id < b.id ? -1 : 1));
function path(f) {
  const out = []; let n = f.nodes[f.leaf];
  if (!n) { for (let k = kids(f, null).at(-1); k; k = kids(f, k.id).at(-1)) out.push(k); return out; }
  for (let x = n; x && out.length < 9999; x = f.nodes[x.parent]) out.unshift(x);
  for (let k = kids(f, n.id).at(-1); k; k = kids(f, k.id).at(-1)) out.push(k);
  return out;
}
const tip = (f, n) => { for (let k = n; k; k = kids(f, k.id).at(-1)) n = k; return n; };
const flip = (f, n, d) => { const s = kids(f, n.parent), to = s[s.findIndex(x => x.id === n.id) + d]; if (to) { f.leaf = tip(f, to).id; act('leaf', { cid: f.id, nid: f.leaf }); draw(); } };
const split = t => { if (!t.startsWith('<think>')) return [null, t, true]; const i = t.indexOf('</think>'); return i < 0 ? [t.slice(7).trim(), '', false] : [t.slice(7, i).trim(), t.slice(i + 8).replace(/^\n+/, ''), true]; };

// ---------------------------------------------------------------- computers and their colours
const hue = new Map();
const colour = uid => { if (!hue.has(uid)) hue.set(uid, hue.size % 8); return 'd' + hue.get(uid); };
const devs = () => S.view.devices || [];
const nameOf = d => d.uid === S.mine.uid ? `${d.name} (this one)` : d.name;

// The cable. Every wire is one layer of the model, in the colour of the computer that
// holds it. It runs beside the conversation, and where a computer left, its wires are cut
// and go on in the colour of whoever took them over.
const held = () => devs().filter(d => d.hi > d.lo).map(d => [d.uid, d.name, d.lo, d.hi]);
const owners = crew => { const o = []; for (const [u, , lo, hi] of crew) for (let i = lo; i < hi; i++) o[i] = u; return o; };
const wires = () => S.view.model?.L || Math.max(0, ...held().map(h => h[3]));
let cabled = '';
function drawCable() {
  const box = $('cable'), sheetTop = $('sheet').getBoundingClientRect().top, now = held(), f = S.cur && S.full.get(S.cur), high = $('sheet').offsetHeight;
  if (!f || !ready() || !now.length) { cabled = ''; return box.replaceChildren(); }
  const cuts = [];                       // [y, crew]: from here on these computers held the layers
  for (const n of path(f)) {
    const a = n.role === 'assistant' && n.crew?.length && shown.get(n.id)?.[1]; if (!a?.isConnected) continue;
    const b = a.getBoundingClientRect(), top = b.top - sheetTop;
    n.crew.forEach(([off, crew], i) => {
      const c = i && a.querySelector(`.splice[data-i="${i}"]`)?.getBoundingClientRect();
      cuts.push([!cuts.length ? 0 : i ? (c ? c.top + c.height / 2 - sheetTop : top + b.height * off / Math.max(1, n.text.length)) : top - 40, crew]);
    });
  }
  if (!cuts.length || cuts.at(-1)[1].some((h, i) => h.join() !== now[i]?.join()) || cuts.at(-1)[1].length !== now.length) cuts.push([cuts.length ? high - 30 : 0, now]);
  const L = Math.max(...cuts.flatMap(c => c[1].map(h => h[3]))), W = box.clientWidth, step = W / L, sig = JSON.stringify([cuts.map(c => [Math.round(c[0]), c[1]]), W]);
  $('sheet').style.setProperty('--end', '0px');
  if (sig === cabled) return; cabled = sig;
  const all = cuts.map(c => owners(c[1])), svg = el('svg:svg', { 'aria-hidden': 'true' });
  for (let i = 0; i < L; i++) {
    for (let a = 0; a < cuts.length;) {
      let b = a + 1; while (b < cuts.length && all[b][i] === all[a][i]) b++;
      const y1 = a ? cuts[a][0] + 4 : 0, y2 = b < cuts.length ? cuts[b][0] - 4 : null;
      if (all[a][i]) svg.append(el('svg:line', { class: colour(all[a][i]), x1: (i + .5) * step, x2: (i + .5) * step, y1, y2: y2 ?? '100%', 'stroke-width': step + .05 }));
      a = b;
    }
  }
  const k = Math.ceil(4 / step);         // thin wires are told apart in groups
  for (let i = k; i < L; i += k) svg.append(el('svg:line', { class: 'gap', x1: Math.round(i * step), x2: Math.round(i * step), y1: 0, y2: '100%' }));
  box.replaceChildren(svg, el('i', { class: 'beam' }));
}
let lastPulse = 0;
function pulse() {                      // a word runs down the cable
  const now = performance.now(), b = document.querySelector('#cable .beam'); if (!b || calm.matches || document.hidden || now - lastPulse < 130) return; lastPulse = now;
  b.animate([{ transform: 'translateY(-190px)', opacity: 0 }, { opacity: 1, offset: .3 }, { transform: 'translateY(0)', opacity: 1 }], { duration: 420, easing: 'ease-in' });
}
// The same cable at its full width: in from the right, round the corner, down into the plug.
function hero() {
  const L = wires(), box = el('div', { class: 'hero' });
  box.draw = () => {
    const w = box.clientWidth, h = box.clientHeight; if (!w || !h) return;
    const R = Math.min(w * .26, h * .42, 190), step = R / L, own = owners(held()), svg = el('svg:svg', { 'aria-hidden': 'true' }), bend = Math.min(70, w * .1);
    for (let i = 0; i < L; i++) {
      const x = (i + .5) * step, r = bend + R - x;
      svg.append(el('svg:path', { class: colour(own[i]), 'stroke-width': Math.max(step * .74, step - 1.6), d: `M${w + 2} ${x} H${R + bend} A${r} ${r} 0 0 0 ${x} ${R + bend} V${h}` }));
    }
    const names = held().map(([u, n, lo, hi]) => { const t = (hi - lo) * step; if (t < 17) return; const e = el('span', { class: colour(u) }, n); e.style.top = (lo + hi) / 2 * step + 'px'; e.style.fontSize = Math.min(20, Math.max(12.5, t * .42)) + 'px'; return e; }).filter(Boolean);
    box.replaceChildren(svg, el('div', { class: 'names' }, names)); box.parentNode.style.setProperty('--r', R + 'px');
  };
  return box;
}
function happened(ev) {
  const t = { loss: `${ev.who || 'A computer'} left. The others took over its part.`, join: `${ev.who} is now helping.`, shift: `Work moved to ${ev.who} for speed.`, lead: `${ev.who} is no longer leading. ${ev.to} carries on.` }[ev.kind];
  if (t) toast(t);
}

// ---------------------------------------------------------------- drawing: frame
let drawn = {};
const once = (name, sig, f) => { sig = JSON.stringify(sig); if (drawn[name] !== sig) { drawn[name] = sig; f(); } };
let due = false;
function draw() { if (due) return; due = true; requestAnimationFrame(() => { due = false; paintAll(); }); }

function paintAll() {
  if (S.view.phase === 'chat') S.peek = true;      // from now on, changing the model does not hide the conversation
  const v = S.view, m = S.mine, chat = ready();
  once('list', [[...S.chats.values()], S.cur, S.hits, day(Date.now() / 1000)], drawList);
  once('top', [chat, !!v.opts?.length, v.model, S.on, v.phase, v.risk, devs().map(d => [d.uid, d.lo, d.hi, d.heirs]), m.away], () => {
    put($('model'), el('span', null, v.model?.title || (chat && ['pick', 'gather'].includes(v.phase) ? 'Choose a model' : 'raidllm')), (v.model || chat) && icon('drop'));
    $('model').disabled = !v.opts?.length;
    put($('strip'), v.model && devs().filter(d => d.hi > d.lo).map(d => el('span', { class: 'who1' }, el('i', { class: 'dot ' + colour(d.uid) }), el('span', null, d.name))));
    $('strip').hidden = !v.model; $('strip').classList.toggle('lost', !!m.away || !S.on);
  });
  $('more').style.visibility = S.cur ? '' : 'hidden';
  once('who', [m.name, m.lead, m.able, m.away, v.leader?.name], () => $('who').replaceChildren(el('strong', null, m.name || ''),
    el('small', null, m.lead ? 'Leads the group' : m.away ? 'Looking for the others' : m.able ? `Follows ${v.leader?.name}, ready to take over` : `Follows ${v.leader?.name || 'the main computer'}`)));
  notice();
  $('main').classList.toggle('setup', !chat);
  $('form').hidden = $('fine').hidden = !chat;
  if (chat) drawChat(); else once('flow', ['setup', v.phase, v.opts, v.devices, v.work, v.problem, m.code, m.paired, m.lead, m.away, S.on, S.locked, S.hello], drawSetup);
  if (!chat) { drawn.chat = null; drawCable(); } else drawn.flow = null;
  $('main').classList.toggle('fresh', !!chat && !(S.cur && S.full.get(S.cur)));
  drawTools();
  if (!$('panel').hidden) once('panel', [v.devices, v.events?.length, v.risk, m, v.model, v.leader], drawPanel);
  drawAsk();
}
const ready = () => S.hello && !S.locked && (['chat', 'memory', 'takeover'].includes(S.view.phase) || S.peek && S.cur && S.full.has(S.cur));

const doing = d => d.failed || (d.cap ? `ready, room for ${many(d.cap, 'layer')}` : d.got != null ? `receiving, ${Math.round(100 * d.got)}%` : 'loading and measuring its speed');
function notice() {
  const v = S.view, m = S.mine;
  const text = !S.hello || S.locked ? null : !S.on ? 'raidllm stopped on this computer. If another of your computers is running, open its page and carry on there.'
    : m.away ? `${v.leader?.name || 'The main computer'} stopped answering. Finding out who takes over…` : v.phase === 'takeover' ? `${v.leader.name} is taking over and picking up where it stopped…`
      : v.phase === 'memory' ? 'There is not enough memory for this model right now. Answers continue when a computer comes back or joins, or pick a smaller model.'
        : ['pick', 'download', 'load', 'gather'].includes(v.phase) && ready() ? { pick: 'No model is running. Choose one at the top.', gather: 'Waiting for a model to be chosen.', download: `Downloading ${v.work?.name || 'the model'}${v.work?.size ? `: ${Math.floor(100 * v.work.got / v.work.size)}%` : ''}…`, load: `Loading the model. ${sentence(devs().map(d => `${d.name}: ${doing(d)}`).join('; '))}` }[v.phase] : null;
  $('notice').hidden = !text; if ($('notice').textContent !== (text || '')) $('notice').textContent = text || '';
}

const day = t => { const d = new Date(t * 1000); return new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime(); };
function drawList() {
  const today = day(Date.now() / 1000), groups = new Map(), hits = S.hits && new Map(S.hits.map(h => [h.id, h.line]));
  const name = c => { if (hits) return 'Found'; if (c.pin) return 'Pinned'; const n = Math.round((today - day(c.used)) / 864e5); return n <= 0 ? 'Today' : n === 1 ? 'Yesterday' : n < 7 ? 'This week' : n < 31 ? 'This month' : new Date(c.used * 1000).toLocaleDateString(undefined, { month: 'long', year: 'numeric' }); };
  for (const c of [...S.chats.values()].filter(c => !hiding.has(c.id) && (!hits || hits.has(c.id))).sort((a, b) => !!b.pin - !!a.pin || b.used - a.used)) { const g = name(c); groups.has(g) || groups.set(g, []); groups.get(g).push(c); }
  $('list').replaceChildren(...(groups.size ? [...groups].map(([g, cs]) => el('section', null, el('h2', null, g), cs.map(c => el('div', { class: 'row' + (c.id === S.cur ? ' on' : '') },
    el('button', { class: 'chat', 'aria-current': c.id === S.cur ? 'true' : null, onclick: () => { S.peek = true; open(c.id); } }, el('span', null, !c.owner && icon('people'), c.title || 'New conversation'), hits?.get(c.id) && el('small', null, hits.get(c.id))),
    btn('dots', `Options for ${c.title || 'this conversation'}`, e => chatMenu(e.currentTarget, c), { 'aria-haspopup': 'menu' })))))
  : [el('p', { class: 'none' }, hits ? 'Nothing found.' : 'Your conversations will be listed here.')]));
}

// ---------------------------------------------------------------- drawing: setting up
function drawSetup() {
  const v = S.view, m = S.mine, f = $('flow'), list = devs(); if (drawn.phase !== v.phase) $('scroll').scrollTop = 0; drawn.phase = v.phase;
  if (S.locked) return f.replaceChildren(el('div', { class: 'setup-box' }, el('h1', null, 'This page needs its key'), el('p', null, 'Open the full address that raidllm printed in its window. It contains the key, and this browser will remember it.')));
  if (!S.hello || !v.phase) return f.replaceChildren(el('div', { class: 'setup-box' }, el('h1', null, S.on || !S.hello ? 'Connecting…' : 'Waiting for the main computer'), el('p', null, S.hello ? 'As soon as it is on, this page continues by itself.' : 'If this takes long, check that raidllm is running on this computer.')));
  if (v.phase === 'download' || v.phase === 'load') {
    const w = v.work || {}, pct = w.size ? Math.floor(100 * w.got / w.size) : null, bar = el('i'); bar.style.width = (pct ?? 100) + '%';
    const wait = list.filter(d => !d.cap && !d.failed);
    return f.replaceChildren(el('div', { class: 'setup-box' }, el('h1', null, v.phase === 'load' ? 'Starting the model' : `Getting ${w.name}`),
      el('p', null, v.phase === 'load' ? 'Each computer receives its copy and measures how fast it is.' : pct != null ? `${w.label}: ${num(Math.round(w.got / 1e6))} of ${num(Math.round(w.size / 1e6))} MB. If it is interrupted, it continues later.` : 'Compressing it to a third of its size…'),
      v.phase === 'load' ? el('ul', { class: 'who' }, list.map(d => el('li', null, el('i', { class: 'dot ' + colour(d.uid) }), el('strong', null, nameOf(d)), el('span', null, doing(d)))))
        : el('div', { class: 'bar' + (pct == null ? ' unsure' : ''), role: 'progressbar', 'aria-valuenow': pct }, bar), wait.length > 0 && v.phase === 'load' && el('p', { class: 'dim' }, `Waiting for ${and(wait.map(d => d.name))}.`)));
  }
  const total = list.reduce((a, d) => a + (d.ram || 0), 0);
  f.replaceChildren(el('div', { class: 'setup-box wide' },
    el('h1', null, list.length > 1 ? `${many(list.length, 'computer')}, ${gb(total)} of free memory together` : 'Bring your computers together'),
    v.problem && el('p', { class: 'bad' }, v.problem),
    el('ul', { class: 'who' }, list.map(d => { const b = el('i', { class: 'lines ' + colour(d.uid) }); b.style.width = Math.max(4, 100 * (d.ram || 0) / Math.max(...list.map(x => x.ram || 1))) + '%'; return el('li', null, el('strong', null, nameOf(d)), el('span', { class: 'ram' }, b), el('span', null, gb(d.ram || 0))); }),
      !list.length && el('li', { class: 'dim' }, 'Looking at this computer…')),
    m.code && pairing(),
    el('h2', null, 'Choose a model'), models(true)));
}
const pairing = () => el('div', { class: 'pair' }, el('div', null, el('strong', null, 'Add a computer'), el('p', null, 'On the other computer, run ', el('code', null, 'raidllm join'), ' and enter this code. If it does not find this one, run ', el('code', null, S.mine.join || ''), '.'),
  S.mine.paired?.length > 0 && el('p', { class: 'dim' }, `Already paired, no code needed: ${and(S.mine.paired)}.`)), el('output', { 'aria-label': 'Pairing code' }, S.mine.code));

function models(setup) {
  const now = S.view.model?.name;
  return el('div', { class: 'models' }, (S.view.opts || []).map(o => el('button', {
    class: 'model' + (o.name === now ? ' on' : ''), disabled: o.state === 'no', onclick: async () => {
      if (o.name === now) return dialog.close();
      if (!o.ready && !await sure(`Download ${o.title}?`, `The main computer downloads ${gb(o.download)} from the internet and compresses it to ${gb(o.need)}. The others get it from there.`, 'Download')) return;
      if (dialog.open) dialog.close();
      if (await act('model', { name: o.name }) && !setup) toast(S.view.busy ? `Switching to ${o.title} after this answer.` : `Switching to ${o.title}.`);
    }
  }, el('span', null, el('strong', null, o.title), o.name === now ? el('em', null, 'In use') : o.best && el('em', null, 'Suggested')),
    el('span', { class: 'dim' }, o.state === 'no' ? sentence(o.why) : `${sentence(o.note)} About ${o.speed < 2 ? o.speed.toFixed(1) : Math.round(o.speed)} tokens a second.`),
    el('span', { class: 'dim' }, `${gb(o.need)} of memory${o.ready ? '' : `, ${gb(o.download)} to download`}${o.state === 'no' ? '' : devs().length < 2 ? '.' : o.safe ? '. Survives losing a computer.' : '. Stops if a computer leaves.'}`))));
}
const sentence = s => s ? s[0].toUpperCase() + s.slice(1).replace(/\.?$/, '.') : '';

// ---------------------------------------------------------------- drawing: the conversation
const shown = new Map();                 // message id -> [signature, element]
function drawChat() {
  const f = S.cur && S.full.get(S.cur), flow = $('flow');
  const stay = atEnd();
  if (!f) {
    once('chat', ['start', S.view.model, devs(), S.view.risk, S.mine.uid], () => { shown.clear(); flow.replaceChildren(start()); $('scroll').scrollTop = 0; }); drawCable(); status([]);
    return;
  }
  if (drawn.chat !== f.id) { drawn.chat = f.id; shown.clear(); flow.replaceChildren(); }
  const p = path(f), last = p.at(-1), keep = [...p].reverse().find(n => n.role === 'assistant' && n.keep)?.keep, out = [];
  p.forEach((n, i) => {
    if (keep && n.id === keep && i) out.push(cached('cut', keep, () => el('p', { class: 'cut' }, 'The conversation grew too long for the model. From the next answer on it only sees what is below this line.')));
    const sib = kids(f, n.parent), at = sib.findIndex(x => x.id === n.id), live = S.live?.nid === n.id && !['done', 'stopped', 'failed'].includes(n.state);
    const sig = JSON.stringify([n, at, sib.length, n === last, S.replace?.id === n.id, S.words === n.id, S.view.model?.name, !!S.view.busy, S.on]);
    out.push(cached(n.id, sig, () => n.role === 'user' ? asked(f, n, sib, at) : answered(f, n, sib, at, n === last)));
    if (live) fill(shown.get(n.id)[1], n, S.live.text, true);
  });
  let c = flow.firstChild;               // touch only what changed, so that selections survive
  for (const e of out) { if (c === e) c = c.nextSibling; else flow.insertBefore(e, c); }
  while (c) { const x = c.nextSibling; c.remove(); c = x; }
  status(p); drawCable(); if (stay) bottom();
}
function cached(k, sig, make) { const o = shown.get(k); if (o && o[0] === sig) return o[1]; const e = make(); shown.set(k, [sig, e]); return e; }

function start() {
  const v = S.view, r = v.risk, n = devs().filter(d => d.hi > d.lo).length, box = el('div', { class: 'start' });
  const safe = !r ? '' : r.lost.length ? `Without ${or(r.lost)} this model no longer fits.` : n > 1 && r.able.length && !r.short ? 'Any one of them can leave, and the answer goes on.' : r.able.length && !r.short ? `If this one leaves, ${or(r.able)} takes over.` : n > 1 ? 'The leading computer has to stay on.' : 'Add a second computer, and either one may leave.';
  const cable = hero();
  add(box, cable, el('div', { class: 'inside' }, el('h1', null, v.model ? (n > 1 ? `${v.model.title}, running across ${n} computers` : `${v.model.title} is ready`) : ''),
    el('p', null, safe), el('p', { class: 'dim' }, `Each of the ${wires()} wires is one layer of the model, in the colour of the computer that holds it.`),
    el('ul', { class: 'ideas' }, ['Explain how a RAID array survives losing a disk', 'Write a small web page with a clock that ticks', 'Plan a study week for an exam on Friday'].map(t => el('li', null, el('button', { type: 'button', onclick: () => { $('ask').value = t; grow(); send(); } }, t))))));
  requestAnimationFrame(cable.draw);
  return box;
}

const versions = (f, n, sib, at) => sib.length > 1 && el('span', { class: 'ver' }, btn('left', 'Previous version', () => flip(f, n, -1), { disabled: !at }), `${at + 1} of ${sib.length}`, btn('right', 'Next version', () => flip(f, n, 1), { disabled: at === sib.length - 1 }));
const copy = (text, what = 'Copied.') => navigator.clipboard.writeText(text).then(() => toast(what), () => toast('The browser did not allow copying.'));

function asked(f, n, sib, at) {
  if (S.replace?.id === n.id) {
    const t = el('textarea', { 'aria-label': 'Edit your message', rows: 3 }); t.value = n.text;
    const go = () => { if (!t.value.trim() && !n.files?.length) return; S.replace = null; post(f.id, n.parent, t.value, n.files); };
    t.addEventListener('keydown', e => { if (e.key === 'Escape') { S.replace = null; draw(); } if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); go(); } });
    setTimeout(() => { t.focus(); t.style.height = t.scrollHeight + 'px'; });
    return el('article', { class: 'asked editing' }, el('div', { class: 'edit' }, t, el('p', { class: 'dim' }, 'The old version is kept, and you can switch between them.'), el('div', { class: 'end' }, el('button', { type: 'button', onclick: () => { S.replace = null; draw(); } }, 'Cancel'), el('button', { type: 'button', class: 'main', onclick: go }, 'Send'))));
  }
  return el('article', { class: 'asked', 'aria-label': 'You' }, n.files?.length > 0 && el('div', { class: 'chips' }, n.files.map(chip)), n.text && el('div', { class: 'bubble' }, n.text),
    el('div', { class: 'acts' }, versions(f, n, sib, at), btn('copy', 'Copy', () => copy(n.text)), btn('edit', 'Edit', () => { S.replace = { id: n.id }; draw(); })));
}
const chip = (x, i, all) => el('span', { class: 'chip' }, icon('file'), el('button', { type: 'button', onclick: () => sheet(x.name, el('pre', { class: 'plain', tabindex: '0' }, x.text)) }, x.name), all === S.files && btn('close', `Remove ${x.name}`, () => { S.files = S.files.filter(y => y !== x); drawFiles(); }));

function answered(f, n, sib, at, last) {
  const a = el('article', { class: 'answer ' + n.state, 'aria-label': 'Answer' }), body = el('div', { class: 'body' }), busy = n.state === 'queued' || n.state === 'busy';
  a.append(body);
  if (S.words === n.id && !busy) body.append(choices(f, n)); else if (!busy || S.live?.nid !== n.id) fill(a, n, n.text, busy);
  const s = n.stats, cid = f.id, more = n.state === 'stopped' && n.why !== 'full' || n.state === 'failed' && !n.why;
  if (busy) { if (sib.length > 1) add(a, el('div', { class: 'acts' }, versions(f, n, sib, at))); return a; }
  add(a, n.why && el('p', { class: 'why' }, n.why === 'full' ? 'The conversation is as long as this model can handle. Start a new one to go on.' : n.why),
    el('div', { class: 'acts' }, versions(f, n, sib, at),
      more && el('button', { type: 'button', class: 'text', onclick: () => act('go', { cid, aid: n.id }) }, icon('go'), 'Continue'),
      btn('copy', 'Copy', () => copy(split(n.text)[1])),
      btn('again', 'Answer again', e => againMenu(e.currentTarget, cid, n), { 'aria-haspopup': 'menu' }),
      n.odds?.some(o => o?.[0] != null) && btn('words', 'Show word choices', () => { S.words = S.words === n.id ? null : n.id; draw(); }, { 'aria-pressed': S.words === n.id ? 'true' : 'false' }),
      voice() && btn('speak', 'Read aloud', () => speak(split(n.text)[1])),
      s && el('button', { type: 'button', class: 'text dim', onclick: () => receipt(n) }, s.rate ? `${s.rate} tokens a second` : 'Details')));
  return a;
}

const open_ = new Set();                 // thoughts that were unfolded
function fill(a, n, text, busy) {
  const body = a.querySelector('.body'), marks = n.marks || [], crew = n.crew || [];
  let t = text;
  marks.map((m, i) => [m.off, 0xE100 + i]).concat(crew.map((c, i) => [c[0], 0xE200 + i]).slice(1)).sort((x, y) => y[0] - x[0]).forEach(([off, code]) => { let k = off; while (k < t.length && !/\s/.test(t[k])) k++; t = t.slice(0, k) + String.fromCharCode(code) + t.slice(k); });
  const [thought, rest, over] = split(t), out = [];
  if (thought) {
    const d = el('details', { class: 'thought', open: open_.has(n.id), ontoggle: e => e.target.open ? open_.add(n.id) : open_.delete(n.id) }, el('summary', null, over ? 'How it thought about this' : 'Thinking…'), el('div', null, markdown(thought, { code: codeBox })));
    out.push(d);
  }
  out.push(...markdown(rest, { code: codeBox }));
  if (busy) {
    const r = S.view.reading, q = (S.view.queue || []).indexOf(n.id), mine = S.view.busy?.nid === n.id;
    if (!text || r) out.push(el('p', { class: 'state' }, el('i', { class: 'wait' }), !mine ? (q >= 0 && (S.view.busy || q > 0) ? 'Waits for the answer before it' : 'Starting') : r ? `Reading ${num(r[0])} of ${num(r[1])} tokens` : 'Reading your message'));
    else { const e = out.at(-1), into = e && !['PRE', 'DIV', 'DETAILS'].includes(e.tagName) ? (e.querySelector('li:last-child') || e) : null; (into || (out.push(el('p')), out.at(-1))).append(el('i', { class: 'caret' })); }
  } else if (!text && n.state === 'stopped') out.push(el('p', { class: 'dim' }, 'Stopped before the first word.'));
  body.replaceChildren(...out);
  if (marks.length || crew.length > 1) plant(body, marks);
}
function plant(root, marks) {            // put the events back where they happened
  const w = document.createTreeWalker(root, NodeFilter.SHOW_TEXT), hits = [];
  while (w.nextNode()) if (/[\uE100-\uE2FF]/.test(w.currentNode.data)) hits.push(w.currentNode);
  for (const t of hits) t.replaceWith(...t.data.split(/([\uE100-\uE2FF])/).map(s => { if (!/^[\uE100-\uE2FF]$/.test(s)) return s; const c = s.charCodeAt(0); return c < 0xE200 ? mark(marks[c - 0xE100]) : el('i', { class: 'splice', 'data-i': c - 0xE200 }); }));
}
function mark(m) {
  if (!m) return '';
  const text = m.kind === 'loss' ? `${m.who || 'A computer'} left here` : m.kind === 'join' ? `${m.who} joined here` : m.kind === 'move' ? `Moved from ${m.who} to ${m.to}` : `${m.who} left here, ${m.to} carried on`;
  const more = m.kind === 'join' ? `${m.who} took over part of the work from this word on.` : `The answer paused for ${m.secs} s and went on from this word.${m.of ? ` ${num(m.kept)} of ${num(m.of)} tokens of memory came from copies${m.kept < m.of ? '; the rest was read again' : ''}.` : ''}`;
  return el('button', { type: 'button', class: 'mark', title: more, onclick: e => pop(e.currentTarget, el('p', null, more)) }, text);
}
let liveDue = false;
function drawLive() { if (liveDue) return; liveDue = true; requestAnimationFrame(() => {
  liveDue = false; const n = S.live && S.full.get(S.cur)?.nodes[S.live.nid], e = n && shown.get(n.id); if (!e || !e[1].isConnected) return draw();
  const stay = atEnd(); fill(e[1], n, S.live.text, true); drawCable(); if (stay) bottom(); drawTools();
}); }

function codeBox(pre, code, lang, shut) {
  const kind = /^(html|svg)$/.test(lang) || !lang && /^\s*<(!doctype html|html|svg)/i.test(code) ? 'html' : /^(js|javascript)$/.test(lang) ? 'js' : null;
  const ext = { python: 'py', javascript: 'js', typescript: 'ts', bash: 'sh', shell: 'sh', rust: 'rs', ruby: 'rb', markdown: 'md', csharp: 'cs', kotlin: 'kt' }[lang] || (/^[a-z0-9]{1,5}$/.test(lang) ? lang : 'txt');
  return el('div', { class: 'code' }, el('div', { class: 'code-top' }, el('span', null, lang || 'Text'), el('span', null, kind && shut && el('button', { type: 'button', class: 'text', onclick: () => run(code, kind) }, icon('eye'), kind === 'js' ? 'Run' : 'Preview'), btn('save', 'Save as a file', () => save('code.' + ext, code)), btn('copy', 'Copy code', () => copy(code)))), pre);
}

// Every word with how sure the model was. Choosing another one starts a new version there.
function choices(f, n) {
  const same = n.model === S.view.model?.name && !S.view.busy, box = el('p', { class: 'words' });
  const from = n.think ? n.odds.findIndex(o => o?.[2] === '</think>') + 1 : 0;
  n.odds.forEach((o, k) => {
    if (!o || k < from) return; const [p, alt, text] = o, sure = p == null || p >= .9;
    if (sure || !alt.length) return box.append(text ?? '');
    const show = text.replace(/\n/g, '↵\n');
    box.append(el('button', { type: 'button', class: 'w' + Math.min(4, Math.floor((1 - p) * 5)), 'aria-label': `${text.trim() || 'space'}, ${Math.round(p * 100)}% sure`, onclick: e => pop(e.currentTarget, el('div', { class: 'alts' },
      el('p', null, `The model gave “${text.trim() || '␣'}” a ${Math.round(p * 100)}% chance here. It also considered:`),
      alt.map(([tid, q, s]) => el('button', { type: 'button', disabled: !same, onclick: () => { close(); S.words = null; act('branch', { cid: f.id, aid: n.id, k, token: tid, nid: id() }); } }, el('span', null, s.trim() || JSON.stringify(s).slice(1, -1)), el('small', null, `${Math.max(1, Math.round(q * 100))}%`))),
      el('p', { class: 'dim' }, same ? 'Pick one to continue from there as a new version.' : S.view.busy ? 'You can pick one when the current answer is finished.' : 'To continue from another word, switch back to the model that wrote this.'))) }, show));
  });
  return el('div', null, el('p', { class: 'dim' }, 'Darker words were less certain. That can be a fact to check, or just one of several good words.'), box);
}

// ---------------------------------------------------------------- the message box
function drawAsk() { const ph = !S.on ? 'raidllm stopped on this computer' : 'Ask anything'; if ($('ask').placeholder !== ph) $('ask').placeholder = ph; }
function drawTools() {
  const v = S.view, f = S.cur && S.full.get(S.cur), p = f ? path(f) : [], b = p.find(n => n.state === 'busy' || n.state === 'queued'), typed = $('ask').value.trim() || S.files.length;
  const conv = S.cur && S.chats.get(S.cur), group = conv ? !conv.owner : !!S.shared;
  once('sees', [group, !!conv], () => {
    $('who-sees').replaceChildren(icon(group ? 'people' : 'lock'), group ? 'Group' : 'Private');
    $('who-sees').title = group ? 'Everyone in the group can read this conversation.' : 'Only you can open what is stored of this conversation.';
  });
  once('tools', [!!v.model?.thinks, think, taste], () => {
    $('think').hidden = !v.model?.thinks; $('think').setAttribute('aria-pressed', think); $('think').replaceChildren(icon('bulb'), 'Think first'); $('think').title = 'Reasons before answering. Better for hard questions, but slower.';
    $('taste').replaceChildren(TASTE[taste][0], icon('drop'));
  });
  once('send', [!!b, !!typed], () => { const stop = b && !typed; $('send').replaceChildren(icon(stop ? 'stop' : 'up')); $('send').setAttribute('aria-label', stop ? 'Stop' : 'Send'); $('send').title = stop ? 'Stop' : 'Send'; $('send').disabled = !stop && !typed; });
  const s = [...p].reverse().find(n => n.stats)?.stats, est = Math.round(($('ask').value.length + S.files.reduce((a, x) => a + x.text.length, 0)) / 3.6), ctx = v.ctx || 4096, used = (s ? s.read + s.tokens : 0) + est;
  once('room', [Math.round(100 * used / ctx), est > ctx * .7], () => { $('room').textContent = est > ctx * .7 ? 'Probably too long for this model' : used > ctx * .5 ? `${Math.min(100, Math.round(100 * used / ctx))}% of its memory used` : ''; $('room').className = est > ctx * .7 ? 'bad' : ''; });
}
let said = null;
function status(p) { const n = p.at(-1), t = n?.role === 'assistant' ? { done: 'Answer finished.', stopped: 'Answer stopped.', busy: 'Answering.' }[n.state] || '' : ''; if (t !== said) { said = t; $('fine').textContent = ''; $('fine').append(el('span', { class: 'hide', role: 'status' }, t), 'Runs only on the computers of your group. It can be wrong, so check what matters.'); } }

function post(cid, parent, text, files) {
  const c = cid || id(), uid = id(), aid = id(), t = Date.now() / 1000; (S.sent ||= new Set()).add(c);
  bottom(true);
  return act('send', { cid: c, shared: !cid && !!S.shared, parent, uid, aid, text, files: files || [], taste, think: think && !!S.view.model?.thinks }).then(ok => {
    if (!ok) return false;
    if (!cid) { S.cur = c; store.set('cur', c); S.shared = false; }
    if (!S.full.has(c)) S.full.set(c, { id: c, leaf: aid, nodes: { [uid]: { id: uid, parent, role: 'user', text, files, at: t, state: 'done' }, [aid]: { id: aid, parent: uid, role: 'assistant', text: '', at: t, state: 'queued' } } });
    draw(); setTimeout(() => bottom(true), 60); return true;
  });
}
async function send() {
  const t = $('ask').value, f = S.cur && S.full.get(S.cur), p = f ? path(f) : [], files = S.files;
  if (!t.trim() && !files.length) { const b = p.find(n => n.state === 'busy' || n.state === 'queued'); if (b) act('stop', { cid: S.cur, aid: b.id }); return; }
  if (!S.on) return toast('raidllm is not running on this computer. Your text is kept.');
  $('ask').value = ''; S.files = []; drawFiles(); grow();
  if (!await post(S.cur, p.at(-1)?.id ?? null, t, files)) { $('ask').value = t; S.files = files; drawFiles(); grow(); }
  store.set('draft', '');
}
function grow() { const a = $('ask'); a.style.height = 'auto'; a.style.height = Math.min(a.scrollHeight, innerHeight * .4) + 'px'; drawTools(); }
function drawFiles() { $('files').replaceChildren(...S.files.map(chip)); drawTools(); }
async function take(list) {
  for (const x of [...list].slice(0, 20)) {
    if (x.size > 2e6) { toast(`${x.name} is too large. The model can read about ${num(Math.round((S.view.ctx || 4096) * 2.6 / 1000) * 1000)} characters.`); continue; }
    const text = await x.text();
    if (text.includes('\0') || (text.match(/\uFFFD/g) || []).length > text.length / 100) { toast(`${x.name} is not a text file. Pictures and PDFs are not supported yet.`); continue; }
    S.files = [...S.files, { name: x.name, text }];
  }
  drawFiles(); $('ask').focus();
}

// ---------------------------------------------------------------- panels, menus, dialogs
function drawPanel() {
  const v = S.view, m = S.mine, r = v.risk, t = x => new Date(x * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  const facts = !r ? [] : [r.lost.length ? `If ${or(r.lost)} leaves, answers wait until there is enough memory again.` : r.slow.length ? `If ${or(r.slow)} leaves, the conversation is read again first, which takes longer.` : devs().length > 1 && !r.sole?.length && 'Any one of the others can leave in the middle of an answer.',
    r.sole?.length && `Copying the experts: ${Math.round(100 * r.copied)}% are on two computers. Until all are, ${and(r.sole)} should stay.`,
    r.disk > 0 && `${Math.round(100 * r.disk)}% of the experts fit in nobody's memory and are read from disk, which is slower.`,
    r.able.length ? (r.short ? `If ${v.leader.name} leaves, ${or(r.able)} keeps the conversation but needs more memory to answer.` : `If ${v.leader.name} leaves, ${or(r.able)} takes over${r.reread ? ' after reading the conversation again' : ''}.`) : `${v.leader?.name} has to stay on for now: no other computer has a full copy and memory to spare.`].filter(Boolean);
  $('panel').replaceChildren(el('header', null, el('h2', null, 'Your computers'), btn('close', 'Close', () => togglePanel(false))),
    el('div', { class: 'in' }, devs().map(d => el('section', { class: 'pc' }, el('i', { class: 'dot ' + colour(d.uid) }), el('div', null, el('strong', null, nameOf(d)), el('p', null, d.failed ? `Cannot help: ${d.failed}.` : d.hi > d.lo ? `Layers ${d.lo + 1} to ${d.hi}.${d.experts == null ? ` Room for ${d.cap}.` : ` Holds ${Math.round(100 * d.experts)}% of the experts.`}` : d.experts ? `Holds ${Math.round(100 * d.experts)}% of the experts.` : d.cap ? 'Standing by.' : d.got != null ? `Receiving the model, ${Math.round(100 * d.got)}%.` : 'Getting ready.'),
      el('p', { class: 'dim' }, [d.lead ? 'Leads the group' : d.able ? 'Ready to take over' : null, d.hi > d.lo && (d.heirs.length ? `copies on ${and(d.heirs.map(h => devs().find(x => x.uid === h[0])?.name || '?'))}` : 'no room for copies elsewhere'), !d.direct && 'sends through the leader'].filter(Boolean).join(', ').replace(/^./, c => c.toUpperCase()))),
      m.original && m.lead && m.paired?.includes(d.name) && btn('trash', `Remove ${d.name}`, async () => { if (await sure(`Remove ${d.name}?`, 'It stops helping at once and has to be paired again to return. Conversations already stored on it stay there.', 'Remove')) act('remove', { name: d.name }); }))),
      !m.lead && el('button', { type: 'button', class: 'wide', disabled: !m.able, onclick: () => act('here') }, icon('move'), m.able ? `Let ${m.name} lead` : `${m.name} cannot lead yet`),
      el('h3', null, 'If one leaves'), facts.map(x => el('p', null, x)),
      m.code && pairing(),
      el('h3', null, 'What happened'), v.events?.length ? el('ol', { class: 'log' }, [...v.events].reverse().slice(0, 30).map(e => el('li', null, el('time', null, t(e.at)), e.text))) : el('p', { class: 'dim' }, 'Nothing yet.')));
}
function togglePanel(on = $('panel').hidden) { if (on) { $('panel').hidden = false; $('panel').dataset.kind = 'pc'; drawn.panel = null; draw(); } else { $('panel').hidden = true; $('panel').replaceChildren(); } }

let runs = 0;
function run(code, kind) {                // in a frame without network and without access to this page
  const me = ++runs, page = kind === 'js' ? `<!doctype html><meta charset=utf-8><style>body{font:14px ui-monospace,monospace;margin:12px;white-space:pre-wrap;color:#14161b;background:#fff}.e{color:#b3261e}</style><script>const say=(c,a)=>{const d=document.createElement('div');d.className=c;d.textContent=a.map(x=>typeof x==='string'?x:x instanceof Error?String(x):JSON.stringify(x,null,1)??String(x)).join(' ');document.body?document.body.append(d):addEventListener('DOMContentLoaded',()=>document.body.append(d))};for(const k of ['log','info','warn','error','debug'])console[k]=(...a)=>say(k==='error'?'e':'',a);onerror=m=>say('e',[m])<\/script><body><script type=module>${code.replace(/<\/script/gi, '<\\/script')}\n<\/script>` : code;
  const frame = el('iframe', { sandbox: 'allow-scripts', src: '/frame', title: 'Preview', referrerpolicy: 'no-referrer' });
  addEventListener('message', function on(e) { if (e.source === frame.contentWindow && e.data === 'ready' && me === runs) { frame.contentWindow.postMessage(page, '*'); removeEventListener('message', on); } });
  $('panel').hidden = false; $('panel').dataset.kind = 'run'; drawn.panel = null;
  $('panel').replaceChildren(el('header', null, el('h2', null, kind === 'js' ? 'Output' : 'Preview'), btn('again', 'Run again', () => run(code, kind)), btn('save', 'Save as a file', () => save(kind === 'js' ? 'code.js' : 'page.html', code)), btn('close', 'Close', () => togglePanel(false))), frame, el('p', { class: 'dim foot' }, 'Runs shut off from the internet, your files and this page.'));
}

let popped = null;
function close() { popped?.remove(); popped = null; }
function pop(at, ...kids) {
  close(); const p = popped = el('div', { class: 'pop' }, kids); document.body.append(p);
  const a = at.getBoundingClientRect(), b = p.getBoundingClientRect(), up = a.bottom + b.height + 12 > innerHeight && a.top > b.height;
  p.style.left = Math.max(8, Math.min(a.left, innerWidth - b.width - 8)) + 'px'; p.style.top = Math.max(8, up ? a.top - b.height - 6 : Math.min(a.bottom + 6, innerHeight - b.height - 8)) + 'px';
  p.back = at; p.querySelector('button:not(:disabled)')?.focus(); return p;
}
function menu(at, items) {
  const p = pop(at, items.filter(Boolean).map(([n, label, f, note, on]) => el('button', { type: 'button', role: on == null ? 'menuitem' : 'menuitemradio', 'aria-checked': on == null ? null : String(on), class: 'item', onclick: () => { close(); f(); } }, icon(on ? 'check' : n), el('span', null, label, note && el('small', null, note)))));
  p.setAttribute('role', 'menu');
  p.addEventListener('keydown', e => { const b = [...p.querySelectorAll('button')], i = b.indexOf(document.activeElement); if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); b[(i + (e.key === 'ArrowDown' ? 1 : b.length - 1)) % b.length].focus(); } });
}
addEventListener('pointerdown', e => { if (popped && !popped.contains(e.target)) close(); }, true);

const dialog = el('dialog', { 'aria-labelledby': 'dialog-title' }); document.body.append(dialog);
dialog.addEventListener('click', e => { if (e.target === dialog && !dialog.dataset.stay) dialog.close(); });
function sheet(title, ...kids) { delete dialog.dataset.stay; dialog.replaceChildren(el('header', null, el('h2', { id: 'dialog-title' }, title), btn('close', 'Close', () => dialog.close())), el('div', { class: 'in' }, kids)); if (!dialog.open) dialog.showModal(); }
function sure(title, text, yes) {
  return new Promise(f => { const d = el('dialog', { class: 'small', 'aria-label': title }, el('h2', null, title), el('p', null, text), el('div', { class: 'end' }, el('button', { type: 'button', onclick: () => d.close() }, 'Cancel'), el('button', { type: 'button', class: 'main', onclick: () => { d.ok = true; d.close(); } }, yes))); d.addEventListener('close', () => { d.remove(); f(!!d.ok); }); document.body.append(d); d.showModal(); });
}
function toast(text, undo) {
  const t = el('div', { class: 'toast' }, el('span', null, text), undo && el('button', { type: 'button', onclick: () => { undo(); t.remove(); } }, 'Undo')); $('toasts').append(t);
  while ($('toasts').children.length > 4) $('toasts').firstChild.remove(); setTimeout(() => t.remove(), undo ? 6000 : 5000);
}

// someone wants in: only the original main computer is asked
let askBox = null;
setInterval(() => {
  const a = S.on && S.mine.ask;
  if (!a && askBox) { askBox.remove(); askBox = null; }
  if (a && !askBox) {
    const say = x => { act('allow', { answer: x }); };
    askBox = el('dialog', { class: 'small', 'aria-label': 'A computer wants to join' }, el('h2', null, `Let ${a.name} join?`), el('p', null, `It entered the right code from ${a.ip}. A computer you let in helps with the work and keeps a copy of all your conversations, so only allow computers you trust.`),
      el('div', { class: 'end' }, el('button', { type: 'button', onclick: () => say('no') }, 'Refuse'), el('button', { type: 'button', onclick: () => say('once') }, 'Only this time'), el('button', { type: 'button', class: 'main', onclick: () => say('yes') }, 'Allow')));
    askBox.addEventListener('cancel', e => e.preventDefault()); document.body.append(askBox); askBox.showModal();
  }
}, 200);

function chatMenu(at, c) {
  menu(at, [['pin', c.pin ? 'Unpin' : 'Pin', () => act('pin', { cid: c.id, pin: !c.pin })], ['edit', 'Rename', () => rename(c)], c.owner && ['people', 'Share with the group', () => share(c)], ['save', 'Save as text', () => exportChat(c, false)], ['save', 'Save with all versions', () => exportChat(c, true)], ['trash', 'Delete', () => remove(c)]]);
}
async function share(c) {
  if (!await sure('Share with the group?', `Everyone in the group will be able to read “${c.title || 'this conversation'}”, and to continue, rename or delete it. This cannot be taken back.`, 'Share')) return;
  const to = id(); if (await act('share', { cid: c.id, nid: to })) { if (S.cur === c.id) { S.cur = to; store.set('cur', to); } toast('Shared with the group.'); if (S.chats.has(to)) open(to); }
}
function whoSees() {
  const c = S.cur && S.chats.get(S.cur);
  if (c?.owner) return share(c);
  if (c) return toast('Everyone in the group can read this conversation. Start a new one for something private.');
  S.shared = !S.shared; drawTools();
}
async function showKey() {
  const k = await call('/key').catch(e => toast(e.message)); if (!k) return;
  const i = el('input', { type: 'text', id: 'other', autocomplete: 'off', spellcheck: 'false' });
  const use = async () => { if (i.value.trim() && await act('key', { words: i.value })) location.reload(); };
  sheet('Your key', el('p', null, 'Whoever has this key can open your private conversations. Without it nobody can, and nobody can replace it. Write it down and keep it somewhere safe, in case this computer is lost.'),
    el('p', { class: 'key' }, k.words), el('div', { class: 'end' }, el('button', { type: 'button', onclick: () => copy(k.words) }, 'Copy')),
    el('h3', null, 'Use your key from another computer'), el('label', { for: 'other', class: 'dim' }, 'Your private conversations are then open here too.'), i,
    el('div', { class: 'end' }, el('button', { type: 'button', class: 'main', onclick: use }, 'Use this key')));
}
function rename(c) {
  const i = el('input', { type: 'text', 'aria-label': 'Title', maxlength: '120' }); i.value = c.title || '';
  const go = () => { act('title', { cid: c.id, title: i.value }); dialog.close(); };
  sheet('Rename', i, el('div', { class: 'end' }, el('button', { type: 'button', class: 'main', onclick: go }, 'Save'))); i.addEventListener('keydown', e => e.key === 'Enter' && go()); i.select();
}
const hiding = new Map();                 // deleted, but can still be undone
function remove(c) {
  if (S.cur === c.id) fresh();
  const drop = () => { hiding.delete(c.id); drawn.list = null; act('drop', { cid: c.id }); };
  hiding.set(c.id, setTimeout(drop, 6000)); drawn.list = null; draw();
  toast(c.owner ? 'Deleted.' : 'Deleted for everyone in the group.', () => { clearTimeout(hiding.get(c.id)); hiding.delete(c.id); drawn.list = null; draw(); });
}
addEventListener('pagehide', () => { for (const [cid, t] of hiding) { clearTimeout(t); fetch('/do', { method: 'POST', keepalive: true, headers: { 'X-Raidllm-Key': key, 'Content-Type': 'application/json' }, body: JSON.stringify({ do: 'drop', cid }) }); } });
function save(name, text) { const u = URL.createObjectURL(new Blob([text], { type: 'text/plain;charset=utf-8' })), a = el('a', { href: u, download: name }); a.click(); setTimeout(() => URL.revokeObjectURL(u), 1000); }
async function exportChat(c, all) {
  const f = await call('/chat/' + c.id).catch(e => toast(e.message)); if (!f) return; const name = (c.title || 'conversation').replace(/[^\p{L}\p{N} _-]/gu, '').trim().slice(0, 60) || 'conversation';
  if (all) return save(name + '.json', JSON.stringify(f, null, 1));
  save(name + '.md', `# ${c.title}\n\n` + path(f).map(n => n.role === 'user' ? `**You:** ${(n.files || []).map(x => `[${x.name}] `).join('')}${n.text}` : split(n.text)[1]).join('\n\n---\n\n') + '\n');
}
function againMenu(at, cid, n) {
  const go = (t, th = n.think) => () => { S.words = null; act('again', { cid, aid: n.id, nid: id(), taste: t, think: th }); bottom(true); };
  menu(at, [['again', 'Another answer', go(n.taste === 'exact' ? 'balanced' : n.taste)], ['again', 'More exact', go('exact')], ['again', 'More lively', go('lively')], S.view.model?.thinks && ['bulb', n.think ? 'Without thinking first' : 'Think first', go(n.taste, !n.think)]]);
}
function receipt(n) {
  const s = n.stats, rows = [['Written by', S.view.opts?.find(o => o.name === n.model)?.title || n.model], ['Computers', and(s.devices || [])], ['Length', many(s.tokens, 'token')], s.rate && ['Speed', `${s.rate} tokens a second`], s.first != null && ['First word after', `${s.first} s`], ['Conversation read', `${many(s.read, 'token')}, ${num(s.reused)} still in memory`], s.guessed > 0 && ['Guessed ahead', `${Math.round(100 * s.right / s.guessed)}% of the small model’s guesses were right`], ['Variety', TASTE[n.taste]?.[0] || ''], n.marks?.length > 0 && ['Survived', and(n.marks.map(m => m.kind === 'join' ? `${m.who} joining` : m.kind === 'move' ? `a move to ${m.to}` : `losing ${m.who}`))]].filter(Boolean);
  sheet('About this answer', el('dl', null, rows.map(([a, b]) => [el('dt', null, a), el('dd', null, b)])));
}
const voice = () => window.speechSynthesis?.getVoices().find(v => v.localService && v.lang.slice(0, 2) === (navigator.language || 'en').slice(0, 2)) || window.speechSynthesis?.getVoices().find(v => v.localService);
function speak(t) { if (speechSynthesis.speaking) return speechSynthesis.cancel(); const u = new SpeechSynthesisUtterance(t.replace(/```[^]*?```/g, ' ').replace(/[*_#`>|]/g, '')); u.voice = voice(); speechSynthesis.speak(u); }

function settings() {
  const t = el('textarea', { rows: 6, id: 'rules', maxlength: '4000', placeholder: 'For example: Keep answers short. I am a student in Lagos. Use metric units.' }); t.value = S.settings;
  sheet('Settings', el('label', { for: 'rules' }, el('strong', null, 'Instructions for your private conversations')), t, el('p', { class: 'dim' }, 'The model reads this before each of your private conversations. It is stored encrypted, just like them.'),
    el('div', { class: 'end' }, el('button', { type: 'button', class: 'main', onclick: () => { act('settings', { text: t.value }); dialog.close(); toast('Saved.'); } }, 'Save')),
    el('h3', null, 'Look'), el('div', { class: 'seg3', role: 'group', 'aria-label': 'Look' }, [['', 'As the system'], ['light', 'Light'], ['dark', 'Dark']].map(([k, l]) => el('button', { type: 'button', 'aria-pressed': String(store.get('look', '') === k), onclick: e => { store.set('look', k); look(); for (const b of e.currentTarget.parentNode.children) b.setAttribute('aria-pressed', String(b === e.currentTarget)); } }, l))),
    el('h3', null, 'Shortcuts'), el('dl', null, [['New conversation', 'Ctrl Shift O'], ['Find or do anything', 'Ctrl K'], ['Your computers', 'Ctrl .'], ['Stop the answer', 'Esc'], ['New line', 'Shift Enter']].map(([a, b]) => [el('dt', null, a), el('dd', null, b)])),
    el('h3', null, 'Who can read what'),
    el('p', { class: 'dim' }, 'A private conversation is stored on every computer of the group, so that it survives, but encrypted: only your key opens it. The computer that leads has to see your question while it answers, and the others that compute could work out much of it with special tools. So use a group you trust, and keep real secrets out of it.'),
    el('p', { class: 'dim' }, S.mine.kept === false ? 'This computer was let in only once, so it keeps nothing on disk, and your key is gone when raidllm stops. Write it down first if you want to read these conversations again.' : 'Everything stays in the folder .raidllm of these computers. Nothing is sent anywhere else.'),
    el('div', { class: 'end' }, el('button', { type: 'button', onclick: showKey }, 'Show my key')),
    el('p', { class: 'dim' }, 'raidllm is made by Abdulrahman Musa and Claude. MIT License.'));
}
const look = () => { const k = store.get('look', ''); k ? document.documentElement.dataset.theme = k : delete document.documentElement.dataset.theme; }; look();

function palette() {
  const i = el('input', { type: 'text', 'aria-label': 'Find or do anything', placeholder: 'Find a conversation, or type what to do' }), out = el('div', { class: 'found' }); let at = 0;
  const doing = [['New conversation', fresh], ['Your computers', () => togglePanel(true)], ['Change the model', pickModel], ['Settings and instructions', settings], S.cur && ['Rename this conversation', () => rename(S.chats.get(S.cur))], S.cur && ['Save this conversation as text', () => exportChat(S.chats.get(S.cur))], !S.mine.lead && S.mine.able && [`Let ${S.mine.name} lead`, () => act('here')]].filter(Boolean);
  const fillIt = () => {
    const q = i.value.toLowerCase(), hit = s => q.split(/\s+/).every(w => s.toLowerCase().includes(w));
    const all = [...doing.filter(d => hit(d[0])).map(d => ['go', ...d]), ...[...S.chats.values()].filter(c => hit(c.title || '')).sort((a, b) => b.used - a.used).slice(0, 8).map(c => ['file', c.title, () => { S.peek = true; open(c.id); }])]; at = Math.min(at, all.length - 1);
    put(out, ...all.map(([n, l, f], k) => el('button', { type: 'button', class: 'item' + (k === at ? ' at' : ''), onclick: () => { dialog.close(); f(); } }, icon(n), el('span', null, l))), !all.length && el('p', { class: 'dim' }, 'Nothing found.'));
  };
  sheet('Find or do anything', i, out); i.addEventListener('input', () => { at = 0; fillIt(); }); fillIt(); i.focus();
  i.addEventListener('keydown', e => { const n = out.querySelectorAll('button').length; if (e.key === 'ArrowDown') at = (at + 1) % n; else if (e.key === 'ArrowUp') at = (at + n - 1) % n; else if (e.key === 'Enter') return out.querySelector('.at')?.click(); else return; e.preventDefault(); fillIt(); });
}
const pickModel = () => sheet('Choose a model', models(false), el('p', { class: 'dim' }, 'Your conversations stay. The new model reads them again when you continue one.'));

// ---------------------------------------------------------------- scrolling and keys
const sc = $('scroll');
let follow = true, auto = 0;
const atEnd = () => follow;
sc.addEventListener('scroll', () => { const gap = sc.scrollHeight - sc.scrollTop - sc.clientHeight; if (gap < 60) follow = true; else if (performance.now() - auto > 120) follow = false; $('down').hidden = gap < 200; });
function bottom(force) { if (!S.cur || $('main').classList.contains('setup')) return; if (force) follow = true; if (!follow) return; auto = performance.now(); sc.scrollTop = sc.scrollHeight; }

$('new').append(icon('plus'), 'New conversation'); $('shut').append(icon('side')); $('menu').append(icon('side')); $('more').append(icon('dots')); $('down').append(icon('down')); $('attach').append(icon('clip'));
const side = on => { if (innerWidth <= 860) { $('app').classList.toggle('side-on', on); $('veil').hidden = !on; } else { $('app').classList.toggle('no-side', !on); store.set('side', on); } };
if (!store.get('side', true)) $('app').classList.add('no-side');
$('menu').onclick = () => side(true); $('shut').onclick = () => side(false); $('veil').onclick = () => side(false);
$('new').onclick = fresh; $('who').onclick = settings; $('strip').onclick = () => togglePanel($('panel').hidden || $('panel').dataset.kind !== 'pc'); $('model').onclick = pickModel; $('down').onclick = () => bottom(true);
$('who-sees').onclick = whoSees;
$('more').onclick = e => S.cur && chatMenu(e.currentTarget, S.chats.get(S.cur));
$('think').onclick = () => { think = !think; store.set('think', think); drawTools(); };
$('taste').onclick = e => menu(e.currentTarget, Object.entries(TASTE).map(([k, [l, n]]) => ['blank', l, () => { taste = k; store.set('taste', k); drawTools(); }, n, k === taste]));
$('attach').onclick = () => $('pick').click(); $('pick').onchange = e => { take(e.target.files); e.target.value = ''; };
$('form').onsubmit = e => { e.preventDefault(); send(); };
$('ask').value = store.get('draft', ''); $('ask').oninput = () => { grow(); store.set('draft', $('ask').value); };
$('ask').onkeydown = e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); if ($('ask').value.trim() || S.files.length) send(); } else if (e.key === 'ArrowUp' && !$('ask').value && S.cur) { const n = path(S.full.get(S.cur)).findLast(n => n.role === 'user'); if (n) { e.preventDefault(); S.replace = { id: n.id }; draw(); } } };
$('ask').onpaste = e => { if (e.clipboardData.files.length) { e.preventDefault(); return take(e.clipboardData.files); } const t = e.clipboardData.getData('text'); if (t.length > 4000) { e.preventDefault(); S.files = [...S.files, { name: 'Pasted text.txt', text: t }]; drawFiles(); } };
let seek; $('find').oninput = e => { clearTimeout(seek); const q = e.target.value.trim(); seek = setTimeout(async () => { S.hits = q ? await call('/search?q=' + encodeURIComponent(q)).catch(() => []) : null; draw(); }, 150); };
addEventListener('keydown', e => {
  const c = e.ctrlKey || e.metaKey, k = e.key.toLowerCase();
  if (c && k === 'k') { e.preventDefault(); palette(); } else if (c && e.shiftKey && k === 'o') { e.preventDefault(); fresh(); } else if (c && k === '.') { e.preventDefault(); togglePanel(); }
  else if (e.key === 'Escape') { if (popped) { const b = popped.back; close(); b?.focus?.(); } else if (!document.querySelector('dialog[open]')) { const b = S.view.busy; if (b && b.cid === S.cur) act('stop', { cid: b.cid, aid: b.nid }); else if (!$('panel').hidden) togglePanel(false); } }
});
let drag = 0; addEventListener('dragenter', e => { if (e.dataTransfer?.types.includes('Files')) { drag++; $('drop').hidden = false; } }); addEventListener('dragleave', () => { if (--drag <= 0) { drag = 0; $('drop').hidden = true; } }); addEventListener('dragover', e => e.preventDefault()); addEventListener('drop', e => { e.preventDefault(); drag = 0; $('drop').hidden = true; if (e.dataTransfer.files.length && ready()) take(e.dataTransfer.files); });
new ResizeObserver(() => { document.querySelector('.hero')?.draw(); drawCable(); bottom(); }).observe($('sheet')); addEventListener('resize', grow);
document.fonts?.ready.then(() => { grow(); drawCable(); });
window.speechSynthesis?.addEventListener?.('voiceschanged', () => { shown.clear(); draw(); });
grow(); draw(); listen();
