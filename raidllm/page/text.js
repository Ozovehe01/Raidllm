// Turns an answer into page elements: Markdown, highlighted code and formulas.
// Nothing here ever parses HTML, so text written by a model cannot become markup.
const NS = { svg: 'http://www.w3.org/2000/svg', math: 'http://www.w3.org/1998/Math/MathML' };

export function el(tag, props, ...kids) {
  const [ns, name] = tag.includes(':') ? tag.split(':') : [null, tag];
  const e = ns ? document.createElementNS(NS[ns], name) : document.createElement(name);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') e.setAttribute('class', v);
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else if (k in e && !ns && typeof v !== 'string') e[k] = v;
    else e.setAttribute(k, v === true ? '' : v);
  }
  e.append(...kids.flat(9).filter(x => x != null && x !== false));
  return e;
}

// ---------------------------------------------------------------- formulas
const GREEK = 'alpha α beta β gamma γ delta δ epsilon ϵ varepsilon ε zeta ζ eta η theta θ vartheta ϑ iota ι kappa κ lambda λ mu μ nu ν xi ξ pi π rho ρ sigma σ tau τ upsilon υ phi ϕ varphi φ chi χ psi ψ omega ω Gamma Γ Delta Δ Theta Θ Lambda Λ Xi Ξ Pi Π Sigma Σ Phi Φ Psi Ψ Omega Ω infty ∞ partial ∂ nabla ∇ hbar ℏ ell ℓ emptyset ∅ Re ℜ Im ℑ aleph ℵ angle ∠ dots … ldots … cdots ⋯ vdots ⋮ ddots ⋱ prime ′ degree °';
const OPS = 'cdot · times × div ÷ pm ± mp ∓ le ≤ leq ≤ ge ≥ geq ≥ ne ≠ neq ≠ approx ≈ equiv ≡ sim ∼ simeq ≃ cong ≅ propto ∝ to → rightarrow → leftarrow ← Rightarrow ⇒ Leftarrow ⇐ leftrightarrow ↔ Leftrightarrow ⇔ iff ⇔ implies ⇒ mapsto ↦ in ∈ notin ∉ subset ⊂ subseteq ⊆ supset ⊃ supseteq ⊇ cup ∪ cap ∩ setminus ∖ forall ∀ exists ∃ neg ¬ land ∧ wedge ∧ lor ∨ vee ∨ oplus ⊕ otimes ⊗ circ ∘ ast ∗ star ⋆ perp ⊥ parallel ∥ mid ∣ ll ≪ gg ≫ langle ⟨ rangle ⟩ lfloor ⌊ rfloor ⌋ lceil ⌈ rceil ⌉ lbrace { rbrace } vert | Vert ‖ colon : therefore ∴ because ∵';
const BIG = 'sum ∑ prod ∏ coprod ∐ int ∫ iint ∬ iiint ∭ oint ∮ bigcup ⋃ bigcap ⋂';
const FUN = 'sin cos tan cot sec csc arcsin arccos arctan sinh cosh tanh log ln lg exp min max sup inf lim det dim ker gcd deg arg Pr argmin argmax mod';
const pairs = s => { const a = s.split(' '), m = {}; for (let i = 0; i < a.length; i += 2) m[a[i]] = a[i + 1]; return m; };
const TEX = { greek: pairs(GREEK), ops: pairs(OPS), big: pairs(BIG), fun: new Set(FUN.split(' ')) };
const OVER = { hat: '^', widehat: '^', bar: '‾', overline: '‾', vec: '→', dot: '˙', ddot: '¨', tilde: '~', widetilde: '~' };

export function math(src, block) {
  const toks = src.match(/\\[a-zA-Z]+|\\.|[{}^_&]|\d+(?:\.\d+)?|\s+|[^]/g) || [];
  let i = 0;
  const m = (t, p, ...k) => el('math:' + t, p, ...k);
  const row = a => a.length === 1 ? a[0] : m('mrow', null, a);
  const skip = () => { while (/^\s+$/.test(toks[i] || '')) i++; };
  const arg = () => {
    skip();
    if (toks[i] === '{') { i++; const r = run(t => t === '}'); i++; return row(r); }
    return atom() || m('mrow');
  };
  const raw = () => {                                   // {plain text}
    skip(); if (toks[i] !== '{') return toks[i++] || '';
    let d = 0, s = ''; do { const t = toks[i++]; if (t === '{' && d++ === 0) continue; if (t === '}' && --d === 0) break; s += t ?? ''; } while (i < toks.length);
    return s;
  };
  function atom() {
    skip();
    const t = toks[i++];
    if (t == null) return null;
    if (t === '{') { const r = run(x => x === '}'); i++; return row(r); }
    if (/^\d/.test(t)) return m('mn', null, t);
    if (/^[a-zA-Z]$/.test(t)) return m('mi', null, t);
    if (t[0] !== '\\') return m('mo', '()[]|/'.includes(t) ? { stretchy: 'false' } : null, t === '-' ? '−' : t === '*' ? '∗' : t);
    const c = t.slice(1);
    if (TEX.greek[c]) return m('mi', null, TEX.greek[c]);
    if (TEX.big[c]) return m('mo', { largeop: 'true', movablelimits: block ? 'false' : 'true', 'data-big': c.includes('int') ? '' : '1' }, TEX.big[c]);
    if (TEX.ops[c]) return m('mo', null, TEX.ops[c]);
    if (TEX.fun.has(c)) return m('mo', { 'data-big': /^(lim|min|max|sup|inf|arg)/.test(c) ? '1' : '', lspace: '0.1em', rspace: '0.17em' }, c);
    if (OVER[c]) return m('mover', { accent: 'true' }, arg(), m('mo', { stretchy: /wide|over|bar/.test(c) ? 'true' : 'false' }, OVER[c]));
    switch (c) {
      case 'frac': case 'dfrac': case 'tfrac': return m('mfrac', null, arg(), arg());
      case 'binom': return m('mrow', null, m('mo', null, '('), m('mfrac', { linethickness: '0' }, arg(), arg()), m('mo', null, ')'));
      case 'sqrt': {
        skip(); if (toks[i] !== '[') return m('msqrt', null, arg());
        i++; const n = run(x => x === ']'); i++; return m('mroot', null, arg(), row(n));
      }
      case 'text': case 'mbox': case 'textbf': case 'textit': case 'operatorname': return m('mtext', null, raw().replace(/^ | $/g, '\u00a0'));
      case 'mathbf': case 'boldsymbol': return m('mrow', { class: 'b' }, arg());
      case 'mathbb': return m('mi', null, [...raw()].map(x => ({ R: 'ℝ', N: 'ℕ', Z: 'ℤ', Q: 'ℚ', C: 'ℂ', P: 'ℙ', E: '𝔼' })[x] || x).join(''));
      case 'mathrm': return m('mi', { mathvariant: 'normal' }, raw());
      case 'mathcal': case 'mathit': case 'mathsf': return arg();
      case 'boxed': return m('mrow', { class: 'boxed' }, arg());
      case 'underbrace': return m('munder', null, arg(), m('mo', null, '⏟'));
      case 'left': case 'right': case 'big': case 'Big': case 'bigl': case 'bigr': case 'Bigl': case 'Bigr': {
        skip(); let d = toks[i++] || ''; if (d === '.') return m('mrow');
        d = d[0] === '\\' ? TEX.ops[d.slice(1)] || d.slice(1) : d; return m('mo', { stretchy: 'true', fence: 'true' }, d);
      }
      case 'begin': {
        const kind = raw(); if (/array/.test(kind)) { skip(); if (toks[i] === '{') raw(); }
        const rows = [[]];
        while (i < toks.length) {
          const cell = run(x => x === '&' || x === '\\\\' || x === '\\end');
          rows.at(-1).push(m('mtd', null, cell));
          const x = toks[i++]; if (x === '\\\\') rows.push([]); else if (x !== '&') { raw(); break; }
        }
        const t = m('mtable', { class: /align|cases|split/.test(kind) ? 'left' : '' }, rows.filter(r => r.length > 1 || r[0]?.childNodes.length).map(r => m('mtr', null, r)));
        const f = { pmatrix: '()', bmatrix: '[]', vmatrix: '||', cases: '{' }[kind.replace('*', '')];
        // Drawn as borders: not every system has a font with brackets that grow.
        if (!f) return t;
        t.setAttribute('class', t.getAttribute('class') + ' f' + { '(': 'round', '[': 'square', '|': 'bar', '{': 'brace' }[f[0]]); return t;
      }
      case ',': case ':': case ';': case ' ': return m('mspace', { width: '0.2em' });
      case '!': return m('mrow');
      case 'quad': return m('mspace', { width: '1em' });
      case 'qquad': return m('mspace', { width: '2em' });
      case 'displaystyle': case 'limits': case 'nolimits': case 'nonumber': return m('mrow');
      default: return m('mtext', null, c.length === 1 ? c : t);
    }
  }
  function run(stop) {
    const out = [];
    for (;;) {
      skip();
      if (i >= toks.length || stop(toks[i])) return out;
      const before = i;
      let a = toks[i] === '^' || toks[i] === '_' ? m('mrow') : atom(), sub, sup;
      for (skip(); toks[i] === '^' || toks[i] === '_' || toks[i] === "'"; skip()) {
        if (toks[i] === "'") { i++; sup = sup ? m('mrow', null, sup, m('mo', null, '′')) : m('mo', null, '′'); continue; }
        const up = toks[i++] === '^', x = arg(); if (up) sup = sup ? m('mrow', null, sup, x) : x; else sub = x;
      }
      if (a && (sub || sup)) {
        const under = block && a.getAttribute('data-big') === '1';
        a = sub && sup ? m(under ? 'munderover' : 'msubsup', null, a, sub, sup) : sub ? m(under ? 'munder' : 'msub', null, a, sub) : m(under ? 'mover' : 'msup', null, a, sup);
      }
      if (a) out.push(a);
      if (i === before) i++;
    }
  }
  return m('math', { display: block ? 'block' : 'inline' }, m('mrow', null, run(() => false)));
}

// ---------------------------------------------------------------- code
const WORDS = {
  py: 'and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield None True False self match case',
  js: 'async await break case catch class const continue default delete do else export extends finally for from function if import in instanceof let new of return static super switch this throw try typeof var void while yield null undefined true false interface type enum implements public private readonly',
  c: 'auto bool break case catch char class const constexpr continue default delete do double else enum extern false final float for fn func go goto if impl import inline int interface let long match mod mut namespace new nil null nullptr override package private protected pub public return self short signed sizeof static string struct super switch template this throw throws true try type typedef typename union unsigned use using var virtual void volatile where while u8 u16 u32 u64 i8 i16 i32 i64 usize String chan defer range select map',
  sql: 'select from where and or not in is null as join left right inner outer full on group by order having limit offset insert into values update set delete create table drop alter add index view union all distinct case when then else end exists between like asc desc primary key foreign references default with over partition count sum avg min max',
  sh: 'if then else elif fi for while do done case esac in function return exit export local echo cd sudo source set unset true false',
};
const KIN = { python: 'py', python3: 'py', javascript: 'js', typescript: 'js', ts: 'js', tsx: 'js', jsx: 'js', json: 'js', bash: 'sh', shell: 'sh', zsh: 'sh', console: 'sh', yaml: 'sh', yml: 'sh', toml: 'sh', ruby: 'py', r: 'py', mysql: 'sql', postgresql: 'sql', xml: 'html', svg: 'html', vue: 'html' };

function paint(code, lang) {
  const k = KIN[lang] || lang || 'c', out = [];
  const comment = { py: '#[^\\n]*', sh: '#[^\\n]*', sql: '--[^\\n]*|/\\*[^]*?(?:\\*/|$)', html: '<!--[^]*?(?:-->|$)', css: '/\\*[^]*?(?:\\*/|$)' }[k] || '//[^\\n]*|/\\*[^]*?(?:\\*/|$)';
  if (/^(text|txt|plain|plaintext|markdown|md|diff|output)$/.test(k)) return [code];
  const string = (k === 'py' ? '"""[^]*?(?:"""|$)|\'\'\'[^]*?(?:\'\'\'|$)|' : k === 'js' ? '`(?:\\\\[^]|[^`\\\\])*`?|' : '') + '"(?:\\\\.|[^"\\\\\\n])*"?|\'(?:\\\\.|[^\'\\\\\\n])*\'?';
  const re = new RegExp(`(${comment})|(${string})|(${k === 'html' ? '</?[\\w-]+|/?>' : '\\b\\d[\\w.]*\\b'})|([A-Za-z_$][\\w$]*)(?=(\\s*\\()?)`, 'g');
  const words = new Set((WORDS[k] || WORDS.c).split(' '));
  let at = 0;
  for (const x of code.matchAll(re)) {
    const cls = x[1] ? 'c' : x[2] ? 's' : x[3] ? (k === 'html' ? 'k' : 'n') : words.has(k === 'sql' ? x[4].toLowerCase() : x[4]) ? 'k' : x[5] ? 'f' : null;
    if (!cls) continue;
    out.push(code.slice(at, x.index), el('span', { class: 'h-' + cls }, x[0]));
    at = x.index + x[0].length;
  }
  out.push(code.slice(at));
  return out;
}

// ---------------------------------------------------------------- Markdown
const LINK = /^(https?:\/\/|mailto:)/i;
const INLINE = new RegExp([
  '(`+)([^]*?[^`])\\1(?!`)', '\\\\\\(([^]*?)\\\\\\)', '\\$(?![\\s\\d][^$]*\\s\\$)([^\\s$](?:[^$\\n]*[^\\s$\\\\])?)\\$(?!\\d)',
  '\\*\\*(?=\\S)([^]*?\\S)\\*\\*(?!\\*)', '~~(?=\\S)([^]*?\\S)~~', '(?<![\\w*])\\*(?=[^\\s*])([^*]*?[^\\s*])\\*(?![\\w*])', '(?<!\\w)_(?=[^\\s_])([^_]*?[^\\s_])_(?!\\w)',
  '!?\\[([^\\]]*)\\]\\(\\s*<?([^\\s)>]+)>?(?:\\s+"[^"]*")?\\s*\\)', '(https?:\\/\\/[^\\s<>()\\[\\]"\']+[^\\s<>()\\[\\]"\'.,;:!?])', '\\\\([\\\\`*_{}\\[\\]()#+\\-.!~$|>])', '(<br\\s*\\/?>)', '\\$\\$([^$]+)\\$\\$', '\\n'].join('|'), 'g');

function inline(s) {
  const out = []; let at = 0;
  for (const x of s.matchAll(INLINE)) {
    out.push(s.slice(at, x.index)); at = x.index + x[0].length;
    if (x[2] != null) out.push(el('code', null, x[2].replace(/^ (.*) $/, '$1')));
    else if (x[3] != null || x[4] != null) out.push(math(x[3] ?? x[4]));
    else if (x[5] != null) out.push(el('strong', null, inline(x[5])));
    else if (x[6] != null) out.push(el('s', null, inline(x[6])));
    else if (x[7] != null || x[8] != null) out.push(el('em', null, inline(x[7] ?? x[8])));
    else if (x[10] != null) out.push(LINK.test(x[10]) ? link(x[10], inline(x[9] || x[10])) : x[9]);
    else if (x[11] != null) out.push(link(x[11], [x[11]]));
    else if (x[12] != null) out.push(x[12]);
    else if (x[14] != null) out.push(math(x[14]));
    else out.push(el('br'));
  }
  out.push(s.slice(at));
  return out.filter(x => x !== '');
}
const link = (href, kids) => el('a', { href, target: '_blank', rel: 'noopener noreferrer', title: href }, kids);

const ITEM = /^(\s*)([-*+•](?=\s|$)|\d{1,9}[.)](?=\s+\S))\s*(.*)$/;      // a lone "91." is an answer, not a list
const NEXT = /^(\s*)([-*+•]|\d{1,9}[.)])(?:\s+|$)(.*)$/;            // inside a list it may still be empty
const cells = l => l.trim().replace(/^\||\|$/g, '').split(/(?<!\\)\|/).map(c => c.trim().replace(/\\\|/g, '|'));

export function markdown(src, opts = {}) {
  const L = src.replace(/\r/g, '').replace(/\t/g, '    ').split('\n'), out = [];
  let i = 0, x;
  const starts = l => /^\s{0,3}(#{1,6}\s|>|```|~~~|\\\[|\$\$)/.test(l) || ITEM.test(l) || /^\s{0,3}([-*_])(\s*\1){2,}\s*$/.test(l);
  while (i < L.length) {
    const l = L[i];
    if (!l.trim()) { i++; continue; }
    if ((x = l.match(/^(\s*)(`{3,}|~{3,})\s*([\w+#.-]*)/))) {
      const body = []; let shut = false;
      for (i++; i < L.length; i++) { if (L[i].trim().startsWith(x[2]) && !L[i].trim().replace(/[`~]/g, '')) { shut = true; i++; break; } body.push(L[i].replace(new RegExp(`^\\s{0,${x[1].length}}`), '')); }
      const code = body.join('\n'), lang = x[3].toLowerCase();
      const pre = el('pre', { tabindex: '0' }, el('code', null, paint(code, lang)));
      out.push(opts.code ? opts.code(pre, code, lang, shut) : pre);
    } else if ((x = l.match(/^\s{0,3}(\\\[|\$\$)(.*)$/))) {
      const end = x[1] === '$$' ? '$$' : '\\]'; let body = x[2];
      if (body.includes(end)) i++; else for (i++; i < L.length;) { body += '\n' + L[i]; if (L[i++].includes(end)) break; }
      const at = body.indexOf(end), rest = at < 0 ? '' : body.slice(at + 2).trim();
      out.push(el('div', { class: 'formula', tabindex: '0' }, math(at < 0 ? body : body.slice(0, at), true)));
      if (rest) out.push(el('p', null, inline(rest)));
    } else if ((x = l.match(/^\s{0,3}(#{1,6})\s+(.*?)\s*#*$/))) {
      out.push(el('h' + Math.min(6, x[1].length + 1), null, inline(x[2]))); i++;
    } else if (/^\s{0,3}([-*_])(\s*\1){2,}\s*$/.test(l)) {
      out.push(el('hr')); i++;
    } else if (/^\s{0,3}>/.test(l)) {
      const body = []; while (i < L.length && /^\s{0,3}>/.test(L[i])) body.push(L[i++].replace(/^\s{0,3}>\s?/, ''));
      out.push(el('blockquote', null, markdown(body.join('\n'), opts)));
    } else if (l.includes('|') && /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/.test(L[i + 1] || '') && L[i + 1].includes('-') && cells(l).length === cells(L[i + 1]).length) {
      const side = cells(L[i + 1]).map(c => /^:-+:$/.test(c) ? 'mid' : /-:$/.test(c) ? 'end' : null), head = cells(l), rows = [];
      for (i += 2; i < L.length && L[i].includes('|') && L[i].trim(); i++) rows.push(cells(L[i]));
      out.push(el('div', { class: 'scroll', tabindex: '0' }, el('table', null,
        el('thead', null, el('tr', null, head.map((c, j) => el('th', { class: side[j] }, inline(c))))),
        el('tbody', null, rows.map(r => el('tr', null, head.map((_, j) => el('td', { class: side[j] }, inline(r[j] || '')))))))));
    } else if ((x = l.match(ITEM))) {
      const base = x[1].length, num = /\d/.test(x[2]), items = []; let loose = false;
      while (i < L.length) {
        const y = L[i].match(NEXT);
        if (y && y[1].length < base + 2 && y[1].length >= base - 1 && /\d/.test(y[2]) === num) { items.push([y[3]]); i++; continue; }
        if (y && y[1].length < base + 2) break;
        if (!L[i].trim()) { if (/^\s{2,}\S/.test(L[i + 1] || '') || (L[i + 1] || '').match(ITEM)) { loose = true; items.at(-1).push(''); i++; continue; } break; }
        if (!/^\s{2,}/.test(L[i]) && (starts(L[i]) || items.at(-1).at(-1) === '')) break;
        items.at(-1).push(L[i++]);
      }
      out.push(el(num ? 'ol' : 'ul', { start: num ? x[2].slice(0, -1) : null }, items.map(it => {
        const rest = it.slice(1), pad = Math.min(...rest.filter(r => r.trim()).map(r => r.match(/^\s*/)[0].length), 9);
        const task = it[0].match(/^\[([ xX])\]\s+(.*)/), kids = markdown([task ? task[2] : it[0], ...rest.map(r => r.slice(pad))].join('\n'), opts);
        const flat = kids[0]?.tagName === 'P' ? [...kids[0].childNodes, ...kids.slice(1)] : kids;
        return el('li', { class: task ? 'task' : null }, task && el('input', { type: 'checkbox', disabled: true, checked: task[1] !== ' ' }), task || !loose ? flat : kids);
      })));
    } else {
      const body = [l.trimStart()]; for (i++; i < L.length && L[i].trim() && !starts(L[i]); i++) body.push(L[i].trimStart());
      out.push(el('p', null, inline(body.join('\n'))));
    }
  }
  return out;
}
