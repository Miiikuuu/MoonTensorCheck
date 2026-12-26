// SPDX-License-Identifier: Apache-2.0
'use strict';

// Graph values come exclusively from the non-executable JSON block.
const $ = id => document.getElementById(id);
const graph = JSON.parse($('model').textContent);
const kind = document.documentElement.dataset.kind;
const engine = kind === 'engine';
const onnx = kind === 'onnx';
const nodes = graph.nodes;
const panel = $('details');
const canvas = $('canvas');
const pane = $('pane');
const producer = new Map();
const consumers = new Map();
const weights = new Map();
const metadata = new Map();
const items = [];
const columns = [];
const edges = [];
let selected = -1;
let scale = 1;
let matches = [];
let cursor = -1;
let measured = 0;
let total = 0;

function add(parent, tag, text, cls = '') {
  const el = document.createElement(tag);
  el.textContent = text;
  el.className = cls;
  parent.append(el);
  return el;
}

function label(n) {
  return n.name || n.op + ' #' + n.index;
}

function link(name, index) {
  const el = add(panel, 'button', name, 'link');
  el.onclick = () => select(index, true);
  return el;
}

function operator(n) {
  if (kind !== 'network') return n.op;
  const subtype = n.attributes.find(a => (a.name === 'type' || a.name === 'op') && typeof a.value === 'string');
  return subtype ? n.op + ' · ' + subtype.value : n.op;
}

function nonfinite(stats) {
  return stats && [stats.min, stats.max, stats.avg].some(v => typeof v === 'string');
}

function shape(t) {
  return (t.dtype ? t.dtype + ' ' : '') + (t.shape ? JSON.stringify(t.shape) : 'unknown rank');
}

function measurement(el, stats) {
  const card = add(el, 'div', '', 'measurements');
  add(card, 'code', 'Sample · ' + shape(stats) + ' · ' + stats.count + (stats.count === 1 ? ' value' : ' values'));
  if (!stats.count) {
    add(card, 'small', 'Empty tensor');
    return;
  }
  const range = add(card, 'div', '', nonfinite(stats) ? 'range alert' : 'range');
  for (const key of ['min', 'avg', 'max']) {
    const value = stats[key];
    const col = add(range, 'span', '');
    add(col, 'small', key);
    const text = typeof value === 'number' ? Number(value.toPrecision(6)) : value;
    add(col, 'span', text ?? '—').title = String(value);
  }
}

for (const t of graph.initializers || []) weights.set(t.name, t);
for (const t of [...graph.inputs, ...graph.outputs, ...(graph.values || [])]) metadata.set(t.name, t);
for (const n of nodes) {
  for (const name of n.outputs) {
    if (!name) continue;
    // An optimized engine can reuse a name. Do not invent a producer.
    producer.set(name, producer.has(name) ? null : n.index);
  }
  for (const name of n.inputs) {
    if (!name) continue;
    if (!consumers.has(name)) consumers.set(name, new Set());
    consumers.get(name).add(n.index);
  }
}

const width = 222, height = 96, gapX = 82, gapY = 44, margin = 40;
function connect(parent, child) {
  const from = items[parent], to = items[child];
  const x = from.x + width, y = from.y + height / 2, end = to.y + height / 2;
  const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
  path.setAttribute('d', 'M' + x + ' ' + y + ' C' + (x + 45) + ' ' + y + ' ' +
    (to.x - 45) + ' ' + end + ' ' + to.x + ' ' + end);
  path.setAttribute('marker-end', 'url(#arrow)');
  $('links').append(path);
  edges.push({parent, child, path});
}

for (const n of nodes) {
  const parents = new Set(n.inputs.map(name => producer.get(name)).filter(i => items[i]));
  let depth = 0;
  for (const p of parents) depth = Math.max(depth, items[p].depth + 1);
  const row = columns[depth] || 0;
  columns[depth] = row + 1;
  const x = margin + depth * (width + gapX), y = margin + row * (height + gapY);
  const button = add(canvas, 'button', '', 'node');
  button.style.left = x + 'px';
  button.style.top = y + 'px';
  button.style.width = width + 'px';
  button.style.height = height + 'px';
  button.title = label(n);
  button.setAttribute('aria-pressed', 'false');
  button.onclick = () => select(n.index);
  const head = add(button, 'small', '');
  add(head, 'span', '#' + n.index + '  ·  ' + (n.domain || (onnx ? 'ONNX' : 'TensorRT')));
  add(button, 'b', operator(n));
  add(button, 'span', n.name && n.name.toLowerCase() !== n.op.toLowerCase()
    ? n.name : '→ ' + n.outputs.join(', '));
  const ports = engine ? [...n.input_ports, ...n.output_ports] : [];
  const count = ports.filter(p => p.statistics).length;
  const warning = ports.some(p => nonfinite(p.statistics));
  measured += count;
  total += ports.length;
  if (warning) {
    button.classList.add('warning');
    add(head, 'span', 'NaN / Inf', 'badge alert');
  } else if (count) {
    add(head, 'span', count + '/' + ports.length + ' ports', 'badge');
  }
  const search = [operator(n), n.name, n.domain, ...n.inputs, ...n.outputs].join(' ').toLowerCase();
  items.push({x, y, depth, button, search, measured: count > 0, warning, missing: count < ports.length});
  for (const p of parents) connect(p, n.index);
}

const showStats = Boolean(graph.sample || measured);
$('filter').hidden = !showStats;
$('title').textContent = graph.name || 'Untitled graph';
$('title').title = $('title').textContent;
$('stats').textContent = onnx
  ? nodes.length + ' nodes  ·  ' + graph.initializers.length + ' initializers  ·  IR ' + graph.ir_version
  : (engine ? 'TensorRT engine' : 'TensorRT network') + '  ·  ' + nodes.length + ' layers' +
    (showStats ? '  ·  ' + measured + '/' + total + ' ports measured' : '');
const rows = columns.reduce((m, n) => Math.max(m, n), 1);
canvas.style.width = (2 * margin + Math.max(0, columns.length * (width + gapX) - gapX)) + 'px';
canvas.style.height = (2 * margin + rows * (height + gapY) - gapY) + 'px';

function setScale(v) {
  scale = Math.min(2, Math.max(.25, v));
  const w = canvas.offsetWidth * scale, h = canvas.offsetHeight * scale;
  // Use the new scroll area before centering. A scrollbar left by the
  // previous zoom level must not affect the next position or fit.
  $('bounds').style.width = w + 'px';
  $('bounds').style.height = h + 'px';
  const tx = Math.max(0, (pane.clientWidth - w) / 2), ty = Math.max(0, (pane.clientHeight - h) / 2);
  canvas.style.transform = 'translate(' + tx + 'px,' + ty + 'px) scale(' + scale + ')';
  $('zoom').textContent = Math.round(scale * 100) + '%';
  $('out').disabled = scale <= .25;
  $('in').disabled = scale >= 2;
  if (items[selected]) items[selected].button.scrollIntoView({block: 'center', inline: 'center'});
}

// A binding-only dump does not declare input/output modes. Show its names
// together, and link only the edges actually present in the layer list.
function connections(name, direction) {
  const p = producer.get(name);
  if (p === null) {
    add(panel, 'small', 'Multiple producers · ambiguous connection');
    return;
  }
  if (direction !== 'out' && p !== undefined) link('← ' + label(nodes[p]), p);
  if (direction !== 'in') {
    for (const id of consumers.get(name) || []) link('→ ' + label(nodes[id]), id);
  }
}

function ports(title, names, direction, details) {
  if (!names.length) return;
  add(panel, 'h3', title);
  for (const [index, name] of names.entries()) {
    if (!name) {
      add(panel, 'small', 'Optional port omitted');
      continue;
    }
    const t = details ? details[index] : weights.get(name) || metadata.get(name);
    const el = add(panel, 'div', name, 'item');
    if (t) {
      const prefix = weights.has(name) ? 'Weight · ' : engine ? 'Engine · ' : '';
      add(el, 'code', prefix + shape(t) + (t.location ? ' · ' + t.location : ''));
      if (t.format) add(el, 'code', t.format);
      if (t.statistics) measurement(el, t.statistics);
      else if (details && showStats) add(el, 'small', 'No measurement');
    }
    connections(name, direction);
  }
}

function profiles() {
  if (!graph.profiles.length) return;
  add(panel, 'h3', 'Optimization profiles');
  for (const [index, profile] of graph.profiles.entries()) {
    const box = add(panel, 'details', '');
    add(box, 'summary', 'Profile ' + index);
    for (const [name, shapes] of Object.entries(profile)) {
      const el = add(box, 'div', name, 'item');
      for (const key of ['min', 'opt', 'max']) {
        add(el, 'code', key + ' ' + JSON.stringify(shapes[key]));
        const values = shapes[key + '_values'];
        if (values) add(el, 'code', key + ' values ' + JSON.stringify(values));
      }
    }
  }
}

function coverage() {
  const box = add(panel, 'div', '', 'summary');
  add(box, 'b', measured + ' of ' + total + ' ports measured');
  const bar = add(box, 'progress', '');
  bar.max = total;
  bar.value = measured;
  bar.setAttribute('aria-label', 'Measured ports');
  const sample = graph.sample;
  if (sample) {
    const runner = sample.runner ? sample.runner + ' · Iteration ' + sample.iteration : 'Single tensor set';
    add(box, 'small', runner);
    if (sample.unmatched_tensors.length) {
      const d = add(panel, 'details', '');
      add(d, 'summary', 'Unmatched tensors (' + sample.unmatched_tensors.length + ')');
      for (const name of sample.unmatched_tensors) add(d, 'code', name);
    }
  }
  const warnings = items.filter(it => it.warning).length;
  if (warnings) {
    const b = add(panel, 'button', 'NaN / Inf in ' + warnings +
      (warnings === 1 ? ' layer' : ' layers') + ' →', 'alert');
    b.onclick = () => {
      $('filter').value = 'warning';
      $('search').value = '';
      search();
      next();
    };
  }
}

function overview() {
  add(panel, 'h2', onnx ? 'Model overview' : engine ? 'Engine overview' : 'Network overview');
  if (onnx) {
    add(panel, 'small', graph.opsets.map(s => (s.domain || 'ONNX') + ' opset ' + s.version).join(' · '));
  } else {
    add(panel, 'small', (engine ? 'Optimized TensorRT engine' : 'Parsed TensorRT network') +
      ' · ' + nodes.length + (nodes.length === 1 ? ' layer' : ' layers'));
  }
  if (engine && graph.device_memory !== null) {
    add(panel, 'code', 'Device memory · ' + graph.device_memory.toLocaleString('en-US') + ' bytes');
  }
  if (showStats) coverage();
  ports('Inputs', graph.inputs.map(t => t.name), 'out');
  ports('Outputs', graph.outputs.map(t => t.name), 'in');
  if (engine) {
    const other = graph.bindings.filter(name => !metadata.has(name));
    ports('Bindings', other, 'both');
    profiles();
  }
  add(panel, 'h3', 'Operators');
  const counts = new Map();
  for (const n of nodes) counts.set(n.op, (counts.get(n.op) || 0) + 1);
  for (const [op, count] of counts) {
    const b = add(panel, 'button', op + '  ×  ' + count);
    b.onclick = () => {
      $('filter').value = 'all';
      $('search').value = op;
      search(op);
      next();
    };
  }
}

function select(i, scroll = false) {
  if (items[selected]) items[selected].button.setAttribute('aria-pressed', 'false');
  selected = i;
  for (const edge of edges) edge.path.classList.toggle('hot', edge.parent === i || edge.child === i);
  panel.replaceChildren();
  panel.scrollTop = 0;
  const n = nodes[i];
  if (!n) return overview();
  items[i].button.setAttribute('aria-pressed', 'true');
  if (scroll) items[i].button.scrollIntoView({block: 'center', inline: 'center'});
  add(panel, 'h2', label(n));
  add(panel, 'small', '#' + i + '  ·  ' + operator(n));
  ports('Inputs', n.inputs, 'in', n.input_ports);
  ports('Outputs', n.outputs, 'out', n.output_ports);
  if (n.attributes.length) add(panel, 'h3', 'Attributes');
  for (const attr of n.attributes) {
    const el = add(panel, 'div', attr.name, 'item');
    const text = typeof attr.value === 'string' ? attr.value : JSON.stringify(attr.value);
    add(el, 'code', engine && attr.name === 'Metadata' ? text.replaceAll('\u001e', '\n') : text);
  }
}

function search(operator) {
  const text = $('search').value.trim().toLowerCase();
  const filter = $('filter').value;
  matches = [];
  cursor = -1;
  for (const [i, it] of items.entries()) {
    const found = operator === undefined ? it.search.includes(text) : nodes[i].op === operator;
    const hit = found && (filter === 'all' || it[filter]);
    if (hit) matches.push(i);
    it.button.classList.toggle('dim', !hit);
  }
  $('count').textContent = matches.length + (matches.length === 1 ? ' result' : ' results');
  $('next').disabled = !matches.length;
}

function next(reverse = false) {
  if (!matches.length) return;
  if (reverse && cursor === -1) cursor = 0;
  cursor = (cursor + (reverse ? -1 : 1) + matches.length) % matches.length;
  select(matches[cursor], true);
}

function reset() {
  $('filter').value = 'all';
  $('search').value = '';
  search();
  select(-1);
  const fit = (pane.clientWidth - 8) / canvas.offsetWidth;
  setScale(fit >= .5 ? Math.min(1, fit) : 1);
  pane.scrollTo(0, 0);
}

$('next').onclick = () => next();
$('filter').onchange = () => { search(); next(); };
$('search').oninput = () => search();
$('search').onkeydown = e => { if (e.key === 'Enter') next(e.shiftKey); };
$('in').onclick = () => setScale(scale + .25);
$('out').onclick = () => setScale(scale - .25);
$('reset').onclick = reset;
window.addEventListener('resize', () => setScale(scale));
window.addEventListener('keydown', e => {
  if (e.key === 'Escape') reset();
  if (e.key === '/' && e.target !== $('search') && !e.ctrlKey && !e.metaKey && !e.altKey) {
    e.preventDefault();
    $('search').focus();
  }
});
reset();
