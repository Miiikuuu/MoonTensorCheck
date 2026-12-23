// SPDX-License-Identifier: Apache-2.0

///|
/// Export an offline graph explorer. Model data is JSON in a non-executable
/// script. Escaping '<' keeps names from ending the script block. All model
/// values are inserted through textContent, never parsed as markup.
pub fn Model::visualize(self : Model) -> String {
  let payload = @json.to_json(self.info)
    .stringify()
    .replace_all(old="<", new="\\u003c")
  viewer.replace(old="__MODEL__", new=payload)
}

///|
let viewer =
  #|<!doctype html>
  #|<html lang="en">
  #|<meta charset="utf-8">
  #|<meta name="viewport" content="width=device-width,initial-scale=1">
  #|<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
  #|<title>ONNX graph · MoonTensorCheck</title>
  #|<style>
  #|*{box-sizing:border-box}
  #|:root{--ink:#142c36;--muted:#586e79;--rule:#d9e4e5;--a:#0a6d61;--pale:#e7f7f2}
  #|body{margin:0;height:100dvh;display:grid;grid-template-rows:auto auto 1fr;font:14px/1.5 system-ui;color:var(--ink)}
  #|header,nav{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
  #|header,nav{padding:12px 22px;border-bottom:1px solid var(--rule)}
  #|header{justify-content:space-between}
  #|.logo{display:flex;gap:10px;align-items:center;font-weight:750;letter-spacing:-.02em;font-size:17px}
  #|.mark{background:var(--a);border-radius:8px;width:26px;height:26px;display:grid;place-items:center;color:white}
  #|strong,h2,h3{overflow-wrap:anywhere}
  #|h2{margin:0;font-size:20px;letter-spacing:-.02em}
  #|h3{margin:24px 0 7px;font-size:11px;text-transform:uppercase;color:var(--muted);letter-spacing:.09em}
  #|button,input{font:inherit;border:1px solid #cbdcdb;border-radius:7px;color:inherit;background:white;padding:6px 11px}
  #|button{cursor:pointer}
  #|button:hover{background:var(--pale)}
  #|:focus-visible{outline:3px solid #4dbdaf;outline-offset:2px}
  #|input{width:min(32vw,320px)}
  #|#count{margin-right:auto}
  #|small,.muted,#count{color:var(--muted);font-size:12px}
  #|main{display:grid;grid-template-columns:1fr 300px;overflow:hidden}
  #|#pane{overflow:auto;background:radial-gradient(#d6e3e3 .9px,transparent 1px) 0 0/18px 18px,#f6faf9}
  #|#canvas{position:relative;transform-origin:top left}
  #|#bounds{position:relative;overflow:hidden}
  #|svg{position:absolute;inset:0;overflow:visible;pointer-events:none}
  #|path{stroke:#91aeae;stroke-width:1.7;fill:none}
  #|path.hot{stroke:var(--a);stroke-width:3}
  #|.node{display:grid;gap:1px;text-align:left;position:absolute;width:208px;height:86px;padding:9px 13px;border-radius:10px;box-shadow:0 3px 7px #18313109}
  #|.node>*{text-overflow:ellipsis;white-space:nowrap;overflow:hidden}
  #|.node b{color:var(--a);font-size:15px}
  #|.node[aria-pressed=true]{background:var(--pale);border-color:var(--a);box-shadow:0 0 0 2px var(--a)}
  #|.node.dim{opacity:.35}
  #|aside{overflow:auto;background:white;border-left:1px solid var(--rule);padding:22px;overflow-wrap:anywhere}
  #|aside button,aside .item{display:block;margin:5px 0;width:100%;text-align:left}
  #|.item{padding:7px 0;border-bottom:1px solid var(--rule)}
  #|code{font:12px/1.5 ui-monospace,monospace;white-space:pre-wrap;display:block;overflow-wrap:anywhere;color:var(--muted)}
  #|@media(max-width:720px){main{grid-template-columns:1fr;grid-template-rows:55% 45%}aside{border-top:1px solid var(--rule)}header,nav{padding:10px 14px;gap:7px}input{flex:1}#stats{display:none}}
  #|</style>
  #|<header>
  #|  <div class="logo"><span class="mark">M</span>MoonTensorCheck <span class="muted">/</span> <strong id="title"></strong></div>
  #|  <span id="stats" class="muted"></span>
  #|</header>
  #|<nav aria-label="Graph controls">
  #|  <input id="search" type="search" placeholder="Find operator, node or tensor" aria-label="Search nodes">
  #|  <button id="next">Next</button><span id="count" role="status"></span>
  #|  <button id="reset">Overview</button><button id="out" aria-label="Zoom out">−</button>
  #|  <span id="zoom">100%</span><button id="in" aria-label="Zoom in">+</button>
  #|</nav>
  #|<main>
  #|  <section id="pane" aria-label="ONNX execution graph"><div id="bounds"><div id="canvas">
  #|    <svg id="links" aria-hidden="true">
  #|      <defs><marker id="arrow" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><polygon points="0,0 10,5 0,10" fill="#44938c"/></marker></defs>
  #|    </svg></div></div></section>
  #|  <aside aria-label="Selection" id="details"></aside>
  #|</main>
  #|<script type="application/json" id="model">__MODEL__</script>
  #|<script>
  #|'use strict';
  #|const $ = id => document.getElementById(id);
  #|const graph = JSON.parse($('model').textContent), nodes = graph.nodes;
  #|const producer = new Map(), consumers = new Map(), weights = new Map(), metadata = new Map();
  #|const items = [], edges = [], columns = [], panel = $('details'), canvas = $('canvas');
  #|let selected = -1, scale = 1, matches = [], cursor = -1;
  #|$('title').textContent = graph.name || 'Untitled graph';
  #|$('stats').textContent = nodes.length + ' nodes  ·  ' + graph.initializers.length + ' initializers  ·  IR ' + graph.ir_version;
  #|const label = n => n.name || n.op + ' #' + n.index;
  #|function add(parent, tag, text, cls = '') {
  #|  const el = document.createElement(tag);
  #|  el.textContent = text;
  #|  el.className = cls;
  #|  parent.append(el);
  #|  return el;
  #|}
  #|function link(name, index) {
  #|  const b = add(panel, 'button', name);
  #|  b.onclick = () => select(index, true);
  #|  return b;
  #|}
  #|function measure(t) {
  #|  return t.dtype + ' ' + (t.shape ? JSON.stringify(t.shape) : 'unknown rank');
  #|}
  #|for (const t of graph.initializers) weights.set(t.name, t);
  #|for (const t of [...graph.inputs, ...graph.outputs, ...graph.values]) metadata.set(t.name,t);
  #|for (const n of nodes) {
  #|  for (const o of n.outputs) if (o) producer.set(o, n.index);
  #|  for (const x of n.inputs) {
  #|    if (!x) continue;
  #|    if (!consumers.has(x)) consumers.set(x, []);
  #|    consumers.get(x).push(n.index);
  #|  }
  #|}
  #|for (const n of nodes) {
  #|  let depth = 0;
  #|  const parents = new Set(n.inputs.map(x => producer.get(x)).filter(i => items[i]));
  #|  for (const parent of parents) depth = Math.max(depth, items[parent].depth + 1);
  #|  const row = columns[depth] || 0;
  #|  columns[depth] = row + 1;
  #|  const x = 40 + depth * 290, y = 45 + row * 132;
  #|  const button = add(canvas, 'button', '', 'node');
  #|  button.style.left = x + 'px';
  #|  button.style.top = y + 'px';
  #|  button.onclick = () => select(n.index);
  #|  add(button, 'small', '#' + n.index + '  ·  ' + (n.domain || 'ONNX'));
  #|  add(button, 'b', n.op);
  #|  add(button, 'span', n.name && n.name.toLowerCase() !== n.op.toLowerCase() ? n.name : '→ ' + n.outputs.join(', '));
  #|  const search = [n.op, n.name, n.domain, ...n.inputs, ...n.outputs].join(' ').toLowerCase();
  #|  items.push({x, y, depth, button, search});
  #|  for (const parent of parents) {
  #|    const from = items[parent], left = from.x + 208, top = from.y + 43;
  #|    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
  #|    path.setAttribute('d', 'M'+left+' '+top+' C'+(left+45)+' '+top+' '+(x-45)+' '+(y+43)+' '+x+' '+(y+43));
  #|    path.setAttribute('marker-end', 'url(#arrow)');
  #|    $('links').append(path);
  #|    edges.push({parent, child:n.index, path});
  #|  }
  #|}
  #|function setScale(v) {
  #|  scale = Math.min(2, Math.max(.25, v));
  #|  const w = canvas.offsetWidth*scale, h = canvas.offsetHeight*scale;
  #|  const tx = Math.max(0, ($('pane').clientWidth-w)/2);
  #|  const ty = Math.max(0, ($('pane').clientHeight-h)/2);
  #|  $('bounds').style.width = (tx+w)+'px';
  #|  $('bounds').style.height = (ty+h)+'px';
  #|  canvas.style.transform = 'translate(' + tx + 'px,' + ty + 'px) scale(' + scale + ')';
  #|  $('zoom').textContent = Math.round(scale*100) + '%';
  #|  if (items[selected]) items[selected].button.scrollIntoView({block:'center',inline:'center'});
  #|}
  #|canvas.style.width = (columns.length * 290 + 10) + 'px';
  #|canvas.style.height = (columns.reduce((m,n)=>Math.max(m,n), 1) * 132 + 55) + 'px';
  #|setScale(1);
  #|window.addEventListener('resize', () => setScale(scale));
  #|function ports(title, names, inputs) {
  #|  add(panel,'h3',title);
  #|  for (const name of names) {
  #|    if (!name) { add(panel, 'small', 'Optional port omitted'); continue; }
  #|    const t = weights.get(name) || metadata.get(name);
  #|    const p = producer.get(name);
  #|    const item = inputs && p !== undefined ? link(name,p) : add(panel,'div',name,'item');
  #|    if (t) add(item,'code',(weights.has(name) ? 'Weight · ' : '') + measure(t));
  #|    if (!inputs) for (const id of consumers.get(name) || []) link('→ ' + label(nodes[id]),id);
  #|  }
  #|}
  #|function select(i, scroll = false) {
  #|  selected = i;
  #|  for (const [idx,item] of items.entries()) item.button.setAttribute('aria-pressed',String(idx === i));
  #|  for (const e of edges) e.path.classList.toggle('hot',e.parent === i || e.child === i);
  #|  panel.replaceChildren();
  #|  const n = nodes[i];
  #|  if (!n) {
  #|    add(panel,'h2','Model');
  #|    add(panel,'small',graph.opsets.map(s => (s.domain || 'ONNX') + ' opset ' + s.version).join(' · '));
  #|    ports('Inputs', graph.inputs.map(t=>t.name),false);
  #|    ports('Outputs', graph.outputs.map(t=>t.name),true);
  #|    add(panel,'h3','Operators');
  #|    const counts = new Map();
  #|    for (const m of nodes) counts.set(m.op,(counts.get(m.op) || 0)+1);
  #|    for (const [op,count] of counts) {
  #|      const b = add(panel,'button',op + '  ×  ' + count);
  #|      b.onclick = () => { $('search').value=op; search(); next(); };
  #|    }
  #|    return;
  #|  }
  #|  if (scroll) items[i].button.scrollIntoView({block:'center',inline:'center'});
  #|  add(panel,'h2',label(n));
  #|  add(panel,'small','#' + i + '  ·  ' + n.op);
  #|  ports('Inputs', n.inputs, true);
  #|  ports('Outputs', n.outputs, false);
  #|  if (n.attributes.length) add(panel,'h3','Attributes');
  #|  for (const attr of n.attributes) {
  #|    const el = add(panel,'div',attr.name,'item');
  #|    add(el,'code',JSON.stringify(attr.value));
  #|  }
  #|  panel.scrollTop = 0;
  #|}
  #|function search() {
  #|  const text = $('search').value.trim().toLowerCase();
  #|  matches = [];
  #|  cursor = -1;
  #|  for (const [i,it] of items.entries()) {
  #|    const hit = it.search.includes(text);
  #|    if (hit) matches.push(i);
  #|    it.button.classList.toggle('dim', !hit);
  #|  }
  #|  $('count').textContent = matches.length + (matches.length === 1 ? ' result' : ' results');
  #|  $('next').disabled = !matches.length;
  #|}
  #|function next() {
  #|  if (matches.length) { cursor = (cursor+1) % matches.length; select(matches[cursor],true); }
  #|}
  #|$('next').onclick=next;
  #|$('search').oninput=search;
  #|$('search').onkeydown=e=>{ if (e.key==='Enter') next(); };
  #|$('in').onclick=()=>setScale(scale+.25);
  #|$('out').onclick=()=>setScale(scale-.25);
  #|$('reset').onclick=()=>{ $('search').value=''; search(); select(-1); setScale(1); $('pane').scrollTo(0,0); };
  #|search();
  #|select(-1);
  #|</script>
  #|</html>
