'use strict';
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const {webcrypto} = require('node:crypto');

const escapeHtml = value => String(value).replace(/[&<>"']/g, ch => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[ch]));
const decodeHtml = value => value.replace(/&(#x[\da-f]+|#\d+|amp|lt|gt|quot|apos|nbsp);/gi, (match, entity) => {
  if (entity[0] === '#') return String.fromCodePoint(entity[1].toLowerCase() === 'x' ? parseInt(entity.slice(2), 16) : Number(entity.slice(1)));
  return ({amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: '\u00a0'})[entity.toLowerCase()];
});
class TextNode {
  constructor(text) { this.textContent = String(text); this.parentNode = null; }
}
class Element {
  constructor(tag) {
    this.tagName = tag.toUpperCase(); this.attributes = {}; this.children = []; this.parentNode = null;
    this.style = {}; this.listeners = {}; this._value = ''; this._html = null;
    const tokens = () => new Set((this.attributes.class || '').split(/\s+/).filter(Boolean));
    const save = set => { this.attributes.class = [...set].join(' '); };
    this.classList = {
      add: (...names) => { const set = tokens(); names.forEach(n => set.add(n)); save(set); },
      remove: (...names) => { const set = tokens(); names.forEach(n => set.delete(n)); save(set); },
      contains: name => tokens().has(name),
      toggle: (name, force) => { const set = tokens(); const on = force === undefined ? !set.has(name) : Boolean(force); if (on) set.add(name); else set.delete(name); save(set); return on; }
    };
  }
  get id() { return this.attributes.id || ''; }
  set id(value) { this.setAttribute('id', value); }
  get value() { return this._value; }
  set value(value) { this._value = String(value); }
  get textContent() { return this._html === null ? this.children.map(child => child.textContent).join('') : decodeHtml(this._html.replace(/<[^>]*>/g, '')); }
  set textContent(value) { this.clear(); this.appendChild(new TextNode(value == null ? '' : value)); }
  get innerHTML() { return this._html === null ? this.children.map(child => child instanceof TextNode ? escapeHtml(child.textContent) : child.outerHTML).join('') : this._html; }
  set innerHTML(value) { this.clear(); this._html = String(value); }
  get outerHTML() { return '<' + this.tagName.toLowerCase() + Object.entries(this.attributes).map(([key, value]) => ' ' + key + '="' + escapeHtml(value) + '"').join('') + '>' + this.innerHTML + '</' + this.tagName.toLowerCase() + '>'; }
  clear() { for (const child of this.children) child.parentNode = null; this.children = []; this._html = null; }
  appendChild(child) { if (child.parentNode) child.parentNode.removeChild(child); this.children.push(child); child.parentNode = this; return child; }
  removeChild(child) { const i = this.children.indexOf(child); if (i < 0) throw new Error('Child not found'); this.children.splice(i, 1); child.parentNode = null; return child; }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  getAttribute(name) { return Object.hasOwn(this.attributes, name) ? this.attributes[name] : null; }
  addEventListener(type, listener) { (this.listeners[type] ||= []).push(listener); }
  click() { const event = {type: 'click', target: this, currentTarget: this, preventDefault() {}}; for (const listener of this.listeners.click || []) listener.call(this, event); }
  focus() {}
  select() {}
}
function makeDocument(html) {
  const elements = [], byId = new Map();
  // Exclude raw script/style contents and comments so markup-like strings are not elements.
  const markup = html.replace(/<!--[\s\S]*?-->/g, '').replace(/<(script|style)\b[^>]*>[\s\S]*?<\/\1\s*>/gi, '');
  const tags = /<([a-z][\w:-]*)\b((?:"[^"]*"|'[^']*'|[^'">])*)>/gi;
  for (const match of markup.matchAll(tags)) {
    const el = new Element(match[1]);
    const attrs = /([^\s=/>]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+)))?/g;
    for (const attr of match[2].matchAll(attrs)) el.setAttribute(attr[1].toLowerCase(), decodeHtml(attr[2] ?? attr[3] ?? attr[4] ?? ''));
    el.value = el.getAttribute('value') ?? '';
    for (const item of (el.getAttribute('style') || '').split(';')) { const colon = item.indexOf(':'); if (colon >= 0) el.style[item.slice(0, colon).trim()] = item.slice(colon + 1).trim(); }
    // Preserve initial text for leaf elements (not a full HTML tree parser).
    const tail = markup.slice(match.index + match[0].length);
    const leaf = /^([^<]*)<\//.exec(tail);
    if (leaf) { el.textContent = decodeHtml(leaf[1]); if (el.tagName === 'TEXTAREA') el.value = el.textContent; }
    elements.push(el);
    if (el.id) { if (byId.has(el.id)) throw new Error('Duplicate HTML id: ' + el.id); byId.set(el.id, el); }
  }
  return {
    body: elements.find(el => el.tagName === 'BODY') || new Element('body'),
    getElementById(id) { if (!byId.has(id)) throw new Error('Unknown HTML id: ' + id); return byId.get(id); },
    querySelectorAll(selector) { if (!['.tab-btn', '.tab-panel'].includes(selector)) throw new Error('Unsupported selector: ' + selector); return elements.filter(el => el.classList.contains(selector.slice(1))); },
    createElement: tag => new Element(tag), createTextNode: text => new TextNode(text),
    addEventListener(type, listener) { (this.listeners[type] ||= []).push(listener); }, listeners: {},
    execCommand: () => true
  };
}
function plainArrays(value) {
  if (ArrayBuffer.isView(value)) return Array.from(value);
  if (Array.isArray(value)) return value.map(plainArrays);
  if (value && typeof value === 'object') return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, plainArrays(v)]));
  return value;
}
const pageFilename = process.env.PAGE ? path.resolve(process.env.PAGE) : path.resolve(__dirname, '../../app/metavoi.html');
const fields = {theta: 'inp-theta', se: 'inp-se', tau2: 'inp-tau2', k: 'inp-k', withinVar: 'inp-within-var',
  mcid: 'inp-mcid', population: 'inp-pop', horizon: 'inp-horizon', cost: 'inp-cost', discount: 'inp-discount', studydata: 'inp-studydata',
  lambda: 'inp-lambda'};
const optionalFields = new Set(['lambda']);  // set only when a test gives it (B7 K1)
const decisionFields = ['mcid', 'population', 'horizon', 'cost', 'discount'];
const cardIds = ['decision-stats', 'evpi-stats', 'evsi-stats', 'evsi-verdict', 'dominance-stats', 'entropy-stats', 'bootstrap-stats'];
async function runOne(run, html, script, filename) {
  const document = makeDocument(html), alerts = [], plots = {};
  const result = {id: run.id, alerts};
  // A direct VM global avoids proxy overhead while retaining fresh realm built-ins.
  const context = vm.createContext(vm.constants.DONT_CONTEXTIFY);
  Object.assign(context, {document, navigator: {}, TextEncoder, crypto: webcrypto, console,
    alert: message => alerts.push(String(message)),
    setTimeout: callback => { callback(); return 1; }, clearTimeout() {},
    Plotly: {newPlot(id, traces, layout, config) { plots[id] = plainArrays(structuredClone({id, traces, layout, config})); }}
  });
  let asynchronousError;
  const rejected = error => { asynchronousError = error; };
  process.on('unhandledRejection', rejected);
  let phase = 'load';
  try {
    vm.runInContext(script, context, {filename});
    phase = 'run';
    for (const id of run.clicks || []) document.getElementById(id).click();
    if (run.mode === 'study') document.getElementById('inputToggle').click();
    else if (run.mode !== 'summary') throw new Error('Unknown mode: ' + run.mode);
    const keys = (run.mode === 'study' ? ['studydata', ...decisionFields, 'lambda'] : Object.keys(fields).filter(k => k !== 'studydata'))
      .filter(k => !optionalFields.has(k) || Object.hasOwn(run.inputs, k));
    if (run.kind !== 'example') for (const key of keys) {
      if (!Object.hasOwn(run.inputs, key)) throw new Error('Missing input: ' + key);
      document.getElementById(fields[key]).value = run.inputs[key];
    }
    const initialReport = document.getElementById('report-json').textContent;
    document.getElementById('btnCompute').click();
    let finished = false;
    for (let turn = 0; turn < 200; turn++) {
      await new Promise(resolve => setImmediate(resolve));
      if (asynchronousError) throw asynchronousError;
      const report = document.getElementById('report-json').textContent;
      if (alerts.length || (report && report !== initialReport)) { finished = true; break; }
    }
    if (!finished) throw new Error('Analysis did not finish within 200 event-loop turns');
  } catch (error) {
    result.error = {phase, message: String(error.message || error), stack: String(error.stack || '')};
    process.exitCode = 1;
  } finally { process.removeListener('unhandledRejection', rejected); }
  result.liveRegion = document.getElementById('liveRegion').textContent;
  result.report_json = null;
  const json = document.getElementById('report-json').textContent;
  if (json.trim().startsWith('{')) {
    try { result.report_json = JSON.parse(json); }
    catch (error) { result.error ||= {phase: 'capture', message: error.message}; process.exitCode = 1; }
  }
  result.report_text = document.getElementById('report-text').textContent;
  result.cards = Object.fromEntries(cardIds.map(id => [id, document.getElementById(id).innerHTML]));
  result['evppi-text'] = document.getElementById('evppi-text').textContent;
  result.plots = plots;
  return result;
}
async function runPage({mode = 'summary', inputs, clicks = []}) {
  const filename = pageFilename;
  const html = fs.readFileSync(filename, 'utf8');
  const scripts = [...html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script\s*>/gi)].filter(m => !/\bsrc\s*=/i.test(m[1]));
  if (scripts.length !== 1) throw Error('Expected one inline script');
  const result = await runOne({mode, inputs, clicks}, html, scripts[0][2], filename);
  if (result.error) throw Error(result.error.stack || result.error.message);
  return result;
}
module.exports = {runPage, pageFilename};
