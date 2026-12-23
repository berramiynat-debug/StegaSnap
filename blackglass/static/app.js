// Runs once when Gradio mounts the page. Gradio passes `element`, `trigger`, `props`, `upload`
// and `watch`. The server sends one view model (blackglass/view.py) as the component value.
// Marks, the drawn box, search, hover and zoom live only here.
// Text from the image, file names and error messages go in with textContent, never innerHTML.

const ui = {};
element.querySelectorAll('[data-ref]').forEach((node) => { ui[node.dataset.ref] = node; });

const S = {
  view: null, sent: 0, job: 0, waiting: '', opening: 0, localProblem: null, keepBox: false,
  marks: new Set(), regions: new Set(), box: null, draft: null,
  editing: false, tool: 'text', query: '', tab: 'all', hover: '', original: false,
  scale: 1, fitted: true, shown: '', settingsRead: false, readyToOpen: false,
};
let rows = [];          // list rows: {token, kind, fold, node}
let hints = [];         // buttons that mark everything of one kind: {group, node, tick}
let overlays = new Map(); // token -> nodes to highlight on hover

// --- helpers ---------------------------------------------------------------------------------

function make(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
function button(className, text, onClick) {
  const node = make('button', className, text);
  node.type = 'button';
  node.addEventListener('click', onClick);
  return node;
}
function show(node, visible) { node.hidden = !visible; }
function press(node, on) { node.setAttribute('aria-pressed', on ? 'true' : 'false'); }
function setText(node, text) { if (node.textContent !== text) node.textContent = text; }
function plural(n, word) { return n + ' ' + word + (n === 1 ? '' : 's'); }
function fileUrl(path) { return '/gradio_api/file=' + path.split('/').map(encodeURIComponent).join('/'); }

// Search ignores case. All four Turkish i letters match each other, so "ILICA", "ılıca" and
// "ilica" find the same line whichever keyboard typed them.
function fold(text) {
  return text.normalize('NFC').replace(/[\u0130I\u0131]/g, 'i').toLowerCase().replace(/\u0307/g, '');
}
function place(node, box) {
  const { width, height } = S.view.image;
  node.style.left = (box[0] / width) * 100 + '%';
  node.style.top = (box[1] / height) * 100 + '%';
  node.style.width = ((box[2] - box[0]) / width) * 100 + '%';
  node.style.height = ((box[3] - box[1]) / height) * 100 + '%';
}
function grow(box, by) {
  const { width, height } = S.view.image;
  return [Math.max(0, box[0] - by), Math.max(0, box[1] - by), Math.min(width, box[2] + by), Math.min(height, box[3] + by)];
}
function union(boxes) {
  return boxes.reduce((a, b) => [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[2], b[2]), Math.max(a[3], b[3])]);
}
function busy() { return S.waiting || (S.view ? S.view.busy : ''); }
function markCount() { return S.marks.size + S.regions.size + (S.box ? 1 : 0); }
function screenNow() {
  if (busy()) return S.view && S.view.image && busy() !== 'open' ? 'busy' : 'start';
  if (!S.view || !S.view.image) return 'start';
  return S.view.result && !S.editing ? 'result' : 'mark';
}

// --- requests --------------------------------------------------------------------------------

// A job replaces the one before it: responses to older requests are dropped in receive().
function send(action, data, waiting) {
  S.sent += 1;
  if (action !== 'edit') { S.job = S.sent; S.waiting = waiting || ''; }
  trigger('submit', { action, request: S.sent, ...data });
}
function job(action, data, waiting) {
  if (busy()) return;
  send(action, data, waiting);
  render(true);
}
function startSettings() {
  return { mode: ui.modeShot.checked ? 'screenshot' : 'photo', backend: ui.backend.value, ocr_mode: ui.clean.value };
}
async function openFile(file) {
  if (!file || busy() || !S.readyToOpen) return;
  const turn = ++S.opening;
  const settings = startSettings();
  S.localProblem = null;
  S.waiting = 'open';
  render(true);
  try {
    const sent = await upload(file);
    if (turn !== S.opening) return;
    send('open', { path: sent.path, name: file.name, settings }, 'open');
  } catch (error) {
    if (turn !== S.opening) return;
    S.waiting = '';
    S.localProblem = {
      error: true, title: 'The file could not be opened', cause: String((error && error.message) || error),
      next: 'Check that BLACKGLASS is still running, then choose the file again.', actions: [],
    };
  }
  render(true);
}
function closeImage() {
  S.opening += 1;
  S.localProblem = null;
  if (S.view) S.view = { ...S.view, image: null, regions: [], lines: [], result: null, problem: null, busy: '', run_id: '' };
  forgetMarks();
  send('close', {});
  render(true);
}
function readAgain(settings) { job('read', { settings }, 'detect'); }
function cover() {
  if (busy() || !markCount()) return;
  const order = (tokens, records) => records.map((r) => r.token).filter((t) => tokens.has(t));
  S.editing = false;
  job('cover', {
    regions: order(S.regions, S.view.regions), lines: order(S.marks, S.view.lines), box: S.box,
  }, 'cover');
}
// Editing a mark makes the exported PNG out of date, here and on the server.
function edited() {
  if (S.view.result) {
    const name = S.view.result.export.name;
    S.view = { ...S.view, result: null };
    send('edit', { export: name });
  }
  render();
}
function forgetMarks() { S.marks.clear(); S.regions.clear(); S.box = null; S.draft = null; S.editing = false; }

// --- server to page --------------------------------------------------------------------------

function receive() {
  const next = props.value;
  if (!next || typeof next !== 'object') return;
  if (next.request < S.job || (S.view && next.sequence <= S.view.sequence)) return;
  const before = S.view;
  const where = screenNow();
  S.view = next;
  S.waiting = '';
  S.readyToOpen = true;
  if (!S.settingsRead) { S.settingsRead = true; setStartSettings(next.settings); }
  const newImage = !next.image || !before || !before.image || before.image.path !== next.image.path;
  // Tokens carry the run ID, so marks from another run can never be sent again.
  if (!before || before.run_id !== next.run_id) {
    const box = S.keepBox && !newImage ? S.box : null;
    forgetMarks();
    S.box = box;
  }
  if (!next.busy) S.keepBox = false;
  if (newImage) Object.assign(S, { query: '', tab: 'all', tool: 'text', original: false, fitted: true });
  if (next.result && (!before || !before.result || before.result.export.name !== next.result.export.name)) S.original = false;
  build(before);
  render(screenNow() !== where);
}

// --- building the parts that follow the data -------------------------------------------------

function hoverable(node, token) {
  node.addEventListener('mouseenter', () => setHover(token));
  node.addEventListener('mouseleave', () => setHover(''));
  if (!overlays.has(token)) overlays.set(token, []);
  overlays.get(token).push(node);
}
function setHover(token) {
  for (const node of overlays.get(S.hover) || []) node.classList.remove('h');
  S.hover = token;
  for (const node of overlays.get(token) || []) node.classList.add('h');
}
function toggle(kind, token) {
  if (screenNow() !== 'mark') return;
  const set = kind === 'region' ? S.regions : S.marks;
  if (!set.delete(token)) set.add(token);
  edited();
}
function build(before) {
  const view = S.view;
  if (!view.image) {
    S.shown = '';
    ui.original.removeAttribute('src');
    ui.covered.removeAttribute('src');
    return;
  }
  if (S.shown !== view.image.path) {
    S.shown = view.image.path;
    show(ui.lost, false);
    ui.original.src = fileUrl(view.image.path);
    ui.original.alt = 'The opened image';
  }
  const sameRun = before && before.run_id === view.run_id && before.lines.length === view.lines.length;
  if (!sameRun) { buildMarks(); if (S.fitted) fit(); }
  buildResult();
}
function buildMarks() {
  overlays = new Map();
  rows = [];
  ui.regions.replaceChildren();
  ui.lines.replaceChildren();
  ui.rows.replaceChildren();
  for (const region of S.view.regions) {
    const frame = make('div', 'region');
    place(frame, region.box);
    const tag = make('div', 'tag', region.label);
    place(tag, [region.box[0], region.box[1], region.box[0], region.box[1]]);
    tag.style.width = tag.style.height = 'auto';
    const all = button('', 'Mark all of it', () => toggle('region', region.token));
    all.tabIndex = -1;
    tag.append(all);
    ui.regions.append(frame, tag);
    addRow('region', region.token, 'All of this ' + region.noun, { frame, all });
  }
  for (const line of S.view.lines) {
    const mark = button('ln', undefined, () => toggle('line', line.token));
    mark.tabIndex = -1;
    place(mark, grow(line.box, 2));
    hoverable(mark, line.token);
    ui.lines.append(mark);
    addRow('line', line.token, line.text, { mark });
  }
  hints = S.view.personal.map((group) => {
    const node = button('chip', undefined, () => {
      const all = group.tokens.every((token) => S.marks.has(token));
      for (const token of group.tokens) if (all) S.marks.delete(token); else S.marks.add(token);
      edited();
    });
    const tick = make('span', 'tick');
    tick.setAttribute('aria-hidden', 'true');
    node.append(tick, make('span', '', group.count + ' ' + group.noun));
    return { group, node, tick };
  });
  ui.hintSet.replaceChildren(...hints.map((hint) => hint.node));
  show(ui.hints, hints.length > 0);
}
function addRow(kind, token, text, extra) {
  const node = button('row', undefined, () => toggle(kind, token));
  const tick = make('span', 'tick');
  tick.setAttribute('aria-hidden', 'true');
  const label = make('span', kind === 'line' ? 'read' : 'name', text);
  if (kind === 'line') label.title = text;
  node.append(tick, label);
  hoverable(node, token);
  node.addEventListener('focus', () => setHover(token));
  node.addEventListener('blur', () => setHover(''));
  ui.rows.append(node);
  rows.push({ kind, token, fold: fold(text), node, tick, ...extra });
}

function buildResult() {
  const result = S.view.result;
  ui.items.replaceChildren();
  ui.done.replaceChildren();
  ui.flags.replaceChildren();
  ui.factsBody.replaceChildren();
  ui.facts.open = false;
  if (!result) { ui.covered.removeAttribute('src'); ui.covered.dataset.name = ''; return; }

  if (ui.covered.dataset.name !== result.export.name) {
    ui.covered.dataset.name = result.export.name;
    ui.covered.classList.remove('wipe');
    ui.covered.src = fileUrl(result.export.path);
    ui.covered.alt = 'The image with your marks covered';
    ui.covered.decode().then(() => ui.covered.classList.add('wipe')).catch(() => {});
  }
  setText(ui.verdict, result.title);
  setText(ui.verdictText, result.detail);
  ui.save.href = fileUrl(result.export.path);
  ui.save.setAttribute('download', result.export.name);
  ui.save.className = result.clean ? 'act' : 'sec tall';

  const lines = new Map(S.view.lines.map((line) => [line.token, line]));
  const twins = new Set();
  result.items.forEach((item, index) => {
    const key = 'item' + index;
    const flag = make('div', 'flag ' + (item.state === 'covered' ? 'ok' : item.state));
    place(flag, item.box);
    if (item.state === 'covered') {
      // Drawn only while its row is hovered.
      flag.classList.add('quiet-flag');
      flag.hidden = true;
    }
    ui.flags.append(flag);
    if (item.state === 'covered') {
      const row = make('div', 'row');
      const name = make('span', item.kind === 'line' ? 'read' : 'name', item.name);
      name.title = item.name;
      row.append(name, make('span', 'quiet end', 'covered'));
      row.addEventListener('mouseenter', () => { row.classList.add('h'); flag.hidden = false; });
      row.addEventListener('mouseleave', () => { row.classList.remove('h'); flag.hidden = true; });
      ui.done.append(row);
      return;
    }
    const card = make('div', 'finding' + (item.state === 'readable' ? ' error' : ''));
    const text = make('div');
    text.append(make('b', '', item.title), document.createElement('br'));
    for (const [kind, value] of item.parts) text.append(make('span', kind === 'read' ? 'read' : '', value));
    card.append(text);
    const found = make('ul');
    found.hidden = true;
    for (const token of item.elsewhere) if (lines.has(token)) found.append(make('li', 'read', lines.get(token).text));
    const actions = make('div', 'buttons');
    item.actions.forEach((action, place) => {
      actions.append(button(place === 0 && action.do === 'cover_more' ? 'act' : 'sec tall', action.label, (event) => {
        if (action.do === 'show') {
          found.hidden = !found.hidden;
          event.currentTarget.textContent = found.hidden ? action.label : 'Hide them';
          if (!found.hidden) focusOn(action.tokens.map((token) => lines.get(token)).filter(Boolean).map((line) => line.box));
          return;
        }
        act(action);
      }));
    });
    card.append(actions, found);
    card.addEventListener('mouseenter', () => { card.classList.add('h'); flag.classList.add('h'); });
    card.addEventListener('mouseleave', () => { card.classList.remove('h'); flag.classList.remove('h'); });
    ui.items.append(card);
    for (const token of item.elsewhere) twins.add(token);
  });
  for (const token of twins) {
    if (!lines.has(token)) continue;
    const flag = make('div', 'flag');
    place(flag, grow(lines.get(token).box, 3));
    ui.flags.append(flag);
  }
  buildUnmarked(result.unmarked);
  buildFacts(result);
}
// Not a failed check: these were never marked, so the card is neutral and only offers them.
function buildUnmarked(groups) {
  show(ui.unmarked, groups.length > 0);
  const text = make('div');
  text.append(make('b', '', 'Not marked, still in the image'), document.createElement('br'),
    make('span', '', 'This text looks personal. Leave it if it may stay.'));
  const actions = make('div', 'buttons');
  for (const group of groups) {
    actions.append(button('sec', 'Cover ' + group.count + ' ' + group.noun, () => act({ do: 'cover_more', tokens: group.tokens })));
  }
  ui.unmarked.replaceChildren(text, actions);
}
function factList(pairs) {
  const list = make('dl');
  for (const [name, value] of pairs) {
    const pair = make('div');
    pair.append(make('dt', '', name), make('dd', '', value));
    list.append(pair);
  }
  return list;
}
function buildFacts(result) {
  ui.factsBody.append(factList(result.facts));
  for (const item of result.items) {
    const section = make('section');
    section.append(make('b', '', item.id), make('span', 'read', item.name));
    for (const row of item.evidence) section.append(make('span', '', Object.entries(row).map((pair) => pair.join(': ')).join(' · ')));
    if (!item.evidence.length) section.append(make('span', '', 'No evidence for this mark.'));
    ui.factsBody.append(section);
  }
}

// --- problems and their next steps -----------------------------------------------------------

function act(action) {
  if (busy()) return;
  if (action.do === 'read') readAgain({ ...S.view.settings, ...action.settings });
  if (action.do === 'check') { S.keepBox = true; job('check', {}, 'check'); }
  if (action.do === 'draw') { S.tool = 'box'; render(); ui.toolBox.focus(); }
  if (action.do === 'change') { S.editing = true; render(true); }
  if (action.do === 'cover_more') {
    for (const token of action.tokens) S.marks.add(token);
    cover();
  }
}
function renderProblem(node, problem) {
  show(node, !!problem);
  if (!problem) { node.replaceChildren(); return; }
  const key = JSON.stringify(problem);
  if (node.dataset.key === key && node.childElementCount) return;
  node.dataset.key = key;
  node.classList.toggle('error', !!problem.error);
  const title = make('h2', '', problem.title);
  title.tabIndex = -1;
  const parts = [title];
  if (problem.cause) parts.push(make('p', '', problem.cause));
  if (problem.next) parts.push(make('p', '', problem.next));
  if (problem.actions.length) {
    const row = make('div', 'buttons');
    for (const action of problem.actions) row.append(button('sec', action.label, () => act(action)));
    parts.push(row);
  }
  node.replaceChildren(...parts);
}

// --- rendering -------------------------------------------------------------------------------

const BUSY = {
  open: ['Opening the image', ''],
  check: ['Checking whether text can be read', ''],
  detect: ['Looking for screens and pages', 'You can already see the image. The text comes after this.'],
  ocr: ['Reading the text', 'A large photo can take a few minutes.'],
  cover: ['Reading the covered image again', 'OCR is going over the new PNG to see if any marked text is left.'],
};
function render(moved) {
  const view = S.view;
  const screen = screenNow();
  const waiting = busy();
  const image = view && view.image;
  ui.root.dataset.screen = screen;
  show(ui.start, screen === 'start');
  show(ui.work, screen !== 'start');
  show(ui.another, screen !== 'start' || waiting === 'open');
  setText(ui.another, waiting ? 'Stop and open another' : 'Open another');
  setText(ui.fileName, screen !== 'start' && image ? image.name + ', ' + image.width + ' × ' + image.height : '');
  ui.fileName.title = ui.fileName.textContent;
  renderStart(view, waiting);
  let message = screen === 'start' && waiting ? BUSY[waiting][0] : '';
  if (screen !== 'start') {
    renderTools(view, screen);
    renderPhoto(view, screen);
    show(ui.busyPanel, screen === 'busy');
    show(ui.markPanel, screen === 'mark');
    show(ui.resultPanel, screen === 'result');
    if (screen === 'busy') {
      let [title, text] = BUSY[waiting];
      if (waiting === 'detect' && view.settings.mode === 'screenshot') [title, text] = ['Preparing the screenshot', ''];
      setText(ui.busyTitle, title);
      setText(ui.busyText, text);
      message = title;
    }
    if (screen === 'mark') message = renderMarks(view);
    if (screen === 'result') message = view.result.title + '. ' + view.result.detail;
  }
  if (moved || waiting) setText(ui.status, message);
  if (moved) moveFocus(screen);
}
function moveFocus(screen) {
  if (S.fitted && screen !== 'start') fit();
  // On the very first view nothing was asked for, so the focus stays where it is.
  if (!S.sent && !S.opening) return;
  const panel = { busy: ui.busyPanel, mark: ui.markPanel, result: ui.resultPanel, start: ui.start }[screen];
  const title = [...panel.querySelectorAll('h1,h2')].find((node) => node.offsetParent);
  if (title) title.focus({ preventScroll: true });
}
function setStartSettings(settings) {
  ui.modeShot.checked = settings.mode === 'screenshot';
  ui.modePhoto.checked = !ui.modeShot.checked;
  ui.backend.value = settings.backend;
  ui.clean.value = settings.ocr_mode;
}
function renderStart(view, waiting) {
  const problem = S.localProblem || (view && !view.image && !waiting ? view.problem : null);
  renderProblem(ui.startProblem, problem);
  ui.backend.disabled = ui.modeShot.checked;
  ui.choose.disabled = ui.sample.disabled = !!waiting || !S.readyToOpen;
  setText(ui.choose, waiting === 'open' ? 'Opening…' : 'Choose a file');
  show(ui.sample, !!(view && view.sample));
  if (!view) return;
  ui.ready.classList.toggle('missing', view.ocr.state === 'missing');
  setText(ui.readyTitle, waiting === 'check' ? BUSY.check[0] : view.ocr.title);
  setText(ui.readyDetail, waiting === 'check' ? '' : view.ocr.detail + (view.ocr.state === 'missing' ? ' You can still open an image and draw a box.' : ''));
  show(ui.readyCheck, view.ocr.state === 'missing' && !waiting);
}
function renderTools(view, screen) {
  show(ui.toolSet, screen === 'mark');
  show(ui.toolText, view.lines.length > 0 || view.regions.length > 0);
  if (!view.lines.length && !view.regions.length && screen === 'mark') S.tool = 'box';
  press(ui.toolText, S.tool === 'text');
  press(ui.toolBox, S.tool === 'box');
  show(ui.viewSet, screen === 'result');
  press(ui.showCovered, !S.original);
  press(ui.showOriginal, S.original);
  show(ui.settings, screen === 'mark');
  if (screen !== 'mark') ui.settings.open = false;
  if (!ui.settings.open) {
    ui.mode2.value = view.settings.mode;
    ui.backend2.value = view.settings.backend;
    ui.clean2.value = view.settings.ocr_mode;
  }
  ui.backend2.disabled = ui.mode2.value === 'screenshot';
  const data = view.hidden_data;
  show(ui.hidden, !!data);
  if (!data) return;
  setText(ui.hiddenShort, data.short);
  setText(ui.hiddenLabel, data.label);
  setText(ui.hiddenScope, data.scope);
  const key = JSON.stringify(data);
  if (ui.hiddenFacts.dataset.key !== key) {
    ui.hiddenFacts.dataset.key = key;
    ui.hiddenFacts.replaceChildren(...factList([
      ['Score', data.score], ['Threshold', data.threshold && data.threshold + '. ' + data.rule],
      ['Reason', data.reason], ['Source', data.provenance],
    ].filter((pair) => pair[1])).children);
  }
}
function renderPhoto(view, screen) {
  const marking = screen === 'mark';
  const drawing = marking && S.tool === 'box';
  ui.layer.classList.toggle('draw', drawing);
  ui.layer.classList.toggle('still', !marking);
  const result = screen === 'result';
  show(ui.covered, result && !S.original);
  show(ui.flags, result);
  show(ui.lines, !result);
  show(ui.regions, !result);
  for (const row of rows) {
    const on = (row.kind === 'region' ? S.regions : S.marks).has(row.token);
    (row.mark || row.frame).classList.toggle('m', on);
    if (row.all) { setText(row.all, on ? 'Remove the mark' : 'Mark all of it'); row.all.disabled = !marking; }
  }
  const box = S.draft || S.box;
  show(ui.box, !!box && !result);
  if (box) place(ui.box, box);
}
function renderMarks(view) {
  const count = markCount();
  const hasLines = view.lines.length > 0;
  renderProblem(ui.problem, view.problem);
  show(ui.markTitle, !view.problem);
  show(ui.findTools, hasLines);
  show(ui.find, hasLines || !view.problem);
  if (ui.query.value !== S.query) ui.query.value = S.query;
  setText(ui.tabAll, 'All ' + view.lines.length);
  setText(ui.tabMarked, 'Marked ' + count);
  press(ui.tabAll, S.tab === 'all');
  press(ui.tabMarked, S.tab === 'marked');

  const query = fold(S.query.trim());
  let visible = 0;
  const fresh = [];
  for (const row of rows) {
    const on = (row.kind === 'region' ? S.regions : S.marks).has(row.token);
    const match = row.kind === 'region' ? !query : !query || row.fold.includes(query);
    const seen = match && (S.tab === 'all' || on);
    press(row.node, on);
    setText(row.tick, on ? '✓' : '');
    show(row.node, seen);
    if (seen) visible += 1;
    if (query && match && !on && row.kind === 'line') fresh.push(row.token);
  }
  for (const { group, node, tick } of hints) {
    const all = group.tokens.every((token) => S.marks.has(token));
    press(node, all);
    setText(tick, all ? '✓' : '');
  }
  renderBoxRow();
  show(ui.bulk, fresh.length > 0 && S.tab === 'all');
  setText(ui.bulk, 'Mark all ' + fresh.length);
  ui.bulk.tokens = fresh;
  const empty = !visible && !S.box;
  show(ui.none, empty && (hasLines || !view.problem));
  setText(ui.none, query ? 'No line matches. If you can see it in the photo, draw a box.' : 'Nothing is marked yet.');

  setText(ui.margin, view.margin.error ? 'The margin setting could not be read: ' + view.margin.error
    : view.margin.px === null ? '' : 'Covers ' + view.margin.px + ' px past each mark');
  ui.margin.classList.toggle('margin-lost', !!view.margin.error);
  show(ui.clear, count > 0);
  ui.go.disabled = !count;
  setText(ui.go, count ? 'Black out ' + plural(count, 'mark') : 'Nothing marked yet');
  if (view.problem) return view.problem.title + '. ' + view.problem.cause;
  return plural(view.lines.length, 'line') + ' found. Mark what should disappear.';
}
function renderBoxRow() {
  let row = ui.rows.querySelector('.drawn');
  if (!S.box) { if (row) row.remove(); return; }
  if (row) return;
  row = make('div', 'row drawn');
  row.append(make('span', 'name marked', 'Drawn box'));
  row.append(button('txt end', 'Remove', () => { S.box = null; edited(); ui.go.focus(); }));
  ui.rows.prepend(row);
}

// --- zoom ------------------------------------------------------------------------------------

function room() {
  const style = getComputedStyle(ui.view);
  return [
    ui.view.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight),
    ui.view.clientHeight - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom),
  ];
}
function scaleFor(box) {
  const [width, height] = room();
  return Math.min(width / (box[2] - box[0]), height / (box[3] - box[1]), 4);
}
function whole() { return [0, 0, S.view.image.width, S.view.image.height]; }
function centre() {
  return [
    (ui.view.scrollLeft + ui.view.clientWidth / 2 - ui.layer.offsetLeft) / S.scale,
    (ui.view.scrollTop + ui.view.clientHeight / 2 - ui.layer.offsetTop) / S.scale,
  ];
}
function setScale(scale, point) {
  S.scale = scale;
  ui.layer.style.width = S.view.image.width * scale + 'px';
  ui.layer.style.height = S.view.image.height * scale + 'px';
  ui.view.scrollLeft = ui.layer.offsetLeft + point[0] * scale - ui.view.clientWidth / 2;
  ui.view.scrollTop = ui.layer.offsetTop + point[1] * scale - ui.view.clientHeight / 2;
}
function focusOn(boxes) {
  if (!boxes.length || !ui.view.clientWidth) return;
  const box = union(boxes);
  S.fitted = false;
  setScale(Math.max(Math.min(scaleFor(box) * 0.9, Math.max(S.scale, 1)), scaleFor(whole())), [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]);
}
function fit() {
  if (!S.view || !S.view.image || !ui.view.clientWidth) return;
  S.fitted = true;
  const box = S.view.regions.length ? union(S.view.regions.map((region) => region.box)) : whole();
  // The padding of the view leaves room for the region label.
  setScale(scaleFor(box), [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2 - 14 / S.scale]);
}
function zoom(factor) {
  if (!S.view || !S.view.image) return;
  const low = Math.min(scaleFor(whole()), S.scale > scaleFor(whole()) ? Infinity : S.scale);
  const scale = Math.max(low, Math.min(Math.max(8, low), S.scale * factor));
  S.fitted = false;
  setScale(scale, centre());
}

// --- drawing a box ---------------------------------------------------------------------------

function pointAt(event) {
  const frame = ui.layer.getBoundingClientRect();
  const { width, height } = S.view.image;
  return [
    Math.max(0, Math.min(width, ((event.clientX - frame.left) / frame.width) * width)),
    Math.max(0, Math.min(height, ((event.clientY - frame.top) / frame.height) * height)),
  ];
}
let from = null;
ui.layer.addEventListener('pointerdown', (event) => {
  if (screenNow() !== 'mark' || S.tool !== 'box' || event.button !== 0 || event.target.closest('.tag')) return;
  event.preventDefault();
  from = pointAt(event);
  ui.layer.setPointerCapture(event.pointerId);
});
ui.layer.addEventListener('pointermove', (event) => {
  if (!from) return;
  const to = pointAt(event);
  S.draft = [
    Math.floor(Math.min(from[0], to[0])), Math.floor(Math.min(from[1], to[1])),
    Math.ceil(Math.max(from[0], to[0])), Math.ceil(Math.max(from[1], to[1])),
  ];
  show(ui.box, true);
  place(ui.box, S.draft);
});
function endDraft(keep) {
  if (!from) return;
  from = null;
  const box = S.draft;
  S.draft = null;
  if (keep && box && box[2] - box[0] >= 4 && box[3] - box[1] >= 4) { S.box = box; edited(); } else render();
}
ui.layer.addEventListener('pointerup', () => endDraft(true));
ui.layer.addEventListener('pointercancel', () => endDraft(false));

// --- controls --------------------------------------------------------------------------------

function on(name, event, run) { ui[name].addEventListener(event, run); }
on('choose', 'click', () => ui.file.click());
on('file', 'change', () => { const file = ui.file.files[0]; ui.file.value = ''; openFile(file); });
on('sample', 'click', () => {
  if (!S.readyToOpen) return;
  S.localProblem = null;
  job('open', { sample: true, settings: { ...startSettings(), mode: 'screenshot' } }, 'open');
});
on('another', 'click', closeImage);
on('modePhoto', 'change', () => render());
on('modeShot', 'change', () => render());
on('readyCheck', 'click', () => job('check', {}, 'check'));
on('toolText', 'click', () => { S.tool = 'text'; render(); });
on('toolBox', 'click', () => { S.tool = 'box'; render(); });
on('showCovered', 'click', () => { S.original = false; render(); });
on('showOriginal', 'click', () => { S.original = true; render(); });
on('zoomIn', 'click', () => zoom(1.4));
on('zoomOut', 'click', () => zoom(1 / 1.4));
on('zoomFit', 'click', fit);
on('mode2', 'change', () => { ui.backend2.disabled = ui.mode2.value === 'screenshot'; });
on('reread', 'click', () => {
  const settings = { mode: ui.mode2.value, backend: ui.backend2.value, ocr_mode: ui.clean2.value };
  ui.settings.open = false;
  readAgain(settings);
});
on('query', 'input', () => { S.query = ui.query.value; render(); });
on('tabAll', 'click', () => { S.tab = 'all'; render(); });
on('tabMarked', 'click', () => { S.tab = 'marked'; render(); });
on('bulk', 'click', () => { for (const token of ui.bulk.tokens || []) S.marks.add(token); edited(); ui.query.focus(); });
on('clear', 'click', () => { forgetMarksOnly(); edited(); ui.list.querySelector('.row:not([hidden])')?.focus(); });
on('go', 'click', cover);
on('back', 'click', () => { S.editing = true; render(true); });
for (const name of ['original', 'covered']) on(name, 'error', () => { if (ui[name].getAttribute('src')) show(ui.lost, true); });
function forgetMarksOnly() { S.marks.clear(); S.regions.clear(); S.box = null; }

// A file dropped next to the target must not replace the page and lose the marks.
const page = element.ownerDocument;
for (const name of ['dragover', 'drop']) page.addEventListener(name, (event) => event.preventDefault());
on('drop', 'dragover', () => ui.drop.classList.add('over-drop'));
on('drop', 'dragleave', (event) => { if (!ui.drop.contains(event.relatedTarget)) ui.drop.classList.remove('over-drop'); });
on('drop', 'drop', (event) => {
  event.preventDefault();
  ui.drop.classList.remove('over-drop');
  openFile(event.dataTransfer && event.dataTransfer.files[0]);
});
page.addEventListener('keydown', (event) => {
  if (event.key !== 'Escape') return;
  if (from) { endDraft(false); return; }
  for (const pop of [ui.settings, ui.hidden]) if (pop.open) { pop.open = false; pop.querySelector('summary').focus(); }
});
page.addEventListener('pointerdown', (event) => {
  for (const pop of [ui.settings, ui.hidden]) if (pop.open && !pop.contains(event.target)) pop.open = false;
});
new ResizeObserver(() => { if (S.fitted) fit(); }).observe(ui.view);

watch('value', receive);
receive();
render();
