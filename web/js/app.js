import { api } from './api.js?v=0.13.3-12';
import { icon, hydrateIcons } from './icons.js?v=0.13.3-12';
import { DrawingView } from './drawing.js?v=0.13.3-12';
import { Viewer3D, KIND_COLOR } from './viewer3d.js?v=0.13.3-12';
import { dimsText, shortName } from './names.js?v=0.13.3-12';
import { Stage } from './stage.js?v=0.13.3-12';

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

const PAGES = {
  new: ['建模', ''],
  history: ['历史任务', '查看以往的建模结果，可再次打开或下载'],
  settings: ['系统设置', 'AI 模型、AM12 连接与 CAD 读取配置'],
  help: ['使用说明', '工作原理与常见问题'],
};
const KIND_CN = { BOX: '长方体', CYLINDER: '圆柱体', EXTRUSION: '拉伸体', TORUS: '弯头（圆环体）', CONE: '圆锥体' };
const FILE_LABEL = {
  mac: ['PML 宏', '现场执行待验证'], obj: ['OBJ 三维模型', '通用三维格式'], stl: ['STL 三维模型', '评审 / 3D 打印'],
  glb: ['GLB 三维模型', 'glTF 2.0 · 米 · Y 向上'], evidence: ['图纸证据', '原图区域、几何与标注来源'],
  json: ['建模方案', '完整实体参数'], rvm: ['RVM 模型', 'AM12 现场导出 · 待回读'], drawing: ['原始图纸', '本次输入'], zip: ['全部文件', 'ZIP 打包'],
  semantics: ['部件结构', '部件候选及证据'],
  dimensions: ['尺寸绑定', '标注、部件和特征引用'], constraints: ['尺寸约束', '方程和证据'],
  solution: ['尺寸求解报告', '数值与残差'],
  modeling_plan: ['参数化建模方案', '装配、实体、特征、操作与预检'],
  step: ['STEP 实体', '通过回读检查的 CAD 装配'],
  brep: ['装配 B-Rep', 'CAD 内核实体'],
  cad_bodies: ['零件 B-Rep 包', '各实体单独保存'],
  geometry_report: ['几何报告', '实体属性、操作和验证结果'],
  validation_report: ['投影校验报告', '逐项尺寸、轮廓差异及未验证项'],
  projections: ['投影视图数据', '对齐基准、可见边、隐藏边及差异'],
  acceptance_report: ['核对报告', '各阶段状态和当前版本'],
  ai_review: ['AI 核对记录', '每轮发现的不一致、采用和退掉的修改'],
  repair_history: ['修正记录', '触发证据、参数变化与复验结果'],
};
const verdict = (status, checks) => {
  const open = checks.filter((c) => c.status === 'not_run').length, bad = checks.filter((c) => c.status === 'fail').length;
  return bad ? `${bad} 项差异` : status === 'not_verified' && open && checks.some((c) => c.status === 'pass') ? `通过，${open} 项待确认` : projectionLabel[status];
};
const projectionLabel = { passed: '投影对照通过', failed: '投影对照有差异', not_verified: '投影覆盖不足' };
const acceptanceLabel = { modeling: '建模中', checking: '验收校验中', repairing: '按证据修正中',
  passed: '正式验收通过', failed: '正式验收未通过', pending_input: '待确认或补参', not_verified: '验收覆盖不足',
  draft: '模型草案', cancelled: '验收已取消', interrupted: '运行中断', stale: '验收版本已失效' };

const BUILT = ['已建模', '待确认'];                          // both stand in the model, the second one wants a look

/** One honest line for a finished job: a checked model whose open questions wait for a person is not a draft. */
function outcomeOf(job) {
  const status = job.acceptance?.status;
  if (job.ai_review?.ruler && status === 'draft' && !job.ai_review.cad_error) {
    const missed = job.ai_review.ruler.parts.filter((p) => !BUILT.includes(p.state)).length;
    return `外形模型已生成${missed ? `，${missed} 个零件未建模` : ''}`;
  }
  if (job.ai_review && status === 'draft') {
    const left = job.ai_review.open.length;
    return job.ai_review.cad_error ? '实体生成失败' : left ? `模型已生成，${left} 处与图纸不一致` : '模型已生成，与图纸一致，待确认';
  }
  return acceptanceLabel[status];
}

const state = {
  status: null, settings: null, upload: null, preview: null, requirements: null, step: 1,
  connections: {}, connModels: {}, jobId: null, es: null, lastSeq: -1, timer: null, runStart: 0, running: false,
  plan: null, links: {}, result: null,
};
let resViewer, resDrawing;

// ====================================================================== helpers
// Embedded browsers and restricted workstations can disable session storage.
function readSession(key) {
  try { return sessionStorage.getItem(key); } catch { return null; }
}

function writeSession(key, value) {
  try { sessionStorage.setItem(key, value); } catch { /* preferences are optional */ }
}

function toast(msg, type = 'info') {
  const t = document.createElement('div');
  t.className = 'toast ' + type;
  t.innerHTML = icon(type === 'ok' ? 'check' : type === 'err' ? 'alert' : 'info') + `<div>${esc(msg)}</div>`;
  $('#toasts').appendChild(t);
  setTimeout(() => { t.style.transition = 'opacity .3s'; t.style.opacity = '0'; setTimeout(() => t.remove(), 320); }, 3800);
}

function modal({ title, body, actions = [], iconName = 'info' }) {
  const root = $('#modal-root');
  root.innerHTML = `<div class="modal-bg"><div class="modal">
    <div class="modal-head"><div class="section-icon">${icon(iconName)}</div><h3>${esc(title)}</h3></div>
    <div class="modal-body">${body}</div><div class="modal-foot"></div></div></div>`;
  const foot = $('.modal-foot', root);
  const close = () => { root.innerHTML = ''; };
  for (const a of actions.concat([{ label: '关闭', primary: !actions.length }])) {
    const b = document.createElement('button');
    b.className = 'btn' + (a.primary ? ' primary' : '');
    b.innerHTML = (a.icon ? icon(a.icon) : '') + esc(a.label);
    b.onclick = async () => { if (a.onClick) await a.onClick(); if (!a.keepOpen) close(); };
    foot.appendChild(b);
  }
  $('.modal-bg', root).addEventListener('click', (e) => { if (e.target.classList.contains('modal-bg')) close(); });
}

const fmtSize = (n) => (n > 1048576 ? (n / 1048576).toFixed(1) + ' MB' : n > 1024 ? (n / 1024).toFixed(1) + ' KB' : n + ' B');
const fmtClock = (s) => `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
const fmtSpan = (s) => (s < 60 ? `${Math.round(s)} 秒` : `${Math.floor(Math.round(s) / 60)} 分 ${Math.round(s) % 60} 秒`);
const fmtNum = (v) => (Math.round(v * 10) / 10).toString();

// Every model call is reported with its token usage and estimated cost.
function usageText(job) {
  const u = job?.usage;
  if (!u || !u.total_tokens) return job?.ai_calls?.length ? '已尝试调用模型，用量未知' : '未调用 AI';
  const cost = job.cost_usd != null ? ` · $${job.cost_usd.toFixed(job.cost_usd < 0.01 ? 6 : 4)}` : '';
  const partial = job.ai_calls?.some((call) => call.total_tokens == null) ? ' · 部分调用用量未知' : '';
  return `输入 ${fmtNum(u.input_tokens)} + 输出 ${fmtNum(u.output_tokens)} = ${fmtNum(u.total_tokens)} tokens${cost}${partial}`;
}

function usageShort(job) {
  const u = job?.usage;
  if (!u || !u.total_tokens) return '—';
  const cost = job.cost_usd != null ? ` · $${job.cost_usd.toFixed(job.cost_usd < 0.01 ? 6 : 4)}` : '';
  return `${fmtNum(u.total_tokens)} tokens${cost}`;
}

// Two-line consumption cell: tokens on top, price underneath.
function usageCell(job) {
  const u = job?.usage;
  if (!u || !u.total_tokens) return `<span class="muted-cost">${job.ai_calls?.length ? '已尝试调用 · 用量未知' : '未调用模型'}</span>`;
  const cost = job.cost_usd != null ? `$${job.cost_usd.toFixed(job.cost_usd < 0.01 ? 6 : 4)}` : '单价未知';
  return `<b class="num">${u.total_tokens.toLocaleString()} tokens</b><div class="mono sub-line">${esc(cost)}</div>`;
}

// Engine on two lines: engine kind on top, model name underneath.
function engineCell(job) {
  const label = engineLabel(job.engine || job.options?.engine);
  const m = /^大模型（(.+)）$/.exec(label);
  return m ? `大模型<div class="mono sub-line">${esc(m[1])}</div>` : esc(label);
}

function usageTag(info) {
  const u = info?.usage;
  if (!u || !u.total_tokens) return '';
  const cost = info.cost_usd != null ? ` · $${info.cost_usd.toFixed(6)}` : '';
  return `（消耗 ${fmtNum(u.total_tokens)} tokens${cost}）`;
}

function engineLabel(e) {
  if (!e || ['rule', 'offline', 'measured'].includes(e)) return '旧版记录（未用 AI）';
  if (e.startsWith('openai')) return '大模型' + (e.includes(':') ? `（${e.split(':')[1]}）` : '');
  return e;
}

function describe(p) {
  if (p.kind === 'BOX') return `${fmtNum(p.xlen)} × ${fmtNum(p.ylen)} × ${fmtNum(p.zlen)}`;
  if (p.kind === 'CYLINDER') return `Ø${fmtNum(p.diameter)} × ${fmtNum(p.height)}（${p.axis} 向）`;
  if (p.kind === 'CONE') return `Ø${fmtNum(p.diameter)} → Ø${fmtNum(p.top)} × ${fmtNum(p.height)}`;
  if (p.kind === 'TORUS') return `Ø${fmtNum(p.diameter)} · R${fmtNum(p.radius)} · ${fmtNum(p.angle)}°`;
  return `${p.verts.length} 边形 × ${fmtNum(p.height)}（${p.axis} 向）`;
}

function seg(el, value, onChange) {
  $$('button', el).forEach((b) => {
    b.classList.toggle('on', b.dataset.v === value);
    b.onclick = () => { $$('button', el).forEach((x) => x.classList.remove('on')); b.classList.add('on'); onChange?.(b.dataset.v); };
  });
}
const segValue = (el) => $('button.on', el)?.dataset.v;

// ====================================================================== status & navigation
async function refreshStatus() {
  try {
    const s = await api.status();
    state.status = s;
    $('#st-ai').textContent = s.ai.ready ? s.ai.label : '未配置 AI';
    $('#st-ai-dot').className = 'dot ' + (s.ai.ready ? 'ok' : 'warn');
    $('#st-version').textContent = 'v' + s.version;
    $('#about-version').textContent = s.version;
    const live = s.am12.mode === 'live', chip = $('#top-mode');
    chip.className = 'chip ' + (live ? 'ok' : 'sky');
    chip.innerHTML = icon('monitor') + (live ? '真实 AM12 已启用' : '演示模式 · 模拟 AM12');
  } catch (e) {
    toast('无法连接本地服务：' + e.message, 'err');
  }
}

function showPage(name) {
  $$('.page').forEach((p) => p.classList.toggle('active', p.id === 'page-' + name));
  $$('.nav-item').forEach((n) => n.classList.toggle('active', n.dataset.page === name));
  $('#page-title').textContent = PAGES[name][0];
  $('#page-crumb').textContent = PAGES[name][1];
  $('#main').classList.toggle('bleed', name === 'new');
  $('#content').scrollTop = 0;
  if (name === 'history') renderHistory();
  if (name === 'settings') loadSettings();
}

/** 1 choose and start, 3 the live run, 4 the result. */
function setStep(n) {
  state.step = n;
  $$('.pane').forEach((p) => p.classList.toggle('active', p.id === 'pane-' + n));
  $('#launch').classList.toggle('off', n === 4);
  $('#launch').dataset.step = n === 3 ? 'run' : state.upload ? 'setup' : 'start';
  document.body.classList.toggle('running', n === 3);
  stage?.setNight(n === 3 && document.body.classList.contains('night'));      // only the live run can be dark
  if (n === 4) for (const q of ['#pane-4', '.result-main', '.side-stack']) $(q).scrollTop = 0;
}

// ====================================================================== the 3D scene
let stage = null;

function initStage() {
  try { stage = new Stage($('#stage')); } catch (e) { console.warn('3D 画面不可用', e); }
}

/** The address of the picture of a sheet, or its lines when it has none. */
const sheetSource = (meta, preview) => (meta?.pdf || meta?.image ? api.pdfPreview(meta.file_id) + `?p=${meta.pdf?.page || 1}` : preview);

/** Behind the start page turns the last model that was really built here. */
async function showLastModel() {
  if (!stage || state.upload) return;
  stage.clearAll();
  stage.frameShift(0.17, 0);
  $('#stage-cap').textContent = '';
  try {
    const ready = (await api.jobs()).filter((j) => j.state === 'done' && j.cad_preview_file && j.counts?.solids > 4);
    const last = ready.find((j) => !j.ai_review?.ruler) || ready[0];           // an outline model only when there is nothing better
    if (!last || state.upload) return;
    const [job, cad, drawing] = await Promise.all([api.job(last.id), api.cadPreview(last.id), api.drawing(last.file_id).catch(() => null)]);
    if (state.upload || state.running) return;
    if (drawing) await stage.setSheet(sheetSource(drawing.meta, drawing.preview));
    stage.dimSheet(0.75, 10);
    stage.showModel(job.plan, cad);
    stage.look('build', 0);
    stage.turn(true, 0.6);
    $('#stage-cap').textContent = `最近完成：${job.part_name || job.equipment} · 拖动可旋转`;
  } catch { /* an empty scene is fine */ }
}

// ====================================================================== step 1 – the drawing
async function loadUploads() {
  const host = $('#uploads'), box = $('#recent');
  try {
    const list = await api.uploads();
    host.innerHTML = list.slice(0, 24).map((u) => `<div class="recent-card">
        <button data-fid="${esc(u.file_id)}" title="${esc(u.name)}"><span class="recent-pic">${u.pdf || u.image
          ? `<img src="${esc(api.pdfPreview(u.file_id))}" alt="" loading="lazy">` : ''}</span><span class="nm">${esc(u.name)}</span></button>
        <button class="recent-del" data-del="${esc(u.file_id)}" aria-label="删除 ${esc(u.name)}">×</button></div>`).join('');
    $$('[data-fid]', host).forEach((b) => (b.onclick = () => useUpload(b.dataset.fid)));
    $$('[data-del]', host).forEach((b) => (b.onclick = () => removeUpload(b.dataset.del)));
    box.classList.toggle('hidden', !list.length);
  } catch { box.classList.add('hidden'); }
}

function removeUpload(fid) {
  modal({ title: '删除这张图纸？', iconName: 'trash', body: '<p>已经生成的模型不受影响。</p>',
    actions: [{ label: '删除', primary: true, onClick: async () => {
      try { await api.deleteUpload(fid); await loadUploads(); toast('图纸已删除', 'ok'); } catch (e) { toast(e.message, 'err'); }
    } }] });
}

async function openSamples() {
  let list, cats;
  try { [list, cats] = await Promise.all([api.samples(), api.sampleCategories()]); } catch (e) { toast(e.message, 'err'); return; }
  modal({ title: '示例图', iconName: 'file', body: '<div class="sample-tabs seg" id="sample-tabs"></div><div class="sample-grid" id="sample-grid"></div>' });
  $('#modal-root .modal').classList.add('wide');
  const show = (cat) => {
    const rows = list.filter((s) => s.cat === cat);
    $('#sample-grid').innerHTML = rows.map((s, i) => `<button class="sample" data-file="${esc(s.file)}"><div class="sample-thumb" id="sample-thumb-${i}"></div>
      <div class="sample-body"><b>${esc(s.title)}</b><p>${esc(s.desc)}</p></div></button>`).join('');
    $$('.sample', $('#sample-grid')).forEach((b) => (b.onclick = async () => {
      $('#modal-root').innerHTML = '';
      setBusy(true, '正在载入示例图…');
      try { await onUploaded(await api.useSample(b.dataset.file)); } catch (e) { toast(e.message, 'err'); } finally { setBusy(false); }
    }));
    rows.forEach(async (s, i) => {
      try {
        s.preview = s.preview || await api.samplePreview(s.file);
        const host = $('#sample-thumb-' + i);
        if (host) new DrawingView(host, { interactive: false, compact: true }).load(s.preview.entities, s.preview.bbox);
      } catch { /* the picture is optional */ }
    });
  };
  $('#sample-tabs').innerHTML = cats.map((c) => `<button data-v="${esc(c.key)}">${esc(c.title)}</button>`).join('');
  seg($('#sample-tabs'), cats[0]?.key, show);
  show(cats[0]?.key);
}

async function useUpload(fid) {
  setBusy(true, '正在载入图纸…');
  try { await onUploaded((await api.drawing(fid)).meta); } catch (e) { toast(e.message, 'err'); } finally { setBusy(false); }
}

function setBusy(on, text = '正在读取图纸…') {
  $('#dz-busy').classList.toggle('hidden', !on);
  $('#dz-busy').textContent = text;
}

async function handleFile(file) {
  if (!file) return;
  if (!/\.(dxf|dwg|pdf|png|jpe?g)$/i.test(file.name)) { toast('请选择 DWG、DXF、PDF、PNG 或 JPG 图纸', 'err'); return; }
  setBusy(true);
  try { await onUploaded(await api.upload(file)); } catch (e) { toast(e.message, 'err'); } finally {
    setBusy(false);
    $('#file-input').value = '';
  }
}

async function switchPdfPage(page) {
  const prev = state.upload, pdf = prev?.pdf;
  if (!pdf || !Number.isInteger(page) || page < 1 || page > pdf.page_count || page === pdf.page) { if (pdf) $('#pdf-page').value = pdf.page; return; }
  $$('#pdf-pages button, #pdf-pages input').forEach((b) => { b.disabled = true; });
  try {
    const next = await api.pdfPage(prev.file_id, page);
    if (prev === state.upload) await onUploaded(next, prev);
  } catch (e) { toast(e.message, 'err'); }
  if (state.upload?.pdf) drawPager(state.upload.pdf);
}

function drawPager(pdf) {
  $('#pdf-pages').classList.toggle('hidden', !pdf || pdf.page_count < 2);
  if (!pdf) return;
  $$('#pdf-pages input').forEach((b) => { b.disabled = false; });
  $('#pdf-page').value = pdf.page;
  $('#pdf-page').max = pdf.page_count;
  $('#pdf-total').textContent = `/ ${pdf.page_count} 页`;
  $('#pdf-prev').disabled = pdf.page <= 1;
  $('#pdf-next').disabled = pdf.page >= pdf.page_count;
}

function showOriginal(viewer, meta, onError) {
  const url = api.pdfPreview(meta.file_id);
  if (meta.image) viewer.loadImage(url, ...meta.image.size_px, onError);
  else viewer.loadPage(url, meta.pdf, onError);
}

/** The untouched sheet in a window of its own, with zoom. */
function seeOriginal() {
  const meta = state.upload;
  if (!meta) return;
  modal({ title: meta.name, iconName: 'file', body: `<div class="see-host" id="see-host"><div class="vp-toolbar">
    <button class="vp-btn" id="see-out" aria-label="缩小">−</button><button class="vp-btn" id="see-in" aria-label="放大">＋</button><button class="vp-btn" id="see-fit">适应窗口</button></div></div>` });
  $('#modal-root .modal').classList.add('wide');
  const view = new DrawingView($('#see-host'));
  if (meta.pdf || meta.image) showOriginal(view, meta, () => toast('原图加载失败', 'err'));
  else view.load(state.preview.entities, state.preview.bbox);
  $('#see-out').onclick = () => view.zoom(1 / 1.25);
  $('#see-in').onclick = () => view.zoom(1.25);
  $('#see-fit').onclick = () => view.fit();
}

function isRaster(meta) {
  return !!(meta?.image || meta?.pdf?.scanned);
}

async function onUploaded(meta, previousPage = null) {
  const pdf = meta.pdf, dwg = await api.drawing(meta.file_id);
  if (previousPage && previousPage !== state.upload) return;      // another drawing was chosen meanwhile
  const runs = meta.previous_jobs || dwg.runs || [];
  state.upload = meta;
  state.preview = pdf?.preview_only ? null : dwg.preview;
  $('#upload-empty').classList.add('hidden');
  $('#recent').classList.add('hidden');
  $('#upload-done').classList.remove('hidden');
  setStep(1);
  drawPager(pdf);
  $('#pv-name').textContent = meta.title?.name && !/^\d*$/.test(meta.title.name) ? meta.title.name : meta.name;
  $('#pv-sub').textContent = [meta.name, meta.format, fmtSize(meta.size), isRaster(meta) ? '扫描件' : ''].filter(Boolean).join(' · ');
  $('#pv-note').innerHTML = pdf?.preview_only && pdf.message ? `<div class="notice warn">${icon('info')}<div>${esc(pdf.message)}</div></div>` : '';
  const done = runs.filter((r) => r.state === 'done');
  $('#pv-runs-host').innerHTML = done.length ? `<details id="pv-runs"><summary>历史建模 ${done.length} 次</summary><ul class="run-list">${done.slice(0, 5).map((r) =>
    `<li>${esc((r.created || '').replace('T', ' ').slice(5, 16))} · ${r.solids ?? '—'} 个实体 <button class="btn sm" data-open-job="${esc(r.id)}">查看</button></li>`).join('')}</ul></details>` : '';
  $$('[data-open-job]').forEach((b) => (b.onclick = async () => {
    try { await showResult(await api.job(b.dataset.openJob)); } catch (e) { toast(e.message, 'err'); }
  }));
  prepareSetup();
  if (stage) {
    stage.turn(false);
    stage.frameShift(0.13, 0);
    await stage.setSheet(sheetSource(meta, dwg.preview));
    stage.look('sheet', previousPage ? 400 : 1300);
    stage.scan(2300);
  }
}

function resetUpload() {
  state.upload = state.preview = state.requirements = null;
  $('#upload-done').classList.add('hidden');
  $('#upload-empty').classList.remove('hidden');
  setStep(1);
  loadUploads();
  showLastModel();
}

// ---------------------------------------------------------------------- what the sheet does not say
async function loadRequirements(fid) {
  state.requirements = null;
  applyRequirements();
  try {
    const r = await api.requirements(fid);
    if (state.upload?.file_id === fid) state.requirements = r;
  } catch { /* the job itself says what is missing */ }
  applyRequirements();
}

function applyRequirements() {
  const thick = state.requirements?.thickness_required;
  $('#thick-field').classList.toggle('hidden', !thick);
  if (!thick) $('#opt-thick').value = '';
  $('#opt-thick-hint').textContent = thick ? `图纸仅有${thick.view || '一个视图'}，未标注厚度。` : '';
}

function prepareSetup() {
  const meta = state.upload, s = state.status, live = s?.am12?.mode === 'live';
  $('#opt-equip').value = meta.analysis?.equipment_name || meta.title?.tag || 'EQUIP-01';
  $('#opt-site').value = (live && state.settings?.am12?.test_site) || s?.defaults?.site || 'SITE-2D3D';
  $('#opt-zone').value = (live && state.settings?.am12?.test_zone) || s?.defaults?.zone || 'ZONE-2D3D';
  $('#opt-am12-test').checked = false;
  $('#opt-am12-field').classList.toggle('hidden', !live);
  $('#speed-field').classList.toggle('hidden', live);
  $('#opt-scale').value = '';
  $('#scale-field').classList.toggle('hidden', !!meta.pdf || !!meta.image);
  renderReady();
  loadRequirements(meta.file_id);
}

function aiReady() {
  const ai = state.settings?.ai;
  if (!ai?.openai_api_key || !ai.openai_model?.trim()) return false;
  try { return ['http:', 'https:'].includes(new URL(ai.openai_base_url).protocol); } catch { return false; }
}

function renderReady() {
  const ready = aiReady() && state.upload && !state.upload.pdf?.preview_only;
  $('#btn-run').disabled = !ready;
  const note = $('#engine-note');
  if (aiReady()) {
    note.textContent = `图纸内容会发送到 ${new URL(state.settings.ai.openai_base_url).host}，由 ${state.settings.ai.openai_model} 识别。`;
  } else {
    note.innerHTML = '尚未配置 AI 模型。<button class="link-btn" id="to-settings">前往设置</button>';
    $('#to-settings').onclick = () => showPage('settings');
  }
}

function collectOptions() {
  const number = (id) => ($(id).value ? +$(id).value : null);
  return {
    engine: 'openai', equipment_name: $('#opt-equip').value.trim(), scale: number('#opt-scale'), thickness: number('#opt-thick'),
    site: $('#opt-site').value.trim(), zone: $('#opt-zone').value.trim(), origin: 'bottom-center', speed: segValue($('#opt-speed')) || 'normal',
    holes: true, replace: $('#opt-replace').checked, savework: $('#opt-save').checked, am12_test_confirmed: $('#opt-am12-test').checked,
    out_step: true, out_obj: true, out_stl: true, out_glb: true,
  };
}

async function startRun() {
  if (!aiReady()) { toast('请先在设置里配置 AI 模型', 'err'); return; }
  const opts = collectOptions();
  if (state.requirements?.thickness_required && !(opts.thickness > 0)) { toast('请输入零件厚度', 'err'); $('#opt-thick').focus(); return; }
  if (!opts.equipment_name) { toast('请输入设备名称', 'err'); $('#opt-equip').focus(); return; }
  if (/[\\/:*?"<>|\s]/.test(opts.equipment_name)) { toast('设备名称不能包含空格和 \\ / : * ? " < > |', 'err'); $('#opt-equip').focus(); return; }
  if (!opts.site || !opts.zone) { $('#more').open = true; toast('请输入目标 SITE 和 ZONE', 'err'); return; }
  if (state.status?.am12?.mode === 'live') {
    const target = state.settings?.am12;
    if (!opts.am12_test_confirmed || opts.site !== target?.test_site || opts.zone !== target?.test_zone) {
      toast('请使用已登记的测试 SITE / ZONE，并勾选确认', 'err');
      return;
    }
  }
  $('#btn-run').disabled = true;
  try {
    const { job_id } = await api.startJob(state.upload.file_id, opts);
    beginRun(job_id, opts);
  } catch (e) { toast(e.message, 'err'); } finally { renderReady(); }
}

// ====================================================================== step 3 – the live run
// the ten stages of the server, told as the five things a person cares about
const STEPS = [
  ['read', '图纸解析', ['env', 'parse', 'views', 'prep']], ['plan', '零件识别与尺寸测量', ['plan']],
  ['check', '实体建模与校核', ['check']], ['build', 'AM12 建模', ['pml', 'connect', 'build']], ['export', '输出成果', ['export']],
];
const NOW = { env: '检查运行环境', parse: '解析图纸', views: '识别视图', prep: '校核尺寸标注', plan: '识别零件', check: '生成实体并校核',
  pml: '生成 AM12 宏', connect: '连接 AM12', build: 'AM12 建模', export: '生成输出文件' };
let run = null;

function setPercent(v) {
  $('#run-pct').textContent = Math.round(v);
  $('#run-bar > i').style.width = v + '%';
}

const say = (text) => { $('#run-now').textContent = text; };

// "电机（ELECTRIC MOTOR）" -> "电机": the English of the parts table is for the list on the result page
const brief = (name) => String(name || '').replace(/（[^（）]*[A-Za-z]{3}[^（）]*）?/g, '').trim() || name;

function partRow(p) {
  let li = run.parts.get(p.id);
  if (li) return li;
  li = document.createElement('li');
  li.innerHTML = `<span>${esc(brief(shortName(p)))}</span><span>${esc(dimsText(p))}</span>`;
  $('#th-parts').append(li);
  run.parts.set(p.id, li);
  return li;
}

function beginRun(jobId, opts) {
  Object.assign(state, { jobId, running: true, lastSeq: -1, plan: null, links: {}, runStart: Date.now() });
  run = { opts, parts: new Map(), byId: {}, solids: 0, total: 0, cad: null };
  const live = state.status?.am12?.mode === 'live';
  setStep(3);
  $('#pane-3').classList.remove('building', 'finished');
  setPercent(0);
  $('#run-bar').className = 'run-bar';
  $('#run-part').textContent = opts.equipment_name;
  $('#run-file').textContent = state.upload?.name || '';
  $('#live-mode').textContent = live ? '真实 AM12' : '演示模式（模拟 AM12）';
  $('#run-log').textContent = '';
  $('#run-pml').textContent = '';
  $('#run-pml').classList.remove('on');
  $('#th-parts').innerHTML = '';
  $('#th-parts-count').textContent = '';
  $('#run-parts').classList.add('hidden');
  $('#th-done').classList.add('hidden');
  $('#am-frame').classList.add('hidden');
  $('#run-stages').innerHTML = STEPS.map(([k, n]) => `<li data-step="${k}"><i></i><div><b>${n}</b><small></small></div></li>`).join('');
  say('正在初始化');
  $('#btn-settle').classList.add('hidden');
  const cancel = $('#btn-cancel');
  cancel.classList.remove('hidden');
  cancel.innerHTML = icon('stop') + '取消';
  cancel.onclick = () => { cancel.innerHTML = icon('stop') + '正在取消…'; api.cancelJob(state.jobId).catch((e) => toast(e.message, 'err')); };
  $('#toasts').innerHTML = '';
  if (stage) {
    stage.reset();
    stage.clearModel();
    stage.clearMarks();
    stage.frameShift(0, 0.05);
    stage.dimSheet(1, 300);
    stage.look('read', 1800);
    stage.begin();
  }
  clearInterval(state.timer);
  const tick = () => { $('#run-time').textContent = fmtClock((Date.now() - state.runStart) / 1000); };
  tick();
  state.timer = setInterval(tick, 500);
  connectEvents();
}

function connectEvents() {
  state.es?.close();
  const es = new EventSource(`/api/jobs/${state.jobId}/events?since=${state.lastSeq + 1}`);
  state.es = es;
  es.onmessage = (m) => {
    const ev = JSON.parse(m.data);
    if (ev.seq <= state.lastSeq) return;
    state.lastSeq = ev.seq;
    handleEvent(ev);
  };
  es.onerror = () => {
    es.close();
    if (state.running) setTimeout(() => state.running && connectEvents(), 1200);
  };
}

/** While the AI is thinking, the light keeps running over the sheet. */
function keepScanning() {
  clearInterval(run.scanner);
  const mine = run;
  mine.scanner = setInterval(() => {
    if (run !== mine || !state.running || state.plan) { clearInterval(mine.scanner); return; }
    if (!run.draft) stage?.scan(3400);      // once there is a model, it is what counts
  }, 9000);
}

function onStage(ev) {
  const step = STEPS.find((s) => s[2].includes(ev.stage));
  const li = step && $(`#run-stages li[data-step="${step[0]}"]`);
  if (!li) return;
  const last = step[2][step[2].length - 1] === ev.stage;
  if (ev.status === 'running') li.className = 'running';
  else if (ev.status === 'error') { li.className = 'error'; $('i', li).innerHTML = icon('x'); }
  else if (last) { li.className = 'done'; $('i', li).innerHTML = icon('check'); }
  if (ev.status !== 'running' && ev.detail && last && !/^(未执行|已整理)/.test(ev.detail)) $('small', li).textContent = ev.detail.split(' · ')[0];
  if (ev.status !== 'running') return;
  say(NOW[ev.stage] || '');
  if (ev.stage === 'parse') { stage?.scan(2600); keepScanning(); }
  if (ev.stage === 'build') {
    $('#pane-3').classList.add('building');
    $('#run-pml').classList.add('on');
    stage?.sway(0.8);
  }
}

/** The model as the AI has it right now: it grows on the sheet while it is being worked out. */
function onDraft(plan, kinds) {
  run.kinds = kinds;
  sayRound();
  const settle = $('#btn-settle');
  if (!run.draft) {
    settle.innerHTML = icon('check') + '用现在的结果';
    settle.disabled = false;
    settle.onclick = () => { settle.disabled = true; settle.innerHTML = icon('check') + '正在收尾…'; api.settleJob(state.jobId).catch((e) => toast(e.message, 'err')); };
    settle.classList.remove('hidden');
  }
  const solids = plan.primitives.filter((p) => !p.negative);
  $('#run-parts').classList.remove('hidden');
  $('#th-parts').innerHTML = '';
  run.parts.clear();
  for (const p of solids) partRow(p);
  $('#th-parts-count').textContent = `${kinds} 种 · ${solids.length} 个实体`;
  if (!stage) return;
  if (!run.draft) { stage.fadeMarks(); stage.dimSheet(0.5); }
  stage.setPlan(plan, { gather: true });
  if (!run.draft || Math.abs(stage.tall - run.tall) > 0.4) { run.tall = stage.tall; stage.look('build', 2200); }     // the size is known only now
  run.draft = true;
}

function onPlan(ev) {
  if (ev.draft) { onDraft(ev.plan, ev.kinds); return; }
  $('#btn-settle').classList.add('hidden');
  if (run.draft) { $('#th-parts').innerHTML = ''; run.parts.clear(); run.draft = false; }
  const first = !state.plan;
  state.plan = ev.plan;
  state.links = ev.links || {};
  const solids = ev.plan.primitives.filter((p) => !p.negative);
  run.total = solids.length;
  $('#run-parts').classList.remove('hidden');
  for (const p of ev.plan.primitives) run.byId[p.id] = p;
  for (const p of solids) partRow(p);
  $('#th-parts-count').textContent = `${solids.length} 个`;
  clearInterval(run.scanner);
  if (stage && first) {
    stage.fadeMarks();
    stage.dimSheet(0.5);
    stage.setPlan(ev.plan, { gather: true });
    stage.look('build', 2200);
    stage.sway(0.5);
  }
  if (ev.cad_preview) {
    const id = state.jobId;
    api.cadPreview(id).then((cad) => { if (state.jobId === id) stage?.setCad(cad); }).catch(() => {});
  }
}

function onStep(ev) {
  if (ev.status !== 'running') return;
  $$('#th-parts .active').forEach((li) => li.classList.remove('active'));
  const p = ev.pid ? run.byId[ev.pid] : null;
  if (!p) return;
  const li = run.parts.get(p.negative ? p.owner : p.id);
  if (li) { li.classList.add('active'); li.scrollIntoView({ block: 'nearest', behavior: 'smooth' }); }
  say(p.negative ? `开孔：${brief(shortName(p))}` : brief(shortName(p)));
}

function onElement(ev) {
  const p = ev.primitive;
  stage?.part(p, p.negative ? '' : `${brief(shortName(p))}　${dimsText(p)}`);
  if (p.negative) return;
  run.solids += 1;
  const li = run.parts.get(p.id);
  if (li) { li.classList.remove('active'); li.classList.add('done'); }
  $('#th-parts-count').textContent = `${run.solids} / ${run.total}`;
}

function onCommand(text) {
  const box = $('#run-pml');
  box.append(text + '\n');
  while (box.childNodes.length > 14) box.firstChild.remove();
}

/** Which round of building and comparing the AI is in. */
function sayRound() {
  if (!run.round) return;
  say(`第 ${run.round[0]} 轮 / 最多 ${run.round[1]} 轮${run.kinds ? ` · 已建 ${run.kinds} 种零件` : ' · 正在看图'}`);
}

function handleEvent(ev) {
  switch (ev.type) {
    case 'stage': onStage(ev); break;
    case 'progress': setPercent(ev.value); break;
    case 'log': if (ev.level !== 'detail') $('#run-log').textContent = ev.msg.trim(); break;
    case 'spots':
      ev.items.forEach((it) => { it.label = brief(it.label); });
      if (ev.kind === 'view') stage?.raise(ev.items);
      else if (ev.kind === 'look') ev.items.forEach((it) => stage?.peek(it));
      else stage?.spots(ev.items, { every: 60, tag: false, ms: 3500, high: 0 });
      if (ev.kind === 'part') sayRound();
      break;
    case 'round': run.round = [ev.n, ev.of]; sayRound(); break;
    case 'ai': if (ev.note) $('#run-log').textContent = `AI ${ev.note}`; else if (ev.chars) $('#run-log').textContent = `AI 正在交零件 · ${ev.chars.toLocaleString()} 字符`; else if (ev.thought) $('#run-log').textContent = `AI 正在思考 · ${ev.thought.toLocaleString()} 字符`; break;
    case 'plan': onPlan(ev); break;
    case 'step': onStep(ev); break;
    case 'cmd': onCommand(ev.text); break;
    case 'element': onElement(ev); break;
    case 'frame': $('#am-frame').classList.remove('hidden'); $('#am-frame').src = 'data:image/jpeg;base64,' + ev.jpeg; break;
    case 'done': finishRun(ev.job); break;
    case 'error': failRun(ev.message); break;
    case 'cancelled': failRun('已取消', true); break;
    default: break;
  }
}

function stopRun() {
  state.running = false;
  state.es?.close();
  clearInterval(state.timer);
  clearInterval(run?.scanner);
  $('#run-pml').classList.remove('on');
  $$('#th-parts .active').forEach((li) => li.classList.remove('active'));
}

function finishRun(job) {
  $('#btn-settle').classList.add('hidden');
  stopRun();
  setPercent(100);
  $('#run-bar').className = 'run-bar ok';
  $('#btn-cancel').classList.add('hidden');
  $('#pane-3').classList.add('finished');
  say(outcomeOf(job) || '建模完成');
  $('#run-log').textContent = usageText(job);
  const asks = questionsOf(job).length;
  $('#done-title').textContent = job.cad || job.cad_preview_file ? '建模完成' : '已生成草案';
  $('#done-sub').textContent = `${job.counts.solids} 个实体${job.counts.holes ? `，${job.counts.holes} 个孔` : ''}，用时 ${Math.round(job.duration)} 秒。${asks ? `${asks} 项待确认。` : ''}`;
  $('#th-done').classList.remove('hidden');
  $('#btn-show-result').onclick = () => showResult(job);
  $('#btn-done-new').onclick = resetUpload;
  refreshHistoryCount();
  stage?.finish();
}

function failRun(message, cancelled = false) {
  $('#btn-settle').classList.add('hidden');
  stopRun();
  $('#run-bar').className = 'run-bar err';
  say(cancelled ? '已取消' : '建模失败');
  $('#run-log').textContent = cancelled ? '' : message;
  const li = $('#run-stages li.running');
  if (li) { li.className = 'error'; $('i', li).innerHTML = icon('x'); }
  const btn = $('#btn-cancel');
  btn.classList.remove('hidden');
  btn.innerHTML = icon('arrow-left') + '返回';
  btn.onclick = () => { setStep(1); stage?.clearModel(); stage?.clearMarks(); stage?.frameShift(0.13, 0); stage?.dimSheet(1); stage?.look('sheet'); };
  if (!cancelled) toast(message, 'err');
}

async function toggleFullscreen() {
  try {
    if (window.pywebview?.api?.toggle_fullscreen) { await window.pywebview.api.toggle_fullscreen(); return; }
    if (document.fullscreenElement) await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  } catch { toast('当前环境不支持全屏，可按 F11', 'info'); }
}

/** Everything the sheet does not say and a person has to look at. */
function questionsOf(job) {
  const r = job.ai_review || {};
  // what was not modelled at all has a list of its own
  return (r.ruler?.questions || []).filter((q) => !(r.ruler && /未建模/.test(q)));
}

// ====================================================================== step 4 – result
function jobDrawingName(job) {
  return (job.file_name || '—') + (job.pdf_page ? ` · 第 ${job.pdf_page} 页` : '');
}

/** What the AI recognised, what the program measured, and what a person should look at. */
function renderReview(job) {
  const host = $('#res-review'), data = job.ai_review;
  host.classList.toggle('hidden', !data);
  if (!data) { host.innerHTML = ''; return; }
  const list = (rows) => `<ul class="ms-list">${rows.map((r) => `<li>${r}</li>`).join('')}</ul>`;
  const fold = (title, rows, open = false) => (rows.length ? `<details${open ? ' open' : ''}><summary>${title}（${rows.length}）</summary>${list(rows)}</details>` : '');
  const where = (r) => (r.view ? `${esc(r.view)}：` : '') + esc(r.message);
  const { ruler } = data, asks = questionsOf(job);
  const built = ruler ? ruler.parts.filter((p) => BUILT.includes(p.state)) : [], missed = ruler ? ruler.parts.filter((p) => !BUILT.includes(p.state)) : [];
  const covered = Object.entries(ruler?.covered || {}).map(([view, share]) => `${esc(view)} ${Math.round(share * 100)}%`).join('，');
  const summary = ruler ? `模型由 AI 看图建立，程序逐条边和图线核对${data.builds ? `（建模 ${data.builds} 次，调用 AI ${data.calls} 次）` : ''}。已建模 ${built.length} 种${missed.length ? `，未建模 ${missed.length} 种` : ''}。${covered ? `图上的主要线条已由模型对应：${covered}。` : ''}`
    : `建模方案由 AI 生成，${data.open.length} 处与图纸不一致。`;
  host.innerHTML = `<div class="card-head"><div class="section-icon">${icon(data.open.length || asks.length ? 'info' : 'check')}</div>
      <h3>${data.open.length ? `${data.open.length} 处与图纸不一致` : asks.length ? `${asks.length} 项待确认` : ruler ? '外形模型' : '与图纸一致'}</h3></div>
    <div class="card-body"><p class="hint">${summary}</p>
      ${data.cad_error ? `<p>CAD 实体生成失败：${esc(data.cad_error)}</p>` : ''}
      ${fold('与图纸不一致', data.open.map(where), true)}
      ${fold('待确认项', asks.map(esc), true)}
      ${ruler ? fold('已建模零件', built.map((p) => `${esc(p.name)}${p.count > 1 ? ` × ${p.count}` : ''}${p.views ? `：${esc(p.views.join('、'))}` : p.drawn != null ? `：${Math.round(p.drawn * 100)}% 的边在图线上` : ''}${p.state === '待确认' ? '，待确认' : ''}${p.printed?.length ? `，标注尺寸 ${esc(p.printed.join('、'))}` : ''}`)) : ''}
      ${ruler ? fold('未建模零件', missed.map((p) => `${esc(p.name)}：${esc(p.state.replace(/，(没有|未)建模/, ''))}`), true) : ''}
      ${fold('未对应到零件的图线与尺寸', data.settled.map((r) => `${where(r)}<br>${esc(r.reason)}`))}
      ${fold('自动处理记录', data.notes.map(esc))}</div>`;
}

async function showResult(job) {
  if (job.state !== 'done') {
    modal({ title: '建模失败', body: `<p>${esc(job.error || '任务没有完成。')}</p>` });
    return;
  }
  showPage('new');
  state.result = job;
  state.resultDrawing = undefined;
  state.resultProjection = null;
  $('[data-tab="projection"]').classList.toggle('hidden', !job.projection_files);
  setStep(4);
  const plan = job.plan;
  const draft = job.modeling_precheck?.execution === 'legacy_draft';
  const exact = job.cad?.status === 'verified';
  const accepted = job.acceptance?.status === 'passed';
  $('#btn-open-am12').disabled = !accepted || !job.files.mac;
  $('#btn-open-am12').title = !accepted ? '当前版本需通过正式验收。' : !job.files.mac ? '当前几何无可用 PML。' : '';
  const title = outcomeOf(job) || '历史兼容结果';
  $('#res-title').textContent = `${title} · ${job.equipment}`;
  $('#res-sub').textContent = `${job.part_name || ''} · ${job.counts.solids} 个实体` + (job.counts.holes ? ` · ${job.counts.holes} 个孔` : '')
    + ` · 用时 ${fmtSpan(job.duration)}`
    + (job.projection_validation?.status === 'passed' ? ` · ${projectionLabel.passed}` : '');
  $('#btn-zip').href = (accepted ? api.deliveryUrl : api.fileUrl)(job.id, 'zip');
  $('#btn-zip').setAttribute('download', job.files.zip);
  $('#btn-zip').innerHTML = icon('download') + (accepted ? '下载验收文件（ZIP）' : '下载全部（ZIP）');
  $('#res-extent').textContent = `外形 ${job.extent.map(fmtNum).join(' × ')} mm`;
  $('#res-extent').title = '外形尺寸 X × Y × Z';

  if (!resViewer) {
    resViewer = new Viewer3D($('#res-3d'));
    const cvs = resViewer.renderer.domElement;
    cvs.addEventListener('pointermove', (e) => {
      if (e.buttons) return;
      const pid = resViewer.pick(e.clientX, e.clientY);
      if (pid !== resViewer.hovered) { resViewer.highlight(pid); markRow(pid); }
    });
    cvs.addEventListener('pointerleave', () => { resViewer.highlight(null); markRow(null); });
    // a click (not a drag) pins the clicked spot and shows its details; a drag only turns the camera
    let down = null;
    cvs.addEventListener('pointerdown', (e) => { down = { x: e.clientX, y: e.clientY }; });
    cvs.addEventListener('pointerup', (e) => {
      if (!down) return;
      const moved = Math.hypot(e.clientX - down.x, e.clientY - down.y);
      down = null;
      if (moved > 5) return;
      showPick(resViewer.pickHit(e.clientX, e.clientY));
    });
  }
  clearPick();
  selectTab('3d');
  const modelHost = $('#res-3d');
  modelHost.dataset.geometry = exact ? 'loading' : 'legacy';
  $('#tg-holes').classList.toggle('hidden', exact);
  resViewer.clear();
  let previewMissing = false;
  if (exact) {
    try {
      const preview = await api.cadPreview(job.id);
      if (state.result !== job) return;
      resViewer.setCadMesh(preview, plan);
      modelHost.dataset.geometry = 'cad';
    } catch {
      if (state.result !== job) return;
      resViewer.clear();
      modelHost.dataset.geometry = 'unavailable';
      previewMissing = true;
      toast('CAD 预览加载失败，请查看已选择的输出文件。', 'err');
    }
  } else {
    resViewer.setPlan(plan);
  }
  resViewer.setHoles($('#tg-holes').classList.contains('on'));
  resViewer.setWireframe($('#tg-wire').classList.contains('on'));
  $$('.vp-views .vp-btn').forEach((b) => b.classList.toggle('on', b.dataset.view === 'iso'));

  // files
  const order = ['acceptance_report', 'ai_review', 'repair_history', 'step', 'glb', 'brep', 'cad_bodies', 'obj', 'stl', 'geometry_report',
    'validation_report', 'projections', 'mac', 'json', 'modeling_plan',
    'semantics', 'dimensions', 'constraints', 'solution', 'evidence', 'rvm', 'drawing', 'zip'];
  const files = { ...job.files, ...job.dimension_files, ...job.projection_files, semantics: job.semantics_file,
    acceptance_report: job.acceptance?.report, repair_history: job.repair_history_file, rvm: job.rvm_file || job.files.rvm };
  $('#res-files').innerHTML = order.filter((k) => files[k]).map((k) => {
    const name = files[k];
    const ext = name.split('.').pop().toLowerCase();
    const [label, description] = FILE_LABEL[k];
    const mesh = ['obj', 'stl'].includes(k);
    const uncut = !exact && job.modeling_precheck && job.counts.holes > 0 && mesh;
    const sub = exact && mesh ? (accepted ? '由已验收 CAD 实体生成' : '由 CAD 实体生成')
      : uncut ? '三维外形，孔未切出' : description;
    const url = (accepted && job.files[k] ? api.deliveryUrl : api.fileUrl)(job.id, k);
    const size = job.sizes?.[k];
    return `<div class="file-row"><div class="file-ic ${ext}">${ext.toUpperCase()}</div>
      <div class="file-meta"><b title="${esc(name)}">${esc(label)}</b><span>${esc(sub)}${Number.isFinite(size) ? ` · ${fmtSize(size)}` : ''}</span></div>
      <a class="btn sm icon" href="${url}" download="${esc(name)}" title="下载 ${esc(name)}">${icon('download')}</a></div>`;
    }).join('');

  const created = job.created ? job.created.replace('T', ' ') : '';
  $('#res-kv').innerHTML = `
    <span>设备名称</span><b class="num">${esc(job.equipment)}</b>
    ${job.element_name && job.element_name !== job.equipment ? `<span>AM12 元素名</span><b class="num">/${esc(job.element_name)}</b>` : ''}
    <span>零件名称</span><b>${esc(job.part_name || '—')}</b>
    <span>识别引擎</span><b>${esc(engineLabel(job.engine))}</b>
    ${exact ? `<span>实体总体积</span><b class="num">${fmtNum(job.cad.volume_mm3)} mm³</b>` : ''}
    <span>AM12</span><b>${job.am12_trial?.status === 'unsupported' ? 'PML 不可用' : job.mode === 'live' ? '真实 AM12 · 待现场核对' : '演示模式'}</b>
    <span>原始图纸</span><b>${esc(jobDrawingName(job))}</b>
    <span>模型消耗</span><b class="num">${esc(usageText(job))}</b>
    <span>生成时间</span><b class="num">${esc(created)}</b>`;
  const warns = [...(plan.warnings || []), ...(previewMissing ? ['CAD 预览加载失败。可下载已选择的三维格式核对。'] : [])];
  const am12Note = job.am12_trial?.status === 'unsupported' ? `PML 格式不支持。${job.modeling_precheck?.compatibility_error || ''}`
    : job.am12_trial?.status === 'sent_unverified' ? '已提交 AM12 测试宏，现场结果待核对。' : '';
  if (am12Note) warns.push(am12Note);
  renderReview(job);
  $('#res-warn').innerHTML = am12Note || previewMissing ? warns.slice(-1).map((w) => `<div class="notice info">${icon('info')}<div>${esc(w)}</div></div>`).join('') : '';

  // table
  const colors = (p) => '#' + (p.negative ? 0xFF5A1F : KIND_COLOR[p.kind]).toString(16).padStart(6, '0');
  $('#res-count').textContent = `共 ${plan.primitives.length} 项`;
  $('#res-table').innerHTML = `<thead><tr><th>#</th><th>名称</th><th>类型</th><th>说明</th><th>规格 (mm)</th><th>位置 E / N / U (mm)</th><th>来源</th></tr></thead><tbody>` +
    plan.primitives.map((p, i) => `<tr data-pid="${esc(p.id)}">
      <td class="num">${i + 1}</td><td class="mono">${esc(p.name)}</td>
      <td><span class="type-pill"><i style="background:${colors(p)}"></i>${p.negative ? (exact ? '开孔操作' : '孔（负实体）') : KIND_CN[p.kind]}</span></td>
      <td>${esc(p.label || '')}</td><td class="mono">${esc(describe(p))}</td>
      <td class="mono">${p.pos.map(fmtNum).join(' / ')}</td><td class="src">${esc(p.source || '')}</td></tr>`).join('') + '</tbody>';
  $$('#res-table tbody tr').forEach((tr) => {
    tr.onmouseenter = () => { resViewer.highlight(tr.dataset.pid); resDrawing?.highlight(job.links?.[tr.dataset.pid] || []); };
    tr.onmouseleave = () => { resViewer.highlight(null); resDrawing?.highlight([]); };
  });

  // drawing tab
  let drawing = state.upload?.file_id === job.file_id ? { meta: state.upload, preview: state.preview } : null;
  if (!drawing) {
    try { drawing = await api.drawing(job.file_id); } catch { drawing = null; }
  }
  if (state.result !== job) return;
  state.resultDrawing = drawing;
  if (!$('#res-2d').classList.contains('hidden')) renderResultDrawing();
}

function markRow(pid) {
  const sel = resViewer?.selected;
  $$('#res-table tbody tr').forEach((tr) => {
    tr.style.background = tr.dataset.pid === sel ? 'var(--navy-100)' : tr.dataset.pid === pid ? 'var(--navy-50)' : '';
  });
}

// ------------------------------------------------------------------ clicking the 3D model
let lastPick = null;

function faceText(n) {
  const [x, y, z] = n;
  const hit = Math.abs(x) >= 0.7 ? [0, x] : Math.abs(y) >= 0.7 ? [1, y] : Math.abs(z) >= 0.7 ? [2, z] : null;
  if (!hit) return '斜面';
  const [i, v] = hit;
  return `朝 ${'ENU'[i]}（${v > 0 ? '+' : '−'}${'XYZ'[i]}）`;
}

function clearPick() {
  lastPick = null;
  resViewer?.select(null);
  resViewer?.clearMarker();
  $('#res-pick')?.classList.add('hidden');
  markRow(null);
}

function showPick(hit) {
  const host = $('#res-pick'), job = state.result;
  if (!host || !job) return;
  if (!hit) { clearPick(); return; }
  const prims = job.plan.primitives;
  const idx = prims.findIndex((p) => p.id === hit.pid);
  const p = prims[idx];
  if (!p) return;
  const [x, y, z] = hit.point;
  const rel = [x - p.pos[0], y - p.pos[1], z - p.pos[2]];
  const owner = p.negative ? prims.find((o) => o.id === p.owner) : null;
  const dist = lastPick ? Math.hypot(x - lastPick[0], y - lastPick[1], z - lastPick[2]) : null;
  const row = (k, v) => `<span>${k}</span><b>${v}</b>`;
  host.innerHTML = `<div class="pk-head"><b>点击位置</b><span>实体清单第 ${idx + 1} 项</span>` +
    `<button class="pk-x" id="res-pick-x" title="清除" aria-label="清除">×</button></div>` +
    `<div class="pk-grid">` +
    row('坐标 E / N / U', `<span class="num">${[x, y, z].map(fmtNum).join(' / ')} mm</span>`) +
    row('所在实体', esc(p.name) + ' · ' + (p.negative ? '孔（负实体）' : KIND_CN[p.kind]) + (p.label ? ' · ' + esc(p.label) : '')) +
    row('规格', esc(describe(p))) +
    row('实体中心', p.pos.map(fmtNum).join(' / ') + ' mm') +
    row('偏离中心', rel.map(fmtNum).join(' / ') + ' mm') +
    row('所在面', faceText(hit.normal)) +
    (owner ? row('切割对象', esc(owner.name) + (owner.label ? ' · ' + esc(owner.label) : '')) : '') +
    (p.source ? row('来源', esc(p.source)) : '') +
    (dist != null ? row('距上一个点', fmtNum(dist) + ' mm') : '') +
    `</div><div class="pk-foot">再次点击可测量两点距离 · 拖动旋转 · 点击空白处清除</div>`;
  host.classList.remove('hidden');
  $('#res-pick-x').onclick = (e) => { e.stopPropagation(); clearPick(); };
  resViewer.select(hit.pid);
  resViewer.setMarker(hit.point);
  markRow(null);
  lastPick = hit.point;
}

function selectTab(tab) {
  $$('.viewer-tabs .tab').forEach((t) => t.classList.toggle('on', t.dataset.tab === tab));
  $('#res-3d').classList.toggle('hidden', tab !== '3d');
  $('#res-2d').classList.toggle('hidden', tab !== '2d');
  $('#res-projection').classList.toggle('hidden', tab !== 'projection');
  if (tab === '2d') renderResultDrawing();
  if (tab === 'projection') renderProjection();
}

async function renderProjection() {
  const job = state.result;
  if (!job?.projection_files) return;
  const host = $('#res-projection');
  let data = state.resultProjection;
  if (!data) {
    host.textContent = '正在加载投影和差异…';
    try {
      const [projection, report] = await Promise.all([api.projection(job.id), api.validation(job.id)]);
      if (state.result !== job) return;
      data = state.resultProjection = { projection, report };
    } catch {
      if (state.result === job) host.textContent = '投影对照无法加载，可重新打开结果或下载报告。';
      return;
    }
  }
  const { projection, report } = data;
  const views = projection.views;
  host.innerHTML = `<div class="row" style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">
      <b>${esc(verdict(report.status, report.checks))}</b>
      ${views.length ? `<label>对照视图 <select class="input" id="projection-view">${views.map((v, i) =>
        `<option value="${i}">${esc(v.label)} · ${esc(verdict(v.status, report.checks.filter((c) => c.view_id === v.id)))}</option>`).join('')}</select></label>` : ''}
    </div><div id="projection-canvas"></div><div id="projection-findings" aria-live="polite"></div>`;
  const chooser = $('#projection-view', host);
  const canvas = $('#projection-canvas', host), findings = $('#projection-findings', host);
  const draw = () => {
    const v = views[Number(chooser?.value || 0)];
    const checks = report.checks.filter(c => c.status !== 'pass' && (c.view_id === v?.id || !c.view_id));
    if (v?.source.length || v?.cad.length) {
      let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
      for (const p of [...v.source, ...v.cad]) for (const [x, y] of p.points) {
        minX = Math.min(minX, x); minY = Math.min(minY, -y); maxX = Math.max(maxX, x); maxY = Math.max(maxY, -y);
      }
      const pad = Math.max(1, (maxX - minX) * .06, (maxY - minY) * .06);
      const sourceDiff = new Set(v.difference_source_ids);
      const cadDiff = new Set(v.difference_projection_ids);
      const line = (p, isSource) => {
        const mismatch = (isSource ? sourceDiff : cadDiff).has(p.id);
        const color = mismatch ? '#DC4C49' : isSource ? '#9B6D1D' : '#2573BC';
        const dash = p.visibility === 'hidden' ? ' stroke-dasharray="3 3"' : '';
        const points = p.points.map(([x, y]) => `${Number(x)},${-Number(y)}`).join(' ');
        return `<polyline points="${points}" fill="none" stroke="${color}"${dash}
          stroke-width="${mismatch ? 2.6 : isSource ? 3 : 1.3}" vector-effect="non-scaling-stroke"><title>${esc(p.id)}</title></polyline>`;
      };
      canvas.innerHTML = `<svg role="img" aria-label="原图线条与 CAD 正投影叠加" style="width:100%;height:320px;background:#fff;border-radius:10px;display:block;margin:12px 0"
          viewBox="${minX - pad} ${minY - pad} ${maxX - minX + 2 * pad} ${maxY - minY + 2 * pad}">
          ${v.source.map(p => line(p, true)).join('')}${v.cad.map(p => line(p, false)).join('')}</svg>
          <div class="hint">棕色原图 · 蓝色 CAD · 红色差异 · 虚线隐藏边</div>`;
    } else {
      canvas.textContent = v?.reason || '本任务没有已对齐的投影视图。';
    }
    const reading = value => Array.isArray(value) ? value.map(fmtNum).join(' / ') : typeof value === 'number' ? fmtNum(value) : esc(value ?? '—');
    findings.innerHTML = checks.length ? `<ul style="margin:12px 0 0 20px">${checks.slice(0, 20).map(c => `<li>
      ${esc(c.message)}${c.expected != null ? ` 预期 ${reading(c.expected)}，实际 ${reading(c.actual)}${c.unit ? ' ' + esc(c.unit) : ''}。` : ''}</li>`).join('')}</ul>`
      : '<p style="margin-top:10px">当前视图的已执行检查通过。</p>';
    const all = report.checks.filter(c => c.view_id === v?.id || !c.view_id);
    findings.innerHTML += `<details style="margin-top:10px"><summary>查看全部校核项（${all.length}）</summary>
      <ul style="margin:8px 0 0 20px;line-height:1.7">${all.map(c => `<li>${{ pass: '✓', fail: '✗' }[c.status] || '待确认'} ${esc(c.message)}</li>`).join('')}</ul></details>`;
  };
  if (chooser) chooser.onchange = draw;
  draw();
}

function renderResultDrawing() {
  const drawing = state.resultDrawing, status = $('#res-drawing-status');
  const pdf = drawing?.meta?.pdf;
  $('#res-pdf-tools').classList.toggle('hidden', !pdf);
  status.classList.toggle('hidden', !!drawing);
  if (!drawing) {
    if (resDrawing) resDrawing.load([], null);
    status.textContent = drawing === undefined ? '正在加载原始图纸…' : '原始图纸已不可用';
    return;
  }
  if (!resDrawing) resDrawing = new DrawingView($('#res-2d'));
  const pv = drawing.preview || { entities: [], bbox: null };
  const fail = () => { status.textContent = '原始图纸已不可用'; status.classList.remove('hidden'); };
  if (pdf || drawing.meta.image) {
    showOriginal(resDrawing, drawing.meta, () => {
      if (drawing !== state.resultDrawing) return;
      if (pv.entities.length) {
        resDrawing.load(pv.entities, pv.bbox);
        toast('原页预览加载失败，已显示识别线条。', 'err');
      } else fail();
    });
  } else if (!pv.entities.length) {
    fail();
  } else {
    resDrawing.load(pv.entities, pv.bbox);
  }
}

async function openInAM12(confirmation) {
  const job = state.result;
  if (!job) return;
  if (state.status?.am12?.mode === 'live' && !confirmation?.am12_test_confirmed) {
    const { test_site: site, test_zone: zone } = state.settings?.am12 || {};
    if (!site || !zone) { toast('请先在系统设置登记独立测试 SITE / ZONE。', 'err'); return; }
    modal({ title: '确认 AM12 测试运行', body: `<p>将在已打开的 AM12 中向 ${esc(site)} / ${esc(zone)} 提交宏。请核对当前项目及测试层级。</p>`,
      actions: [{ label: '向测试 ZONE 提交宏', primary: true,
        onClick: () => openInAM12({ site, zone, am12_test_confirmed: true }) }] });
    return;
  }
  try {
    const r = await api.openAM12(job.id, confirmation?.am12_test_confirmed ? confirmation : {});
    if (r.mode === 'simulate') {
      modal({
        title: '在 AM12 中打开', iconName: 'external',
        body: `<p>${esc(r.message)}</p><p>测试命令使用已生成的宏。请先确认当前项目和宏内的独立测试 SITE / ZONE。</p>
          <div class="code-box"><code>${esc(r.command)}</code><button class="btn sm" id="copy-cmd">${icon('copy')}复制</button></div>`,
        actions: [{ label: '打开文件夹', icon: 'folder', onClick: () => api.reveal(job.id), keepOpen: true }],
      });
      $('#copy-cmd').onclick = async () => {
        try { await navigator.clipboard.writeText(r.command); toast('已复制到剪贴板', 'ok'); } catch { toast('复制失败，请手动选择复制', 'err'); }
      };
    } else if (r.ok) toast(r.message, 'ok');
    else toast(r.message, 'err');
  } catch (e) { toast(e.message, 'err'); }
}

// ====================================================================== history
async function refreshHistoryCount() {
  try { $('#history-count').textContent = (await api.jobs()).length; } catch { /* ignore */ }
}

async function renderHistory() {
  const host = $('#history-body');
  host.innerHTML = '<div class="empty">加载中…</div>';
  let list = [];
  try { list = await api.jobs(); } catch (e) { host.innerHTML = `<div class="empty">${esc(e.message)}</div>`; return; }
  $('#history-count').textContent = list.length;
  if (!list.length) {
    $('#ledger').classList.add('hidden');
    host.innerHTML = `<div class="empty"><div class="em-ic">${icon('history')}</div><h3>暂无建模记录</h3><p>完成第一个建模任务后，会显示在这里。</p>
      <button class="btn primary" id="hist-new">${icon('plus')}新建建模任务</button></div>`;
    $('#hist-new').onclick = () => showPage('new');
    return;
  }
  const spent = list.reduce((n, j) => n + (j.cost_usd || 0), 0), solids = list.reduce((n, j) => n + (j.state === 'done' && j.counts?.solids || 0), 0);
  $('#ledger').classList.remove('hidden');
  $('#ledger').innerHTML = [[list.length, '次建模'], [list.filter((j) => j.state === 'done').length, '次完成'], [solids.toLocaleString(), '个实体'], ['$' + spent.toFixed(2), '模型费用（估算）']]
    .map(([n, t]) => `<div><b class="num">${n}</b><span>${t}</span></div>`).join('');
  const badge = { done: ['ok', '完成'], error: ['err', '失败'], cancelled: ['', '已取消'], running: ['navy', '进行中'] };
  host.innerHTML = `<table class="tbl jobs"><thead><tr><th>时间</th><th>零件 / 设备</th><th>图纸</th><th>识别引擎</th><th>实体</th><th>用时</th><th>模型消耗</th><th>状态</th><th></th></tr></thead><tbody>` +
    list.map((j) => {
      const result = j.acceptance?.status;
      const b = result ? [result === 'passed' ? 'ok' : ['failed', 'stale'].includes(result) || (result === 'draft' && j.ai_review?.cad_error) ? 'err'
        : ['cancelled', 'interrupted'].includes(result) ? 'off' : 'navy',
        result === 'passed' ? '验收通过' : outcomeOf(j)] : badge[j.state] || ['', j.state];
      return `<tr><td class="num">${esc((j.created || '').slice(11))}<div class="mono sub-line">${esc((j.created || '').slice(0, 10))}</div></td>
        <td><b style="color:var(--ink-900)">${esc(j.part_name || '—')}</b><div class="mono sub-line clip-eq" style="font-family:var(--mono);font-size:12px;color:var(--ink-500)" title="${esc(j.equipment || '')}">${esc(j.equipment || '')}</div></td>
        <td class="clip" title="${esc(jobDrawingName(j))}">${esc(jobDrawingName(j))}</td><td>${engineCell(j)}</td>
        <td class="num">${j.counts ? j.counts.solids + (j.counts.holes ? ` + ${j.counts.holes} 孔` : '') : j.structure ? `${j.structure.parts} 候选` : '—'}</td>
        <td class="num">${j.duration ? fmtSpan(j.duration) : '—'}</td>
        <td>${usageCell(j)}</td>
        <td><span class="badge ${b[0]}" title="${esc(result === 'passed' ? '查看结果时重新核验文件版本' : j.error || b[1] || '')}">${b[1]}</span><div class="mono sub-line">${j.options?.dimension_check ? '尺寸核对' : j.mode === 'structure' ? '部件结构' : j.mode === 'live' ? '真实 AM12' : '演示'}</div></td>
        <td style="text-align:right">${j.state === 'done' || ((j.mode === 'structure' || j.modeling_plan_file || result) && j.state !== 'running') ? `<button class="btn sm" data-open="${j.id}">${icon('eye')}查看</button>` : ''}
          <button class="btn sm icon ghost" data-del="${j.id}" title="删除">${icon('trash')}</button></td></tr>`;
    }).join('') + '</tbody></table>';
  $$('[data-open]', host).forEach((b) => (b.onclick = async () => {
    try {
      const job = await api.job(b.dataset.open);
      showPage('new');
      await showResult(job);
    } catch (e) { toast(e.message, 'err'); }
  }));
  $$('[data-del]', host).forEach((b) => (b.onclick = () => modal({
    title: '删除任务记录', iconName: 'trash', body: '<p>将删除该任务及其所有输出文件，且无法恢复。确定删除吗？</p>',
    actions: [{ label: '删除', icon: 'trash', primary: true, onClick: async () => { await api.deleteJob(b.dataset.del); renderHistory(); } }],
  })));
}

// ====================================================================== settings
// Fill the form from one saved endpoint; every endpoint keeps its own url / key / model list.
function applyConn(cid) {
  const def = (state.settings?._options?.openai_connections || []).find((d) => d.id === cid);
  const saved = state.connections?.[cid] || {};
  $('#set-oa-url').value = saved.base_url || def?.base_url || '';
  $('#set-oa-model').value = saved.model || def?.model || '';
  $('#set-oa-key').value = '';
  $('#set-oa-key').placeholder = saved.api_key
    ? `已保存（${saved.api_key}），留空不修改`
    : 'sk-…（可点下方按钮从环境变量读取）';
  state.connModels[cid] = saved.models?.length ? saved.models : (def?.models || []);
  $('#set-oa-model-list').innerHTML = state.connModels[cid]
    .map((m) => `<option value="${esc(m)}"></option>`).join('');
}

async function loadSettings() {
  try {
    const s = await api.settings();
    state.settings = s;
    state.connections = s.ai.connections || {};
    state.connModels = state.connModels || {};
    const defs = s._options.openai_connections || [];
    const ids = defs.map((d) => d.id).concat(
      Object.keys(state.connections).filter((id) => !defs.some((d) => d.id === id)));
    $('#set-oa-conn').innerHTML = ids.map((id) => {
      const d = defs.find((x) => x.id === id);
      const label = d ? d.label : (state.connections[id]?.label || id);
    return `<option value="${esc(id)}">${esc(label)}</option>`;
    }).join('');
    const active = ids.includes(s.ai.openai_connection) ? s.ai.openai_connection : (ids[0] || 'custom');
    $('#set-oa-conn').value = active;
    applyConn(active);
    $('#set-oa-vision').checked = !!s.ai.openai_vision;
    $('#set-prep-vision').checked = s.prep?.vision_read !== false;
    seg($('#set-mode'), s.am12.mode);
    $('#set-title').value = s.am12.window_title;
    $('#set-macro').value = s.am12.macro_dir;
    $('#set-test-site').value = s.am12.test_site || '';
    $('#set-test-zone').value = s.am12.test_zone || '';
    $('#set-repair').value = String(s.validation?.repair_rounds ?? 1);
    $('#set-tolerance').value = String(s.validation?.dimension_tolerance_mm ?? 0.001);
    $('#set-rvm').checked = !!s.am12.export_rvm;
    $('#set-oda').value = s.cad.oda_converter;
    $('#set-oda-hint').textContent = state.status?.oda ? `已检测到：${state.status.oda}` : '未检测到 ODA File Converter（读取 DXF 和 PDF 无需安装）。可从 opendesign.com 免费下载。';
    $('#set-site').value = s.defaults.site;
    $('#set-zone').value = s.defaults.zone;
    $$('.test-result').forEach((x) => { x.textContent = ''; x.className = 'test-result'; });
  } catch (e) { toast(e.message, 'err'); }
}

function settingsPayload() {
  const ok = $('#set-oa-key').value.trim();
  const cid = $('#set-oa-conn').value;
  const def = (state.settings?._options?.openai_connections || []).find((d) => d.id === cid);
  const conns = { ...(state.settings?.ai?.connections || {}) };
  conns[cid] = {
    label: def?.label || conns[cid]?.label || cid,
    base_url: $('#set-oa-url').value.trim(),
    model: $('#set-oa-model').value.trim(),
    models: state.connModels?.[cid] || [],
    api_key: ok || null,
  };
  return {
    ai: {
      provider: 'openai',
      openai_connection: cid,
      openai_base_url: $('#set-oa-url').value.trim(),
      openai_api_key: ok || null,
      openai_model: $('#set-oa-model').value.trim(),
      openai_vision: $('#set-oa-vision').checked,
      connections: conns,
    },
    am12: { mode: segValue($('#set-mode')), window_title: $('#set-title').value.trim() || 'AVEVA',
      macro_dir: $('#set-macro').value.trim() || 'C:\\AI2D3D\\macros', export_rvm: $('#set-rvm').checked,
      test_site: $('#set-test-site').value.trim(), test_zone: $('#set-test-zone').value.trim() },
    validation: { repair_rounds: Number($('#set-repair').value), dimension_tolerance_mm: Number($('#set-tolerance').value) },
    cad: { oda_converter: $('#set-oda').value.trim() },
    prep: { vision_read: $('#set-prep-vision').checked },
    defaults: { site: $('#set-site').value.trim() || 'SITE-2D3D', zone: $('#set-zone').value.trim() || 'ZONE-2D3D' },
  };
}

async function saveSettings(silent = false) {
  try {
    const r = await api.saveSettings(settingsPayload());
    state.settings = r.settings;
    state.status = r.status;
    await refreshStatus();
    if (!silent) toast('设置已保存', 'ok');
    if (state.upload) renderReady();
    await loadSettings();
    return true;
  } catch (e) { toast(e.message, 'err'); return false; }
}

async function runTest(btnId, resId, fn) {
  const btn = $(btnId), res = $(resId);
  btn.disabled = true;
  res.className = 'test-result';
  res.textContent = '测试中…';
  if (!(await saveSettings(true))) { btn.disabled = false; return; }
  try {
    const r = await fn();
    res.className = 'test-result ' + (r.ok ? 'ok' : 'err');
    res.textContent = r.message + usageTag(r);
  } catch (e) { res.className = 'test-result err'; res.textContent = e.message; }
  btn.disabled = false;
}

// ====================================================================== init
function bind() {
  $$('.nav-item').forEach((n) => (n.onclick = () => showPage(n.dataset.page)));

  const dz = $('#dropzone'), input = $('#file-input');
  dz.onclick = () => input.click();
  dz.onkeydown = (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.click(); } };
  input.onclick = (e) => e.stopPropagation();
  input.onchange = () => handleFile(input.files[0]);
  // a drawing can be dropped anywhere on the page
  window.addEventListener('dragover', (e) => { e.preventDefault(); if (!state.running) dz.classList.add('drag'); });
  window.addEventListener('dragleave', (e) => { if (!e.relatedTarget) dz.classList.remove('drag'); });
  window.addEventListener('drop', (e) => {
    e.preventDefault();
    dz.classList.remove('drag');
    if (!state.running && e.dataTransfer.files[0]) { showPage('new'); handleFile(e.dataTransfer.files[0]); }
  });
  $('#btn-samples').onclick = openSamples;
  $('#btn-reupload').onclick = resetUpload;
  $('#btn-see').onclick = seeOriginal;
  $('#pdf-pages').onsubmit = (e) => { e.preventDefault(); switchPdfPage($('#pdf-page').valueAsNumber); };
  $('#pdf-prev').onclick = () => switchPdfPage(state.upload.pdf.page - 1);
  $('#pdf-next').onclick = () => switchPdfPage(state.upload.pdf.page + 1);
  $('#btn-run').onclick = startRun;
  seg($('#opt-speed'), 'normal');

  $('#btn-new').onclick = resetUpload;
  $('#btn-open-am12').onclick = openInAM12;
  $('#btn-reveal').onclick = () => state.result && api.reveal(state.result.id).catch((e) => toast(e.message, 'err'));
  $$('.viewer-tabs .tab').forEach((t) => (t.onclick = () => selectTab(t.dataset.tab)));
  $('#res-pdf-out').onclick = () => resDrawing?.zoom(1 / 1.25);
  $('#res-pdf-in').onclick = () => resDrawing?.zoom(1.25);
  $('#res-pdf-fit').onclick = () => resDrawing?.fit();
  $$('.vp-views .vp-btn').forEach((b) => (b.onclick = () => {
    $$('.vp-views .vp-btn').forEach((x) => x.classList.toggle('on', x === b));
    resViewer?.fit(b.dataset.view, true);
  }));
  $('#tg-holes').onclick = (e) => { const b = e.currentTarget; b.classList.toggle('on'); resViewer?.setHoles(b.classList.contains('on')); };
  $('#tg-wire').onclick = (e) => { const b = e.currentTarget; b.classList.toggle('on'); resViewer?.setWireframe(b.classList.contains('on')); };
  $('#tg-fit').onclick = () => resViewer?.fit($('.vp-views .vp-btn.on')?.dataset.view || 'iso', true);

  $('#th-full').onclick = toggleFullscreen;
  const night = (on) => {
    document.body.classList.toggle('night', on);
    $('#th-night').setAttribute('aria-pressed', on);
    $('#th-night').lastChild.textContent = on ? '亮场' : '暗场';
    stage?.setNight(on);
    writeSession('night', on ? '1' : '');
  };
  $('#th-night').onclick = () => night(!document.body.classList.contains('night'));
  state.night = night;
  window.addEventListener('keydown', (e) => {
    if (e.key === 'F11') { e.preventDefault(); toggleFullscreen(); }
  });

  $('#set-save').onclick = () => saveSettings();
  $('#set-reset').onclick = loadSettings;
  $('#set-oa-conn').onchange = () => applyConn($('#set-oa-conn').value);
  $('#set-oa-env').onclick = async () => {
    const cid = $('#set-oa-conn').value;
    try {
      const r = await api.importEnv(cid);
      state.settings = r.settings;
      state.connections = r.settings.ai.connections || {};
      applyConn(cid);
      toast(`已从环境变量 ${r.imported.source} 读取 API Key`, 'ok');
    } catch (e) { toast(e.message, 'err'); }
  };
  $('#set-oa-fetch').onclick = async () => {
    const cid = $('#set-oa-conn').value;
    try {
      const r = await api.fetchModels($('#set-oa-url').value.trim(), $('#set-oa-key').value.trim(), cid);
      state.connModels[cid] = r.models;
      $('#set-oa-model-list').innerHTML = r.models.map((m) => `<option value="${esc(m)}"></option>`).join('');
      if (!$('#set-oa-model').value.trim() && r.models.length) $('#set-oa-model').value = r.models[0];
      toast(`该接口共 ${r.models.length} 个可用模型`, 'ok');
    } catch (e) { toast(e.message, 'err'); }
  };
  $('#test-openai').onclick = () => runTest('#test-openai', '#test-openai-res', () => api.testAI('openai'));
  $('#test-am12').onclick = () => runTest('#test-am12', '#test-am12-res', () => api.testAM12());
}

function runSplash() {
  const sp = $('#splash');
  if (!sp) return;
  if (readSession('splash-seen')) { sp.remove(); return; }
  writeSession('splash-seen', '1');
  const msgs = ['正在加载识图引擎…', '正在检查 AM12 环境…', '准备就绪'];
  msgs.forEach((m, i) => setTimeout(() => { const st = $('#splash-status'); if (st) st.textContent = m; }, 300 + i * 800));
  const close = () => { sp.classList.add('out'); setTimeout(() => sp.remove(), 750); };
  sp.onclick = close;
  setTimeout(close, 2700);
}

async function init() {
  runSplash();
  hydrateIcons();
  bind();
  initStage();
  if (readSession('night')) state.night(true);
  setStep(1);
  await refreshStatus();
  try { state.settings = await api.settings(); } catch { /* status shows the error */ }
  loadUploads();
  showLastModel();
  refreshHistoryCount();
}

init();
