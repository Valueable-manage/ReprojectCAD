// Thin wrappers around the local backend API
async function request(method, url, body, isForm = false) {
  const opts = { method, headers: {} };
  if (body !== undefined) {
    if (isForm) opts.body = body;
    else { opts.headers['Content-Type'] = 'application/json'; opts.body = JSON.stringify(body); }
  }
  const res = await fetch(url, opts);
  let data = null;
  try { data = await res.json(); } catch { data = null; }
  if (!res.ok) {
    const msg = (data && (data.detail || data.message)) || `请求失败（${res.status}）`;
    throw new Error(typeof msg === 'string' ? msg : JSON.stringify(msg));
  }
  return data;
}

export const api = {
  status: () => request('GET', '/api/status'),
  settings: () => request('GET', '/api/settings'),
  saveSettings: (s) => request('POST', '/api/settings', s),
  importEnv: (connection_id) => request('POST', '/api/settings/import-env', { connection_id }),
  fetchModels: (base_url, api_key, connection_id) => request('POST', '/api/settings/fetch-models', { base_url, api_key, connection_id }),
  testAI: (provider) => request('POST', '/api/settings/test-ai', { provider }),
  testAM12: () => request('POST', '/api/settings/test-am12', {}),
  samples: () => request('GET', '/api/samples'),
  sampleCategories: () => request('GET', '/api/sample-categories'),
  samplePreview: (name) => request('GET', `/api/samples/${encodeURIComponent(name)}/preview`),
  useSample: (name) => request('POST', `/api/samples/${encodeURIComponent(name)}`),
  uploads: () => request('GET', '/api/uploads'),
  deleteUpload: (fid) => request('DELETE', `/api/uploads/${encodeURIComponent(fid)}`),
  upload: (file) => { const fd = new FormData(); fd.append('file', file); return request('POST', '/api/upload', fd, true); },
  drawing: (fid) => request('GET', `/api/drawings/${encodeURIComponent(fid)}`),
  drawingEvidence: (fid) => request('GET', `/api/drawings/${encodeURIComponent(fid)}/evidence`),
  requirements: (fid) => request('GET', `/api/drawings/${encodeURIComponent(fid)}/requirements`),
  pdfPage: (fid, page) => request('POST', `/api/drawings/${encodeURIComponent(fid)}/pdf-page?page=${encodeURIComponent(page)}`),
  pdfPreview: (fid) => `/api/drawings/${encodeURIComponent(fid)}/pdf-preview`,
  startJob: (fileId, options) => request('POST', '/api/jobs', { file_id: fileId, options }),
  jobs: () => request('GET', '/api/jobs'),
  job: (id) => request('GET', `/api/jobs/${id}`),
  structure: (id) => request('GET', `/api/jobs/${encodeURIComponent(id)}/files/semantics`),
  solution: (id) => request('GET', `/api/jobs/${encodeURIComponent(id)}/files/solution`),
  cadPreview: (id) => request('GET', `/api/jobs/${encodeURIComponent(id)}/files/cad_preview`),
  projection: (id) => request('GET', `/api/jobs/${encodeURIComponent(id)}/files/projections`),
  validation: (id) => request('GET', `/api/jobs/${encodeURIComponent(id)}/files/validation_report`),
  deleteJob: (id) => request('DELETE', `/api/jobs/${id}`),
  settleJob: (id) => request('POST', `/api/jobs/${id}/settle`, {}),
  cancelJob: (id) => request('POST', `/api/jobs/${id}/cancel`, {}),
  reveal: (id) => request('POST', `/api/jobs/${id}/reveal`, {}),
  openAM12: (id, confirmation = {}) => request('POST', `/api/jobs/${id}/open-am12`, confirmation),
  fileUrl: (id, kind) => `/api/jobs/${id}/files/${kind}`,
  deliveryUrl: (id, kind) => `/api/jobs/${id}/delivery/${kind}`,
  events: (id) => new EventSource(`/api/jobs/${id}/events`),
};
