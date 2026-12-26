/* VisionGuard AI v2 — Frontend: 2x2 multi-camera grid, per-camera ROI editor, equipment safety tab. */
(() => {
  'use strict';

  const SLOTS = [1, 2, 3, 4];
  const state = {
    settings: {},
    meta: { violation_meta: {}, zone_type_meta: {}, equipment_category_meta: {}, models: [], samples: { videos: [], images: [] }, camera_slots: [] },
    zones: [],
    violations: [],
    stats: {},
    equipment: [],
    eqSummary: {},
    inspections: [],
    status: { slots: {} },
    audioEnabled: true,
    drawSlot: null,
    draftPoints: [],
    mousePos: null,
    lastSpokenAt: 0,
    audioCtx: null,
    editingEquipmentId: null,
  };

  const $ = (s) => document.querySelector(s);
  const $$ = (s) => [...document.querySelectorAll(s)];

  const SEVERITY_LABELS = { critical: 'Khẩn cấp', high: 'Cao', medium: 'Trung bình', low: 'Thấp' };
  const CATEGORY_LABELS = { worker_ppe: 'PPE/Vùng cấm', height_fall: 'Ngã cao/Dây đai', fire_smoke: 'Cháy/Khói', equipment: 'Thiết bị' };
  const STATUS_META = {
    confirmed: { label: 'VLM xác nhận', cls: 'badge--confirmed' },
    false_positive: { label: 'VLM lọc giả', cls: 'badge--fp' },
    pending_vlm: { label: 'Đang kiểm chứng', cls: 'badge--pending' },
    yolo_only: { label: 'YOLO cảnh báo', cls: 'badge--yolo' },
  };
  const HEALTH_META = {
    valid: { label: 'Còn hạn', cls: 'badge--ok' },
    expiring_soon: { label: 'Sắp hết hạn', cls: 'badge--medium' },
    expired: { label: 'Quá hạn', cls: 'badge--critical' },
  };
  const EQ_STATUS = { active: 'Hoạt động', maintenance: 'Bảo trì', suspended: 'Đình chỉ' };
  const INSPECT_META = {
    pass: { label: 'Đạt', cls: 'badge--ok' },
    warning: { label: 'Cần khắc phục', cls: 'badge--medium' },
    fail: { label: 'Không đạt', cls: 'badge--critical' },
  };

  const ICONS = {
    play: '<svg viewBox="0 0 24 24" width="14" height="14" fill="currentColor"><polygon points="6 4 20 12 6 20 6 4"/></svg>',
    stop: '<svg viewBox="0 0 24 24" width="13" height="13" fill="currentColor"><rect x="5" y="5" width="14" height="14" rx="2"/></svg>',
    radio: '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4.9 19.1C1 15.2 1 8.8 4.9 4.9M7.8 16.2c-2.3-2.3-2.3-6.1 0-8.5M19.1 4.9c3.9 3.9 3.9 10.3 0 14.2M16.2 7.8c2.3 2.3 2.3 6.1 0 8.5"/><circle cx="12" cy="12" r="2"/></svg>',
    camera: '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="3.5"/></svg>',
    upload: '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M17 8l-5-5-5 5M12 3v12"/></svg>',
    roi: '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 22 8.5 18 21 6 21 2 8.5 12 2"/></svg>',
    expand: '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"/></svg>',
    trash: '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/></svg>',
    x: '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M18 6 6 18M6 6l12 12"/></svg>',
  };

  const esc = (str) => String(str ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

  async function api(url, options = {}) {
    const resp = await fetch(url, options);
    const isJson = (resp.headers.get('content-type') || '').includes('application/json');
    const data = isJson ? await resp.json() : await resp.text();
    if (!resp.ok) {
      let detail = data && data.detail;
      if (Array.isArray(detail)) detail = detail.map((d) => d.msg).join('; ');
      throw new Error(detail || (typeof data === 'string' ? data : `HTTP ${resp.status}`));
    }
    return data;
  }
  const jsonOpts = (method, body) => ({ method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });

  function toast(message, variant = '') {
    const node = document.createElement('div');
    node.className = `toast ${variant ? `toast--${variant}` : ''}`;
    node.textContent = message;
    $('#toast-stack').append(node);
    setTimeout(() => node.remove(), 4800);
  }

  const vLabels = (codes) => (codes || []).map((c) => state.meta.violation_meta?.[c]?.label_vi || c);
  const vShort = (codes) => (codes || []).map((c) => state.meta.violation_meta?.[c]?.short_vi || c);
  function fmtTime(iso) {
    if (!iso) return '--';
    const d = new Date(iso);
    return Number.isNaN(d.getTime()) ? iso : `${d.toLocaleTimeString('vi-VN', { hour12: false })} ${d.toLocaleDateString('vi-VN')}`;
  }

  // ---------------- Dialog + ARIA validation (Modern Web Guidance) ----------------
  function initDialogs() {
    if (!('closedBy' in HTMLDialogElement.prototype)) {
      const outside = (e, dlg) => {
        const r = dlg.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      for (const dlg of $$('dialog[closedby="any"]')) {
        let down = false;
        dlg.addEventListener('pointerdown', (e) => { down = outside(e, dlg); });
        dlg.addEventListener('pointerup', (e) => { if (down && outside(e, dlg)) dlg.close(); });
      }
    }
    for (const dlg of $$('dialog')) dlg.addEventListener('close', () => { dlg.returnValue = ''; });
    document.addEventListener('click', (e) => {
      const btn = e.target.closest('[data-close-dialog]');
      if (!btn) return;
      const dlg = document.getElementById(btn.dataset.closeDialog);
      if (dlg?.open) dlg.close();
    });
  }

  function initAriaValidation() {
    const announcer = $('#sr-announcer');
    const native = CSS.supports('selector(:user-invalid)');
    let timer;
    const link = (el, shown) => {
      const id = el.dataset.error;
      if (!id) return;
      const ids = (el.getAttribute('aria-describedby') || '').split(/\s+/).filter((x) => x && x !== id);
      if (shown) ids.push(id);
      if (ids.length) el.setAttribute('aria-describedby', ids.join(' '));
      else el.removeAttribute('aria-describedby');
    };
    const sync = (el, announce = false) => {
      if (!el.matches?.('input, select, textarea')) return;
      const invalid = native ? el.matches(':user-invalid') : el.classList.contains('user-invalid-fallback');
      el.setAttribute('aria-invalid', invalid ? 'true' : 'false');
      link(el, invalid);
      if (invalid && announce && el.dataset.error && announcer) {
        const n = document.getElementById(el.dataset.error);
        clearTimeout(timer);
        announcer.textContent = '';
        timer = setTimeout(() => { announcer.textContent = n?.textContent.trim() || ''; }, 450);
      }
    };
    $$('input, select, textarea').forEach((el) => sync(el));
    document.addEventListener('blur', (e) => {
      if (!native && e.target.checkValidity) e.target.classList.toggle('user-invalid-fallback', !e.target.validity.valid);
      sync(e.target, true);
    }, true);
    document.addEventListener('input', (e) => {
      if (!native && e.target.classList?.contains('user-invalid-fallback')) e.target.classList.toggle('user-invalid-fallback', !e.target.validity.valid);
      if (e.target.hasAttribute?.('aria-invalid')) sync(e.target);
    });
    document.addEventListener('invalid', (e) => {
      if (!native) e.target.classList.add('user-invalid-fallback');
      sync(e.target);
    }, true);
  }

  // ---------------- Audio ----------------
  function siren(sev = 'high') {
    if (!state.audioEnabled || state.settings.ui_sound_enabled === false) return;
    try {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return;
      state.audioCtx ||= new Ctx();
      const ctx = state.audioCtx;
      if (ctx.state === 'suspended') ctx.resume();
      const now = ctx.currentTime;
      const pulses = sev === 'critical' ? 3 : 2;
      for (let i = 0; i < pulses; i++) {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = sev === 'critical' ? 'sawtooth' : 'triangle';
        const t = now + i * 0.22;
        osc.frequency.setValueAtTime(sev === 'critical' ? 920 : 740, t);
        osc.frequency.exponentialRampToValueAtTime(sev === 'critical' ? 1240 : 880, t + 0.14);
        gain.gain.setValueAtTime(0.001, t);
        gain.gain.exponentialRampToValueAtTime(0.14, t + 0.02);
        gain.gain.exponentialRampToValueAtTime(0.001, t + 0.18);
        osc.connect(gain); gain.connect(ctx.destination);
        osc.start(t); osc.stop(t + 0.19);
      }
    } catch { /* autoplay blocked */ }
  }

  function speak(text) {
    if (!text || !state.audioEnabled || state.settings.ui_tts_enabled === false || !('speechSynthesis' in window)) return;
    const now = Date.now();
    if (now - state.lastSpokenAt < 3500) return;
    state.lastSpokenAt = now;
    try {
      speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(text);
      u.lang = 'vi-VN';
      const v = speechSynthesis.getVoices().find((x) => x.lang.toLowerCase().startsWith('vi'));
      if (v) u.voice = v;
      speechSynthesis.speak(u);
    } catch { /* ignore */ }
  }

  // ---------------- 2x2 camera grid ----------------
  function buildGrid() {
    const grid = $('#cam-grid');
    grid.innerHTML = SLOTS.map((sid) => {
      const cfg = state.meta.camera_slots.find((s) => s.slot_id === sid) || {};
      const rtsp = cfg.source_type === 'rtsp' ? cfg.source_value : '';
      return `
      <article class="cam-cell" data-slot="${sid}" aria-label="Camera ${sid}">
        <header class="cam-head">
          <input type="text" class="cam-name input input-sm" data-cam-name="${sid}" value="${esc(cfg.name || `CAM-0${sid}`)}" aria-label="Tên camera ${sid}" maxlength="60">
          <span class="cam-state" data-cam-state="${sid}">CHỜ</span>
          <button type="button" class="btn-icon-bare" data-cam-roi="${sid}" aria-label="Vẽ vùng ROI camera ${sid}" title="Vẽ vùng ROI">${ICONS.roi}</button>
          <button type="button" class="btn-icon-bare" data-cam-focus="${sid}" aria-label="Phóng to camera ${sid}" title="Phóng to / thu nhỏ">${ICONS.expand}</button>
        </header>
        <div class="cam-view">
          <img src="/api/cameras/${sid}/video" alt="Luồng camera ${sid}" data-cam-img="${sid}">
          <canvas class="roi-canvas" data-cam-canvas="${sid}" aria-label="Vẽ vùng ROI camera ${sid}"></canvas>
          <div class="cam-chips" data-cam-chips="${sid}"></div>
        </div>
        <footer class="cam-controls">
          <input type="text" class="input input-sm cam-rtsp" data-cam-rtsp="${sid}" value="${esc(rtsp)}" placeholder="rtsp://user:pass@ip:554/stream" aria-label="Địa chỉ RTSP camera ${sid}">
          <div class="cam-btn-group">
            <button type="button" class="btn btn-secondary btn-xs" data-cam-start-rtsp="${sid}" title="Kết nối luồng RTSP">${ICONS.radio}<span>RTSP</span></button>
            <button type="button" class="btn btn-secondary btn-xs" data-cam-start-sample="${sid}" title="Chạy video mẫu">${ICONS.play}<span>Mẫu</span></button>
            <button type="button" class="btn btn-secondary btn-xs" data-cam-start-webcam="${sid}" aria-label="Mở Webcam" title="Mở Webcam">${ICONS.camera}</button>
            <label class="btn btn-secondary btn-xs file-btn" title="Tải video lên" aria-label="Tải video lên">${ICONS.upload}
              <input type="file" accept="video/*,.mkv" data-cam-upload="${sid}" hidden>
            </label>
            <button type="button" class="btn btn-danger btn-xs" data-cam-stop="${sid}" aria-label="Dừng camera ${sid}" title="Dừng camera" disabled>${ICONS.stop}</button>
          </div>
        </footer>
      </article>`;
    }).join('');
    resizeCanvases();
  }

  function renderTelemetry(t) {
    state.status = t;
    const running = Boolean(t.running);
    const activeCount = t.active_cameras || 0;
    const pill = $('#stream-live-pill');
    pill.textContent = running ? `TRỰC TIẾP • ${activeCount}/4` : 'CHỜ NGUỒN';
    pill.className = `live-badge ${running ? 'live-badge--active' : ''}`;
    $('#btn-stop-all').disabled = !running;

    const navCamBadge = $('#nav-badge-cams');
    if (navCamBadge) {
      navCamBadge.textContent = `${activeCount}/4`;
      navCamBadge.className = `nav-badge ${running ? 'nav-badge--danger' : ''}`;
    }

    const rate = t.compliance_rate ?? 100;
    $('#kpi-compliance').textContent = `${Math.round(rate)}%`;
    $('#kpi-compliance').className = `metric-value ${rate < 80 ? 'metric-value--danger' : 'metric-value--ok'}`;
    $('#kpi-workers').textContent = `${t.total_workers ?? 0} công nhân (${t.violating_workers ?? 0} vi phạm)`;
    const bar = $('#kpi-compliance-bar');
    bar.style.width = `${Math.max(0, Math.min(100, rate))}%`;
    bar.style.backgroundColor = rate < 70 ? 'var(--danger)' : rate < 90 ? 'var(--accent-amber)' : 'var(--ok)';
    $('#kpi-fps').textContent = `${Number(t.fps || 0).toFixed(1)} FPS`;
    $('#kpi-special-live').textContent = `${t.fall_count ?? 0} ngã • ${t.fire_smoke_count ?? 0} cháy/khói`;
    $('#kpi-source').textContent = t.source_label || 'Chưa kết nối nguồn';

    for (const sid of SLOTS) {
      const td = t.slots?.[sid];
      if (!td) continue;
      const st = $(`[data-cam-state="${sid}"]`);
      if (!st) continue;
      st.textContent = td.running ? `LIVE ${td.fps} FPS` : 'CHỜ';
      st.className = `cam-state ${td.running ? 'cam-state--live' : ''}`;
      const stop = $(`[data-cam-stop="${sid}"]`);
      if (stop) stop.disabled = !td.running;
      const chips = $(`[data-cam-chips="${sid}"]`);
      if (chips) {
        const parts = [];
        if (td.running) {
          parts.push(`<span class="chip">CN: ${td.total_workers}</span>`);
          if (td.violating_workers) parts.push(`<span class="chip chip--danger">Vi phạm: ${td.violating_workers}</span>`);
          if (td.substandard_helmet_count) parts.push(`<span class="chip chip--warn">Thiếu tem: ${td.substandard_helmet_count}</span>`);
          if (td.machinery_count) parts.push(`<span class="chip chip--warn">TB: ${td.machinery_count}</span>`);
          if (td.fall_count) parts.push('<span class="chip chip--crit">NGÃ CAO</span>');
          if (td.fire_smoke_count) parts.push('<span class="chip chip--crit">CHÁY/KHÓI</span>');
        }
        chips.innerHTML = parts.join('');
      }
    }
    if (!$('#panel-equipment').hidden) renderEquipmentLive();
  }

  function renderStats() {
    const s = state.stats || {};
    $('#kpi-confirmed').textContent = s.confirmed_violations ?? 0;
    const unack = s.unacknowledged ?? 0;
    $('#kpi-unack').textContent = `${unack} chưa xử lý`;
    const navUnack = $('#nav-badge-unack');
    if (navUnack) {
      navUnack.textContent = String(unack);
      navUnack.hidden = unack <= 0;
    }
    const sev = s.by_severity || {};
    $('#kpi-sev-breakdown').textContent = `Khẩn cấp: ${sev.critical || 0} • Cao: ${sev.high || 0} • TB: ${sev.medium || 0}`;
    const c = s.by_category || {};
    $('#kpi-special').textContent = (c.height_fall || 0) + (c.fire_smoke || 0) + (c.equipment || 0);
    $('#kpi-cat-breakdown').textContent = `PPE: ${c.worker_ppe || 0} • Cao: ${c.height_fall || 0} • Cháy: ${c.fire_smoke || 0} • TB: ${c.equipment || 0}`;
    $('#kpi-fp').textContent = s.false_positives_filtered ?? 0;
    $('#feed-count').textContent = String(state.violations.length);
  }

  // ---------------- Feed + violations table ----------------
  function renderFeed() {
    const list = $('#live-feed-list');
    const items = state.violations.slice(0, 25);
    if (!items.length) {
      list.innerHTML = '<div class="empty-state"><p>Chưa có sự cố nào được ghi nhận.</p><p class="muted">Bấm <strong>Chạy 4 camera demo</strong> để bắt đầu.</p></div>';
      return;
    }
    list.innerHTML = items.map((v) => {
      const st = STATUS_META[v.status] || { label: v.status, cls: '' };
      const mod = v.acknowledged ? 'feed-card--ack' : v.status === 'false_positive' ? 'feed-card--fp' : v.status === 'pending_vlm' ? 'feed-card--pending' : 'feed-card--alert';
      const summary = v.vlm_summary || (v.status === 'pending_vlm' ? 'Đang gửi ảnh cho VLM kiểm chứng...' : 'Nhấp để xem chi tiết.');
      return `
      <article class="feed-card ${mod}" data-violation-id="${v.id}" tabindex="0" role="button" aria-label="Xem sự cố #${v.id}">
        <img class="feed-thumb" src="${esc(v.snapshot_url)}" alt="Bằng chứng #${v.id}" loading="lazy">
        <div class="feed-meta">
          <div class="feed-top">
            <span class="badge badge--${esc(v.severity)}">${SEVERITY_LABELS[v.severity] || v.severity}</span>
            <span class="badge ${st.cls}">${st.label}</span>
          </div>
          <div class="feed-title">#${v.id} • CAM-0${v.camera_slot} • ${esc(vShort(v.violation_types).join(', '))}</div>
          <div class="feed-summary">${esc(summary)}</div>
          <div class="muted" style="font-size:.72rem">${fmtTime(v.timestamp)}${v.acknowledged ? ' • Đã xử lý' : ''}</div>
        </div>
      </article>`;
    }).join('');
  }

  function renderTable() {
    const cat = $('#filter-category').value;
    const stF = $('#filter-status').value;
    const sevF = $('#filter-severity').value;
    const rows = state.violations.filter((v) =>
      (cat === 'all' || v.category === cat) && (stF === 'all' || v.status === stF) && (sevF === 'all' || v.severity === sevF));
    const tbody = $('#violations-tbody');
    if (!rows.length) {
      tbody.innerHTML = '<tr><td colspan="7" class="table-empty">Không có bản ghi phù hợp.</td></tr>';
      return;
    }
    tbody.innerHTML = rows.map((v) => {
      const st = STATUS_META[v.status] || { label: v.status, cls: '' };
      return `
      <tr>
        <th><div>#${v.id}</div><div class="muted" style="font-size:.74rem">${fmtTime(v.timestamp)}</div>
          <div class="muted" style="font-size:.72rem">CAM-0${v.camera_slot} • ${esc(v.camera_name)}</div></th>
        <td>${v.snapshot_url ? `<img class="table-thumb" src="${esc(v.snapshot_url)}" alt="Ảnh sự cố #${v.id}" data-violation-id="${v.id}" loading="lazy">` : '--'}</td>
        <td><div><strong>${esc(vLabels(v.violation_types).join(', '))}</strong></div>
          <div class="muted" style="font-size:.76rem">${esc(CATEGORY_LABELS[v.category] || v.category)} • ID #${v.track_id ?? '-'} • YOLO ${Math.round((v.yolo_confidence || 0) * 100)}%${v.equipment_code ? ` • TB ${esc(v.equipment_code)}` : ''}${v.roi_name ? ` • ${esc(v.roi_name)}` : ''}</div></td>
        <td><span class="badge badge--${esc(v.severity)}">${SEVERITY_LABELS[v.severity] || v.severity}</span></td>
        <td><span class="badge ${st.cls}">${st.label}</span>${v.acknowledged ? '<div><span class="badge badge--ok" style="margin-top:4px">Đã xử lý</span></div>' : ''}</td>
        <td style="max-width:340px"><div>${esc(v.vlm_summary || 'Chưa có nhận định VLM')}</div>
          ${v.vlm_recommendation ? `<div class="muted" style="font-size:.76rem;margin-top:2px">Khuyến nghị: ${esc(v.vlm_recommendation)}</div>` : ''}</td>
        <td><div style="display:flex;gap:4px;flex-wrap:wrap">
          <button type="button" class="btn btn-secondary btn-sm" data-violation-id="${v.id}">Chi tiết</button>
          ${!v.acknowledged && v.status !== 'false_positive' ? `<button type="button" class="btn btn-ghost btn-sm" data-ack-id="${v.id}">Xử lý</button>` : ''}
        </div></td>
      </tr>`;
    }).join('');
  }

  function upsertViolation(v) {
    const i = state.violations.findIndex((x) => x.id === v.id);
    if (i >= 0) state.violations[i] = v; else state.violations.unshift(v);
    renderFeed(); renderTable(); refreshStats();
  }

  async function refreshStats() {
    try { state.stats = await api('/api/stats'); renderStats(); } catch { /* ignore */ }
  }

  // ---------------- WebSocket ----------------
  function connectWs() {
    const ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/live`);
    ws.onopen = () => { const b = $('#badge-ws'); b.innerHTML = '<span class="dot"></span><span class="health-text truncate">WS Trực tuyến</span>'; b.className = 'health-row health-row--ok'; };
    ws.onclose = () => { const b = $('#badge-ws'); b.innerHTML = '<span class="dot"></span><span class="health-text truncate">WS Mất kết nối</span>'; b.className = 'health-row health-row--offline'; setTimeout(connectWs, 2500); };
    ws.onmessage = (ev) => {
      let msg;
      try { msg = JSON.parse(ev.data); } catch { return; }
      if (msg.type === 'telemetry') renderTelemetry(msg.data);
      else if (msg.type === 'violation_pending') upsertViolation(msg.data);
      else if (msg.type === 'violation_updated') {
        upsertViolation(msg.data);
        if (msg.data.status === 'false_positive') toast(`VLM đã lọc báo động giả #${msg.data.id}.`, 'ok');
      } else if (msg.type === 'alert_confirmed') { upsertViolation(msg.data); liveAlert(msg.data); }
      else if (msg.type === 'zones_updated') { state.zones = msg.data || []; renderZones(); drawRoi(); }
      else if (msg.type === 'equipment_updated') { state.equipment = msg.data || []; loadEquipment(); }
      else if (msg.type === 'equipment_inspection_created') loadEquipment();
    };
  }

  function liveAlert(v) {
    const crit = v.severity === 'critical';
    toast(`CAM-0${v.camera_slot}: ${vLabels(v.violation_types).join(', ')}`, 'danger');
    siren(v.severity);
    speak(v.voice_alert || `Cảnh báo an toàn! ${vLabels(v.violation_types).join(', ')}.`);
    const cell = $(`.cam-cell[data-slot="${v.camera_slot}"]`);
    if (cell) {
      cell.classList.add(crit ? 'cam-cell--crit' : 'cam-cell--alert');
      setTimeout(() => cell.classList.remove('cam-cell--crit', 'cam-cell--alert'), 6000);
    }
  }

  // ---------------- ROI editor (per camera) ----------------
  function resizeCanvases() {
    for (const c of $$('canvas.roi-canvas')) {
      const r = c.getBoundingClientRect();
      if (r.width && r.height) { c.width = Math.round(r.width); c.height = Math.round(r.height); }
    }
    drawRoi();
  }

  function drawPoly(ctx, pts, w, h, color, dashed, fill) {
    if (!pts.length) return;
    ctx.save();
    ctx.beginPath();
    pts.forEach(([x, y], i) => (i ? ctx.lineTo(x * w, y * h) : ctx.moveTo(x * w, y * h)));
    if (fill) { ctx.closePath(); ctx.fillStyle = `${color}33`; ctx.fill(); }
    ctx.strokeStyle = color; ctx.lineWidth = 2.5;
    if (dashed) ctx.setLineDash([6, 4]);
    ctx.stroke();
    ctx.restore();
  }

  function drawRoi() {
    for (const c of $$('canvas.roi-canvas')) {
      const sid = Number(c.dataset.camCanvas);
      const ctx = c.getContext('2d');
      ctx.clearRect(0, 0, c.width, c.height);
      if (state.drawSlot !== sid) continue;
      for (const z of state.zones) if (z.enabled && z.camera_slot === sid) drawPoly(ctx, z.points, c.width, c.height, z.color || '#ef4444', true, false);
      const color = $('#roi-color-input').value || '#ef4444';
      const pts = [...state.draftPoints];
      if (state.mousePos && pts.length) pts.push(state.mousePos);
      drawPoly(ctx, pts, c.width, c.height, color, false, state.draftPoints.length >= 3);
      state.draftPoints.forEach(([x, y], i) => {
        ctx.beginPath(); ctx.arc(x * c.width, y * c.height, 5, 0, Math.PI * 2);
        ctx.fillStyle = '#fff'; ctx.fill(); ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.stroke();
        ctx.fillStyle = '#fff'; ctx.font = 'bold 12px Segoe UI'; ctx.fillText(String(i + 1), x * c.width + 8, y * c.height - 6);
      });
    }
  }

  function setDrawing(slot) {
    state.drawSlot = slot;
    state.draftPoints = [];
    state.mousePos = null;
    $$('canvas.roi-canvas').forEach((c) => c.classList.toggle('is-drawing', Number(c.dataset.camCanvas) === slot));
    $('#roi-draw-controls').hidden = !slot;
    const hint = $('#roi-draw-hint');
    hint.hidden = !slot;
    if (slot) {
      hint.textContent = `Camera ${slot}: nhấp lên khung hình để đặt đỉnh (tối thiểu 3 điểm), rồi bấm Lưu vùng.`;
      $('#roi-name-input').value = `Vùng ${state.zones.filter((z) => z.camera_slot === slot).length + 1} (CAM-0${slot})`;
    }
    drawRoi();
  }

  function renderZones() {
    const wrap = $('#zones-list');
    if (!state.zones.length) {
      wrap.innerHTML = '<span class="muted">Chưa có vùng ROI. Bấm nút đa giác trên thanh tiêu đề camera để khoanh vùng cấm / giàn giáo.</span>';
      return;
    }
    wrap.innerHTML = state.zones.map((z) => {
      const tl = state.meta.zone_type_meta?.[z.zone_type]?.label_vi || z.zone_type;
      return `<div class="zone-chip"><span class="zone-dot" style="background:${esc(z.color)}"></span>
        <label style="display:flex;align-items:center;gap:6px;cursor:pointer">
          <input type="checkbox" data-toggle-zone="${z.id}" ${z.enabled ? 'checked' : ''}>
          <strong>${esc(z.name)}</strong><span class="muted">CAM-0${z.camera_slot} • ${esc(tl)}</span></label>
        <button type="button" data-delete-zone="${z.id}" aria-label="Xóa vùng ${esc(z.name)}">${ICONS.x}</button></div>`;
    }).join('');
  }

  // ---------------- Equipment tab ----------------
  async function loadEquipment() {
    try {
      const d = await api('/api/equipment');
      state.equipment = d.equipment || [];
      state.eqSummary = d.summary || {};
      state.inspections = d.inspections || [];
      renderEquipment();
    } catch (e) { toast(`Lỗi tải thiết bị: ${e.message}`, 'danger'); }
  }

  function renderEquipmentLive() { renderEquipment(); }

  function renderEquipment() {
    const s = state.eqSummary;
    $('#eq-kpi-total').textContent = s.total_equipment ?? 0;
    $('#eq-kpi-valid').textContent = `${s.active_valid ?? 0} hợp lệ`;
    $('#eq-kpi-expiring').textContent = s.expiring_soon ?? 0;
    const expired = s.expired ?? 0;
    $('#eq-kpi-expired').textContent = expired;
    const navExp = $('#nav-badge-expired');
    if (navExp) {
      navExp.textContent = String(expired);
      navExp.hidden = expired <= 0;
    }
    $('#eq-kpi-maint').textContent = `${s.maintenance_or_suspended ?? 0} bảo trì/đình chỉ`;
    $('#eq-kpi-viol').textContent = s.equipment_violations ?? 0;
    $('#eq-kpi-insp').textContent = `${s.total_inspections ?? 0} phiếu kiểm tra`;

    const cats = state.meta.equipment_category_meta || {};
    const tbody = $('#equipment-tbody');
    if (!state.equipment.length) tbody.innerHTML = '<tr><td colspan="7" class="table-empty">Chưa có thiết bị nào.</td></tr>';
    else {
      tbody.innerHTML = state.equipment.map((e) => {
        const h = HEALTH_META[e.inspection_health] || { label: e.inspection_health, cls: '' };
        const days = e.days_until_expiry < 0 ? `quá ${-e.days_until_expiry} ngày` : `còn ${e.days_until_expiry} ngày`;
        const c = cats[e.category] || {};
        return `<tr>
          <th><div>${esc(e.code)}</div><div class="muted" style="font-size:.76rem">${esc(e.name)}</div><div class="muted" style="font-size:.72rem">${esc(e.serial_or_plate)}</div></th>
          <td>${esc(c.label_vi || e.category)}</td>
          <td>CAM-0${e.camera_slot}${state.status.slots?.[e.camera_slot]?.machinery_count ? ' <span class="badge badge--high">đang hoạt động</span>' : ''}</td>
          <td><div>${esc(e.operator_name || '--')}</div><div class="muted" style="font-size:.72rem">${esc(e.operator_cert)}</div></td>
          <td><div>${esc(e.next_inspection_date)}</div><div class="muted" style="font-size:.72rem">${days}</div></td>
          <td><span class="badge ${h.cls}">${h.label}</span> <span class="badge badge--low">${EQ_STATUS[e.status] || e.status}</span>
            ${e.notes ? `<div class="muted" style="font-size:.72rem;margin-top:2px">${esc(e.notes)}</div>` : ''}</td>
          <td><div style="display:flex;gap:4px;flex-wrap:wrap">
            <button type="button" class="btn btn-secondary btn-sm" data-edit-equipment="${e.id}">Sửa</button>
            <button type="button" class="btn btn-ghost btn-sm btn-icon" data-delete-equipment="${e.id}" aria-label="Xóa ${esc(e.code)}" title="Xóa">${ICONS.trash}</button></div></td></tr>`;
      }).join('');
    }

    const sel = $('#eq-inspect-target');
    const prev = sel.value;
    sel.innerHTML = '<option value="">Chẩn đoán chung (không gắn thiết bị)</option>' +
      state.equipment.map((e) => `<option value="${e.id}">${esc(e.code)} — ${esc(e.name)}</option>`).join('');
    sel.value = prev;

    const list = $('#inspection-list');
    if (!state.inspections.length) list.innerHTML = '<div class="empty-state"><p>Chưa có phiếu kiểm tra nào.</p><p class="muted">Tải ảnh thiết bị / giàn giáo để YOLO + VLM đánh giá kỹ thuật.</p></div>';
    else {
      list.innerHTML = state.inspections.map((i) => {
        const m = INSPECT_META[i.result_status] || { label: i.result_status, cls: '' };
        return `<article class="feed-card insp-card" data-inspection-id="${i.id}" tabindex="0" role="button" aria-label="Xem phiếu #${i.id}">
          ${i.snapshot_url ? `<img class="feed-thumb" src="${esc(i.snapshot_url)}" alt="Ảnh kiểm tra #${i.id}" loading="lazy">` : ''}
          <div class="feed-meta"><div class="feed-top"><span class="badge ${m.cls}">${m.label}</span><span class="muted" style="font-size:.72rem">${fmtTime(i.timestamp)}</span></div>
            <div class="feed-title">${esc(i.equipment_code)} — ${esc(i.equipment_name)}</div>
            <div class="feed-summary">${esc(i.summary_vi)}</div></div></article>`;
      }).join('');
    }
  }

  function openInspection(id) {
    const i = state.inspections.find((x) => x.id === id);
    if (!i) return;
    const m = INSPECT_META[i.result_status] || { label: i.result_status, cls: '' };
    $('#inspection-dialog-title').textContent = `Phiếu #${i.id} — ${i.equipment_code}`;
    $('#inspection-dialog-content').innerHTML = `
      ${i.snapshot_url ? `<img class="incident-img" src="${esc(i.snapshot_url)}" alt="Ảnh kiểm tra thiết bị">` : ''}
      <div class="incident-grid">
        <div class="incident-box"><h4>Kết luận</h4><span class="badge ${m.cls}">${m.label}</span>
          <div style="margin-top:4px">${esc(i.equipment_name)}</div><div class="muted">${esc(i.vlm_provider)} ${esc(i.vlm_model)} • ${fmtTime(i.timestamp)}</div></div>
        <div class="incident-box"><h4>YOLO phát hiện</h4><div>${esc((i.yolo_findings || []).join(', ') || 'Không có')}</div></div>
        <div class="incident-box" style="grid-column:1/-1"><h4>Nhận định kỹ thuật</h4><div>${esc(i.summary_vi)}</div></div>
        <div class="incident-box"><h4>Lỗi / nguy cơ</h4>${(i.defects || []).length ? `<ul>${i.defects.map((d) => `<li>${esc(d)}</li>`).join('')}</ul>` : '<div>Không ghi nhận.</div>'}</div>
        <div class="incident-box"><h4>Khuyến nghị &amp; quy chuẩn</h4><div>${esc(i.recommendation_vi)}</div><div class="muted" style="margin-top:4px">${esc(i.regulation_ref)}</div></div>
      </div>
      <div style="text-align:right"><button type="button" class="btn btn-primary" data-close-dialog="inspection-dialog">Đóng</button></div>`;
    $('#inspection-dialog').showModal();
  }

  function openEquipmentDialog(id) {
    state.editingEquipmentId = id || null;
    const e = id ? state.equipment.find((x) => x.id === id) : null;
    $('#equipment-dialog-title').textContent = e ? `Sửa thiết bị ${e.code}` : 'Thêm thiết bị';
    const cats = state.meta.equipment_category_meta || {};
    $('#eq-category').innerHTML = Object.entries(cats).map(([k, v]) => `<option value="${k}">${esc(v.label_vi)}</option>`).join('');
    const today = new Date().toISOString().slice(0, 10);
    const set = (sel, v) => { $(sel).value = v ?? ''; };
    set('#eq-code', e?.code); set('#eq-name', e?.name); set('#eq-category', e?.category || 'excavator');
    set('#eq-slot', e?.camera_slot || 1); set('#eq-serial', e?.serial_or_plate); set('#eq-radius', e?.safety_radius_m ?? 5);
    set('#eq-operator', e?.operator_name); set('#eq-cert', e?.operator_cert);
    set('#eq-last', e?.last_inspection_date || today); set('#eq-next', e?.next_inspection_date || '');
    set('#eq-status', e?.status || 'active'); set('#eq-notes', e?.notes);
    $('#equipment-dialog').showModal();
  }

  async function saveEquipment(ev) {
    ev.preventDefault();
    const form = ev.target;
    if (!form.checkValidity()) { form.reportValidity(); return; }
    const body = {
      code: $('#eq-code').value.trim(), name: $('#eq-name').value.trim(), category: $('#eq-category').value,
      camera_slot: Number($('#eq-slot').value), serial_or_plate: $('#eq-serial').value.trim(),
      operator_name: $('#eq-operator').value.trim(), operator_cert: $('#eq-cert').value.trim(),
      last_inspection_date: $('#eq-last').value, next_inspection_date: $('#eq-next').value,
      safety_radius_m: Number($('#eq-radius').value) || 5, status: $('#eq-status').value, notes: $('#eq-notes').value.trim(),
    };
    try {
      if (state.editingEquipmentId) await api(`/api/equipment/${state.editingEquipmentId}`, jsonOpts('PUT', body));
      else await api('/api/equipment', jsonOpts('POST', body));
      $('#equipment-dialog').close();
      toast('Đã lưu thiết bị.', 'ok');
      loadEquipment();
    } catch (e) { toast(`Lỗi lưu thiết bị: ${e.message}`, 'danger'); }
  }

  async function runInspection(fetcher, label) {
    toast(`Đang kiểm tra ${label} bằng YOLO + VLM...`);
    try {
      const rec = await fetcher();
      toast('Đã tạo phiếu kiểm tra thiết bị.', 'ok');
      await loadEquipment();
      openInspection(rec.id);
    } catch (e) { toast(`Lỗi kiểm tra thiết bị: ${e.message}`, 'danger'); }
  }

  // ---------------- Incident + report modals ----------------
  async function openIncident(id) {
    try {
      const v = await api(`/api/violations/${id}`);
      const st = STATUS_META[v.status] || { label: v.status, cls: '' };
      $('#incident-dialog-title').textContent = `Sự cố #${v.id} — ${vLabels(v.violation_types).join(', ')}`;
      $('#incident-dialog-content').innerHTML = `
        ${v.snapshot_url ? `<img class="incident-img" src="${esc(v.snapshot_url)}" alt="Ảnh bằng chứng #${v.id}">` : ''}
        <div class="incident-grid">
          <div class="incident-box"><h4>YOLO</h4>
            <div><strong>Camera:</strong> CAM-0${v.camera_slot} — ${esc(v.camera_name)}</div>
            <div><strong>Thời gian:</strong> ${fmtTime(v.timestamp)}</div>
            <div><strong>Nhóm:</strong> ${esc(CATEGORY_LABELS[v.category] || v.category)}</div>
            <div><strong>ID:</strong> #${v.track_id ?? '-'} (${Math.round((v.yolo_confidence || 0) * 100)}%)</div>
            ${v.equipment_code ? `<div><strong>Thiết bị:</strong> ${esc(v.equipment_code)}</div>` : ''}
            ${v.roi_name ? `<div><strong>ROI:</strong> ${esc(v.roi_name)}</div>` : ''}</div>
          <div class="incident-box"><h4>Kết luận VLM</h4>
            <div style="margin-bottom:4px"><span class="badge badge--${esc(v.severity)}">${SEVERITY_LABELS[v.severity] || v.severity}</span> <span class="badge ${st.cls}">${st.label}</span></div>
            <div><strong>Model:</strong> ${esc(v.vlm_provider || '--')} ${esc(v.vlm_model || '')}</div>
            <div><strong>Đã gửi:</strong> ${(v.alert_channels || []).length ? esc(v.alert_channels.join(', ')) : 'Web UI'}</div></div>
          <div class="incident-box" style="grid-column:1/-1"><h4>Phân tích tình huống</h4><div>${esc(v.vlm_summary || 'Chưa có phân tích VLM.')}</div></div>
          <div class="incident-box"><h4>Khuyến nghị</h4><div>${esc(v.vlm_recommendation || 'Nhắc nhở và khắc phục tại hiện trường.')}</div></div>
          <div class="incident-box"><h4>Quy chuẩn</h4><div>${esc(v.vlm_regulation || 'QCVN 18:2021/BXD')}</div></div>
        </div>
        <div style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px">
          <div style="display:flex;gap:6px;flex-wrap:wrap">
            <button type="button" class="btn btn-secondary btn-sm" id="btn-modal-reverify">Phân tích lại VLM</button>
            <button type="button" class="btn btn-ghost btn-sm" id="btn-modal-speak">Đọc cảnh báo</button></div>
          <div style="display:flex;gap:6px;align-items:center">
            ${!v.acknowledged ? '<button type="button" class="btn btn-primary btn-sm" id="btn-modal-ack">Xác nhận đã xử lý</button>' : '<span class="badge badge--ok">Đã xử lý</span>'}
            <button type="button" class="btn btn-ghost btn-sm" data-close-dialog="incident-dialog">Đóng</button></div></div>`;
      $('#btn-modal-reverify').onclick = async (e) => {
        e.target.disabled = true; e.target.textContent = 'Đang gọi VLM...';
        try { upsertViolation(await api(`/api/violations/${id}/reverify`, { method: 'POST' })); openIncident(id); toast('Đã phân tích lại.', 'ok'); }
        catch (err) { toast(`Lỗi VLM: ${err.message}`, 'danger'); e.target.disabled = false; e.target.textContent = 'Phân tích lại VLM'; }
      };
      $('#btn-modal-speak').onclick = () => { state.lastSpokenAt = 0; speak(v.voice_alert || v.vlm_summary); };
      const ack = $('#btn-modal-ack');
      if (ack) ack.onclick = async () => { upsertViolation(await api(`/api/violations/${id}/ack`, jsonOpts('POST', { note: 'Đã nhắc nhở tại hiện trường' }))); openIncident(id); };
      const dlg = $('#incident-dialog');
      if (!dlg.open) dlg.showModal();
    } catch (e) { toast(`Không tải được sự cố: ${e.message}`, 'danger'); }
  }

  async function openReport() {
    const dlg = $('#report-dialog');
    $('#report-meta').textContent = 'Đang gọi LLM tổng hợp...';
    $('#report-output').textContent = '⏳ Vui lòng chờ...';
    if (!dlg.open) dlg.showModal();
    try {
      const r = await api('/api/reports/llm-summary', { method: 'POST' });
      if (!r.ok) { $('#report-meta').textContent = 'Không thể tạo báo cáo'; $('#report-output').textContent = `Lỗi: ${r.error || 'không xác định'}`; return; }
      $('#report-meta').textContent = `${r.provider.toUpperCase()} (${r.model}) • ${new Date().toLocaleString('vi-VN')}`;
      $('#report-output').textContent = r.report_markdown;
    } catch (e) { $('#report-output').textContent = `Lỗi LLM: ${e.message}`; }
  }

  // ---------------- Settings ----------------
  function modelOptions(sel, current, optionalEmptyLabel = '') {
    const opts = [];
    if (optionalEmptyLabel) opts.push(`<option value="">${esc(optionalEmptyLabel)}</option>`);
    for (const m of (state.meta.models || [])) {
      opts.push(`<option value="${esc(m.name)}">${esc(m.name)} (${m.size_mb} MB)</option>`);
    }
    sel.innerHTML = opts.join('');
    sel.value = current || '';
  }

  function fillSettings(s, ollama) {
    modelOptions($('#set-yolo-model'), s.yolo_model);
    modelOptions($('#set-aux-fall-model'), s.aux_fall_harness_model);
    modelOptions($('#set-aux-fire-model'), s.aux_fire_smoke_model);
    modelOptions($('#set-aux-helmet-sticker-model'), s.aux_helmet_sticker_enabled ? s.aux_helmet_sticker_model : '', 'Tự động (CV + VLM tích hợp)');
    if (ollama?.models?.length) $('#ollama-models-datalist').innerHTML = ollama.models.map((m) => `<option value="${esc(m.name)}">${esc(m.name)} (${m.size_gb} GB)</option>`).join('');
    const v = (id, val) => { $(id).value = val ?? ''; };
    const c = (id, val) => { $(id).checked = Boolean(val); };
    v('#set-site-name', s.site_name); v('#set-conf', s.conf_threshold); v('#set-fire-conf', s.fire_conf_threshold);
    v('#set-hyst-win', s.hysteresis_window); v('#set-hyst-hits', s.hysteresis_min_hits);
    v('#set-cooldown', s.alert_cooldown_sec); v('#set-mach-buf', s.machinery_buffer_ratio);
    c('#set-chk-hardhat', s.check_no_hardhat); c('#set-chk-helmet-stickers', s.check_helmet_stickers);
    v('#set-helmet-min-stickers', s.helmet_min_stickers ?? 2);
    v('#set-helmet-min-px', s.helmet_sticker_min_px ?? 36);
    v('#set-helmet-sensitivity', s.helmet_sticker_sensitivity ?? 0.50);
    v('#set-helmet-required-labels', s.helmet_required_labels || 'Tem huấn luyện ATLĐ, Tem phản quang, Tem kiểm định CR');
    c('#set-chk-vest', s.check_no_vest); c('#set-chk-mask', s.check_no_mask);
    c('#set-chk-harness', s.check_no_harness); c('#set-chk-fall', s.check_fall_detected); c('#set-chk-fire', s.check_fire_smoke);
    c('#set-chk-roi', s.check_roi_intrusion); c('#set-chk-machinery', s.check_machinery_proximity);
    c('#set-chk-eq-unsafe', s.check_equipment_unsafe_op); c('#set-chk-eq-barricade', s.check_equipment_barricade);
    c('#set-vlm-enabled', s.vlm_enabled); c('#set-vlm-filter-fp', s.vlm_filter_false_positives);
    v('#set-vlm-provider', s.vlm_provider); v('#set-vlm-timeout', s.vlm_timeout_sec);
    v('#set-ollama-url', s.ollama_base_url); v('#set-ollama-model', s.ollama_model); c('#set-ollama-think', s.ollama_think);
    v('#set-openai-url', s.openai_base_url); v('#set-openai-model', s.openai_model); v('#set-openai-key', s.openai_api_key);
    v('#set-gemini-model', s.gemini_model); v('#set-gemini-key', s.gemini_api_key);
    c('#set-ui-sound', s.ui_sound_enabled); c('#set-ui-tts', s.ui_tts_enabled);
    c('#set-tg-enabled', s.telegram_enabled); v('#set-tg-token', s.telegram_bot_token); v('#set-tg-chat', s.telegram_chat_id);
    c('#set-wh-enabled', s.webhook_enabled); v('#set-wh-url', s.webhook_url); v('#set-wh-secret', s.webhook_secret);
    c('#set-email-enabled', s.email_enabled); v('#set-smtp-host', s.smtp_host); v('#set-smtp-port', s.smtp_port);
    v('#set-smtp-user', s.smtp_user); v('#set-smtp-pass', s.smtp_password); v('#set-email-to', s.email_to);
    toggleProviders();
  }

  function toggleProviders() {
    const a = $('#set-vlm-provider').value;
    $$('[data-provider-box]').forEach((b) => { b.hidden = b.dataset.providerBox !== a; });
  }

  function collectSettings() {
    const n = (id) => Number($(id).value);
    const t = (id) => $(id).value.trim();
    const k = (id) => $(id).checked;
    return {
      site_name: t('#set-site-name'), yolo_model: t('#set-yolo-model'),
      aux_fall_harness_model: t('#set-aux-fall-model'), aux_fire_smoke_model: t('#set-aux-fire-model'),
      aux_helmet_sticker_enabled: Boolean(t('#set-aux-helmet-sticker-model')),
      aux_helmet_sticker_model: t('#set-aux-helmet-sticker-model'),
      conf_threshold: n('#set-conf'), fire_conf_threshold: n('#set-fire-conf'),
      hysteresis_window: Math.round(n('#set-hyst-win')), hysteresis_min_hits: Math.round(n('#set-hyst-hits')),
      alert_cooldown_sec: Math.round(n('#set-cooldown')), machinery_buffer_ratio: n('#set-mach-buf'),
      check_no_hardhat: k('#set-chk-hardhat'), check_helmet_stickers: k('#set-chk-helmet-stickers'),
      helmet_min_stickers: Math.round(n('#set-helmet-min-stickers') || 2),
      helmet_sticker_min_px: Math.round(n('#set-helmet-min-px') || 36),
      helmet_sticker_sensitivity: n('#set-helmet-sensitivity') || 0.50,
      helmet_required_labels: t('#set-helmet-required-labels'),
      check_no_vest: k('#set-chk-vest'), check_no_mask: k('#set-chk-mask'),
      check_no_harness: k('#set-chk-harness'), check_fall_detected: k('#set-chk-fall'), check_fire_smoke: k('#set-chk-fire'),
      check_roi_intrusion: k('#set-chk-roi'), check_machinery_proximity: k('#set-chk-machinery'),
      check_equipment_unsafe_op: k('#set-chk-eq-unsafe'), check_equipment_barricade: k('#set-chk-eq-barricade'),
      vlm_enabled: k('#set-vlm-enabled'), vlm_filter_false_positives: k('#set-vlm-filter-fp'),
      vlm_provider: t('#set-vlm-provider'), vlm_timeout_sec: Math.round(n('#set-vlm-timeout')),
      ollama_base_url: t('#set-ollama-url'), ollama_model: t('#set-ollama-model'), ollama_think: k('#set-ollama-think'),
      openai_base_url: t('#set-openai-url'), openai_model: t('#set-openai-model'), openai_api_key: t('#set-openai-key'),
      gemini_model: t('#set-gemini-model'), gemini_api_key: t('#set-gemini-key'),
      ui_sound_enabled: k('#set-ui-sound'), ui_tts_enabled: k('#set-ui-tts'),
      telegram_enabled: k('#set-tg-enabled'), telegram_bot_token: t('#set-tg-token'), telegram_chat_id: t('#set-tg-chat'),
      webhook_enabled: k('#set-wh-enabled'), webhook_url: t('#set-wh-url'), webhook_secret: t('#set-wh-secret'),
      email_enabled: k('#set-email-enabled'), smtp_host: t('#set-smtp-host'), smtp_port: Math.round(n('#set-smtp-port') || 587),
      smtp_user: t('#set-smtp-user'), smtp_password: t('#set-smtp-pass'), email_to: t('#set-email-to'),
    };
  }

  function renderHealth(h) {
    const setHealth = (el, text, level) => {
      if (!el) return;
      el.innerHTML = `<span class="dot"></span><span class="health-text truncate">${esc(text)}</span>`;
      el.className = `health-row ${level ? `health-row--${level}` : ''}`;
      el.title = text;
    };
    const cuda = (h.device || '').startsWith('cuda');
    setHealth($('#badge-gpu'), cuda ? `GPU: ${(h.gpu_name || 'CUDA').replace('NVIDIA ', '').slice(0, 24)}` : 'Thiết bị: CPU', cuda ? 'ok' : 'warn');
    const extra = [h.aux_fall_harness_model && 'Ngã/Đai', h.aux_fire_smoke_model && 'Cháy/Khói', h.aux_helmet_sticker_model && 'Tem mũ'].filter(Boolean).join(' + ');
    setHealth($('#badge-model'), `YOLO: ${h.active_model || '--'}${extra ? ` + ${extra}` : ''}`, 'ok');
    const p = state.settings.vlm_provider || 'ollama';
    if (!state.settings.vlm_enabled) { setHealth($('#badge-vlm'), 'VLM: Tắt', ''); }
    else if (p === 'ollama') {
      const ok = Boolean(h.ollama?.online);
      setHealth($('#badge-vlm'), ok ? `VLM: ${state.settings.ollama_model}` : 'VLM: Ollama ngoại tuyến', ok ? 'ok' : 'offline');
    } else { setHealth($('#badge-vlm'), `VLM: ${p.toUpperCase()}`, 'ok'); }
    if (state.settings.site_name) $('#site-subtitle').textContent = state.settings.site_name;
  }

  // ---------------- Camera actions ----------------
  async function startSlot(sid, body) {
    const name = $(`[data-cam-name="${sid}"]`)?.value.trim() || undefined;
    try {
      await api(`/api/cameras/${sid}/start`, jsonOpts('POST', { slot_id: sid, camera_name: name, loop_video: true, ...body }));
      toast(`CAM-0${sid} đã khởi chạy.`, 'ok');
    } catch (e) { toast(`CAM-0${sid}: ${e.message}`, 'danger'); }
  }

  async function analyzeImageResult(res, label) {
    const inspectedHelmets = (res.helmet_sticker_details || []).filter((h) => h.inspectable);
    const helmetPart = res.substandard_helmet_count
      ? ` • ${res.substandard_helmet_count} mũ thiếu tem`
      : inspectedHelmets.length
        ? ` • ${inspectedHelmets.length} mũ đủ tem`
        : '';
    $('#image-result-text').textContent = `Ảnh ${label}: ${res.total_workers} công nhân • ${res.violating_workers} vi phạm${helmetPart} • Tuân thủ ${res.compliance_rate}% • ${res.machinery_count} thiết bị • ${res.fire_smoke_count} cháy/khói • ${res.fall_count} ngã`;
    $('#image-result-bar').hidden = false;
    if (res.violations?.length) { res.violations.forEach(upsertViolation); toast(`Phát hiện ${res.violations.length} sự cố trên ảnh.`, 'danger'); }
    else toast(`Ảnh ${label}: không phát hiện vi phạm.`, 'ok');
  }

  function bindEvents() {
    window.addEventListener('resize', resizeCanvases);

    // Sidebar collapse (desktop) & slide-over drawer (mobile)
    const shell = $('#app-shell');
    const sidebar = $('#sidebar');
    const backdrop = $('#sidebar-backdrop');
    const isMobile = () => window.matchMedia('(max-width: 960px)').matches;
    const closeMobileSidebar = () => {
      sidebar.classList.remove('is-mobile-open');
      backdrop.hidden = true;
    };
    if (localStorage.getItem('safesite_sidebar_collapsed') === '1') {
      shell.classList.add('is-collapsed');
    }
    $('#btn-toggle-sidebar').addEventListener('click', () => {
      if (isMobile()) {
        const open = !sidebar.classList.contains('is-mobile-open');
        sidebar.classList.toggle('is-mobile-open', open);
        backdrop.hidden = !open;
      } else {
        const collapsed = shell.classList.toggle('is-collapsed');
        localStorage.setItem('safesite_sidebar_collapsed', collapsed ? '1' : '0');
        setTimeout(resizeCanvases, 210);
      }
    });
    $('#btn-close-sidebar').addEventListener('click', closeMobileSidebar);
    backdrop.addEventListener('click', closeMobileSidebar);

    $('#btn-theme-toggle').addEventListener('click', () => {
      const r = document.documentElement;
      r.dataset.theme = r.dataset.theme === 'light' ? 'dark' : 'light';
      localStorage.setItem('safesite_theme', r.dataset.theme);
    });
    const th = localStorage.getItem('safesite_theme');
    if (th === 'light' || th === 'dark') document.documentElement.dataset.theme = th;

    $('#btn-toggle-audio').addEventListener('click', (e) => {
      state.audioEnabled = !state.audioEnabled;
      e.currentTarget.setAttribute('aria-pressed', String(state.audioEnabled));
      const lbl = $('#audio-btn-label');
      if (lbl) lbl.textContent = state.audioEnabled ? 'Loa: Bật' : 'Loa: Tắt';
    });
    $('#btn-test-voice').addEventListener('click', () => { state.lastSpokenAt = 0; siren('high'); speak('Cảnh báo an toàn! Hệ thống VisionGuard AI đang hoạt động bình thường.'); });

    // main navigation tabs
    const tabs = $$('.main-tab');
    const selectTab = (btn, focus = false) => {
      tabs.forEach((t) => {
        const on = t === btn;
        t.setAttribute('aria-selected', String(on));
        const panel = document.getElementById(t.dataset.mainTab);
        if (panel) panel.hidden = !on;
      });
      if (btn.dataset.pageTitle) $('#active-page-title').textContent = btn.dataset.pageTitle;
      if (focus) btn.focus();
      closeMobileSidebar();
      if (btn.dataset.mainTab === 'panel-equipment') loadEquipment();
      else if (btn.dataset.mainTab === 'panel-monitor') setTimeout(resizeCanvases, 40);
    };
    tabs.forEach((t, i) => {
      t.addEventListener('click', () => selectTab(t));
      t.addEventListener('keydown', (e) => {
        if (e.key === 'ArrowDown' || e.key === 'ArrowUp' || e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
          e.preventDefault();
          const next = e.key === 'ArrowDown' || e.key === 'ArrowRight';
          selectTab(tabs[(i + (next ? 1 : tabs.length - 1)) % tabs.length], true);
        }
      });
    });
    $('#btn-jump-history')?.addEventListener('click', () => {
      const histBtn = $('#tab-history');
      if (histBtn) selectTab(histBtn);
    });

    $('#btn-start-grid').addEventListener('click', async () => {
      try { await api('/api/cameras/start-grid-demo', { method: 'POST' }); toast('Đã chạy lưới 4 camera demo.', 'ok'); $('#image-result-bar').hidden = true; }
      catch (e) { toast(`Lỗi: ${e.message}`, 'danger'); }
    });
    $('#btn-stop-all').addEventListener('click', async () => { await api('/api/cameras/stop-all', { method: 'POST' }); toast('Đã dừng tất cả camera.'); });

    const grid = $('#cam-grid');
    grid.addEventListener('click', async (e) => {
      const q = (a) => e.target.closest(`[${a}]`)?.getAttribute(a);
      let sid;
      if ((sid = q('data-cam-start-sample'))) return startSlot(Number(sid), { source_type: 'sample', source_value: state.meta.samples.videos[(Number(sid) - 1) % Math.max(1, state.meta.samples.videos.length)]?.name || '' });
      if ((sid = q('data-cam-start-rtsp'))) {
        const url = $(`[data-cam-rtsp="${sid}"]`).value.trim();
        if (!url) { toast('Nhập địa chỉ RTSP / HTTP stream.', 'danger'); $(`[data-cam-rtsp="${sid}"]`).focus(); return; }
        return startSlot(Number(sid), { source_type: 'rtsp', source_value: url });
      }
      if ((sid = q('data-cam-start-webcam'))) return startSlot(Number(sid), { source_type: 'webcam', source_value: '0' });
      if ((sid = q('data-cam-stop'))) { await api(`/api/cameras/${sid}/stop`, { method: 'POST' }); return; }
      if ((sid = q('data-cam-roi'))) { sid = Number(sid); return setDrawing(state.drawSlot === sid ? null : sid); }
      if ((sid = q('data-cam-focus'))) {
        const on = grid.dataset.focus !== sid;
        if (on) grid.dataset.focus = sid; else delete grid.dataset.focus;
        $$('.cam-cell').forEach((c) => c.classList.toggle('is-focus', on && c.dataset.slot === sid));
        setTimeout(resizeCanvases, 60);
      }
    });
    grid.addEventListener('change', async (e) => {
      const up = e.target.closest('[data-cam-upload]');
      if (up && up.files?.[0]) {
        const sid = up.dataset.camUpload;
        const fd = new FormData(); fd.append('file', up.files[0]);
        const name = $(`[data-cam-name="${sid}"]`).value.trim();
        toast(`Đang tải video lên CAM-0${sid}...`);
        try { await api(`/api/cameras/${sid}/upload-video${name ? `?camera_name=${encodeURIComponent(name)}` : ''}`, { method: 'POST', body: fd }); toast(`CAM-0${sid} đang phân tích video.`, 'ok'); }
        catch (err) { toast(`Lỗi tải video: ${err.message}`, 'danger'); }
        up.value = '';
        return;
      }
      const nm = e.target.closest('[data-cam-name]');
      if (nm && nm.value.trim()) {
        try { await api(`/api/cameras/${nm.dataset.camName}`, jsonOpts('PUT', { name: nm.value.trim() })); } catch (err) { toast(err.message, 'danger'); }
      }
    });
    grid.addEventListener('click', (e) => {
      const cv = e.target.closest('canvas.roi-canvas');
      if (!cv || state.drawSlot !== Number(cv.dataset.camCanvas)) return;
      const r = cv.getBoundingClientRect();
      state.draftPoints.push([+Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)).toFixed(4), +Math.min(1, Math.max(0, (e.clientY - r.top) / r.height)).toFixed(4)]);
      drawRoi();
    });
    grid.addEventListener('mousemove', (e) => {
      const cv = e.target.closest('canvas.roi-canvas');
      if (!cv || state.drawSlot !== Number(cv.dataset.camCanvas) || !state.draftPoints.length) return;
      const r = cv.getBoundingClientRect();
      state.mousePos = [Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), Math.min(1, Math.max(0, (e.clientY - r.top) / r.height))];
      drawRoi();
    });

    $('#btn-roi-cancel').addEventListener('click', () => setDrawing(null));
    $('#btn-roi-undo').addEventListener('click', () => { state.draftPoints.pop(); drawRoi(); });
    $('#roi-color-input').addEventListener('input', drawRoi);
    $('#roi-type-select').addEventListener('change', () => {
      const def = state.meta.zone_type_meta?.[$('#roi-type-select').value]?.default_color;
      if (def) { $('#roi-color-input').value = def; drawRoi(); }
    });
    $('#btn-roi-save').addEventListener('click', async () => {
      if (state.draftPoints.length < 3) { toast('Cần ít nhất 3 điểm cho vùng ROI.', 'danger'); return; }
      try {
        await api('/api/zones', jsonOpts('POST', {
          camera_slot: state.drawSlot, name: $('#roi-name-input').value.trim() || 'Vùng ROI',
          zone_type: $('#roi-type-select').value, points: state.draftPoints, color: $('#roi-color-input').value, enabled: true,
        }));
        toast('Đã lưu vùng ROI.', 'ok');
        setDrawing(null);
      } catch (e) { toast(`Lỗi lưu ROI: ${e.message}`, 'danger'); }
    });
    $('#zones-list').addEventListener('change', async (e) => {
      const c = e.target.closest('[data-toggle-zone]');
      if (c) await api(`/api/zones/${c.dataset.toggleZone}`, jsonOpts('PUT', { enabled: c.checked }));
    });
    $('#zones-list').addEventListener('click', async (e) => {
      const b = e.target.closest('[data-delete-zone]');
      if (b) { await api(`/api/zones/${b.dataset.deleteZone}`, { method: 'DELETE' }); toast('Đã xóa vùng ROI.'); }
    });

    // image analysis
    $('#input-analyze-image').addEventListener('change', async (e) => {
      const f = e.target.files?.[0]; if (!f) return;
      const fd = new FormData(); fd.append('file', f);
      toast(`Đang chạy YOLO + VLM trên ảnh ${f.name}...`);
      try { await analyzeImageResult(await api('/api/analyze/image?run_vlm=true', { method: 'POST', body: fd }), f.name); }
      catch (err) { toast(`Lỗi phân tích ảnh: ${err.message}`, 'danger'); }
      e.target.value = '';
    });
    let imgIdx = 0;
    $('#btn-sample-img-1').addEventListener('click', async () => {
      const imgs = state.meta.samples?.images || [];
      if (!imgs.length) { toast('Không có ảnh mẫu.', 'danger'); return; }
      const ch = imgs[imgIdx++ % imgs.length];
      toast(`Phân tích ảnh mẫu ${ch.name}...`);
      try { await analyzeImageResult(await api(`/api/analyze/sample-image?name=${encodeURIComponent(ch.name)}&run_vlm=true`, { method: 'POST' }), ch.name); }
      catch (err) { toast(`Lỗi: ${err.message}`, 'danger'); }
    });
    $('#btn-close-image-result').addEventListener('click', () => { $('#image-result-bar').hidden = true; });

    // feed/table clicks
    document.addEventListener('click', async (e) => {
      const ack = e.target.closest('[data-ack-id]');
      if (ack) {
        e.stopPropagation();
        upsertViolation(await api(`/api/violations/${ack.dataset.ackId}/ack`, jsonOpts('POST', { note: 'Đã xử lý' })));
        toast(`Đã xử lý #${ack.dataset.ackId}.`, 'ok'); return;
      }
      const insp = e.target.closest('[data-inspection-id]');
      if (insp) { openInspection(Number(insp.dataset.inspectionId)); return; }
      const open = e.target.closest('[data-violation-id]');
      if (open) openIncident(Number(open.dataset.violationId));
    });
    document.addEventListener('keydown', (e) => {
      if ((e.key === 'Enter' || e.key === ' ') && e.target.matches?.('.feed-card')) { e.preventDefault(); e.target.click(); }
    });
    ['#filter-category', '#filter-status', '#filter-severity'].forEach((s) => $(s).addEventListener('change', renderTable));
    $('#btn-clear-history').addEventListener('click', async () => {
      if (!confirm('Xóa toàn bộ nhật ký vi phạm?')) return;
      await api('/api/violations', { method: 'DELETE' });
      state.violations = []; renderFeed(); renderTable(); refreshStats();
    });

    // equipment
    $('#btn-add-equipment').addEventListener('click', () => openEquipmentDialog(null));
    $('#equipment-form').addEventListener('submit', saveEquipment);
    $('#equipment-tbody').addEventListener('click', async (e) => {
      const ed = e.target.closest('[data-edit-equipment]');
      if (ed) { openEquipmentDialog(Number(ed.dataset.editEquipment)); return; }
      const del = e.target.closest('[data-delete-equipment]');
      if (del && confirm('Xóa thiết bị này khỏi sổ đăng ký?')) { await api(`/api/equipment/${del.dataset.deleteEquipment}`, { method: 'DELETE' }); loadEquipment(); }
    });
    $('#input-inspect-equipment').addEventListener('change', async (e) => {
      const f = e.target.files?.[0]; if (!f) return;
      const fd = new FormData(); fd.append('file', f);
      const id = $('#eq-inspect-target').value; if (id) fd.append('equipment_id', id);
      await runInspection(() => api('/api/equipment/inspect-image', { method: 'POST', body: fd }), f.name);
      e.target.value = '';
    });
    $('#btn-inspect-sample').addEventListener('click', () => {
      const id = $('#eq-inspect-target').value;
      const imgs = state.meta.samples?.images || [];
      const name = imgs[0]?.name || 'construction_workers_1.jpg';
      runInspection(() => api(`/api/equipment/inspect-sample?name=${encodeURIComponent(name)}${id ? `&equipment_id=${id}` : ''}`, { method: 'POST' }), name);
    });

    // settings
    $('#btn-open-settings').addEventListener('click', async () => {
      const [s, h] = await Promise.all([api('/api/settings'), api('/api/health')]);
      state.settings = s; fillSettings(s, h.ollama); $('#settings-dialog').showModal();
    });
    $$('.tab-btn').forEach((b) => b.addEventListener('click', () => {
      $$('.tab-btn').forEach((x) => { x.classList.toggle('is-active', x === b); x.setAttribute('aria-selected', String(x === b)); });
      $$('.tab-panel').forEach((p) => p.classList.toggle('is-active', p.id === b.dataset.tab));
    }));
    $('#set-vlm-provider').addEventListener('change', toggleProviders);
    $('#settings-form').addEventListener('submit', async (e) => {
      e.preventDefault();
      if (!e.target.checkValidity()) { e.target.reportValidity(); return; }
      try {
        state.settings = await api('/api/settings', jsonOpts('PUT', collectSettings()));
        renderHealth(await api('/api/health'));
        $('#settings-dialog').close();
        toast('Đã lưu cấu hình.', 'ok');
      } catch (err) { toast(`Lỗi lưu cấu hình: ${err.message}`, 'danger'); }
    });
    $$('.btn-test-channel').forEach((b) => b.addEventListener('click', async () => {
      await api('/api/settings', jsonOpts('PUT', collectSettings()));
      const box = $('#alert-test-result'); box.hidden = false; box.textContent = `⏳ Đang gửi thử tới ${b.dataset.channel}...`;
      try {
        const r = await api('/api/alerts/test', jsonOpts('POST', { channel: b.dataset.channel }));
        box.textContent = r.ok ? `✅ ${r.message}` : `❌ Thất bại: ${r.error}`;
      } catch (err) { box.textContent = `❌ ${err.message}`; }
    }));

    $('#btn-llm-report').addEventListener('click', openReport);
    $('#btn-regen-report').addEventListener('click', openReport);
    $('#btn-copy-report').addEventListener('click', async () => {
      try { await navigator.clipboard.writeText($('#report-output').textContent); toast('Đã sao chép.', 'ok'); } catch { toast('Không thể sao chép.', 'danger'); }
    });
  }

  async function boot() {
    initDialogs();
    try {
      const [meta, settings, health, zones, vio, eq] = await Promise.all([
        api('/api/meta'), api('/api/settings'), api('/api/health'), api('/api/zones'), api('/api/violations?limit=60'), api('/api/equipment'),
      ]);
      state.meta = meta; state.settings = settings; state.zones = zones.zones || [];
      state.violations = vio.violations || []; state.stats = vio.stats || {};
      state.equipment = eq.equipment || []; state.eqSummary = eq.summary || {}; state.inspections = eq.inspections || [];
      buildGrid();
      bindEvents();
      initAriaValidation();
      renderHealth(health); renderTelemetry(health.stream || {});
      renderStats(); renderZones(); renderFeed(); renderTable(); renderEquipment();
      fillSettings(settings, health.ollama);
    } catch (e) { toast(`Lỗi khởi tạo: ${e.message}`, 'danger'); }
    connectWs();
  }
  boot();
})();
