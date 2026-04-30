/* ============================================================
   Voice Biometric System — Frontend
   ============================================================ */

'use strict';

/* ── Audio Recorder ─────────────────────────────────────────────────────────*/
class AudioRecorder {
  constructor(canvasId) {
    this._canvas   = document.getElementById(canvasId);
    this._ctx2d    = this._canvas ? this._canvas.getContext('2d') : null;
    this._audioCtx = null;
    this._source   = null;
    this._proc     = null;
    this._analyser = null;
    this._stream   = null;
    this._chunks   = [];
    this._nativeSR = 44100;
    this._animId   = null;
    this.isRecording = false;
  }

  async start() {
    this._stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
    this._audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    this._nativeSR = this._audioCtx.sampleRate;
    this._source   = this._audioCtx.createMediaStreamSource(this._stream);
    this._analyser = this._audioCtx.createAnalyser();
    this._analyser.fftSize = 1024;
    this._proc = this._audioCtx.createScriptProcessor(4096, 1, 1);
    this._chunks = [];
    this.isRecording = true;
    this._proc.onaudioprocess = (e) => {
      if (this.isRecording)
        this._chunks.push(Float32Array.from(e.inputBuffer.getChannelData(0)));
    };
    this._source.connect(this._analyser);
    this._source.connect(this._proc);
    this._proc.connect(this._audioCtx.destination);
    this._drawWaveform();
  }

  stop() {
    this.isRecording = false;
    cancelAnimationFrame(this._animId);
    try { this._source.disconnect(); } catch (_) {}
    try { this._proc.disconnect(); }   catch (_) {}
    if (this._stream) this._stream.getTracks().forEach(t => t.stop());
    this._clearCanvas();
    const total = this._chunks.reduce((s, c) => s + c.length, 0);
    const pcm   = new Float32Array(total);
    let off = 0;
    for (const c of this._chunks) { pcm.set(c, off); off += c.length; }
    const TARGET_SR = 16000;
    const resampled = (this._nativeSR === TARGET_SR) ? pcm : this._resample(pcm, this._nativeSR, TARGET_SR);
    return this._encodeWAV(resampled, TARGET_SR);
  }

  _resample(samples, fromSR, toSR) {
    const ratio  = toSR / fromSR;
    const newLen = Math.round(samples.length * ratio);
    const out    = new Float32Array(newLen);
    for (let i = 0; i < newLen; i++) {
      const pos  = i / ratio;
      const idx  = Math.floor(pos);
      const frac = pos - idx;
      out[i] = (idx + 1 < samples.length)
        ? samples[idx] * (1 - frac) + samples[idx + 1] * frac
        : samples[idx];
    }
    return out;
  }

  _encodeWAV(samples, sr) {
    const n   = samples.length;
    const buf = new ArrayBuffer(44 + n * 2);
    const v   = new DataView(buf);
    const ws  = (off, s) => { for (let i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i)); };
    ws(0, 'RIFF'); v.setUint32(4, 36 + n * 2, true);
    ws(8, 'WAVE'); ws(12, 'fmt ');
    v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
    v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true);
    v.setUint16(32, 2, true);  v.setUint16(34, 16, true);
    ws(36, 'data'); v.setUint32(40, n * 2, true);
    for (let i = 0; i < n; i++) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
    }
    return new Blob([buf], { type: 'audio/wav' });
  }

  _clearCanvas() {
    if (this._ctx2d && this._canvas)
      this._ctx2d.clearRect(0, 0, this._canvas.width, this._canvas.height);
  }

  _drawWaveform() {
    if (!this._ctx2d || !this._analyser || !this._canvas) return;
    const analyser = this._analyser;
    const canvas   = this._canvas;
    const ctx      = this._ctx2d;
    const timeBuf  = new Uint8Array(analyser.frequencyBinCount);
    const draw = () => {
      if (!this.isRecording) return;
      this._animId = requestAnimationFrame(draw);
      const W = canvas.width  = canvas.offsetWidth;
      const H = canvas.height = canvas.offsetHeight;
      analyser.getByteTimeDomainData(timeBuf);
      ctx.fillStyle = 'rgba(0,5,15,0.25)';
      ctx.fillRect(0, 0, W, H);
      ctx.lineWidth   = 1.8;
      ctx.strokeStyle = '#00e5ff';
      ctx.shadowBlur  = 10;
      ctx.shadowColor = 'rgba(0,229,255,0.6)';
      ctx.beginPath();
      const sliceW = W / timeBuf.length;
      let x = 0;
      for (let i = 0; i < timeBuf.length; i++) {
        const y = ((timeBuf[i] / 128) * H) / 2;
        i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
        x += sliceW;
      }
      ctx.lineTo(W, H / 2);
      ctx.stroke();
      ctx.shadowBlur = 0;
    };
    draw();
  }
}


/* ── API helpers ─────────────────────────────────────────────────────────── */
const API = {
  async status() {
    const r = await fetch('/api/status');
    return r.json();
  },
  async speakers() {
    const r = await fetch('/api/speakers');
    return r.ok ? r.json() : { speakers: [] };
  },
  async enroll(name, blobs, overwrite = false) {
    const fd = new FormData();
    fd.append('speaker_name', name);
    blobs.forEach((blob, i) => fd.append('audio', blob, `voice_${i}.wav`));
    fd.append('overwrite', overwrite ? 'true' : 'false');
    const r = await fetch('/api/enroll', { method: 'POST', body: fd });
    return [r.ok, await r.json()];
  },
  async verify(claimedName, blob) {
    const fd = new FormData();
    fd.append('claimed_speaker', claimedName);
    fd.append('audio', blob, 'voice.wav');
    const r = await fetch('/api/verify', { method: 'POST', body: fd });
    return [r.ok, await r.json()];
  },
  async identify(blob) {
    const fd = new FormData();
    fd.append('audio', blob, 'voice.wav');
    fd.append('top_k', '5');
    const r = await fetch('/api/identify', { method: 'POST', body: fd });
    return [r.ok, await r.json()];
  },
  async deleteSpeaker(name) {
    const r = await fetch(`/api/speakers/${encodeURIComponent(name)}`, { method: 'DELETE' });
    return [r.ok, await r.json()];
  },
  async setThreshold(val) {
    const fd = new FormData();
    fd.append('threshold', String(val));
    const r = await fetch('/api/threshold', { method: 'POST', body: fd });
    return r.json();
  },
  async reloadModel(modelName) {
    const fd = new FormData();
    fd.append('model_name', modelName);
    const r = await fetch('/api/reload', { method: 'POST', body: fd });
    return [r.ok, await r.json()];
  },
  async auditLog(limit = 100) {
    const r = await fetch(`/api/audit-log?limit=${limit}`);
    return r.ok ? r.json() : { entries: [] };
  },
  async importSpeakers(file, overwrite = false) {
    const fd = new FormData();
    fd.append('file', file, file.name);
    fd.append('overwrite', overwrite ? 'true' : 'false');
    const r = await fetch('/api/speakers/import', { method: 'POST', body: fd });
    return [r.ok, await r.json()];
  },
};


/* ── Toast notifications ─────────────────────────────────────────────────── */
function toast(message, type = 'info') {
  const icons = { success: '⊕', error: '⊗', info: '⬡' };
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  el.innerHTML = `<span class="toast-icon">${icons[type] || '⬡'}</span><span>${message}</span>`;
  document.getElementById('toastContainer').prepend(el);
  setTimeout(() => {
    el.classList.add('fadeout');
    setTimeout(() => el.remove(), 260);
  }, 3200);
}


/* ── Speaker list rendering ──────────────────────────────────────────────── */
function renderSpeakers(speakers) {
  const list  = document.getElementById('speakerList');
  const count = document.getElementById('speakerCount');
  const sel   = document.getElementById('verifySpeaker');

  count.textContent = speakers.length;
  const prev = sel.value;
  sel.innerHTML = '<option value="">— SELECT ENROLLED SUBJECT —</option>';

  if (!speakers.length) {
    list.innerHTML = `
      <div class="empty-state">
        <div class="empty-icon">◉</div>
        <div>NO RECORDS FOUND</div>
        <div class="empty-hint">// enroll a subject to begin</div>
      </div>`;
    return;
  }

  list.innerHTML = speakers.map(name => `
    <div class="speaker-item">
      <div class="speaker-avatar">${name.trim()[0].toUpperCase()}</div>
      <span class="speaker-name-text" title="${name}">${name}</span>
      <button class="delete-btn" data-name="${name}" title="Remove speaker">✕</button>
    </div>
  `).join('');

  list.querySelectorAll('.delete-btn').forEach(btn => {
    btn.addEventListener('click', () => deleteSpeaker(btn.dataset.name));
  });

  speakers.forEach(name => sel.appendChild(new Option(name, name)));
  if (prev && speakers.includes(prev)) sel.value = prev;
}

async function deleteSpeaker(name) {
  if (!confirm(`REVOKE CLEARANCE\n\nRemove subject "${name}" from the biometric registry?`)) return;
  const [ok, data] = await API.deleteSpeaker(name);
  if (ok) {
    toast(`"${name}" removed`, 'success');
    renderSpeakers(data.speakers || []);
  } else {
    toast(data.detail || 'Failed to remove speaker', 'error');
  }
}


/* ── Tab switching ───────────────────────────────────────────────────────── */
document.querySelectorAll('.tab-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add('active');
    if (btn.dataset.tab === 'audit') loadAuditLog();
  });
});


/* ── Input mode toggle (mic / file) ─────────────────────────────────────── */
function setupModeToggle(micBtnId, fileBtnId, micPanelId, filePanelId, onModeChange) {
  const micBtn    = document.getElementById(micBtnId);
  const fileBtn   = document.getElementById(fileBtnId);
  const micPanel  = document.getElementById(micPanelId);
  const filePanel = document.getElementById(filePanelId);
  let currentMode = 'mic';

  micBtn.addEventListener('click', () => {
    if (currentMode === 'mic') return;
    currentMode = 'mic';
    micBtn.classList.add('active');
    fileBtn.classList.remove('active');
    micPanel.style.display = '';
    filePanel.style.display = 'none';
    onModeChange('mic');
  });

  fileBtn.addEventListener('click', () => {
    if (currentMode === 'file') return;
    currentMode = 'file';
    fileBtn.classList.add('active');
    micBtn.classList.remove('active');
    micPanel.style.display = 'none';
    filePanel.style.display = '';
    onModeChange('file');
  });

  return { getMode: () => currentMode };
}


/* ── Generic recorder setup ──────────────────────────────────────────────── */
function setupRecorder({ canvasId, btnId, timerId, previewId, audioId, onReady }) {
  const recorder  = new AudioRecorder(canvasId);
  const btn       = document.getElementById(btnId);
  const timerEl   = document.getElementById(timerId);
  const previewEl = document.getElementById(previewId);
  const audioEl   = document.getElementById(audioId);
  let blob     = null;
  let interval = null;
  let secs     = 0;

  btn.addEventListener('click', async () => {
    if (!recorder.isRecording) {
      try { await recorder.start(); }
      catch { toast('MIC ACCESS DENIED — allow microphone permission and retry.', 'error'); return; }
      blob = null;
      onReady(null);
      previewEl.style.display = 'none';
      btn.classList.add('recording');
      btn.querySelector('.record-label').textContent = 'STOP CAPTURE';
      timerEl.classList.add('active');
      secs = 0;
      timerEl.textContent = '00:00';
      interval = setInterval(() => {
        secs++;
        const m = String(Math.floor(secs / 60)).padStart(2, '0');
        const s = String(secs % 60).padStart(2, '0');
        timerEl.textContent = `${m}:${s}`;
      }, 1000);
    } else {
      clearInterval(interval);
      blob = recorder.stop();
      btn.classList.remove('recording');
      btn.querySelector('.record-label').textContent = 'RECORD VOICE SAMPLE';
      timerEl.classList.remove('active');
      if (blob) {
        audioEl.src = URL.createObjectURL(blob);
        previewEl.style.display = 'flex';
        onReady(blob);
      }
    }
  });

  return { getBlob: () => blob };
}


/* ── Result renderers ────────────────────────────────────────────────────── */
function scoreClass(score, threshold) {
  if (score >= threshold)        return 'high';
  if (score >= threshold * 0.75) return 'mid';
  return 'low';
}

function renderEnrollResult(el, name, nSamples) {
  el.style.display = 'block';
  el.className = 'result-panel result-accept';
  el.innerHTML = `
    <div class="result-verdict">⊕ CLEARANCE GRANTED</div>
    <div class="result-sub">// SUBJECT <strong>${name}</strong> registered with <strong>${nSamples}</strong> voice sample(s).</div>
  `;
}

function renderVerifyResult(el, data) {
  const { accepted, score, threshold, claimed_speaker, znorm_active } = data;
  const pct     = Math.round(score * 100);
  const cls     = scoreClass(score, threshold);
  const verdict = accepted ? '⊕ ACCESS GRANTED' : '⊗ ACCESS DENIED';
  const mode    = znorm_active ? '// MODE: Z-NORM COHORT' : '// MODE: COSINE DIRECT';

  el.style.display = 'block';
  el.className = `result-panel ${accepted ? 'result-accept' : 'result-reject'}`;
  el.innerHTML = `
    <div class="result-verdict">${verdict}</div>
    <div class="result-sub">// CLAIMED IDENTITY: <strong>${claimed_speaker}</strong></div>
    <div class="score-bar-wrap">
      <div class="score-bar-labels">
        <span>// BIOMETRIC MATCH SCORE</span>
        <span class="score-val">${score.toFixed(4)}</span>
      </div>
      <div class="score-track">
        <div class="score-fill ${cls}" style="width:${pct}%"></div>
      </div>
    </div>
    <div class="score-meta">${mode} &nbsp;·&nbsp; THRESHOLD: ${threshold.toFixed(2)} &nbsp;·&nbsp; MATCH: ${pct}%</div>
  `;
}

function renderIdentifyResult(el, data, threshold) {
  const { identified, score, top_k, znorm_active } = data;
  const mode = znorm_active ? '// MODE: Z-NORM COHORT' : '// MODE: COSINE DIRECT';

  const topKHtml = top_k.map((item, i) => {
    const pct   = Math.round(item.score * 100);
    const cls   = scoreClass(item.score, threshold);
    const match = item.name === identified ? 'match' : '';
    return `
      <div class="topk-item ${match}">
        <span class="topk-rank">#${i + 1}</span>
        <span class="topk-name">${item.name}</span>
        <div class="topk-bar-wrap">
          <div class="score-track">
            <div class="score-fill ${cls}" style="width:${pct}%"></div>
          </div>
        </div>
        <span class="topk-score">${item.score.toFixed(4)}</span>
      </div>`;
  }).join('');

  el.style.display = 'block';

  if (identified) {
    el.className = 'result-panel result-accept';
    el.innerHTML = `
      <div class="result-verdict">◎ SUBJECT IDENTIFIED: ${identified}</div>
      <div class="result-sub">// BEST MATCH SCORE: <strong>${score.toFixed(4)}</strong> &nbsp;≥&nbsp; THRESHOLD ${threshold.toFixed(2)}</div>
      <div class="score-meta">${mode}</div>
      <div class="topk-list">${topKHtml}</div>
    `;
  } else {
    el.className = 'result-panel result-unknown';
    el.innerHTML = `
      <div class="result-verdict">◉ UNKNOWN SUBJECT</div>
      <div class="result-sub">// BEST SCORE <strong>${score.toFixed(4)}</strong> BELOW THRESHOLD ${threshold.toFixed(2)} — NO MATCH</div>
      <div class="score-meta">${mode}</div>
      <div class="topk-list">${topKHtml}</div>
    `;
  }
}


/* ── Audit log ───────────────────────────────────────────────────────────── */
async function loadAuditLog() {
  const body  = document.getElementById('auditBody');
  const count = document.getElementById('auditCount');
  const data  = await API.auditLog(100);
  const entries = data.entries || [];

  count.textContent = `${entries.length} ENTRIES`;

  if (!entries.length) {
    body.innerHTML = `<tr><td colspan="7" class="audit-empty">// No log entries yet</td></tr>`;
    return;
  }

  body.innerHTML = [...entries].reverse().map(e => {
    const accepted = e.accepted === 'True';
    const decCls   = e.accepted === '' ? '' : (accepted ? 'audit-accept' : 'audit-reject');
    const decLabel = e.accepted === '' ? '—' : (accepted ? '✓ ACCEPT' : '✗ REJECT');
    const modLabel = e.znorm_active === 'True' ? 'Z-NORM' : 'COSINE';
    return `
      <tr>
        <td class="audit-ts">${e.timestamp}</td>
        <td class="audit-op">${(e.operation || '').toUpperCase()}</td>
        <td>${e.speaker || '—'}</td>
        <td class="audit-score">${e.score || '—'}</td>
        <td class="${decCls}">${decLabel}</td>
        <td class="audit-mode">${modLabel}</td>
        <td class="audit-model">${e.model || '—'}</td>
      </tr>`;
  }).join('');
}


/* ── Initialization ──────────────────────────────────────────────────────── */
async function init() {
  let currentThreshold = 0.82;

  const statusDot  = document.getElementById('statusDot');
  const statusText = document.getElementById('statusText');
  const modelBadge = document.getElementById('modelBadge');
  const noBanner   = document.getElementById('noModelBanner');
  const modelSel   = document.getElementById('modelSelect');

  // ── Load status ──────────────────────────────────────────────────────────
  try {
    const st = await API.status();
    currentThreshold = st.threshold || 0.82;

    if (st.ready) {
      statusDot.className   = 'status-dot ready';
      statusText.textContent = 'ONLINE';
      modelBadge.textContent = st.model ? st.model.toUpperCase() : '—';
    } else {
      statusDot.className   = 'status-dot error';
      statusText.textContent = 'NO MODEL';
      noBanner.style.display = 'block';
      document.querySelectorAll('.record-btn, .primary-btn').forEach(b => b.disabled = true);
    }

    // Populate model selector
    const available = st.models_available || [];
    modelSel.innerHTML = available.length
      ? available.map(m => `<option value="${m}" ${m === st.model ? 'selected' : ''}>${m.toUpperCase()}</option>`).join('')
      : '<option value="">No checkpoints found</option>';

    const spk = await API.speakers();
    renderSpeakers(spk.speakers || []);

  } catch {
    statusDot.className   = 'status-dot error';
    statusText.textContent = 'OFFLINE';
    toast('SERVER UNREACHABLE — is app.py running?', 'error');
  }

  // ── Model selector ────────────────────────────────────────────────────────
  modelSel.addEventListener('change', async () => {
    const name = modelSel.value;
    if (!name) return;
    toast(`Loading model: ${name.toUpperCase()} …`, 'info');
    const [ok, data] = await API.reloadModel(name);
    if (ok) {
      modelBadge.textContent = name.toUpperCase();
      toast(`Model switched to ${name.toUpperCase()}`, 'success');
    } else {
      toast(data.detail || 'Model reload failed', 'error');
    }
  });

  // ── Threshold slider ──────────────────────────────────────────────────────
  const slider    = document.getElementById('thresholdSlider');
  const sliderVal = document.getElementById('thresholdValue');
  slider.value = currentThreshold.toFixed(2);
  sliderVal.textContent = currentThreshold.toFixed(2);

  slider.addEventListener('input', () => {
    sliderVal.textContent = parseFloat(slider.value).toFixed(2);
  });
  slider.addEventListener('change', async () => {
    currentThreshold = parseFloat(slider.value);
    await API.setThreshold(currentThreshold);
    toast(`THRESHOLD → ${currentThreshold.toFixed(2)}`, 'info');
  });

  // ── Export ────────────────────────────────────────────────────────────────
  // Export is a plain <a href> so no JS needed — browser triggers download directly

  // ── Import ────────────────────────────────────────────────────────────────
  document.getElementById('importFile').addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const merge = confirm(
      `IMPORT SPEAKER DATABASE\n\nFile: ${file.name}\n\n` +
      `Click OK to MERGE (keep existing + import)\nClick Cancel to OVERWRITE (replace all)`
    );
    const [ok, data] = await API.importSpeakers(file, !merge);
    if (ok) {
      toast(`Imported ${data.imported} speaker(s). Total: ${data.total}`, 'success');
      renderSpeakers(data.speakers || []);
    } else {
      toast(data.detail || 'Import failed', 'error');
    }
    e.target.value = '';   // reset file input
  });

  // ── Audit log refresh button ──────────────────────────────────────────────
  document.getElementById('refreshAuditBtn').addEventListener('click', loadAuditLog);


  /* ════════════════════════════════════════════════════════════════
     ENROLL TAB
  ════════════════════════════════════════════════════════════════ */
  const enrollNameEl   = document.getElementById('enrollName');
  const enrollSubmit   = document.getElementById('enrollSubmitBtn');
  const enrollResult   = document.getElementById('enrollResult');
  const sampleChips    = document.getElementById('sampleChips');
  const sampleCount    = document.getElementById('sampleCount');
  const sampleChipList = document.getElementById('sampleChipList');
  const addSampleBtn   = document.getElementById('enrollAddSampleBtn');
  const MAX_SAMPLES    = 5;

  let enrollBlobs = [];   // accumulated blobs

  function updateEnrollUI() {
    const n = enrollBlobs.length;
    sampleCount.textContent = n;
    sampleChips.style.display = n > 0 ? '' : 'none';

    sampleChipList.innerHTML = enrollBlobs.map((_, i) => `
      <div class="chip">
        <span>Sample ${i + 1}</span>
        <button class="chip-del" data-idx="${i}">✕</button>
      </div>`).join('');

    sampleChipList.querySelectorAll('.chip-del').forEach(btn => {
      btn.addEventListener('click', () => {
        enrollBlobs.splice(parseInt(btn.dataset.idx), 1);
        updateEnrollUI();
        checkEnrollReady();
      });
    });

    addSampleBtn.style.display = 'none';
    checkEnrollReady();
  }

  function checkEnrollReady() {
    enrollSubmit.disabled = enrollBlobs.length === 0 || !enrollNameEl.value.trim();
  }

  // Mode toggle for enroll
  const { getMode: getEnrollMode } = setupModeToggle(
    'enrollMicMode', 'enrollFileMode',
    'enrollMicPanel', 'enrollFilePanel',
    (mode) => {
      enrollBlobs = [];
      updateEnrollUI();
      checkEnrollReady();
    }
  );

  // Microphone recorder
  const { getBlob: getEnrollBlob } = setupRecorder({
    canvasId:  'enrollCanvas',
    btnId:     'enrollRecordBtn',
    timerId:   'enrollTimer',
    previewId: 'enrollPreview',
    audioId:   'enrollAudio',
    onReady: (blob) => {
      if (blob) addSampleBtn.style.display = '';
      else addSampleBtn.style.display = 'none';
      checkEnrollReady();
    },
  });

  addSampleBtn.addEventListener('click', () => {
    const blob = getEnrollBlob();
    if (!blob) return;
    if (enrollBlobs.length >= MAX_SAMPLES) {
      toast(`MAX ${MAX_SAMPLES} SAMPLES REACHED`, 'info');
      return;
    }
    enrollBlobs.push(blob);
    updateEnrollUI();
    addSampleBtn.style.display = 'none';
    toast(`Sample ${enrollBlobs.length} added`, 'info');
  });

  // File upload for enroll
  document.getElementById('enrollFileInput').addEventListener('change', (e) => {
    const files = Array.from(e.target.files).slice(0, MAX_SAMPLES);
    enrollBlobs = files.map(f => f);   // store File objects — compatible with FormData
    updateEnrollUI();
  });

  enrollNameEl.addEventListener('input', checkEnrollReady);

  enrollSubmit.addEventListener('click', async () => {
    const name = enrollNameEl.value.trim();
    if (!name || enrollBlobs.length === 0) return;

    // In mic mode, if user hasn't explicitly added, use the current blob
    if (getEnrollMode() === 'mic' && enrollBlobs.length === 0) {
      const blob = getEnrollBlob();
      if (!blob) return;
      enrollBlobs.push(blob);
    }

    enrollSubmit.classList.add('loading');
    enrollSubmit.disabled = true;

    const [ok, data] = await API.enroll(name, enrollBlobs, false);
    enrollSubmit.classList.remove('loading');

    if (ok) {
      toast(`SUBJECT "${name}" REGISTERED (${enrollBlobs.length} sample(s))`, 'success');
      renderEnrollResult(enrollResult, name, enrollBlobs.length);
      renderSpeakers(data.speakers || []);
      enrollNameEl.value = '';
      enrollBlobs = [];
      updateEnrollUI();

    } else if (data.detail && data.detail.includes('already enrolled')) {
      if (confirm(`DUPLICATE RECORD\n\nSubject "${name}" already exists.\nOverwrite with new sample(s)?`)) {
        enrollSubmit.classList.add('loading');
        enrollSubmit.disabled = true;
        const [ok2, data2] = await API.enroll(name, enrollBlobs, true);
        enrollSubmit.classList.remove('loading');
        if (ok2) {
          toast(`"${name}" RE-ENROLLED`, 'success');
          renderEnrollResult(enrollResult, name, enrollBlobs.length);
          renderSpeakers(data2.speakers || []);
          enrollNameEl.value = '';
          enrollBlobs = [];
          updateEnrollUI();
        } else {
          toast(data2.detail || 'RE-ENROLLMENT FAILED', 'error');
        }
      }
      enrollSubmit.disabled = false;
    } else {
      toast(data.detail || 'ENROLLMENT FAILED', 'error');
      enrollResult.style.display = 'block';
      enrollResult.className = 'result-panel result-reject';
      enrollResult.innerHTML = `<div style="color:var(--red);font-family:var(--font-mono);font-size:0.8rem;">⊗ ${data.detail || 'ENROLLMENT FAILED'}</div>`;
      enrollSubmit.disabled = false;
    }
  });


  /* ════════════════════════════════════════════════════════════════
     VERIFY TAB
  ════════════════════════════════════════════════════════════════ */
  const verifySel    = document.getElementById('verifySpeaker');
  const verifySubmit = document.getElementById('verifySubmitBtn');
  const verifyResult = document.getElementById('verifyResult');
  let verifyBlob = null;

  const { getMode: getVerifyMode } = setupModeToggle(
    'verifyMicMode', 'verifyFileMode',
    'verifyMicPanel', 'verifyFilePanel',
    () => { verifyBlob = null; verifySubmit.disabled = true; }
  );

  const { getBlob: getVerifyMicBlob } = setupRecorder({
    canvasId:  'verifyCanvas',
    btnId:     'verifyRecordBtn',
    timerId:   'verifyTimer',
    previewId: 'verifyPreview',
    audioId:   'verifyAudio',
    onReady: (blob) => {
      verifyBlob = blob;
      verifySubmit.disabled = !blob || !verifySel.value;
    },
  });

  document.getElementById('verifyFileInput').addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (!file) return;
    verifyBlob = file;
    const prev = document.getElementById('verifyFilePreview');
    prev.textContent = `// Selected: ${file.name}`;
    prev.style.display = '';
    verifySubmit.disabled = !verifySel.value;
  });

  verifySel.addEventListener('change', () => {
    verifySubmit.disabled = !verifyBlob || !verifySel.value;
  });

  verifySubmit.addEventListener('click', async () => {
    const name = verifySel.value;
    const blob = getVerifyMode() === 'mic' ? getVerifyMicBlob() : verifyBlob;
    if (!name || !blob) return;

    verifySubmit.classList.add('loading');
    verifySubmit.disabled = true;

    const [ok, data] = await API.verify(name, blob);
    verifySubmit.classList.remove('loading');
    verifySubmit.disabled = false;

    if (ok) {
      renderVerifyResult(verifyResult, data);
      toast(
        data.accepted ? `ACCESS GRANTED — ${name} VERIFIED` : `ACCESS DENIED — IDENTITY MISMATCH`,
        data.accepted ? 'success' : 'error'
      );
    } else {
      toast(data.detail || 'VERIFICATION ERROR', 'error');
    }
  });


  /* ════════════════════════════════════════════════════════════════
     IDENTIFY TAB
  ════════════════════════════════════════════════════════════════ */
  const identifySubmit = document.getElementById('identifySubmitBtn');
  const identifyResult = document.getElementById('identifyResult');
  let identifyBlob = null;

  const { getMode: getIdentifyMode } = setupModeToggle(
    'identifyMicMode', 'identifyFileMode',
    'identifyMicPanel', 'identifyFilePanel',
    () => { identifyBlob = null; identifySubmit.disabled = true; }
  );

  const { getBlob: getIdentifyMicBlob } = setupRecorder({
    canvasId:  'identifyCanvas',
    btnId:     'identifyRecordBtn',
    timerId:   'identifyTimer',
    previewId: 'identifyPreview',
    audioId:   'identifyAudio',
    onReady: (blob) => {
      identifyBlob = blob;
      identifySubmit.disabled = !blob;
    },
  });

  document.getElementById('identifyFileInput').addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (!file) return;
    identifyBlob = file;
    const prev = document.getElementById('identifyFilePreview');
    prev.textContent = `// Selected: ${file.name}`;
    prev.style.display = '';
    identifySubmit.disabled = false;
  });

  identifySubmit.addEventListener('click', async () => {
    const blob = getIdentifyMode() === 'mic' ? getIdentifyMicBlob() : identifyBlob;
    if (!blob) return;

    identifySubmit.classList.add('loading');
    identifySubmit.disabled = true;

    const [ok, data] = await API.identify(blob);
    identifySubmit.classList.remove('loading');
    identifySubmit.disabled = false;

    if (ok) {
      renderIdentifyResult(identifyResult, data, currentThreshold);
      const msg = data.identified
        ? `SUBJECT IDENTIFIED: ${data.identified} [${data.score.toFixed(3)}]`
        : 'UNKNOWN SUBJECT — NO REGISTRY MATCH';
      toast(msg, data.identified ? 'success' : 'info');
    } else {
      toast(data.detail || 'IDENTIFICATION ERROR', 'error');
    }
  });
}

document.addEventListener('DOMContentLoaded', init);
