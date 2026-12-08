(() => {
  "use strict";

  const el = {
    modelStatusPill: document.getElementById("modelStatusPill"),
    wsStatusPill: document.getElementById("wsStatusPill"),
    speechActivityBadge: document.getElementById("speechActivityBadge"),
    engineSelect: document.getElementById("engineSelect"),
    whisperModelField: document.getElementById("whisperModelField"),
    modelSizeSelect: document.getElementById("modelSizeSelect"),
    geminiModelField: document.getElementById("geminiModelField"),
    geminiModelSelect: document.getElementById("geminiModelSelect"),
    languageSelect: document.getElementById("languageSelect"),
    taskSelect: document.getElementById("taskSelect"),
    geminiKeyRow: document.getElementById("geminiKeyRow"),
    geminiApiKeyInput: document.getElementById("geminiApiKeyInput"),
    autoSaveToggle: document.getElementById("autoSaveToggle"),
    waveformCanvas: document.getElementById("waveformCanvas"),
    recordBtn: document.getElementById("recordBtn"),
    recordBtnLabel: document.getElementById("recordBtnLabel"),
    flushBtn: document.getElementById("flushBtn"),
    detectedLangBadge: document.getElementById("detectedLangBadge"),
    liveDurationBadge: document.getElementById("liveDurationBadge"),
    liveTranscriptDisplay: document.getElementById("liveTranscriptDisplay"),
    saveSessionBtn: document.getElementById("saveSessionBtn"),
    speakLiveBtn: document.getElementById("speakLiveBtn"),
    copyLiveBtn: document.getElementById("copyLiveBtn"),
    clearLiveBtn: document.getElementById("clearLiveBtn"),
    audioFileInput: document.getElementById("audioFileInput"),
    newManualBtn: document.getElementById("newManualBtn"),
    statTotal: document.getElementById("statTotal"),
    statDuration: document.getElementById("statDuration"),
    statLanguages: document.getElementById("statLanguages"),
    searchInput: document.getElementById("searchInput"),
    filterLanguage: document.getElementById("filterLanguage"),
    pinnedOnlyToggle: document.getElementById("pinnedOnlyToggle"),
    bulkDeleteBtn: document.getElementById("bulkDeleteBtn"),
    selectedCount: document.getElementById("selectedCount"),
    historyList: document.getElementById("historyList"),
    crudModal: document.getElementById("crudModal"),
    modalTitle: document.getElementById("modalTitle"),
    closeModalBtn: document.getElementById("closeModalBtn"),
    cancelModalBtn: document.getElementById("cancelModalBtn"),
    crudForm: document.getElementById("crudForm"),
    editId: document.getElementById("editId"),
    editTitle: document.getElementById("editTitle"),
    editLanguage: document.getElementById("editLanguage"),
    editText: document.getElementById("editText"),
    editNotes: document.getElementById("editNotes"),
    editPinned: document.getElementById("editPinned"),
    ttsAudioPlayer: document.getElementById("ttsAudioPlayer"),
    toastContainer: document.getElementById("toastContainer"),
  };

  const state = {
    recording: false,
    ws: null,
    audioCtx: null,
    mediaStream: null,
    sourceNode: null,
    workletNode: null,
    scriptNode: null,
    analyser: null,
    animFrameId: null,
    finalizedLines: [],
    partialLine: "",
    sessionDuration: 0,
    lastDetectedLang: null,
    selectedIds: new Set(),
    records: [],
    ttsAvailable: false,
  };

  function showToast(message, variant = "info") {
    const toast = document.createElement("div");
    toast.className = `toast ${variant}`;
    toast.textContent = message;
    el.toastContainer.appendChild(toast);
    setTimeout(() => toast.remove(), 3500);
  }

  function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text;
    return div.innerHTML;
  }

  async function pollHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      state.ttsAvailable = Boolean(data.tts_available);
      if (data.whisper_loaded) {
        el.modelStatusPill.textContent = `Faster-Whisper (${data.whisper_model}) Ready`;
        el.modelStatusPill.className = "pill pill-ok";
      } else {
        el.modelStatusPill.textContent = `Loading Whisper (${data.whisper_model})...`;
        el.modelStatusPill.className = "pill pill-warn";
        setTimeout(pollHealth, 2500);
      }
    } catch {
      el.modelStatusPill.textContent = "Backend Unreachable";
      el.modelStatusPill.className = "pill pill-live";
    }
  }

  /* ---------------- Live Transcript Rendering ---------------- */
  function renderLiveTranscript() {
    const hasContent = state.finalizedLines.length > 0 || state.partialLine.length > 0;
    if (!hasContent) {
      el.liveTranscriptDisplay.innerHTML =
        '<p class="placeholder">Press "Start Live Transcription" and speak in Hindi, English, or mixed Hinglish...</p>';
    } else {
      const finalsHtml = state.finalizedLines
        .map((line) => `<p class="final-line">${escapeHtml(line)}</p>`)
        .join("");
      const partialHtml = state.partialLine
        ? `<p class="partial-line">${escapeHtml(state.partialLine)} ...</p>`
        : "";
      el.liveTranscriptDisplay.innerHTML = finalsHtml + partialHtml;
      el.liveTranscriptDisplay.scrollTop = el.liveTranscriptDisplay.scrollHeight;
    }

    const fullText = getFullLiveText();
    el.saveSessionBtn.disabled = !fullText;
    el.speakLiveBtn.disabled = !fullText;
    el.copyLiveBtn.disabled = !fullText;
    el.liveDurationBadge.textContent = `${state.sessionDuration.toFixed(1)}s`;
  }

  function getFullLiveText() {
    return [...state.finalizedLines, state.partialLine].filter(Boolean).join(" ").trim();
  }

  /* ---------------- Waveform Canvas ---------------- */
  function drawIdleWaveform() {
    const canvas = el.waveformCanvas;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = "#283552";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(0, canvas.height / 2);
    ctx.lineTo(canvas.width, canvas.height / 2);
    ctx.stroke();
  }

  function startWaveformLoop() {
    const canvas = el.waveformCanvas;
    const ctx = canvas.getContext("2d");
    const bufferLen = state.analyser.fftSize;
    const dataArray = new Uint8Array(bufferLen);

    const draw = () => {
      if (!state.recording || !state.analyser) return;
      state.animFrameId = requestAnimationFrame(draw);
      state.analyser.getByteTimeDomainData(dataArray);

      ctx.fillStyle = "#070a12";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#6366f1";
      ctx.beginPath();

      const sliceWidth = canvas.width / bufferLen;
      let x = 0;
      for (let i = 0; i < bufferLen; i++) {
        const v = dataArray[i] / 128.0;
        const y = (v * canvas.height) / 2;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
        x += sliceWidth;
      }
      ctx.lineTo(canvas.width, canvas.height / 2);
      ctx.stroke();
    };
    draw();
  }

  /* ---------------- WebSocket + Microphone Streaming ---------------- */
  function sendConfig() {
    if (!state.ws || state.ws.readyState !== WebSocket.OPEN) return;
    state.ws.send(
      JSON.stringify({
        type: "config",
        engine: el.engineSelect.value,
        model_size: el.modelSizeSelect.value,
        gemini_model: el.geminiModelSelect.value,
        language_mode: el.languageSelect.value,
        task: el.taskSelect.value,
        auto_save: el.autoSaveToggle.checked,
        gemini_api_key: el.geminiApiKeyInput.value.trim() || null,
      })
    );
  }

  async function startRecording() {
    if (state.recording) return;
    try {
      state.mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
    } catch (err) {
      showToast(`Microphone access denied or unavailable: ${err.message}`, "error");
      return;
    }

    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    const wsUrl = `${proto}://${window.location.host}/ws/transcribe`;
    state.ws = new WebSocket(wsUrl);
    state.ws.binaryType = "arraybuffer";

    state.ws.onopen = async () => {
      sendConfig();
      await initAudioPipeline();
      state.recording = true;
      el.recordBtn.classList.add("recording");
      el.recordBtnLabel.textContent = "Stop Recording";
      el.flushBtn.disabled = false;
      el.wsStatusPill.textContent = "Streaming Live";
      el.wsStatusPill.className = "pill pill-live";
      el.speechActivityBadge.textContent = "Listening...";
    };

    state.ws.onmessage = (event) => {
      const msg = JSON.parse(event.data);
      handleWsMessage(msg);
    };

    state.ws.onerror = () => {
      showToast("WebSocket streaming error occurred.", "error");
    };

    state.ws.onclose = () => {
      if (state.recording) {
        stopRecording(false);
      }
    };
  }

  async function initAudioPipeline() {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    state.audioCtx = new AudioCtx();
    state.sourceNode = state.audioCtx.createMediaStreamSource(state.mediaStream);
    state.analyser = state.audioCtx.createAnalyser();
    state.analyser.fftSize = 1024;
    state.sourceNode.connect(state.analyser);

    if (state.audioCtx.audioWorklet) {
      await state.audioCtx.audioWorklet.addModule("/static/audio-processor.js");
      state.workletNode = new AudioWorkletNode(state.audioCtx, "pcm-16k-downsampler");
      state.workletNode.port.onmessage = (e) => {
        if (state.ws && state.ws.readyState === WebSocket.OPEN) {
          state.ws.send(e.data);
        }
      };
      state.sourceNode.connect(state.workletNode);
      state.workletNode.connect(state.audioCtx.destination);
    } else {
      // Legacy ScriptProcessor fallback
      const bufferSize = 4096;
      state.scriptNode = state.audioCtx.createScriptProcessor(bufferSize, 1, 1);
      const ratio = state.audioCtx.sampleRate / 16000;
      state.scriptNode.onaudioprocess = (ev) => {
        if (!state.ws || state.ws.readyState !== WebSocket.OPEN) return;
        const input = ev.inputBuffer.getChannelData(0);
        const outLen = Math.floor(input.length / ratio);
        const downsampled = new Float32Array(outLen);
        for (let i = 0; i < outLen; i++) {
          downsampled[i] = input[Math.floor(i * ratio)];
        }
        state.ws.send(downsampled.buffer);
      };
      state.sourceNode.connect(state.scriptNode);
      state.scriptNode.connect(state.audioCtx.destination);
    }

    startWaveformLoop();
  }

  function handleWsMessage(msg) {
    if (msg.type === "status") {
      if (msg.status === "loading_model") {
        el.speechActivityBadge.textContent = "Loading model...";
        el.speechActivityBadge.classList.remove("speaking");
      } else if (msg.status === "speech_detected") {
        el.speechActivityBadge.textContent = "Speech Detected";
        el.speechActivityBadge.classList.add("speaking");
      } else if (msg.status === "listening") {
        el.speechActivityBadge.textContent = "Listening...";
        el.speechActivityBadge.classList.remove("speaking");
      }
    } else if (msg.type === "partial") {
      state.partialLine = msg.text || "";
      if (msg.language) {
        state.lastDetectedLang = msg.language;
        const prob = msg.language_probability ? ` · ${Math.round(msg.language_probability * 100)}%` : "";
        el.detectedLangBadge.textContent = `${msg.language}${prob}`;
        el.detectedLangBadge.classList.remove("hidden");
      }
      renderLiveTranscript();
    } else if (msg.type === "final") {
      state.partialLine = "";
      if (msg.text) {
        state.finalizedLines.push(msg.text);
      }
      if (msg.duration_seconds) {
        state.sessionDuration += msg.duration_seconds;
      }
      el.speechActivityBadge.textContent = "Listening...";
      el.speechActivityBadge.classList.remove("speaking");
      renderLiveTranscript();

      if (msg.saved_record) {
        showToast("Sentence saved to database", "success");
        loadTranscriptions();
      }
    } else if (msg.type === "error") {
      showToast(msg.message || "Streaming error", "error");
    }
  }

  function stopRecording(sendStopFrame = true) {
    state.recording = false;
    if (state.animFrameId) {
      cancelAnimationFrame(state.animFrameId);
      state.animFrameId = null;
    }

    if (sendStopFrame && state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify({ type: "stop" }));
      setTimeout(() => {
        if (state.ws) {
          state.ws.close();
          state.ws = null;
        }
      }, 450);
    } else if (state.ws) {
      state.ws.close();
      state.ws = null;
    }

    if (state.workletNode) {
      state.workletNode.disconnect();
      state.workletNode = null;
    }
    if (state.scriptNode) {
      state.scriptNode.disconnect();
      state.scriptNode = null;
    }
    if (state.sourceNode) {
      state.sourceNode.disconnect();
      state.sourceNode = null;
    }
    if (state.audioCtx) {
      state.audioCtx.close();
      state.audioCtx = null;
    }
    if (state.mediaStream) {
      state.mediaStream.getTracks().forEach((t) => t.stop());
      state.mediaStream = null;
    }
    state.analyser = null;

    el.recordBtn.classList.remove("recording");
    el.recordBtnLabel.textContent = "Start Live Transcription";
    el.flushBtn.disabled = true;
    el.wsStatusPill.textContent = "Mic Idle";
    el.wsStatusPill.className = "pill pill-muted";
    el.speechActivityBadge.textContent = "Ready";
    el.speechActivityBadge.classList.remove("speaking");
    drawIdleWaveform();
  }

  /* ---------------- Text-to-Speech Playback ---------------- */
  async function speakText(text) {
    if (!text) return;
    if (state.ttsAvailable) {
      try {
        const res = await fetch("/api/tts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text, rate: 175 }),
        });
        if (res.ok) {
          const blob = await res.blob();
          const url = URL.createObjectURL(blob);
          el.ttsAudioPlayer.src = url;
          el.ttsAudioPlayer.play();
          return;
        }
      } catch {
        // Fall through to browser SpeechSynthesis
      }
    }
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(text);
      window.speechSynthesis.speak(utter);
    } else {
      showToast("No TTS engine available in this browser/host.", "error");
    }
  }

  /* ---------------- CRUD Dashboard API ---------------- */
  async function loadTranscriptions() {
    const params = new URLSearchParams();
    const q = el.searchInput.value.trim();
    if (q) params.set("search", q);
    if (el.filterLanguage.value && el.filterLanguage.value !== "all") {
      params.set("language", el.filterLanguage.value);
    }
    if (el.pinnedOnlyToggle.checked) {
      params.set("pinned_only", "true");
    }

    try {
      const res = await fetch(`/api/transcriptions?${params.toString()}`);
      const data = await res.json();
      state.records = data.items || [];

      el.statTotal.textContent = String(data.total ?? 0);
      el.statDuration.textContent = `${Number(data.total_duration_seconds || 0).toFixed(1)}s`;
      el.statLanguages.textContent =
        data.languages && data.languages.length ? data.languages.join(", ") : "—";

      syncLanguageFilter(data.languages || []);
      renderHistoryList();
    } catch (err) {
      showToast(`Failed to load history: ${err.message}`, "error");
    }
  }

  function syncLanguageFilter(languages) {
    const current = el.filterLanguage.value;
    const options = ['<option value="all">All Languages</option>'];
    for (const lang of languages) {
      options.push(`<option value="${escapeHtml(lang)}">${escapeHtml(lang)}</option>`);
    }
    el.filterLanguage.innerHTML = options.join("");
    if (languages.includes(current)) {
      el.filterLanguage.value = current;
    }
  }

  function renderHistoryList() {
    if (!state.records.length) {
      el.historyList.innerHTML =
        '<div class="empty-state">No transcriptions match your filter. Speak into the mic or click "+ New Entry".</div>';
      updateBulkDeleteBtn();
      return;
    }

    el.historyList.innerHTML = state.records
      .map((item) => {
        const checked = state.selectedIds.has(item.id) ? "checked" : "";
        const pinClass = item.is_pinned ? "pinned" : "";
        const pinLabel = item.is_pinned ? "★ Unpin" : "☆ Pin";
        const langBadge = item.detected_language || item.language || "auto";
        const probText = item.language_probability
          ? ` (${Math.round(item.language_probability * 100)}%)`
          : "";
        const createdStr = new Date(item.created_at).toLocaleString();
        const notesHtml = item.notes
          ? `<p class="card-notes">${escapeHtml(item.notes)}</p>`
          : "";

        return `
          <article class="history-card ${pinClass}" data-id="${item.id}">
            <div class="card-top">
              <div class="card-title-row">
                <input type="checkbox" class="row-select" data-id="${item.id}" ${checked} aria-label="Select record ${item.id}" />
                <h3 class="card-title">${escapeHtml(item.title)}</h3>
              </div>
              <div class="card-tags">
                <span class="tag tag-lang">${escapeHtml(langBadge)}${probText}</span>
                <span class="tag">${escapeHtml(item.engine)}</span>
              </div>
            </div>
            <p class="card-text">${escapeHtml(item.text)}</p>
            ${notesHtml}
            <div class="card-bottom">
              <span class="card-meta">${createdStr} · ${item.word_count} words · ${item.duration_seconds.toFixed(1)}s</span>
              <div class="card-actions">
                <button class="btn btn-ghost btn-sm action-pin" data-id="${item.id}" type="button">${pinLabel}</button>
                <button class="btn btn-secondary btn-sm action-speak" data-id="${item.id}" type="button">🔊</button>
                <button class="btn btn-secondary btn-sm action-edit" data-id="${item.id}" type="button">Edit</button>
                <button class="btn btn-danger btn-sm action-delete" data-id="${item.id}" type="button">Delete</button>
              </div>
            </div>
          </article>
        `;
      })
      .join("");

    updateBulkDeleteBtn();
  }

  function updateBulkDeleteBtn() {
    el.selectedCount.textContent = String(state.selectedIds.size);
    el.bulkDeleteBtn.classList.toggle("hidden", state.selectedIds.size === 0);
  }

  function openModal(record = null) {
    if (record) {
      el.modalTitle.textContent = "Edit Transcription";
      el.editId.value = String(record.id);
      el.editTitle.value = record.title;
      el.editLanguage.value = record.detected_language || record.language || "hinglish";
      el.editText.value = record.text;
      el.editNotes.value = record.notes || "";
      el.editPinned.checked = Boolean(record.is_pinned);
    } else {
      el.modalTitle.textContent = "New Manual Transcription";
      el.editId.value = "";
      el.editTitle.value = "";
      el.editLanguage.value = el.languageSelect.value || "hinglish";
      el.editText.value = "";
      el.editNotes.value = "";
      el.editPinned.checked = false;
    }
    el.crudModal.classList.remove("hidden");
    el.editTitle.focus();
  }

  function closeModal() {
    el.crudModal.classList.add("hidden");
  }

  /* ---------------- Event Listeners ---------------- */
  el.engineSelect.addEventListener("change", () => {
    const isGemini = el.engineSelect.value === "gemini";
    el.geminiKeyRow.classList.toggle("hidden", !isGemini);
    el.geminiModelField.classList.toggle("hidden", !isGemini);
    el.whisperModelField.classList.toggle("hidden", isGemini);
    sendConfig();
  });

  [el.modelSizeSelect, el.geminiModelSelect, el.languageSelect, el.taskSelect, el.autoSaveToggle].forEach((node) => {
    node.addEventListener("change", sendConfig);
  });

  el.recordBtn.addEventListener("click", () => {
    if (state.recording) stopRecording(true);
    else startRecording();
  });

  el.flushBtn.addEventListener("click", () => {
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify({ type: "flush" }));
    }
  });

  el.saveSessionBtn.addEventListener("click", async () => {
    const text = getFullLiveText();
    if (!text) return;
    const title = text.split(/\s+/).slice(0, 7).join(" ");
    const res = await fetch("/api/transcriptions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        title,
        text,
        language: el.languageSelect.value,
        detected_language: state.lastDetectedLang,
        engine: `${el.engineSelect.value} (session)`,
        duration_seconds: Number(state.sessionDuration.toFixed(2)),
      }),
    });
    if (res.ok) {
      showToast("Full session saved to database", "success");
      loadTranscriptions();
    } else {
      showToast("Failed to save session", "error");
    }
  });

  el.speakLiveBtn.addEventListener("click", () => speakText(getFullLiveText()));

  el.copyLiveBtn.addEventListener("click", async () => {
    const text = getFullLiveText();
    if (!text) return;
    await navigator.clipboard.writeText(text);
    showToast("Copied live transcript", "success");
  });

  el.clearLiveBtn.addEventListener("click", () => {
    state.finalizedLines = [];
    state.partialLine = "";
    state.sessionDuration = 0;
    state.lastDetectedLang = null;
    el.detectedLangBadge.classList.add("hidden");
    renderLiveTranscript();
  });

  el.audioFileInput.addEventListener("change", async (ev) => {
    const file = ev.target.files?.[0];
    if (!file) return;
    const formData = new FormData();
    formData.append("file", file);
    formData.append("language_mode", el.languageSelect.value);
    formData.append("task", el.taskSelect.value);
    formData.append("save_to_db", "true");

    showToast(`Transcribing '${file.name}'...`);
    try {
      const res = await fetch("/api/transcribe-file", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "File transcription failed");
      }
      state.finalizedLines.push(data.text);
      state.sessionDuration += data.duration_seconds || 0;
      renderLiveTranscript();
      loadTranscriptions();
      showToast("Audio file transcribed & saved!", "success");
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      el.audioFileInput.value = "";
    }
  });

  el.newManualBtn.addEventListener("click", () => openModal(null));
  el.closeModalBtn.addEventListener("click", closeModal);
  el.cancelModalBtn.addEventListener("click", closeModal);

  el.crudForm.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const id = el.editId.value;
    const payload = {
      title: el.editTitle.value.trim(),
      language: el.editLanguage.value.trim() || "auto",
      text: el.editText.value.trim(),
      notes: el.editNotes.value.trim() || null,
      is_pinned: el.editPinned.checked,
    };

    const url = id ? `/api/transcriptions/${id}` : "/api/transcriptions";
    const method = id ? "PATCH" : "POST";
    const res = await fetch(url, {
      method,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (res.ok) {
      closeModal();
      showToast(id ? "Transcription updated" : "Transcription created", "success");
      loadTranscriptions();
    } else {
      const err = await res.json().catch(() => ({}));
      showToast(err.detail || "Save failed", "error");
    }
  });

  el.historyList.addEventListener("click", async (ev) => {
    const target = ev.target;
    const id = Number(target.dataset?.id);
    if (!id) return;

    const record = state.records.find((r) => r.id === id);
    if (!record) return;

    if (target.classList.contains("action-edit")) {
      openModal(record);
    } else if (target.classList.contains("action-speak")) {
      speakText(record.text);
    } else if (target.classList.contains("action-pin")) {
      const res = await fetch(`/api/transcriptions/${id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ is_pinned: !record.is_pinned }),
      });
      if (res.ok) loadTranscriptions();
    } else if (target.classList.contains("action-delete")) {
      if (!confirm(`Delete "${record.title}"?`)) return;
      const res = await fetch(`/api/transcriptions/${id}`, { method: "DELETE" });
      if (res.ok) {
        state.selectedIds.delete(id);
        showToast("Transcription deleted", "success");
        loadTranscriptions();
      }
    }
  });

  el.historyList.addEventListener("change", (ev) => {
    const target = ev.target;
    if (!target.classList.contains("row-select")) return;
    const id = Number(target.dataset.id);
    if (target.checked) state.selectedIds.add(id);
    else state.selectedIds.delete(id);
    updateBulkDeleteBtn();
  });

  el.bulkDeleteBtn.addEventListener("click", async () => {
    const ids = Array.from(state.selectedIds);
    if (!ids.length || !confirm(`Delete ${ids.length} selected transcription(s)?`)) return;
    const res = await fetch("/api/transcriptions/bulk-delete", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ids }),
    });
    if (res.ok) {
      state.selectedIds.clear();
      showToast(`Deleted ${ids.length} records`, "success");
      loadTranscriptions();
    }
  });

  document.querySelectorAll(".export-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const fmt = btn.dataset.format;
      const params = new URLSearchParams({ format: fmt });
      if (el.searchInput.value.trim()) params.set("search", el.searchInput.value.trim());
      if (el.filterLanguage.value !== "all") params.set("language", el.filterLanguage.value);
      window.location.href = `/api/transcriptions/export?${params.toString()}`;
    });
  });

  let searchTimer = null;
  el.searchInput.addEventListener("input", () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(loadTranscriptions, 220);
  });
  el.filterLanguage.addEventListener("change", loadTranscriptions);
  el.pinnedOnlyToggle.addEventListener("change", loadTranscriptions);

  // Initial bootstrap
  drawIdleWaveform();
  renderLiveTranscript();
  pollHealth();
  loadTranscriptions();
})();
