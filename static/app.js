/* ==========================================================================
   YT Sinhala Pro — Frontend Application Controller
   - Pitch-preserving WSOLA Web Audio Engine (24kHz PCM, 0.85x / 1.0x / 1.15x / 1.3x)
   - Smart Audio Auto-Ducking Engine (Smooth YouTube Background Music & Speech Ducking)
   - Synchronized YouTube IFrame Player (Initial Sync + >6s Auto-Catchup + Manual Sync)
   - One-Tap Clipboard Paste & Start
   - Live Sinhala Subtitles & Full Transcript Copy / Save .txt
   ========================================================================== */

(() => {
  "use strict";

  // -------------------------------------------------------------------------
  // Constants
  // -------------------------------------------------------------------------
  const OUTPUT_SAMPLE_RATE = 24000;
  const DEFAULT_VOICE_GAIN = 1.25;
  const DEFAULT_BG_VOLUME = 65;
  const DEFAULT_DUCK_VOLUME = 12;
  const DUCK_LOOP_INTERVAL_MS = 80;
  const DUCK_HOLD_SEC = 0.75;
  const DUCK_ATTACK_TAU_SEC = 0.065; // ~150ms fast attack when Sinhala speech starts
  const DUCK_RELEASE_TAU_SEC = 0.26; // ~700ms smooth release when Sinhala speech finishes
  const AUTO_SYNC_PAUSE_THRESHOLD_SEC = 6.0;
  const AUTO_SYNC_RESUME_THRESHOLD_SEC = 1.8;
  const INTERPRETER_LOOKAHEAD_SEC = 2.2;
  const LIVE_CAPTION_MAX_CHARS = 165;

  // -------------------------------------------------------------------------
  // Pitch-Preserving WSOLA Speech Time-Stretcher (24kHz Mono)
  // -------------------------------------------------------------------------
  class WsolaTimeStretcher {
    constructor(sampleRate = OUTPUT_SAMPLE_RATE) {
      this.sampleRate = sampleRate;
      this.winSize = 960; // 40ms @ 24kHz
      this.hopSyn = 480; // 20ms synthesis hop (50% Hann COLA: w[i] + w[i+480] === 1.0)
      this.searchRadius = 144; // +/- 6ms pitch-period alignment window
      this.speed = 1.0;

      this.window = new Float32Array(this.winSize);
      for (let i = 0; i < this.winSize; i++) {
        this.window[i] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * i) / this.winSize));
      }

      this.reset();
    }

    setSpeed(newSpeed) {
      const clamped = Math.max(0.5, Math.min(2.0, Number(newSpeed) || 1.0));
      this.speed = clamped;
    }

    reset() {
      this.inputBuf = new Float32Array(0);
      this.overlapTail = new Float32Array(this.hopSyn);
      this.naturalTemplate = new Float32Array(this.hopSyn);
      this.primed = false;
    }

    _appendInput(samples) {
      if (!samples || samples.length === 0) return;
      if (this.inputBuf.length === 0) {
        this.inputBuf = new Float32Array(samples);
        return;
      }
      const merged = new Float32Array(this.inputBuf.length + samples.length);
      merged.set(this.inputBuf, 0);
      merged.set(samples, this.inputBuf.length);
      this.inputBuf = merged;
    }

    _findBestOffset(centerPos) {
      const minPos = Math.max(0, centerPos - this.searchRadius);
      const maxPos = Math.min(
        this.inputBuf.length - this.winSize,
        centerPos + this.searchRadius
      );
      if (maxPos <= minPos) return Math.max(0, minPos);

      const tpl = this.naturalTemplate;
      const buf = this.inputBuf;
      const len = this.hopSyn;

      // Check template energy; during near-silence skip correlation search
      let tplEnergy = 0;
      for (let i = 0; i < len; i += 2) {
        tplEnergy += tpl[i] * tpl[i];
      }
      if (tplEnergy < 1e-6) {
        return Math.max(0, Math.min(centerPos, maxPos));
      }

      let bestPos = Math.max(minPos, Math.min(centerPos, maxPos));
      let bestScore = -Infinity;

      // Coarse step-2 search + fine local refinement for minimal CPU overhead
      for (let pos = minPos; pos <= maxPos; pos += 2) {
        let dot = 0;
        let candEnergy = 0;
        for (let i = 0; i < len; i += 2) {
          const s = buf[pos + i];
          dot += tpl[i] * s;
          candEnergy += s * s;
        }
        const score = dot / Math.sqrt(candEnergy + 1e-7);
        if (score > bestScore) {
          bestScore = score;
          bestPos = pos;
        }
      }

      // 1-sample refinement around peak
      for (const neighbor of [bestPos - 1, bestPos + 1]) {
        if (neighbor >= minPos && neighbor <= maxPos) {
          let dot = 0;
          let candEnergy = 0;
          for (let i = 0; i < len; i++) {
            const s = buf[neighbor + i];
            dot += tpl[i] * s;
            candEnergy += s * s;
          }
          const score = dot / Math.sqrt(candEnergy + 1e-7);
          if (score > bestScore) {
            bestScore = score;
            bestPos = neighbor;
          }
        }
      }

      return bestPos;
    }

    process(inputSamples) {
      // Fast-path when at 1.0x and no active overlap tail needs draining
      if (Math.abs(this.speed - 1.0) < 0.001 && !this.primed && this.inputBuf.length === 0) {
        return inputSamples;
      }

      this._appendInput(inputSamples);

      const hopAna = Math.max(1, Math.round(this.hopSyn * this.speed));
      const minRequired = this.winSize + this.searchRadius + hopAna;
      if (this.inputBuf.length < minRequired) {
        return new Float32Array(0);
      }

      const outChunks = [];
      let readCursor = 0;

      if (!this.primed) {
        // Initialize overlap state from the very first frame
        const out = new Float32Array(this.hopSyn);
        for (let i = 0; i < this.hopSyn; i++) {
          out[i] = this.inputBuf[i];
          this.overlapTail[i] = this.inputBuf[this.hopSyn + i] * this.window[this.hopSyn + i];
          this.naturalTemplate[i] = this.inputBuf[this.hopSyn + i];
        }
        outChunks.push(out);
        this.primed = true;
        readCursor = hopAna;
      }

      while (readCursor + this.winSize + this.searchRadius <= this.inputBuf.length) {
        const chosenPos = this._findBestOffset(readCursor);
        const out = new Float32Array(this.hopSyn);

        for (let i = 0; i < this.hopSyn; i++) {
          out[i] = this.overlapTail[i] + this.inputBuf[chosenPos + i] * this.window[i];
          this.overlapTail[i] =
            this.inputBuf[chosenPos + this.hopSyn + i] * this.window[this.hopSyn + i];
        }

        // Save natural continuation immediately following chosenPos for next frame's alignment
        for (let i = 0; i < this.hopSyn; i++) {
          const idx = chosenPos + this.hopSyn + i;
          this.naturalTemplate[i] = idx < this.inputBuf.length ? this.inputBuf[idx] : 0;
        }

        outChunks.push(out);
        readCursor += hopAna;
      }

      if (readCursor > 0) {
        this.inputBuf = this.inputBuf.subarray(readCursor);
      }

      if (outChunks.length === 0) {
        return new Float32Array(0);
      }

      const totalLen = outChunks.length * this.hopSyn;
      const combined = new Float32Array(totalLen);
      let offset = 0;
      for (const chunk of outChunks) {
        combined.set(chunk, offset);
        offset += chunk.length;
      }
      return combined;
    }

    flush() {
      if (!this.primed && this.inputBuf.length === 0) {
        return new Float32Array(0);
      }
      if (!this.primed) {
        const direct = this.inputBuf;
        this.reset();
        return direct;
      }

      const rem = this.inputBuf.length;
      const outLen = Math.max(this.hopSyn, rem);
      const tailOut = new Float32Array(outLen);
      for (let i = 0; i < this.hopSyn; i++) {
        const s = i < rem ? this.inputBuf[i] * this.window[i] : 0;
        tailOut[i] = this.overlapTail[i] + s;
      }
      for (let i = this.hopSyn; i < rem; i++) {
        tailOut[i] = this.inputBuf[i];
      }
      this.reset();
      return tailOut;
    }
  }

  // -------------------------------------------------------------------------
  // Seamless Web Audio API Streaming Engine
  // -------------------------------------------------------------------------
  class SinhalaAudioEngine {
    constructor() {
      this.audioCtx = null;
      this.gainNode = null;
      this.nextPlayTime = 0;
      this.lastVoiceEndTime = -Infinity;
      this.volume = DEFAULT_VOICE_GAIN;
      this.speed = 1.0;
      this.stretcher = new WsolaTimeStretcher(OUTPUT_SAMPLE_RATE);
      this.activeSources = new Set();
      this.leftoverByte = null;
      this.initialJitterSec = 0.06;
    }

    ensureContext() {
      if (!this.audioCtx) {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        try {
          this.audioCtx = new AudioCtx({ sampleRate: OUTPUT_SAMPLE_RATE });
        } catch (_) {
          this.audioCtx = new AudioCtx();
        }
        this.gainNode = this.audioCtx.createGain();
        this.gainNode.gain.value = this.volume;
        this.gainNode.connect(this.audioCtx.destination);
      }
      if (this.audioCtx.state === "suspended") {
        this.audioCtx.resume().catch(() => {});
      }
    }

    setVolume(val) {
      this.volume = Math.max(0, Math.min(1.5, Number(val)));
      if (this.gainNode && this.audioCtx) {
        this.gainNode.gain.setTargetAtTime(this.volume, this.audioCtx.currentTime, 0.015);
      }
    }

    setSpeed(rate) {
      this.speed = Number(rate) || 1.0;
      this.stretcher.setSpeed(this.speed);
    }

    enqueuePcm16(arrayBuffer) {
      this.ensureContext();
      let bytes = new Uint8Array(arrayBuffer);
      if (bytes.length === 0) return 0;

      // Guard against odd-byte TCP splits
      if (this.leftoverByte !== null) {
        const joined = new Uint8Array(bytes.length + 1);
        joined[0] = this.leftoverByte;
        joined.set(bytes, 1);
        bytes = joined;
        this.leftoverByte = null;
      }
      if (bytes.length % 2 === 1) {
        this.leftoverByte = bytes[bytes.length - 1];
        bytes = bytes.subarray(0, bytes.length - 1);
      }
      if (bytes.length === 0) return 0;

      const sampleCount = bytes.length >> 1;
      const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      const floatSamples = new Float32Array(sampleCount);
      for (let i = 0; i < sampleCount; i++) {
        floatSamples[i] = view.getInt16(i * 2, true) / 32768.0;
      }

      const stretched = this.stretcher.process(floatSamples);
      if (!stretched || stretched.length === 0) return 0;

      const now = this.audioCtx.currentTime;
      const wasUnderrun = this.nextPlayTime < now;

      // Tiny 2.5ms anti-click ramp only when starting fresh after silence/underrun
      if (wasUnderrun && stretched.length > 60) {
        const rampSamples = 60;
        for (let i = 0; i < rampSamples; i++) {
          stretched[i] *= i / rampSamples;
        }
      }

      const audioBuffer = this.audioCtx.createBuffer(1, stretched.length, OUTPUT_SAMPLE_RATE);
      audioBuffer.getChannelData(0).set(stretched);

      const source = this.audioCtx.createBufferSource();
      source.buffer = audioBuffer;
      source.connect(this.gainNode);

      const startAt = wasUnderrun ? now + this.initialJitterSec : this.nextPlayTime;
      this.nextPlayTime = startAt + audioBuffer.duration;
      this.lastVoiceEndTime = this.nextPlayTime;

      this.activeSources.add(source);
      source.onended = () => {
        this.activeSources.delete(source);
      };

      source.start(startAt);
      return audioBuffer.duration;
    }

    flushTail() {
      if (!this.audioCtx) return;
      const tail = this.stretcher.flush();
      if (!tail || tail.length === 0) return;

      const audioBuffer = this.audioCtx.createBuffer(1, tail.length, OUTPUT_SAMPLE_RATE);
      audioBuffer.getChannelData(0).set(tail);

      const source = this.audioCtx.createBufferSource();
      source.buffer = audioBuffer;
      source.connect(this.gainNode);

      const now = this.audioCtx.currentTime;
      const startAt = this.nextPlayTime < now ? now + 0.01 : this.nextPlayTime;
      this.nextPlayTime = startAt + audioBuffer.duration;
      this.lastVoiceEndTime = this.nextPlayTime;

      this.activeSources.add(source);
      source.onended = () => {
        this.activeSources.delete(source);
      };
      source.start(startAt);
    }

    getQueuedSeconds() {
      if (!this.audioCtx) return 0;
      return Math.max(0, this.nextPlayTime - this.audioCtx.currentTime);
    }

    stopAndClear() {
      for (const src of this.activeSources) {
        try {
          src.stop();
          src.disconnect();
        } catch (_) {}
      }
      this.activeSources.clear();
      this.nextPlayTime = 0;
      this.lastVoiceEndTime = -Infinity;
      this.leftoverByte = null;
      this.stretcher.reset();
    }
  }

  // -------------------------------------------------------------------------
  // DOM References
  // -------------------------------------------------------------------------
  const dom = {
    urlInput: document.getElementById("yt-url-input"),
    clearUrlBtn: document.getElementById("clear-url-btn"),
    pasteStartBtn: document.getElementById("paste-start-btn"),
    startBtn: document.getElementById("start-btn"),
    startBtnLabel: document.getElementById("start-btn-label"),
    stopBtn: document.getElementById("stop-btn"),
    statusPill: document.getElementById("status-pill"),
    statusText: document.getElementById("status-text"),
    installPwaBtn: document.getElementById("install-pwa-btn"),
    videoTitleChip: document.getElementById("video-title-chip"),
    modelBadge: document.getElementById("model-badge"),
    cookiesBadge: document.getElementById("cookies-badge"),
    playerPlaceholder: document.getElementById("yt-player-placeholder"),
    syncOverlay: document.getElementById("sync-overlay"),
    syncOverlayText: document.getElementById("sync-overlay-text"),
    audioWave: document.getElementById("audio-wave"),
    duckStateBadge: document.getElementById("duck-state-badge"),
    syncStateBadge: document.getElementById("sync-state-badge"),
    bufferBadge: document.getElementById("buffer-badge"),
    liveSubtitleText: document.getElementById("live-subtitle-text"),
    voiceSelect: document.getElementById("voice-select"),
    speedActiveHint: document.getElementById("speed-active-hint"),
    speedButtons: Array.from(document.querySelectorAll(".seg-btn[data-speed]")),
    volumeSlider: document.getElementById("volume-slider"),
    volumeValue: document.getElementById("volume-value"),
    volumeIcon: document.getElementById("volume-icon"),
    autoDuckToggle: document.getElementById("auto-duck-toggle"),
    ytLiveVolBadge: document.getElementById("yt-live-vol-badge"),
    bgVolumeSlider: document.getElementById("bg-volume-slider"),
    bgVolumeValue: document.getElementById("bg-volume-value"),
    duckVolumeSlider: document.getElementById("duck-volume-slider"),
    duckVolumeValue: document.getElementById("duck-volume-value"),
    duckLevelGroup: document.getElementById("duck-level-group"),
    autoSyncToggle: document.getElementById("auto-sync-toggle"),
    syncNowBtn: document.getElementById("sync-now-btn"),
    offsetSlider: document.getElementById("offset-slider"),
    offsetValue: document.getElementById("offset-value"),
    offsetDecBtn: document.getElementById("offset-dec-btn"),
    offsetIncBtn: document.getElementById("offset-inc-btn"),
    offsetResetBtn: document.getElementById("offset-reset-btn"),
    transcriptList: document.getElementById("transcript-list"),
    transcriptEmpty: document.getElementById("transcript-empty"),
    transcriptCount: document.getElementById("transcript-count"),
    copyTranscriptBtn: document.getElementById("copy-transcript-btn"),
    copyConfirmBadge: document.getElementById("copy-confirm-badge"),
    saveTranscriptBtn: document.getElementById("save-transcript-btn"),
    clearTranscriptBtn: document.getElementById("clear-transcript-btn"),
    toastContainer: document.getElementById("toast-container"),
  };

  // -------------------------------------------------------------------------
  // Application State
  // -------------------------------------------------------------------------
  const audioEngine = new SinhalaAudioEngine();

  const state = {
    ws: null,
    isRunning: false,
    awaitingFirstAudio: false,
    isAutoCatchingUp: false,
    autoSyncEnabled: true,
    autoDuckEnabled: true,
    bgVolume: DEFAULT_BG_VOLUME,
    duckVolume: DEFAULT_DUCK_VOLUME,
    currentYtVolume: DEFAULT_BG_VOLUME,
    lastAppliedYtVolume: -1,
    ytGestureUnlocked: false,
    isRestoringYtVolume: false,
    lastDuckBadgeState: null,
    fineTuneOffsetSec: 0.0,
    latestSourceTimeSec: 0.0,
    currentVideoId: "",
    currentVideoUrl: "",
    currentVideoTitle: "",
    ytPlayer: null,
    ytApiReady: false,
    pendingCue: null,
    delayedPlayTimer: null,
    transcriptEntries: [], // Array of { timestamp: string, text: string }
    activeEntryEl: null,
    activeEntryData: null,
    liveRollingText: "",
    deferredInstallPrompt: null,
  };

  // -------------------------------------------------------------------------
  // Toast Helper
  // -------------------------------------------------------------------------
  function showToast(message, variant = "info", durationMs = 3600) {
    const toast = document.createElement("div");
    toast.className = `toast toast-${variant}`;
    const icon =
      variant === "error"
        ? "⚠️"
        : variant === "warn"
        ? "💡"
        : variant === "success"
        ? "✅"
        : "ℹ️";
    toast.innerHTML = `<span>${icon}</span><span></span>`;
    toast.lastElementChild.textContent = message;
    dom.toastContainer.appendChild(toast);

    setTimeout(() => {
      toast.style.opacity = "0";
      toast.style.transition = "opacity 0.22s ease";
      setTimeout(() => toast.remove(), 240);
    }, durationMs);
  }

  // -------------------------------------------------------------------------
  // YouTube URL Parsing Helpers
  // -------------------------------------------------------------------------
  function extractUrlCandidate(rawText) {
    if (!rawText) return "";
    const trimmed = rawText.trim();
    const urlMatch = trimmed.match(/https?:\/\/[^\s"'<>]+/i);
    if (urlMatch) return urlMatch[0];
    if (/^(www\.|m\.)?(youtube\.com|youtu\.be)\//i.test(trimmed)) {
      return "https://" + trimmed;
    }
    if (/^[a-zA-Z0-9_-]{11}$/.test(trimmed)) {
      return `https://www.youtube.com/watch?v=${trimmed}`;
    }
    return trimmed;
  }

  function parseYouTubeUrl(rawInput) {
    const candidate = extractUrlCandidate(rawInput);
    if (!candidate) return null;

    if (/^[a-zA-Z0-9_-]{11}$/.test(candidate)) {
      return {
        videoId: candidate,
        normalizedUrl: `https://www.youtube.com/watch?v=${candidate}`,
        startSeconds: 0,
      };
    }

    let parsed;
    try {
      parsed = new URL(candidate);
    } catch (_) {
      return null;
    }

    const host = parsed.hostname.replace(/^(www\.|m\.|music\.)/i, "").toLowerCase();
    let videoId = "";

    if (host === "youtu.be") {
      videoId = parsed.pathname.split("/").filter(Boolean)[0] || "";
    } else if (host === "youtube.com" || host === "youtube-nocookie.com") {
      if (parsed.pathname === "/watch") {
        videoId = parsed.searchParams.get("v") || "";
      } else {
        const parts = parsed.pathname.split("/").filter(Boolean);
        if (["shorts", "live", "embed", "v"].includes(parts[0]) && parts[1]) {
          videoId = parts[1];
        }
      }
    }

    videoId = videoId.substring(0, 11);
    if (!/^[a-zA-Z0-9_-]{11}$/.test(videoId)) {
      return null;
    }

    // Parse optional timestamp (?t=90 or ?t=1m30s or ?start=45)
    let startSeconds = 0;
    const tParam = parsed.searchParams.get("t") || parsed.searchParams.get("start") || "";
    if (tParam) {
      if (/^\d+$/.test(tParam)) {
        startSeconds = parseInt(tParam, 10);
      } else {
        const h = tParam.match(/(\d+)h/i);
        const m = tParam.match(/(\d+)m/i);
        const s = tParam.match(/(\d+)s/i);
        startSeconds =
          (h ? parseInt(h[1], 10) * 3600 : 0) +
          (m ? parseInt(m[1], 10) * 60 : 0) +
          (s ? parseInt(s[1], 10) : 0);
      }
    }

    return {
      videoId,
      normalizedUrl: `https://www.youtube.com/watch?v=${videoId}`,
      startSeconds,
    };
  }

  // -------------------------------------------------------------------------
  // YouTube IFrame Player Integration (Smart Auto-Ducking + Programmatic Sync)
  // -------------------------------------------------------------------------
  function updateYtLiveVolumeReadout(roundedVol, isDucking = false) {
    if (!dom.ytLiveVolBadge) return;
    dom.ytLiveVolBadge.textContent = `YT ${roundedVol}%`;
    dom.ytLiveVolBadge.classList.toggle("is-ducked", Boolean(isDucking));
  }

  function updateDuckStatusBadge(isDucking) {
    if (dom.ytLiveVolBadge) {
      dom.ytLiveVolBadge.classList.toggle("is-ducked", Boolean(isDucking));
    }
    if (!dom.duckStateBadge || state.lastDuckBadgeState === isDucking) return;
    state.lastDuckBadgeState = isDucking;
    if (isDucking) {
      dom.duckStateBadge.textContent = "🎙️ Voice Ducking";
      dom.duckStateBadge.classList.add("is-ducking");
      dom.duckStateBadge.classList.remove("is-bg");
    } else {
      dom.duckStateBadge.textContent = "🎵 Background Audio";
      dom.duckStateBadge.classList.remove("is-ducking");
      dom.duckStateBadge.classList.add("is-bg");
    }
  }

  function unmuteYouTubeOnUserGesture() {
    state.ytGestureUnlocked = true;
    state.isRestoringYtVolume = false;
    state.currentYtVolume = state.bgVolume;
    const initVol = Math.max(0, Math.min(100, Math.round(state.bgVolume)));
    state.lastAppliedYtVolume = initVol;
    updateYtLiveVolumeReadout(initVol, false);

    if (state.ytPlayer) {
      try {
        if (typeof state.ytPlayer.unMute === "function") {
          state.ytPlayer.unMute();
        }
        if (typeof state.ytPlayer.setVolume === "function") {
          state.ytPlayer.setVolume(initVol);
        }
      } catch (_) {}
    }
  }

  function initYouTubePlayer() {
    if (!window.YT || !window.YT.Player || state.ytPlayer) return;
    state.ytApiReady = true;

    state.ytPlayer = new window.YT.Player("yt-player", {
      width: "100%",
      height: "100%",
      playerVars: {
        autoplay: 0,
        mute: 0,
        controls: 1,
        playsinline: 1,
        rel: 0,
        modestbranding: 1,
        iv_load_policy: 3,
        origin: window.location.origin,
      },
      events: {
        onReady: () => {
          const initVol = Math.max(0, Math.min(100, Math.round(state.currentYtVolume)));
          try {
            if (state.ytGestureUnlocked || state.isRunning) {
              state.ytPlayer.unMute();
            }
            state.ytPlayer.setVolume(initVol);
            state.lastAppliedYtVolume = initVol;
          } catch (_) {}
          if (state.pendingCue) {
            const { videoId, startSeconds } = state.pendingCue;
            state.pendingCue = null;
            cueYouTubeVideo(videoId, startSeconds);
          }
        },
        onStateChange: (ev) => {
          if (ev.data === window.YT.PlayerState.PLAYING && (state.isRunning || state.ytGestureUnlocked)) {
            try {
              if (
                typeof state.ytPlayer.isMuted === "function" &&
                state.ytPlayer.isMuted() &&
                typeof state.ytPlayer.unMute === "function"
              ) {
                state.ytPlayer.unMute();
              }
              if (typeof state.ytPlayer.setVolume === "function") {
                state.ytPlayer.setVolume(Math.max(0, Math.min(100, Math.round(state.currentYtVolume))));
              }
            } catch (_) {}
          }
        },
      },
    });
  }

  // Hook global YouTube IFrame callback cleanly
  const prevYtReady = window.onYouTubeIframeAPIReady;
  window.onYouTubeIframeAPIReady = () => {
    if (typeof prevYtReady === "function") prevYtReady();
    initYouTubePlayer();
  };
  if (window.YT && window.YT.Player) {
    initYouTubePlayer();
  }

  function cueYouTubeVideo(videoId, startSeconds = 0) {
    dom.playerPlaceholder.classList.add("hidden");
    if (!state.ytPlayer || typeof state.ytPlayer.cueVideoById !== "function") {
      state.pendingCue = { videoId, startSeconds };
      return;
    }
    try {
      state.ytPlayer.cueVideoById({
        videoId,
        startSeconds: Math.max(0, startSeconds),
      });
      if (state.ytGestureUnlocked || state.isRunning) {
        if (typeof state.ytPlayer.unMute === "function") {
          state.ytPlayer.unMute();
        }
        const initVol = Math.max(0, Math.min(100, Math.round(state.bgVolume)));
        if (typeof state.ytPlayer.setVolume === "function") {
          state.ytPlayer.setVolume(initVol);
        }
        state.currentYtVolume = state.bgVolume;
        state.lastAppliedYtVolume = initVol;
        updateYtLiveVolumeReadout(initVol, false);
      }
    } catch (_) {}
  }

  function getVideoCurrentTime() {
    if (state.ytPlayer && typeof state.ytPlayer.getCurrentTime === "function") {
      return Number(state.ytPlayer.getCurrentTime()) || 0;
    }
    return 0;
  }

  function playVideoInInitialSync() {
    if (state.delayedPlayTimer) {
      clearTimeout(state.delayedPlayTimer);
      state.delayedPlayTimer = null;
    }

    const offset = state.fineTuneOffsetSec;
    const launchPlay = (seekForwardSec = 0) => {
      if (!state.ytPlayer || typeof state.ytPlayer.playVideo !== "function") return;
      try {
        if (typeof state.ytPlayer.unMute === "function") {
          state.ytPlayer.unMute();
        }
        if (typeof state.ytPlayer.setVolume === "function") {
          state.ytPlayer.setVolume(Math.max(0, Math.min(100, Math.round(state.currentYtVolume))));
        }
        if (seekForwardSec > 0.05) {
          const base = getVideoCurrentTime();
          state.ytPlayer.seekTo(base + seekForwardSec, true);
        }
        state.ytPlayer.playVideo();
      } catch (_) {}
    };

    if (offset < -0.05) {
      // Negative offset delays video relative to Sinhala audio
      state.delayedPlayTimer = setTimeout(() => {
        state.delayedPlayTimer = null;
        if (state.isRunning && !state.isAutoCatchingUp) {
          launchPlay(0);
        }
      }, Math.abs(offset) * 1000);
    } else {
      launchPlay(offset);
    }
  }

  function pauseYouTubeVideo() {
    if (state.ytPlayer && typeof state.ytPlayer.pauseVideo === "function") {
      try {
        state.ytPlayer.pauseVideo();
      } catch (_) {}
    }
  }

  function resumeYouTubeVideo() {
    if (state.ytPlayer && typeof state.ytPlayer.playVideo === "function") {
      try {
        if (typeof state.ytPlayer.unMute === "function") {
          state.ytPlayer.unMute();
        }
        if (typeof state.ytPlayer.setVolume === "function") {
          state.ytPlayer.setVolume(Math.max(0, Math.min(100, Math.round(state.currentYtVolume))));
        }
        state.ytPlayer.playVideo();
      } catch (_) {}
    }
  }

  // -------------------------------------------------------------------------
  // UI Status & Sync Helpers
  // -------------------------------------------------------------------------
  function setStatusPill(mode, label) {
    dom.statusPill.className = `status-pill status-${mode}`;
    dom.statusText.textContent = label;
  }

  function showSyncOverlay(text) {
    dom.syncOverlayText.textContent = text;
    dom.syncOverlay.classList.remove("hidden");
  }

  function hideSyncOverlay() {
    dom.syncOverlay.classList.add("hidden");
  }

  function updateSyncBadge(mode, text) {
    dom.syncStateBadge.className = "sync-badge";
    if (mode === "in-sync") dom.syncStateBadge.classList.add("in-sync");
    if (mode === "catching-up") dom.syncStateBadge.classList.add("catching-up");
    dom.syncStateBadge.textContent = text;
  }

  function formatTimestamp(totalSeconds) {
    const s = Math.max(0, Math.floor(totalSeconds || 0));
    const hrs = Math.floor(s / 3600);
    const mins = Math.floor((s % 3600) / 60);
    const secs = s % 60;
    if (hrs > 0) {
      return `${String(hrs).padStart(2, "0")}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
    }
    return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  }

  // -------------------------------------------------------------------------
  // Live Captions & Scrolling Sinhala Transcript Management
  // -------------------------------------------------------------------------
  function updateTranscriptButtons() {
    const totalLines = state.transcriptEntries.length + (state.activeEntryData ? 1 : 0);
    dom.transcriptCount.textContent = `${totalLines} ${totalLines === 1 ? "line" : "lines"}`;
    const hasContent = totalLines > 0;
    dom.copyTranscriptBtn.disabled = !hasContent;
    dom.saveTranscriptBtn.disabled = !hasContent;
    dom.clearTranscriptBtn.disabled = !hasContent;
    dom.transcriptEmpty.classList.toggle("hidden", hasContent);
  }

  function isTranscriptNearBottom() {
    const el = dom.transcriptList;
    return el.scrollHeight - el.scrollTop - el.clientHeight < 85;
  }

  function scrollTranscriptToBottom() {
    dom.transcriptList.scrollTop = dom.transcriptList.scrollHeight;
  }

  function updateLiveSubtitleDisplay(fragment) {
    state.liveRollingText = (state.liveRollingText + fragment).replace(/\s+/g, " ").trimStart();
    if (state.liveRollingText.length > LIVE_CAPTION_MAX_CHARS) {
      // Trim cleanly at a word boundary
      const sliced = state.liveRollingText.slice(-LIVE_CAPTION_MAX_CHARS);
      const firstSpace = sliced.indexOf(" ");
      state.liveRollingText = firstSpace > 0 ? "… " + sliced.slice(firstSpace + 1) : sliced;
    }
    dom.liveSubtitleText.classList.remove("placeholder-caption");
    dom.liveSubtitleText.textContent = state.liveRollingText;
  }

  function appendTranscriptFragment(textChunk, isFinished = false) {
    if (!textChunk) return;

    updateLiveSubtitleDisplay(textChunk);

    const shouldAutoScroll = isTranscriptNearBottom();

    if (!state.activeEntryData) {
      const ts = formatTimestamp(getVideoCurrentTime() || state.latestSourceTimeSec);
      state.activeEntryData = { timestamp: ts, text: "" };

      const item = document.createElement("div");
      item.className = "transcript-item active-line";

      const timeEl = document.createElement("span");
      timeEl.className = "transcript-time";
      timeEl.textContent = `[${ts}]`;

      const textEl = document.createElement("p");
      textEl.className = "transcript-text";
      textEl.lang = "si";

      item.appendChild(timeEl);
      item.appendChild(textEl);
      dom.transcriptList.appendChild(item);
      state.activeEntryEl = item;
    }

    state.activeEntryData.text += textChunk;
    const cleaned = state.activeEntryData.text.replace(/\s+/g, " ").trim();
    const pEl = state.activeEntryEl.querySelector(".transcript-text");
    if (pEl) pEl.textContent = cleaned;

    updateTranscriptButtons();
    if (shouldAutoScroll) {
      scrollTranscriptToBottom();
    }

    // Seal sentence on explicit finished flag or natural sentence end after reasonable clause length
    const endsWithSentencePunct = /[.?!।॥]\s*$/.test(textChunk);
    if (isFinished || (endsWithSentencePunct && cleaned.length >= 90)) {
      sealActiveTranscriptLine();
    }
  }

  function sealActiveTranscriptLine() {
    if (!state.activeEntryData) return;
    const cleaned = state.activeEntryData.text.replace(/\s+/g, " ").trim();
    if (cleaned) {
      state.transcriptEntries.push({
        timestamp: state.activeEntryData.timestamp,
        text: cleaned,
      });
      if (state.activeEntryEl) {
        state.activeEntryEl.classList.remove("active-line");
      }
    } else if (state.activeEntryEl) {
      state.activeEntryEl.remove();
    }

    state.activeEntryData = null;
    state.activeEntryEl = null;
    state.liveRollingText = "";
    updateTranscriptButtons();
  }

  function buildFullTranscriptText(includeHeader = false) {
    const lines = [...state.transcriptEntries];
    if (state.activeEntryData) {
      const liveClean = state.activeEntryData.text.replace(/\s+/g, " ").trim();
      if (liveClean) {
        lines.push({
          timestamp: state.activeEntryData.timestamp,
          text: liveClean,
        });
      }
    }
    if (lines.length === 0) return "";

    const body = lines.map((entry) => `[${entry.timestamp}] ${entry.text}`).join("\n\n");
    if (!includeHeader) return body;

    const header = [
      "YT Sinhala Pro — සිංහල හඬ පරිවර්තන පිටපත (Sinhala Transcript)",
      state.currentVideoTitle ? `Video: ${state.currentVideoTitle}` : null,
      state.currentVideoUrl ? `URL: ${state.currentVideoUrl}` : null,
      `Exported: ${new Date().toLocaleString()}`,
      "------------------------------------------------------------",
      "",
    ]
      .filter((x) => x !== null)
      .join("\n");

    return header + body + "\n";
  }

  async function copyAllTranscript() {
    const text = buildFullTranscriptText(false);
    if (!text) return;

    let copied = false;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      try {
        await navigator.clipboard.writeText(text);
        copied = true;
      } catch (_) {}
    }

    if (!copied) {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      try {
        copied = document.execCommand("copy");
      } catch (_) {}
      ta.remove();
    }

    if (copied) {
      dom.copyConfirmBadge.classList.remove("hidden");
      showToast("Full Sinhala transcript copied to clipboard!", "success", 2400);
      setTimeout(() => {
        dom.copyConfirmBadge.classList.add("hidden");
      }, 2300);
    } else {
      showToast("Could not access clipboard. Use Save .txt instead.", "warn");
    }
  }

  function saveTranscriptAsTxt() {
    const fullText = buildFullTranscriptText(true);
    if (!fullText) return;

    // Prepend UTF-8 BOM (\uFEFF) so Windows Notepad renders Sinhala Unicode cleanly
    const blob = new Blob(["\uFEFF" + fullText], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const slug = state.currentVideoId || "session";
    const datePart = new Date().toISOString().slice(0, 10);
    a.href = url;
    a.download = `yt-sinhala-transcript-${slug}-${datePart}.txt`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    showToast("Saved Sinhala transcript (.txt)", "success", 2400);
  }

  function clearTranscript() {
    state.transcriptEntries = [];
    state.activeEntryData = null;
    state.activeEntryEl = null;
    state.liveRollingText = "";

    Array.from(dom.transcriptList.querySelectorAll(".transcript-item")).forEach((n) => n.remove());
    dom.liveSubtitleText.textContent =
      "ආයුබෝවන්! සිංහල සජීවී හඬ පරිවර්තනය සහ උපසිරැසි මෙහි දිස්වනු ඇත...";
    dom.liveSubtitleText.classList.add("placeholder-caption");
    updateTranscriptButtons();
  }

  // -------------------------------------------------------------------------
  // WebSocket Translation Pipeline Client
  // -------------------------------------------------------------------------
  function buildWsUrl() {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    return `${proto}//${window.location.host}/ws/translate`;
  }

  function sendWsJson(payload) {
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify(payload));
    }
  }

  function closeWebSocket() {
    if (state.ws) {
      const sock = state.ws;
      state.ws = null;
      sock.onopen = null;
      sock.onmessage = null;
      sock.onerror = null;
      sock.onclose = null;
      try {
        if (sock.readyState === WebSocket.OPEN) {
          sock.send(JSON.stringify({ type: "stop" }));
        }
        sock.close();
      } catch (_) {}
    }
  }

  function startTranslationSession(overrideSeekSec = null) {
    // Unlock Web Audio & unmute YouTube player immediately inside user gesture
    audioEngine.ensureContext();
    unmuteYouTubeOnUserGesture();

    const parsed = parseYouTubeUrl(dom.urlInput.value);
    if (!parsed) {
      showToast("Please enter or paste a valid YouTube video URL.", "warn");
      dom.urlInput.focus();
      return;
    }

    dom.urlInput.value = parsed.normalizedUrl;
    dom.clearUrlBtn.classList.remove("hidden");

    const seekSeconds =
      overrideSeekSec !== null ? Math.max(0, overrideSeekSec) : parsed.startSeconds;

    // Tear down any existing session cleanly
    closeWebSocket();
    audioEngine.stopAndClear();
    if (state.delayedPlayTimer) {
      clearTimeout(state.delayedPlayTimer);
      state.delayedPlayTimer = null;
    }

    state.isRunning = true;
    state.isRestoringYtVolume = false;
    state.awaitingFirstAudio = true;
    state.isAutoCatchingUp = false;
    state.latestSourceTimeSec = seekSeconds;
    state.currentVideoId = parsed.videoId;
    state.currentVideoUrl = parsed.normalizedUrl;
    state.liveRollingText = "";
    updateDuckStatusBadge(false);

    // Cue YouTube player at bgVolume (paused until first Sinhala audio chunk arrives!)
    cueYouTubeVideo(parsed.videoId, seekSeconds);

    dom.startBtn.classList.add("hidden");
    dom.stopBtn.classList.remove("hidden");
    setStatusPill("connecting", "Connecting...");
    updateSyncBadge("waiting", "Waiting 1st Chunk");
    showSyncOverlay("Waiting for first Sinhala audio chunk to start video in exact sync...");

    const selectedVoice = dom.voiceSelect.value || "Aoede";
    const ws = new WebSocket(buildWsUrl());
    ws.binaryType = "arraybuffer";
    state.ws = ws;

    ws.onopen = () => {
      if (state.ws !== ws) return;
      sendWsJson({
        type: "start",
        url: parsed.normalizedUrl,
        voice: selectedVoice,
        seek_seconds: seekSeconds,
      });
    };

    ws.onmessage = (event) => {
      if (state.ws !== ws) return;

      // Binary frame: 24kHz 16-bit mono PCM Sinhala audio chunk
      if (event.data instanceof ArrayBuffer) {
        const scheduledDur = audioEngine.enqueuePcm16(event.data);

        // Initial Sync: trigger muted YouTube playback the moment first Sinhala audio plays!
        if (state.awaitingFirstAudio && scheduledDur > 0) {
          state.awaitingFirstAudio = false;
          hideSyncOverlay();
          setStatusPill("live", "Live • සිංහල");
          updateSyncBadge("in-sync", "In Sync");
          playVideoInInitialSync();
        }
        return;
      }

      // JSON control/transcript frame
      let msg;
      try {
        msg = JSON.parse(event.data);
      } catch (_) {
        return;
      }

      handleServerJsonMessage(msg);
    };

    ws.onerror = () => {
      if (state.ws !== ws) return;
      setStatusPill("error", "Connection Error");
    };

    ws.onclose = () => {
      if (state.ws !== ws) return;
      state.ws = null;
      if (state.isRunning) {
        state.isRunning = false;
        state.isRestoringYtVolume = true;
        updateDuckStatusBadge(false);
        dom.startBtn.classList.remove("hidden");
        dom.stopBtn.classList.add("hidden");
        hideSyncOverlay();
        sealActiveTranscriptLine();
        if (dom.statusText.textContent !== "Connection Error") {
          setStatusPill("idle", "Idle");
        }
      }
    };
  }

  function handleServerJsonMessage(msg) {
    switch (msg.type) {
      case "status": {
        if (msg.stage === "extracting") {
          setStatusPill("connecting", "Extracting Audio...");
          showSyncOverlay("Extracting YouTube stream & 403 bypass headers...");
        } else if (msg.stage === "connecting") {
          setStatusPill("connecting", "Connecting Gemini...");
          showSyncOverlay(msg.message || "Connecting to Gemini Live...");
        } else if (msg.stage === "buffering") {
          setStatusPill("connecting", "Translating...");
          showSyncOverlay("Waiting for first translated Sinhala phrase to start video...");
        } else if (msg.stage === "translating") {
          setStatusPill("live", "Live • සිංහල");
        } else if (msg.stage === "ended") {
          audioEngine.flushTail();
          sealActiveTranscriptLine();
          showToast("Video translation finished.", "success");
          setStatusPill("idle", "Completed");
        } else if (msg.stage === "stopped") {
          stopTranslationSession(false);
        }
        break;
      }

      case "video_info": {
        state.currentVideoTitle = msg.title || "YouTube Video";
        const channelPart = msg.channel ? ` • ${msg.channel}` : "";
        dom.videoTitleChip.textContent = `${state.currentVideoTitle}${channelPart}`;
        if (msg.model) {
          dom.modelBadge.textContent = msg.model;
        }
        dom.cookiesBadge.classList.toggle("hidden", !msg.cookies_active);
        break;
      }

      case "transcript": {
        appendTranscriptFragment(msg.text || "", Boolean(msg.finished));
        break;
      }

      case "turn_complete": {
        audioEngine.flushTail();
        sealActiveTranscriptLine();
        break;
      }

      case "sync_telemetry": {
        if (typeof msg.source_time === "number") {
          state.latestSourceTimeSec = msg.source_time;
        }
        break;
      }

      case "error": {
        setStatusPill("error", "Error");
        hideSyncOverlay();
        showToast(msg.message || "Translation pipeline error occurred.", "error", 5500);
        stopTranslationSession(false);
        break;
      }
    }
  }

  function stopTranslationSession(resetStatus = true) {
    state.isRunning = false;
    state.isRestoringYtVolume = true;
    state.awaitingFirstAudio = false;
    state.isAutoCatchingUp = false;
    if (state.delayedPlayTimer) {
      clearTimeout(state.delayedPlayTimer);
      state.delayedPlayTimer = null;
    }

    closeWebSocket();
    audioEngine.stopAndClear();
    updateDuckStatusBadge(false);
    pauseYouTubeVideo();
    hideSyncOverlay();
    sealActiveTranscriptLine();

    dom.startBtn.classList.remove("hidden");
    dom.stopBtn.classList.add("hidden");
    dom.audioWave.classList.remove("speaking");
    dom.bufferBadge.textContent = "Buffer: 0.0s";
    updateSyncBadge("idle", "Stopped");
    if (resetStatus) {
      setStatusPill("idle", "Ready");
    }
  }

  // -------------------------------------------------------------------------
  // Smart Sync Monitor Loop (Auto-Catchup > 6s & Buffer Telemetry)
  // -------------------------------------------------------------------------
  function computeExpectedVideoTime() {
    const queuedPlaybackSec = audioEngine.getQueuedSeconds();
    const queuedSourceEquivalent = queuedPlaybackSec * audioEngine.speed;
    const baseSource = state.latestSourceTimeSec > 0 ? state.latestSourceTimeSec : getVideoCurrentTime();
    return Math.max(
      0,
      baseSource - INTERPRETER_LOOKAHEAD_SEC - queuedSourceEquivalent + state.fineTuneOffsetSec
    );
  }

  function manualSyncNow() {
    if (!state.ytPlayer || typeof state.ytPlayer.seekTo !== "function") {
      showToast("Start a YouTube video first to sync playback.", "warn");
      return;
    }

    const targetTime = computeExpectedVideoTime();
    try {
      if (state.ytGestureUnlocked || state.isRunning) {
        if (typeof state.ytPlayer.unMute === "function") {
          state.ytPlayer.unMute();
        }
        if (typeof state.ytPlayer.setVolume === "function") {
          state.ytPlayer.setVolume(Math.max(0, Math.min(100, Math.round(state.currentYtVolume))));
        }
      }
      state.ytPlayer.seekTo(targetTime, true);
      if (state.isRunning && !state.awaitingFirstAudio && !state.isAutoCatchingUp) {
        state.ytPlayer.playVideo();
      }
    } catch (_) {}

    updateSyncBadge("in-sync", "Synced");
    showToast(`🔄 Synced video to ${formatTimestamp(targetTime)}`, "success", 2200);
  }

  function adjustFineTuneOffset(newOffsetSec) {
    const clamped = Math.max(-5, Math.min(5, Math.round(newOffsetSec * 2) / 2));
    const delta = clamped - state.fineTuneOffsetSec;
    state.fineTuneOffsetSec = clamped;

    dom.offsetSlider.value = String(clamped);
    const sign = clamped > 0 ? "+" : "";
    dom.offsetValue.textContent = `${sign}${clamped.toFixed(1)}s`;

    if (
      Math.abs(delta) >= 0.05 &&
      state.isRunning &&
      !state.awaitingFirstAudio &&
      state.ytPlayer &&
      typeof state.ytPlayer.seekTo === "function"
    ) {
      const shifted = Math.max(0, getVideoCurrentTime() + delta);
      try {
        state.ytPlayer.seekTo(shifted, true);
      } catch (_) {}
    }
  }

  setInterval(() => {
    const queued = audioEngine.getQueuedSeconds();
    dom.bufferBadge.textContent = `Buffer: ${queued.toFixed(1)}s`;
    dom.audioWave.classList.toggle("speaking", queued > 0.08);

    if (!state.isRunning || state.awaitingFirstAudio) return;

    // Auto-Catchup: pause YouTube video if Sinhala audio queue exceeds 6.0s behind real-time
    if (state.autoSyncEnabled) {
      if (!state.isAutoCatchingUp && queued > AUTO_SYNC_PAUSE_THRESHOLD_SEC) {
        state.isAutoCatchingUp = true;
        pauseYouTubeVideo();
        sendWsJson({ type: "flow_control", paused: true });
        updateSyncBadge("catching-up", "Auto-Catchup");
        showSyncOverlay(
          `Auto-Sync: Pausing video briefly while Sinhala audio catches up (${queued.toFixed(1)}s queued)...`
        );
      } else if (state.isAutoCatchingUp) {
        if (queued <= AUTO_SYNC_RESUME_THRESHOLD_SEC) {
          state.isAutoCatchingUp = false;
          hideSyncOverlay();
          sendWsJson({ type: "flow_control", paused: false });
          resumeYouTubeVideo();
          updateSyncBadge("in-sync", "In Sync");
        } else {
          dom.syncOverlayText.textContent = `Auto-Sync: Catching up Sinhala audio (${queued.toFixed(1)}s queued)...`;
        }
      }
    } else if (state.isAutoCatchingUp) {
      // Auto-Sync toggled OFF while paused for catchup -> resume immediately
      state.isAutoCatchingUp = false;
      hideSyncOverlay();
      sendWsJson({ type: "flow_control", paused: false });
      resumeYouTubeVideo();
      updateSyncBadge("in-sync", "Manual Sync");
    }
  }, 200);

  // -------------------------------------------------------------------------
  // Real-Time Smooth Audio Auto-Ducking Engine (80ms Loop)
  // -------------------------------------------------------------------------
  let lastDuckTickMs = performance.now();

  setInterval(() => {
    const nowMs = performance.now();
    const dt = Math.min(0.25, Math.max(0.02, (nowMs - lastDuckTickMs) / 1000));
    lastDuckTickMs = nowMs;

    const audioCtx = audioEngine.audioCtx;
    const isSinhalaSpeaking =
      state.isRunning &&
      state.autoDuckEnabled &&
      Boolean(audioCtx) &&
      audioCtx.currentTime < audioEngine.lastVoiceEndTime + DUCK_HOLD_SEC;

    updateDuckStatusBadge(isSinhalaSpeaking);

    if (!state.isRunning && !state.isRestoringYtVolume) {
      return;
    }

    const effectiveDuckVolume = Math.min(state.duckVolume, state.bgVolume);
    const targetVolume = isSinhalaSpeaking ? effectiveDuckVolume : state.bgVolume;
    const diff = targetVolume - state.currentYtVolume;

    if (Math.abs(diff) <= 0.35) {
      state.currentYtVolume = targetVolume;
      if (!state.isRunning) {
        state.isRestoringYtVolume = false;
      }
    } else {
      // Fast ~150ms attack when Sinhala voice starts, smooth ~700ms release when voice ends
      const tau = diff < 0 ? DUCK_ATTACK_TAU_SEC : DUCK_RELEASE_TAU_SEC;
      const alpha = 1 - Math.exp(-dt / tau);
      state.currentYtVolume += diff * alpha;
    }

    const rounded = Math.max(0, Math.min(100, Math.round(state.currentYtVolume)));
    if (rounded !== state.lastAppliedYtVolume) {
      state.lastAppliedYtVolume = rounded;
      updateYtLiveVolumeReadout(rounded, isSinhalaSpeaking);
      if (state.ytPlayer && typeof state.ytPlayer.setVolume === "function") {
        try {
          state.ytPlayer.setVolume(rounded);
        } catch (_) {}
      }
    }
  }, DUCK_LOOP_INTERVAL_MS);

  // -------------------------------------------------------------------------
  // One-Tap Clipboard Paste & Start
  // -------------------------------------------------------------------------
  async function handlePasteAndStart() {
    // Unlock Web Audio & unmute YouTube player right inside user tap before awaiting clipboard promise
    audioEngine.ensureContext();
    unmuteYouTubeOnUserGesture();

    if (!navigator.clipboard || typeof navigator.clipboard.readText !== "function") {
      showToast(
        "Clipboard access is unavailable in this browser context. Please long-press the input box to paste manually.",
        "warn",
        4500
      );
      dom.urlInput.focus();
      return;
    }

    let clipText = "";
    try {
      clipText = await navigator.clipboard.readText();
    } catch (_) {
      showToast(
        "Clipboard permission blocked. Allow clipboard access or paste the YouTube URL into the box manually.",
        "warn",
        4800
      );
      dom.urlInput.focus();
      return;
    }

    if (!clipText || !clipText.trim()) {
      showToast("Your clipboard is empty. Copy a YouTube link first!", "warn");
      dom.urlInput.focus();
      return;
    }

    const parsed = parseYouTubeUrl(clipText);
    if (!parsed) {
      showToast(
        "No valid YouTube URL found in clipboard. Copy a YouTube link and tap Paste & Start.",
        "warn",
        4200
      );
      dom.urlInput.focus();
      return;
    }

    dom.urlInput.value = parsed.normalizedUrl;
    dom.clearUrlBtn.classList.remove("hidden");
    showToast("YouTube link pasted — starting Sinhala interpreter...", "success", 2200);
    startTranslationSession();
  }

  // -------------------------------------------------------------------------
  // Event Listeners
  // -------------------------------------------------------------------------
  dom.pasteStartBtn.addEventListener("click", handlePasteAndStart);

  dom.startBtn.addEventListener("click", () => {
    unmuteYouTubeOnUserGesture();
    startTranslationSession();
  });

  dom.stopBtn.addEventListener("click", () => {
    stopTranslationSession(true);
  });

  dom.urlInput.addEventListener("input", () => {
    dom.clearUrlBtn.classList.toggle("hidden", !dom.urlInput.value.trim());
  });

  dom.urlInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      startTranslationSession();
    }
  });

  dom.clearUrlBtn.addEventListener("click", () => {
    dom.urlInput.value = "";
    dom.clearUrlBtn.classList.add("hidden");
    dom.urlInput.focus();
  });

  // Voice Selector: applies on start, and live-switches if already running
  dom.voiceSelect.addEventListener("change", () => {
    const newVoice = dom.voiceSelect.value;
    try {
      localStorage.setItem("yt_sinhala_voice", newVoice);
    } catch (_) {}

    if (state.isRunning) {
      const resumeAt = getVideoCurrentTime();
      showToast(`Switching interpreter voice to ${newVoice}...`, "info", 2400);
      startTranslationSession(resumeAt);
    }
  });

  // Sinhala Speech Speed Selector (0.85x, 1.0x, 1.15x, 1.3x)
  dom.speedButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const rate = parseFloat(btn.dataset.speed || "1.0");
      audioEngine.setSpeed(rate);
      dom.speedButtons.forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-checked", String(active));
      });
      dom.speedActiveHint.textContent = `Pitch-Locked ${rate}x`;
      try {
        localStorage.setItem("yt_sinhala_speed", String(rate));
      } catch (_) {}
    });
  });

  // Volume Control (Sinhala Voice GainNode, default 1.25 / 125%)
  function applyVoiceVolumeUi(vol) {
    const clamped = Math.max(0, Math.min(1.5, Number(vol)));
    audioEngine.setVolume(clamped);
    dom.volumeSlider.value = String(clamped);
    const pct = Math.round(clamped * 100);
    dom.volumeValue.textContent = `${pct}%`;
    dom.volumeIcon.textContent = pct === 0 ? "🔇" : pct < 55 ? "🔉" : "🔊";
  }

  dom.volumeSlider.addEventListener("input", () => {
    const vol = parseFloat(dom.volumeSlider.value);
    applyVoiceVolumeUi(vol);
    try {
      localStorage.setItem("yt_sinhala_voice_gain", String(vol));
    } catch (_) {}
  });

  // Smart Auto-Ducking Controls (Toggle, Background Music 0-100%, Speech Duck Level 0-40%)
  function applyAutoDuckToggleUi(enabled) {
    state.autoDuckEnabled = Boolean(enabled);
    if (dom.autoDuckToggle) {
      dom.autoDuckToggle.checked = state.autoDuckEnabled;
    }
    if (dom.duckLevelGroup) {
      dom.duckLevelGroup.classList.toggle("is-bypassed", !state.autoDuckEnabled);
    }
  }

  function applyBgVolumeUi(val) {
    const clamped = Math.max(0, Math.min(100, Math.round(Number(val))));
    state.bgVolume = clamped;
    if (dom.bgVolumeSlider) dom.bgVolumeSlider.value = String(clamped);
    if (dom.bgVolumeValue) dom.bgVolumeValue.textContent = `${clamped}%`;

    if (!state.isRunning && !state.isRestoringYtVolume) {
      state.currentYtVolume = clamped;
      state.lastAppliedYtVolume = clamped;
      updateYtLiveVolumeReadout(clamped, false);
      if (state.ytPlayer && typeof state.ytPlayer.setVolume === "function") {
        try {
          state.ytPlayer.setVolume(clamped);
        } catch (_) {}
      }
    }
  }

  function applyDuckVolumeUi(val) {
    const clamped = Math.max(0, Math.min(40, Math.round(Number(val))));
    state.duckVolume = clamped;
    if (dom.duckVolumeSlider) dom.duckVolumeSlider.value = String(clamped);
    if (dom.duckVolumeValue) dom.duckVolumeValue.textContent = `${clamped}%`;
  }

  if (dom.autoDuckToggle) {
    dom.autoDuckToggle.addEventListener("change", () => {
      applyAutoDuckToggleUi(dom.autoDuckToggle.checked);
      try {
        localStorage.setItem("yt_sinhala_autoduck", state.autoDuckEnabled ? "1" : "0");
      } catch (_) {}
      showToast(
        state.autoDuckEnabled
          ? `Smart Auto-Ducking ON (${state.bgVolume}% music → ${state.duckVolume}% speech)`
          : `Auto-Ducking OFF (YouTube stays at ${state.bgVolume}%)`,
        "info",
        2300
      );
    });
  }

  if (dom.bgVolumeSlider) {
    dom.bgVolumeSlider.addEventListener("input", () => {
      applyBgVolumeUi(parseInt(dom.bgVolumeSlider.value, 10));
      try {
        localStorage.setItem("yt_sinhala_bg_vol", String(state.bgVolume));
      } catch (_) {}
    });
  }

  if (dom.duckVolumeSlider) {
    dom.duckVolumeSlider.addEventListener("input", () => {
      applyDuckVolumeUi(parseInt(dom.duckVolumeSlider.value, 10));
      try {
        localStorage.setItem("yt_sinhala_duck_vol", String(state.duckVolume));
      } catch (_) {}
    });
  }

  // Auto-Sync Catchup Toggle
  dom.autoSyncToggle.addEventListener("change", () => {
    state.autoSyncEnabled = dom.autoSyncToggle.checked;
    showToast(
      state.autoSyncEnabled
        ? "Auto-Sync enabled (pauses video if Sinhala queue > 6s)"
        : "Auto-Sync disabled (manual sync mode)",
      "info",
      2400
    );
  });

  // Manual Sync Now & Fine-Tune Offset (-5s to +5s)
  dom.syncNowBtn.addEventListener("click", manualSyncNow);

  dom.offsetSlider.addEventListener("input", () => {
    adjustFineTuneOffset(parseFloat(dom.offsetSlider.value));
  });

  dom.offsetDecBtn.addEventListener("click", () => {
    adjustFineTuneOffset(state.fineTuneOffsetSec - 0.5);
  });

  dom.offsetIncBtn.addEventListener("click", () => {
    adjustFineTuneOffset(state.fineTuneOffsetSec + 0.5);
  });

  dom.offsetResetBtn.addEventListener("click", () => {
    adjustFineTuneOffset(0);
  });

  // Transcript Copy / Save / Clear
  dom.copyTranscriptBtn.addEventListener("click", copyAllTranscript);
  dom.saveTranscriptBtn.addEventListener("click", saveTranscriptAsTxt);
  dom.clearTranscriptBtn.addEventListener("click", clearTranscript);

  // Restore saved Voice & Speed preferences + Support Web Share Target (?url=... or ?text=...)
  function restorePreferencesAndShareParams() {
    try {
      const savedVoice = localStorage.getItem("yt_sinhala_voice");
      if (savedVoice && Array.from(dom.voiceSelect.options).some((o) => o.value === savedVoice)) {
        dom.voiceSelect.value = savedVoice;
      }
      const savedSpeed = localStorage.getItem("yt_sinhala_speed");
      if (savedSpeed) {
        const matchBtn = dom.speedButtons.find((b) => b.dataset.speed === savedSpeed);
        if (matchBtn) matchBtn.click();
      }
      const savedVoiceGain = localStorage.getItem("yt_sinhala_voice_gain");
      if (savedVoiceGain !== null && !Number.isNaN(parseFloat(savedVoiceGain))) {
        applyVoiceVolumeUi(parseFloat(savedVoiceGain));
      } else {
        applyVoiceVolumeUi(DEFAULT_VOICE_GAIN);
      }
      const savedAutoDuck = localStorage.getItem("yt_sinhala_autoduck");
      if (savedAutoDuck !== null) {
        applyAutoDuckToggleUi(savedAutoDuck === "1");
      } else {
        applyAutoDuckToggleUi(true);
      }
      const savedBgVol = localStorage.getItem("yt_sinhala_bg_vol");
      if (savedBgVol !== null && !Number.isNaN(parseInt(savedBgVol, 10))) {
        applyBgVolumeUi(parseInt(savedBgVol, 10));
      } else {
        applyBgVolumeUi(DEFAULT_BG_VOLUME);
      }
      const savedDuckVol = localStorage.getItem("yt_sinhala_duck_vol");
      if (savedDuckVol !== null && !Number.isNaN(parseInt(savedDuckVol, 10))) {
        applyDuckVolumeUi(parseInt(savedDuckVol, 10));
      } else {
        applyDuckVolumeUi(DEFAULT_DUCK_VOLUME);
      }
    } catch (_) {}

    const params = new URLSearchParams(window.location.search);
    const sharedInput = params.get("url") || params.get("text") || params.get("title") || "";
    if (sharedInput) {
      const parsed = parseYouTubeUrl(sharedInput);
      if (parsed) {
        dom.urlInput.value = parsed.normalizedUrl;
        dom.clearUrlBtn.classList.remove("hidden");
      }
    }
  }

  // Fetch Backend Runtime Health
  async function checkBackendHealth() {
    try {
      const res = await fetch("/api/health", { cache: "no-store" });
      if (!res.ok) return;
      const info = await res.json();
      if (info.model) {
        dom.modelBadge.textContent = info.model;
      }
      if (info.cookies_detected) {
        dom.cookiesBadge.classList.remove("hidden");
      }
      if (!info.api_key_configured) {
        showToast("Server note: GEMINI_API_KEY is not set yet.", "warn", 5000);
      }
    } catch (_) {}
  }

  // PWA Service Worker & Install Prompt
  function setupPwa() {
    if ("serviceWorker" in navigator) {
      window.addEventListener("load", () => {
        navigator.serviceWorker.register("/sw.js", { scope: "/" }).catch(() => {});
      });
    }

    window.addEventListener("beforeinstallprompt", (e) => {
      e.preventDefault();
      state.deferredInstallPrompt = e;
      dom.installPwaBtn.classList.remove("hidden");
    });

    dom.installPwaBtn.addEventListener("click", async () => {
      if (!state.deferredInstallPrompt) return;
      state.deferredInstallPrompt.prompt();
      try {
        await state.deferredInstallPrompt.userChoice;
      } catch (_) {}
      state.deferredInstallPrompt = null;
      dom.installPwaBtn.classList.add("hidden");
    });

    window.addEventListener("appinstalled", () => {
      state.deferredInstallPrompt = null;
      dom.installPwaBtn.classList.add("hidden");
      showToast("YT Sinhala Pro installed!", "success");
    });
  }

  restorePreferencesAndShareParams();
  checkBackendHealth();
  setupPwa();
})();
