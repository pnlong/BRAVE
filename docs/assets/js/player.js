(() => {
  const AUDIO_BASE = "assets/audio/";

  const domainSelect = document.getElementById("domain-select");
  const clipSelect = document.getElementById("clip-select");
  const playersRoot = document.getElementById("players");
  const statusEl = document.getElementById("demo-status");
  const sidechainToggle = document.getElementById("sidechain-toggle");
  const sidechainControl = document.getElementById("sidechain-control");

  /** @type {any} */
  let manifest = null;
  /** @type {HTMLAudioElement[]} */
  let audios = [];
  /** @type {number|null} */
  let rafId = null;
  let sidechainOn = true;

  function setStatus(msg) {
    if (statusEl) statusEl.textContent = msg || "";
  }

  function currentDomain() {
    return manifest.domains.find((d) => d.id === domainSelect.value);
  }

  function currentClip(domain) {
    return domain.clips.find((c) => c.id === clipSelect.value) || domain.clips[0];
  }

  function fillSelect(select, items, preferredId) {
    select.innerHTML = "";
    items.forEach((item) => {
      const opt = document.createElement("option");
      opt.value = item.id;
      opt.textContent = item.label;
      select.appendChild(opt);
    });
    if (preferredId && items.some((i) => i.id === preferredId)) {
      select.value = preferredId;
    }
  }

  function pauseOthers(active) {
    audios.forEach((audio) => {
      if (audio !== active && !audio.paused) {
        audio.pause();
      }
    });
  }

  function fileForTrack(clip, track) {
    if (track.sidechain && sidechainOn && clip.files[`${track.id}_sc`]) {
      return clip.files[`${track.id}_sc`];
    }
    return clip.files[track.id];
  }

  function specForTrack(clip, track) {
    if (!clip.specs) return null;
    if (track.sidechain && sidechainOn && clip.specs[`${track.id}_sc`]) {
      return clip.specs[`${track.id}_sc`];
    }
    return clip.specs[track.id] || null;
  }

  function formatTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) return "0:00";
    const s = Math.floor(sec);
    const m = Math.floor(s / 60);
    const r = s % 60;
    return `${m}:${r.toString().padStart(2, "0")}`;
  }

  function stopRaf() {
    if (rafId != null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
  }

  function tickPlayheads() {
    let anyPlaying = false;
    audios.forEach((audio) => {
      const card = audio.closest(".player");
      if (!card) return;
      const head = card.querySelector(".playhead");
      const timeEl = card.querySelector(".time");
      const dur = audio.duration;
      const t = audio.currentTime;
      if (head && Number.isFinite(dur) && dur > 0) {
        head.style.left = `${(t / dur) * 100}%`;
      }
      if (timeEl) {
        timeEl.textContent = `${formatTime(t)} / ${formatTime(dur)}`;
      }
      if (!audio.paused && !audio.ended) anyPlaying = true;
      const btn = card.querySelector(".play-btn");
      if (btn) {
        const playing = !audio.paused && !audio.ended;
        btn.setAttribute("aria-pressed", playing ? "true" : "false");
        btn.setAttribute("aria-label", playing ? "Pause" : "Play");
        btn.textContent = playing ? "Pause" : "Play";
      }
    });
    if (anyPlaying) {
      rafId = requestAnimationFrame(tickPlayheads);
    } else {
      rafId = null;
    }
  }

  function ensureRaf() {
    if (rafId == null) rafId = requestAnimationFrame(tickPlayheads);
  }

  function seekFromEvent(audio, viz, event) {
    const rect = viz.getBoundingClientRect();
    if (rect.width <= 0) return;
    const clientX = event.touches ? event.touches[0].clientX : event.clientX;
    const ratio = Math.min(1, Math.max(0, (clientX - rect.left) / rect.width));
    if (Number.isFinite(audio.duration) && audio.duration > 0) {
      audio.currentTime = ratio * audio.duration;
      ensureRaf();
    }
  }

  function bindSeek(audio, viz) {
    let dragging = false;

    const onDown = (event) => {
      dragging = true;
      viz.classList.add("is-seeking");
      seekFromEvent(audio, viz, event);
      event.preventDefault();
    };
    const onMove = (event) => {
      if (!dragging) return;
      seekFromEvent(audio, viz, event);
      event.preventDefault();
    };
    const onUp = () => {
      dragging = false;
      viz.classList.remove("is-seeking");
    };

    viz.addEventListener("mousedown", onDown);
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    viz.addEventListener("touchstart", onDown, { passive: false });
    window.addEventListener("touchmove", onMove, { passive: false });
    window.addEventListener("touchend", onUp);
  }

  function renderPlayers() {
    stopRaf();
    const domain = currentDomain();
    if (!domain || !domain.clips.length) {
      playersRoot.innerHTML = "<p class='hint'>No clips for this domain.</p>";
      return;
    }

    const clip = currentClip(domain);
    if (clipSelect.value !== clip.id) {
      clipSelect.value = clip.id;
    }

    const clipHasSc = Boolean(clip.has_sidechain);
    if (sidechainControl) {
      sidechainControl.hidden = !(manifest.sidechain_available && clipHasSc);
    }
    const useSc = Boolean(sidechainToggle && sidechainToggle.checked && clipHasSc);
    sidechainOn = useSc;

    playersRoot.innerHTML = "";
    audios = [];

    manifest.tracks.forEach((track) => {
      const file = fileForTrack(clip, track);
      if (!file) return;
      const spec = specForTrack(clip, track);

      const card = document.createElement("article");
      card.className = "player";
      card.dataset.track = track.id;

      const label = document.createElement("div");
      label.className = "label";

      const name = document.createElement("span");
      name.className = "name";
      name.textContent = track.label;

      const tag = document.createElement("span");
      tag.className = "tag";
      tag.textContent =
        track.sidechain && sidechainOn && clip.files[`${track.id}_sc`]
          ? "sidechain on"
          : domain.label;

      const transport = document.createElement("div");
      transport.className = "transport";

      const playBtn = document.createElement("button");
      playBtn.type = "button";
      playBtn.className = "play-btn";
      playBtn.setAttribute("aria-pressed", "false");
      playBtn.setAttribute("aria-label", "Play");
      playBtn.textContent = "Play";

      const timeEl = document.createElement("span");
      timeEl.className = "time";
      timeEl.textContent = "0:00 / 0:00";

      transport.append(playBtn, timeEl);
      label.append(name, tag, transport);

      const viz = document.createElement("div");
      viz.className = "viz";
      viz.setAttribute("role", "slider");
      viz.setAttribute("aria-label", `${track.label} spectrogram seek`);
      viz.setAttribute("aria-valuemin", "0");
      viz.setAttribute("aria-valuemax", "100");
      viz.setAttribute("aria-valuenow", "0");
      viz.tabIndex = 0;

      if (spec) {
        const img = document.createElement("img");
        img.className = "spec";
        img.src = AUDIO_BASE + spec;
        img.alt = `${track.label} spectrogram`;
        img.draggable = false;
        viz.appendChild(img);
      } else {
        viz.classList.add("viz-empty");
        const missing = document.createElement("span");
        missing.className = "viz-missing";
        missing.textContent = "No spectrogram";
        viz.appendChild(missing);
      }

      const playhead = document.createElement("div");
      playhead.className = "playhead";
      playhead.setAttribute("aria-hidden", "true");
      viz.appendChild(playhead);

      const audio = document.createElement("audio");
      audio.preload = "metadata";
      audio.src = AUDIO_BASE + file;
      audio.dataset.trackId = track.id;
      audio.addEventListener("play", () => {
        pauseOthers(audio);
        ensureRaf();
      });
      audio.addEventListener("pause", ensureRaf);
      audio.addEventListener("ended", ensureRaf);
      audio.addEventListener("loadedmetadata", () => {
        timeEl.textContent = `0:00 / ${formatTime(audio.duration)}`;
      });

      playBtn.addEventListener("click", async () => {
        try {
          if (audio.paused) {
            pauseOthers(audio);
            await audio.play();
          } else {
            audio.pause();
          }
        } catch (err) {
          console.error(err);
          setStatus("Playback failed — try again after interacting with the page.");
        }
      });

      viz.addEventListener("keydown", (event) => {
        if (!Number.isFinite(audio.duration) || audio.duration <= 0) return;
        const step = event.shiftKey ? 1.0 : 0.25;
        if (event.key === "ArrowLeft") {
          audio.currentTime = Math.max(0, audio.currentTime - step);
          ensureRaf();
          event.preventDefault();
        } else if (event.key === "ArrowRight") {
          audio.currentTime = Math.min(audio.duration, audio.currentTime + step);
          ensureRaf();
          event.preventDefault();
        } else if (event.key === " " || event.key === "Enter") {
          playBtn.click();
          event.preventDefault();
        }
      });

      bindSeek(audio, viz);

      card.append(label, viz, audio);
      playersRoot.appendChild(card);
      audios.push(audio);
    });

    const scNote =
      sidechainOn && clipHasSc ? " · loudness sidechain on" : " · sidechain off";
    setStatus(`${domain.label} · ${clip.label}${clipHasSc ? scNote : ""}`);
  }

  function preferredClipId(domain) {
    const shotgun = domain.clips.find((c) =>
      String(c.id).toLowerCase().startsWith("shotgun")
    );
    return shotgun?.id || domain.clips[0]?.id;
  }

  function onDomainChange() {
    const domain = currentDomain();
    fillSelect(clipSelect, domain.clips, preferredClipId(domain));
    renderPlayers();
  }

  function onSidechainToggle() {
    sidechainOn = Boolean(sidechainToggle && sidechainToggle.checked);
    renderPlayers();
  }

  async function init() {
    try {
      const res = await fetch(AUDIO_BASE + "manifest.json", { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      manifest = await res.json();
    } catch (err) {
      setStatus("Could not load audio manifest.");
      console.error(err);
      return;
    }

    if (!manifest.domains?.length) {
      setStatus("Manifest has no domains.");
      return;
    }

    sidechainOn = manifest.sidechain_default !== false;
    if (sidechainToggle) {
      sidechainToggle.checked = sidechainOn;
      sidechainToggle.addEventListener("change", onSidechainToggle);
    }

    fillSelect(domainSelect, manifest.domains, "babbling_brook");
    onDomainChange();

    domainSelect.addEventListener("change", onDomainChange);
    clipSelect.addEventListener("change", renderPlayers);
  }

  init();
})();
