(() => {
  const $ = id => document.getElementById(id);
  const drop = $("drop"), file = $("file"), player = $("player");
  let current = null, last = null;

  const show = (el, on) => { el.hidden = !on; };
  const err = m => { $("error").textContent = m; show($("error"), !!m); };

  function pick(f) {
    if (!f) return;
    err(""); show($("result"), false);
    current = f;
    player.src = URL.createObjectURL(f);
    $("fname").textContent = f.name + " (" + (f.size / 1048576).toFixed(1) + " MB)";
    show(drop, false); show($("preview"), true);
  }
  drop.addEventListener("click", () => file.click());
  drop.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") file.click(); });
  file.addEventListener("change", () => pick(file.files[0]));
  ["dragenter", "dragover"].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", e => pick(e.dataTransfer.files[0]));
  $("reset").addEventListener("click", () => {
    current = null; file.value = ""; player.removeAttribute("src"); player.load();
    show($("preview"), false); show(drop, true); show($("result"), false); err("");
  });

  $("go").addEventListener("click", async () => {
    if (!current) return;
    err(""); show($("result"), false); show($("busy"), true); $("go").disabled = true;
    const fd = new FormData();
    fd.append("video", current);
    fd.append("explain", $("explain").checked ? "1" : "0");
    try {
      const r = await fetch("/predict", { method: "POST", body: fd });
      const j = await r.json();
      if (!r.ok) throw new Error(j.error || "Request failed");
      render(j);
    } catch (e) { err(e.message); }
    finally { show($("busy"), false); $("go").disabled = false; }
  });

  const pct = x => (100 * x).toFixed(1) + "%";
  const fill = (id, x) => { $(id).style.width = Math.max(0, Math.min(100, x * 100)) + "%"; };

  function render(r) {
    last = r;
    const fake = r.decision === "FAKE";
    $("verdict").className = "card verdict " + (fake ? "fake" : "real");
    $("decision").textContent = fake ? "FAKE" : "REAL";
    $("decisionSub").textContent = fake
      ? "Manipulated " + (r.manipulated_modality === "video and audio" ? "video and audio" : r.manipulated_modality) + " detected"
      : "No manipulation detected";
    $("scoreTxt").textContent = r.score.toFixed(3);
    $("thrTxt").textContent = r.threshold.toFixed(3);
    fill("scoreFill", r.score); $("thrMark").style.left = (r.threshold * 100) + "%";

    const s = $("segs"); s.innerHTML = "";
    if (r.forged_segments_s.length) {
      r.forged_segments_s.forEach(([a, b]) => {
        const c = document.createElement("span"); c.className = "chip";
        c.textContent = a.toFixed(2) + " s – " + b.toFixed(2) + " s";
        c.onclick = () => { player.currentTime = a; player.play(); window.scrollTo({ top: 0, behavior: "smooth" }); };
        s.appendChild(c);
      });
    } else {
      const c = document.createElement("span"); c.className = "chip ok"; c.textContent = "No forged segment"; s.appendChild(c);
    }

    fill("vFill", r.video_score); $("vTxt").textContent = pct(r.video_score);
    fill("aFill", r.audio_score); $("aTxt").textContent = pct(r.audio_score);
    $("modTxt").textContent = fake
      ? "Highest-scoring stream decides which modality is reported as manipulated."
      : "Both streams score low, so neither is flagged.";
    fill("wvFill", r.weight.video); $("wvTxt").textContent = pct(r.weight.video);
    fill("waFill", r.weight.audio); $("waTxt").textContent = pct(r.weight.audio);

    if (r.explanation_png) { $("expImg").src = "data:image/png;base64," + r.explanation_png; show($("expCard"), true); }
    else show($("expCard"), false);

    const notes = [];
    if (!r.has_audio) notes.push("No usable audio track was found, so the audio branch saw silence. Treat this result with caution.");
    if (r.truncated) notes.push("The video is longer than the limit; only the first " + r.duration_s + " s were analysed.");
    if (r.explanation_error) notes.push("The explanation figure could not be created: " + r.explanation_error);
    $("notes").innerHTML = notes.map(n => '<div class="n">' + n.replace(/</g, "&lt;") + "</div>").join("");

    show($("result"), true);
    draw();
    $("result").scrollIntoView({ behavior: "smooth" });
  }

  // ---- timeline -----------------------------------------------------------
  const cv = $("tl");
  function draw() {
    if (!last) return;
    const r = last, dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = 150;
    cv.width = W * dpr; cv.height = H * dpr;
    const g = cv.getContext("2d"); g.scale(dpr, dpr);
    const L = 34, B = 22, pw = W - L - 8, ph = H - B - 8, dur = r.duration_s, n = r.timeline.length;
    const X = t => L + (t / dur) * pw, Y = p => 8 + (1 - p) * ph;
    g.clearRect(0, 0, W, H);
    g.fillStyle = "rgba(220,38,38,.14)";
    r.forged_segments_s.forEach(([a, b]) => g.fillRect(X(a), 8, X(b) - X(a), ph));
    g.strokeStyle = "#e3e7ee"; g.fillStyle = "#667085"; g.font = "11px system-ui"; g.lineWidth = 1;
    [0, .5, 1].forEach(p => { g.beginPath(); g.moveTo(L, Y(p)); g.lineTo(W - 8, Y(p)); g.stroke(); g.fillText(p.toFixed(1), 6, Y(p) + 4); });
    g.setLineDash([5, 4]); g.strokeStyle = "#dc2626"; g.beginPath(); g.moveTo(L, Y(.5)); g.lineTo(W - 8, Y(.5)); g.stroke(); g.setLineDash([]);
    const step = dur > 40 ? 10 : dur > 15 ? 5 : dur > 6 ? 2 : 1;
    for (let t = 0; t <= dur; t += step) g.fillText(t + "s", X(t) - 6, H - 6);
    g.beginPath(); g.lineWidth = 2; g.strokeStyle = "#3157d5";
    r.timeline.forEach((p, i) => { const x = X(i / (n - 1) * dur), y = Y(p); i ? g.lineTo(x, y) : g.moveTo(x, y); });
    g.stroke();
    if (player.duration) { g.strokeStyle = "#111"; g.lineWidth = 1.5; g.beginPath(); const x = X(Math.min(player.currentTime, dur)); g.moveTo(x, 8); g.lineTo(x, 8 + ph); g.stroke(); }
  }
  cv.addEventListener("click", e => {
    if (!last) return;
    const rect = cv.getBoundingClientRect(), L = 34, pw = rect.width - L - 8;
    const t = Math.max(0, Math.min(last.duration_s, (e.clientX - rect.left - L) / pw * last.duration_s));
    player.currentTime = t; window.scrollTo({ top: 0, behavior: "smooth" });
  });
  player.addEventListener("timeupdate", draw);
  window.addEventListener("resize", draw);
})();
