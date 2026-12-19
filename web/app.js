"use strict";

const el = id => document.getElementById(id);
const recording = JSON.parse(el("recording")?.textContent || "null");
const video = el("video");
const form = el("uploadForm");
const selector = el("example");
const seek = el("seek");
const toggle = el("toggle");
const bytes = 1024 * 1024;
const colors = {blue: "#3167dd", orange: "#f27730", green: "#259769"};
const reasons = {
  "document.missing_rule": "The guide gives no rule for this question.",
  "document.unverified_source": "The proposed rule could not be verified in the guide.",
  "document.unsupported_rule": "The wording of the rule could not be verified.",
  "document.conflicting_rules": "The guide contains conflicting requirements.",
  "document.invalid_output": "The reader did not return a valid requirement.",
  "video.invalid_output": "The observer did not return a valid result.",
  "video.unknown_window": "The observer cited an unknown video interval.",
  "video.not_observed": "No observation could be verified.",
  "video.no_detection": "No supported detection was found.",
  "video.weak_evidence": "The detection lacked enough supporting frames."
};
let review, interval, stopAt, urls = [], selected = "blue";
let exampleRequest = 0;

function mediaURL(encoded, type) {
  const bytes = Uint8Array.from(atob(encoded), ch => ch.charCodeAt(0));
  const url = URL.createObjectURL(new Blob([bytes], {type}));
  urls.push(url);
  return url;
}

function time(seconds) {
  if (!Number.isFinite(seconds)) return "--:--";
  return [Math.floor(seconds / 60), Math.floor(seconds % 60)]
    .map(v => String(v).padStart(2, "0")).join(":");
}

function timestamp(seconds) {
  const millis = Math.round(seconds * 1000);
  const part = String(millis % 1000).padStart(3, "0").replace(/0+$/, "");
  return time(millis / 1000) + (part ? "." + part : "");
}

function valueLabel(id, evidence) {
  const node = el(id);
  node.replaceChildren();
  if (evidence.value === null) {
    node.textContent = "Unverified";
  } else if (evidence.target.attribute === "count") {
    node.textContent = String(evidence.value);
  } else {
    const value = evidence.value;
    const spot = document.createElement("span");
    spot.className = "swatch";
    spot.style.backgroundColor = colors[value] || value;
    node.append(spot, value.charAt(0).toUpperCase() + value.slice(1));
  }
}

function explanation({requirement: rule, observation: seen, reasons: issues}) {
  if (issues.length) return issues.map(code => reasons[code] || code).join(" ");
  const {subject, attribute} = rule.target;
  if (attribute === "count") {
    return "Required count for " + subject + " is " + rule.value + ". Visible count is " + seen.value + ".";
  }
  if (rule.value === seen.value) {
    return "The " + subject + " is " + seen.value + ", as required by the guide.";
  }
  return "The guide requires " + rule.value + ". The " + subject + " in the video is " + seen.value + ".";
}

function status(message) {
  el("status").hidden = !message;
  el("status").textContent = message;
}

function release() {
  video.pause();
  urls.forEach(url => URL.revokeObjectURL(url));
  urls = [];
}

function show(data, files = null) {
  release();
  review = data.review;
  const {requirement: rule, observation: seen, verdict} = review;
  selected = files ? "custom" : selector.value;
  selector.value = selected;
  el("origin").hidden = false;
  el("origin").textContent = recording ? "Recorded inference" : files ? "Live inference" : "Scripted example";
  el("question").textContent = review.question;
  el("outcome").textContent = verdict;
  const kind = verdict === "Match" ? "check" : verdict === "Mismatch" ? "warn" : "info";
  el("verdict").dataset.kind = kind;
  el("verdictIcon").setAttribute("href", "#" + kind);
  el("explanation").textContent = explanation(review);
  valueLabel("expected", rule);
  valueLabel("observed", seen);

  const cited = Boolean(rule.page_id);
  el("pageLabel").textContent = cited ? "Page " + rule.page_id.slice(1) + " of " + data.page_count : "No citation";
  el("inspect").hidden = !cited;
  el("noPage").hidden = cited;
  el("pageHint").textContent = rule.status === "missing_rule"
    ? "Open the guide to check what it specifies."
    : "Open the PDF to check what the guide requires.";
  el("large").removeAttribute("src");
  if (cited) el("preview").src = "data:image/png;base64," + data.page_png_base64;
  else el("preview").removeAttribute("src");
  el("quote").textContent = rule.quote || "";

  if (files) {
    const pdf = files.guide.slice(0, files.guide.size, "application/pdf");
    urls = [URL.createObjectURL(pdf), URL.createObjectURL(files.video)];
  }
  const guide = recording ? mediaURL(data.pdf, "application/pdf")
    : files ? urls[0] : "/api/examples/" + selected + "/guide.pdf";
  el("open").href = guide + (cited ? "#page=" + rule.page_id.slice(1) : "");
  el("filename").textContent = files ? files.guide.name : "packing-guide.pdf";
  el("clipname").textContent = files ? files.video.name : "parcel.mp4";
  el("note").textContent = recording
    ? "Replay of saved model outputs on a synthetic clip. The guides are recreated from the demo templates. No model runs in this file."
    : files ? review.inference_revision + " · The video observer received a neutral question."
    : "Synthetic example with scripted observations. Change the guide to compare verdicts on the same clip.";
  interval = seen.window?.interval;
  stopAt = null;
  el("interval").textContent = interval
    ? timestamp(interval.start_s) + " – " + timestamp(interval.end_s) : "No interval";
  el("replay").hidden = !interval;
  el("replay").disabled = true;
  el("clock").textContent = "00:00";
  el("duration").textContent = "--:--";
  el("track").querySelector("i").hidden = true;
  seek.value = 0;
  video.onloadedmetadata = () => {
    el("replay").disabled = !interval;
    seek.max = video.duration;
    el("duration").textContent = time(video.duration);
    const bar = el("track").querySelector("i");
    bar.hidden = !interval;
    if (interval) {
      bar.style.left = (100 * interval.start_s / video.duration) + "%";
      bar.style.width = (100 * (interval.end_s - interval.start_s) / video.duration) + "%";
    }
    video.currentTime = interval ? (interval.start_s + interval.end_s) / 2 : 0;
    updateTime();
  };
  video.src = recording ? mediaURL(recording.clip, "video/mp4")
    : files ? urls[1] : "/assets/parcel.mp4";
  el("review").hidden = false;
  el("export").disabled = false;
  status("");
}

async function loadExample() {
  const request = ++exampleRequest;
  if (recording) {
    show(recording.examples[selector.value]);
    return;
  }
  selector.disabled = true;
  el("export").disabled = true;
  try {
    const response = await fetch("/api/examples/" + selector.value);
    if (!response.ok) throw new Error();
    const data = await response.json();
    if (request === exampleRequest) show(data);
  } catch {
    if (request !== exampleRequest) return;
    selector.value = selected;
    status("Could not load the example. Check the server and try again.");
  } finally {
    if (request === exampleRequest) {
      selector.disabled = false;
      el("export").disabled = !review;
    }
  }
}

function updateTime() {
  if (stopAt != null && video.currentTime >= stopAt) {
    video.pause();
    video.currentTime = stopAt;
    stopAt = null;
  }
  seek.value = video.currentTime;
  el("clock").textContent = time(video.currentTime);
  if (!video.paused && stopAt != null) requestAnimationFrame(updateTime);
}

async function play() {
  try {
    await video.play();
    updateTime();
  } catch {
    status("Playback failed. Open the source in a browser that supports H.264.");
  }
}

function togglePlayback() {
  stopAt = null;
  if (video.paused) play();
  else video.pause();
}

function setPlayerState() {
  toggle.setAttribute("aria-label", video.paused ? "Play video" : "Pause video");
  toggle.querySelector("use").setAttribute("href", video.paused ? "#play" : "#pause");
}

toggle.onclick = video.onclick = togglePlayback;
video.onpause = video.onplay = setPlayerState;
video.ontimeupdate = () => {
  if (stopAt == null || video.currentTime >= stopAt) updateTime();
};
video.onerror = () => status("This browser cannot play the source clip. Use an H.264-compatible browser.");
seek.oninput = () => {
  stopAt = null;
  video.currentTime = Number(seek.value);
  updateTime();
};
el("replay").onclick = () => {
  video.currentTime = interval.start_s;
  stopAt = interval.end_s;
  play();
};
el("fullscreen").onclick = async () => {
  if (document.fullscreenElement) await document.exitFullscreen();
  else if (el("player").requestFullscreen) await el("player").requestFullscreen();
  else if (video.webkitEnterFullscreen) video.webkitEnterFullscreen();
};

el("export").onclick = () => {
  const link = document.createElement("a");
  const blob = new Blob([JSON.stringify(review, null, 2)], {type: "application/json"});
  link.href = URL.createObjectURL(blob);
  link.download = "pagetoframe-" + (recording ? "recorded-" + selected : review.source) + ".json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};
el("inspect").onclick = () => {
  video.pause();
  el("large").src = el("preview").src;
  el("detail").showModal();
};
el("results").onclick = () => {
  video.pause();
  el("metrics").showModal();
};
el("new").onclick = () => {
  video.pause();
  el("files").showModal();
};
for (const close of document.querySelectorAll(".close")) {
  close.onclick = () => close.closest("dialog").close();
}
selector.onchange = loadExample;

form.onsubmit = async event => {
  event.preventDefault();
  const submit = form.querySelector("button");
  const feedback = el("feedback");
  const fields = new FormData(form);
  const guide = fields.get("guide"), clip = fields.get("video");
  submit.disabled = true;
  const dialog = el("files");
  dialog.querySelector(".close").disabled = true;
  dialog.oncancel = event => event.preventDefault();
  feedback.className = "";
  const start = performance.now();
  const elapsed = el("elapsed");
  elapsed.textContent = "0 s";
  elapsed.hidden = false;
  const timer = setInterval(() => {
    elapsed.textContent = Math.floor((performance.now() - start) / 1000) + " s";
  }, 1000);
  feedback.textContent = "Checking both files. The first request may take a minute while the models load.";
  try {
    if (guide.size > 8 * bytes || clip.size > 64 * bytes) throw new Error("Choose smaller files.");
    const response = await fetch("/api/verify", {method: "POST", body: fields});
    if (response.status === 401) throw new Error("Sign in again, then retry the upload.");
    const data = await response.json().catch(() => null);
    if (!response.ok || !data?.review) {
      if (typeof data?.detail === "string") throw new Error(data.detail);
      throw new Error(response.ok || response.status >= 500
        ? "No review was returned. Check the service before retrying."
        : "Check the PDF, video and question, then try again.");
    }
    // A delayed example must never replace the result of a completed upload.
    exampleRequest++;
    selector.disabled = false;
    show(data, {guide, video: clip});
    el("files").close();
    form.reset();
    feedback.textContent = "";
  } catch (error) {
    feedback.className = "error";
    feedback.textContent = error.message;
  } finally {
    clearInterval(timer);
    elapsed.hidden = true;
    submit.disabled = false;
    dialog.querySelector(".close").disabled = false;
    dialog.oncancel = null;
  }
};

async function checkService() {
  try {
    const response = await fetch("/api/health");
    if (!response.ok) throw new Error();
    const {mode} = await response.json();
    if (mode !== "inference") return;
    el("mode").textContent = "Live uploads enabled";
    el("mode").classList.add("live");
    form.hidden = false;
    el("setup").hidden = true;
  } catch {
    el("mode").textContent = "Server unavailable";
  }
}

if (recording) {
  el("mode").textContent = "Offline replay";
  el("new").hidden = true;
  el("project").hidden = false;
  document.querySelectorAll("header a[href='/']").forEach(a => a.href = "#question");
} else {
  checkService();
}
loadExample();
