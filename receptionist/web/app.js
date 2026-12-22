const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
};
const query = new URLSearchParams(location.search);
const token = query.get("token") || "";
let config, today, day, seen = new Set(), firstSchedule = true, recorded = false;

async function get(path) {
  if (recorded) return (await fetch(`demo/${path.split("?")[0]}.json`)).json();
  const response = await fetch(`api/${path}`, { headers: token ? { Authorization: `Bearer ${token}` } : {} });
  if (!response.ok) throw new Error(response.status);
  return response.json();
}

// ------------------------------------------------------------ waveform

const wave = $("wave"), ink = wave.getContext("2d");
const levels = { caller: new Array(90).fill(0), agent: new Array(90).fill(0) };
let now = { caller: 0, agent: 0 };
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;

function drawWave() {
  const ratio = devicePixelRatio || 1, w = wave.clientWidth, h = 112;
  if (wave.width !== Math.round(w * ratio)) { wave.width = w * ratio; wave.height = h * ratio; }
  ink.setTransform(ratio, 0, 0, ratio, 0, 0);
  ink.clearRect(0, 0, w, h);
  const n = levels.agent.length, gap = w / n;
  for (let i = 0; i < n; i++) {
    const up = Math.min(50, levels.agent[i] * 62), down = Math.min(50, levels.caller[i] * 62);
    ink.fillStyle = "#f2b544";
    ink.fillRect(i * gap, 55 - Math.max(up, 1), gap * 0.55, Math.max(up, 1));
    ink.fillStyle = "#7fd6b8";
    ink.fillRect(i * gap, 57, gap * 0.55, Math.max(down, 1));
  }
}
setInterval(() => {
  for (const who of ["caller", "agent"]) { levels[who].push(now[who]); levels[who].shift(); now[who] *= 0.55; }
  if (!calm) drawWave();
}, 50);
new ResizeObserver(drawWave).observe(wave);
const loudness = (pcm) => { let s = 0; for (const x of pcm) s += x * x; return Math.sqrt(s / pcm.length) * 3.2; };

// ------------------------------------------------------------ conversation

let lastAgent = null, lastWho = "";
function talk(who, text) {
  const list = $("talk");
  if (who === "agent" && lastWho === "agent") lastAgent.textContent += ` ${text}`;
  else {
    const line = el("li", who, text);
    line.lang = /[\u0900-\u097f]/.test(text) ? "hi" : "en";
    list.append(line);
    if (who === "agent") lastAgent = line;
  }
  lastWho = who;
  while (list.children.length > 60) list.firstChild.remove();
  const panel = list.parentElement;  // scroll the call, never the page
  panel.scrollTo({ top: list.offsetTop - panel.offsetTop + list.offsetHeight - panel.clientHeight + 90, behavior: calm ? "auto" : "smooth" });
}
function state(name, text) { $("dot").className = `dot ${name}`; $("state").textContent = text; }

const OUTCOMES = {
  booked: "Booked", rescheduled: "Moved", cancelled: "Cancelled", answered: "Question answered", handoff: "Passed to staff",
  callback: "Call-back noted", emergency: "Emergency", abandoned: "Hung up", in_progress: "On the line",
};

function onEvent(event) {
  if (event.type === "caller") { talk("caller", event.text); state("thinking", "Asha is thinking"); }
  if (event.type === "agent") { talk("agent", event.text); state("speaking", "Asha is speaking"); }
  if (event.type === "backchannel") { talk("aside", `“${event.text}”, heard as a nod. Asha keeps talking.`); lastWho = "agent"; }
  if (event.type === "interrupted") { lastAgent?.classList.add("cut"); lastWho = ""; state("listening", "Listening"); }
  if (event.type === "latency") facts.last = event.ms;
  if (event.type === "ended") {
    talk("aside", `Call ended. ${OUTCOMES[event.outcome] ?? event.outcome}.`);
    facts.counts = event.metrics;
  }
  showFacts();
  if (["agent", "ended"].includes(event.type)) refreshSoon();
}

const facts = {};
function showFacts() {
  const rows = [];
  if (facts.last) rows.push(["Last answer started after", `${(facts.last / 1000).toFixed(2)} s`]);
  if (facts.counts?.latency_p50_ms) rows.push(["Typical answer in this call", `${(facts.counts.latency_p50_ms / 1000).toFixed(2)} s`]);
  if (facts.counts) rows.push(["Interruptions, nods", `${facts.counts.interruptions}, ${facts.counts.backchannels}`]);
  $("facts").replaceChildren(...rows.flatMap(([k, v]) => [el("dt", "", k), el("dd", "", v)]));
}

// ------------------------------------------------------------ live call from the browser

let call = null;
class BrowserCall {
  async start(phone) {
    this.context = new AudioContext();
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    });
    await this.context.audioWorklet.addModule("mic.js");
    this.socket = new WebSocket(`${location.origin.replace("http", "ws")}/ws/call?phone=${phone}`);
    this.socket.binaryType = "arraybuffer";
    this.sources = new Set();
    this.playhead = 0;
    this.socket.onmessage = ({ data }) => (typeof data === "string" ? this.message(JSON.parse(data)) : this.play(new Int16Array(data)));
    this.socket.onclose = () => this.stop();
    await new Promise((ok, bad) => { this.socket.onopen = ok; this.socket.onerror = () => bad(new Error("The server did not answer.")); });
    const mic = new AudioWorkletNode(this.context, "mic");
    mic.port.onmessage = ({ data }) => {
      now.caller = Math.max(now.caller, loudness(Float32Array.from(new Int16Array(data), (x) => x / 32768)));
      if (this.socket.readyState === 1) this.socket.send(data);
    };
    this.context.createMediaStreamSource(this.stream).connect(mic);
    this.began = Date.now();
    this.tick = setInterval(() => {
      const s = Math.floor((Date.now() - this.began) / 1000);
      $("timer").textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
      if (this.context.currentTime > this.playhead && $("dot").classList.contains("speaking")) state("listening", "Listening");
    }, 200);
  }
  play(pcm) {
    const buffer = this.context.createBuffer(1, pcm.length, 8000), samples = buffer.getChannelData(0);
    for (let i = 0; i < pcm.length; i++) samples[i] = pcm[i] / 32768;
    const source = this.context.createBufferSource();
    source.buffer = buffer;
    source.connect(this.context.destination);
    this.playhead = Math.max(this.playhead, this.context.currentTime + 0.03);
    source.start(this.playhead);
    this.playhead += buffer.duration;
    this.sources.add(source);
    source.onended = () => this.sources.delete(source);
    now.agent = Math.max(now.agent, loudness(samples));
  }
  message(event) {
    if (event.type === "clear") { this.sources.forEach((s) => s.stop()); this.sources.clear(); this.playhead = 0; return; }
    if (event.type === "transfer") { talk("aside", "On a phone line, the call now rings at the reception."); return; }
    if (event.type === "hangup") return;
    onEvent(event);
    if (event.type === "ended") setTimeout(() => this.stop(), Math.max(0, this.playhead - this.context.currentTime) * 1000 + 200);
  }
  stop() {
    if (this.stopped) return;
    this.stopped = true;
    clearInterval(this.tick);
    this.stream?.getTracks().forEach((t) => t.stop());
    if (this.socket?.readyState < 2) this.socket.close();
    this.context.close();
    call = null;
    $("call").textContent = "Start a call";
    $("call").classList.remove("end");
    state("", "Ready");
    refreshSoon();
  }
}

$("call").onclick = async () => {
  if (call) return call.stop();
  $("talk").replaceChildren();
  lastWho = ""; facts.last = facts.counts = undefined; showFacts();
  $("tries").hidden = true;
  $("call").disabled = true;
  state("thinking", "Connecting");
  call = new BrowserCall();
  const mine = call;
  try {
    await mine.start($("phone").value.replace(/\D/g, ""));
    $("call").textContent = "Hang up";
    $("call").classList.add("end");
  } catch (error) {
    mine.stop();
    state("", error.name === "NotAllowedError" ? "Allow the microphone in your browser, then start again." : error.message);
  }
  $("call").disabled = false;
};

// ------------------------------------------------------------ recorded calls

const player = $("player");
async function recordings() {
  let list = [];
  try {
    const answer = await fetch("demo/recordings.json");
    if (answer.ok) list = await answer.json();
  } catch { return; }
  $("recordings").hidden = !list.length;
  $("recording-list").replaceChildren(...list.map((r) => {
    const button = el("button");
    button.append(el("b", "", r.title), el("span", "", `${Math.floor(r.seconds / 60)}:${String(Math.round(r.seconds % 60)).padStart(2, "0")}`));
    button.setAttribute("aria-pressed", "false");
    button.onclick = () => playRecording(r, button);
    return button;
  }));
}
let following = 0;
function playRecording(r, button) {
  const again = button.getAttribute("aria-pressed") === "true";
  document.querySelectorAll("#recording-list button").forEach((b) => b.setAttribute("aria-pressed", "false"));
  clearInterval(following);
  player.pause();
  if (again) return state("", "Ready");
  button.setAttribute("aria-pressed", "true");
  $("talk").replaceChildren();
  $("tries").hidden = true;
  lastWho = ""; facts.last = undefined; facts.counts = r.metrics; showFacts();
  player.src = `demo/${r.audio}`;
  player.play();
  let next = 0;
  following = setInterval(() => {
    const t = player.currentTime;
    while (next < r.turns.length && r.turns[next].at <= t) { talk(r.turns[next].who, r.turns[next].text); next++; }
    const i = Math.floor(t * 20);
    now.caller = Math.max(now.caller, (r.levels.caller[i] || 0) / 100);
    now.agent = Math.max(now.agent, (r.levels.agent[i] || 0) / 100);
    state(now.agent > now.caller ? "speaking" : "listening", now.agent > now.caller ? "Asha is speaking" : "Listening");
    $("timer").textContent = `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
    if (player.ended) { clearInterval(following); button.setAttribute("aria-pressed", "false"); talk("aside", `Call ended. ${OUTCOMES[r.outcome]}.`); state("", "Ready"); }
  }, 50);
}

// ------------------------------------------------------------ the desk

const pct = (x) => `${Math.round(x * 100)}%`;
function figures(o) {
  const items = [
    [o.calls, "calls answered in 14 days"],
    [o.handled_alone === null ? "–" : pct(o.handled_alone), "finished without staff"],
    [o.outcomes.booked || 0, "new appointments booked"],
    [o.after_hours, `calls outside reception hours, ${o.after_hours_booked} of them booked`],
  ];
  $("figures").replaceChildren(...items.map(([n, label]) => { const d = el("div"); d.append(el("b", "", n), el("span", "", label)); return d; }));
}

const NS = "http://www.w3.org/2000/svg";
const svg = (tag, attrs, text) => { const n = document.createElementNS(NS, tag); for (const k in attrs) n.setAttribute(k, attrs[k]); if (text !== undefined) n.textContent = text; return n; };
const hour = (h) => `${(h + 11) % 12 + 1} ${h < 12 ? "am" : "pm"}`;
function tip(node, text) {
  const box = $("tip");
  node.addEventListener("pointermove", (e) => { box.textContent = text; box.hidden = false; box.style.left = `${Math.min(e.clientX + 14, innerWidth - 270)}px`; box.style.top = `${e.clientY + 16}px`; });
  node.addEventListener("pointerleave", () => { box.hidden = true; });
}
function hours(o) {
  const W = Math.max(280, $("hours").clientWidth || 560), H = 190, base = 156, first = 7, last = 22, step = W / (last - first + 1);
  const top = Math.max(1, ...Object.values(o.by_hour));
  const chart = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Calls by hour of day" });
  const open = o.reception_hours.map((t) => { const [h, m] = t.split(":").map(Number); return (h + m / 60 - first) * step; });
  chart.append(svg("rect", { x: open[0], y: 0, width: open[1] - open[0], height: base, fill: "#e9efe9" }), svg("text", { x: open[0] + 8, y: 15 }, "Reception staffed"));
  chart.append(svg("line", { x1: 0, x2: W, y1: base, y2: base, stroke: "#b9c7c0" }));
  const peak = Object.entries(o.by_hour).sort((a, b) => b[1] - a[1])[0];
  for (let h = first; h <= last; h++) {
    const n = o.by_hour[h] || 0, x = (h - first) * step + 1, tall = (n / top) * 116, w = step - 2;
    if (n) chart.append(svg("path", { d: `M${x} ${base}V${base - tall + 4}q0 -4 4 -4H${x + w - 4}q4 0 4 4V${base}Z`, fill: "#1f7a63" }));
    if (peak && +peak[0] === h) chart.append(svg("text", { x: x + w / 2, y: base - tall - 6, "text-anchor": "middle" }, n));
    if (h % 3 === 0) chart.append(svg("text", { x: x + w / 2, y: base + 18, "text-anchor": "middle" }, hour(h)));
    const hit = svg("rect", { x: x - 1, y: 0, width: step, height: base, fill: "transparent" });
    tip(hit, `${hour(h)} to ${hour(h + 1)}: ${n} calls`);
    chart.append(hit);
  }
  $("hours").replaceChildren(chart);
  $("hours-note").textContent = `Calls by hour. ${o.after_hours} of ${o.calls} came when nobody was at the desk.`;
}
function outcomes(o) {
  const rows = Object.entries(o.outcomes).sort((a, b) => b[1] - a[1]), top = rows[0]?.[1] || 1;
  $("outcomes").replaceChildren(...rows.map(([name, n]) => {
    const row = el("div"), bar = el("i"), track = el("span");
    bar.style.width = `${(n / top) * 100}%`;
    track.append(bar);
    row.append(el("span", "", OUTCOMES[name] ?? name), track, el("em", "", n));
    return row;
  }));
}

const minutes = (t) => +t.slice(0, 2) * 60 + +t.slice(3);
const clock = (m) => `${(Math.floor(m / 60) + 11) % 12 + 1}:${String(m % 60).padStart(2, "0")}`;
function schedule(s) {
  $("day").textContent = new Date(`${s.day}T12:00`).toLocaleDateString("en-IN", { weekday: "long", day: "numeric", month: "long" });
  $("schedule").replaceChildren(...(s.open ? s.doctors.map((d) => {
    const row = el("div", "doctor"), head = el("div"), slots = el("div", "slots");
    head.append(el("b", "", d.name), el("small", "", d.specialty));
    d.sessions.forEach(([from, to], i) => {
      if (i) slots.append(el("div", "gap"));
      for (let m = minutes(from); m + d.slot_minutes <= minutes(to); m += d.slot_minutes) {
        const a = d.appointments.find((x) => minutes(x.start) === m);
        const slot = el("div", "slot");
        slot.append(el("span", "", clock(m)));
        if (a) {
          slot.classList.add(a.status === "held" ? "is-held" : a.source === "voice" ? "by-voice" : "by-desk");
          slot.append(el("span", "", a.status === "held" ? "on hold" : a.patient.split(" ")[0]));
          tip(slot, `${clock(m)}, ${a.status === "held" ? "on hold while the caller confirms" : `${a.patient}, ${a.phone}`}`);
          const key = `${a.id}${a.status}`;
          if (!seen.has(key) && !firstSchedule) slot.classList.add("new");
          seen.add(key);
        }
        slots.append(slot);
      }
    });
    row.append(head, slots);
    return row;
  }) : [el("p", "closed", "The clinic is closed on this day.")]));
  firstSchedule = false;
}

const REASON = { EMERGENCY: "Emergency reported on the phone" };
function callbacks(list) {
  $("callbacks").replaceChildren(...(list.length ? list.slice(0, 6).map((c) => {
    const row = el("div", `cb${c.reason === "EMERGENCY" ? " urgent" : ""}${c.done ? " done" : ""}`);
    const at = new Date(c.created_at).toLocaleString("en-IN", { day: "numeric", month: "short", hour: "numeric", minute: "2-digit" });
    row.append(el("b", "", c.phone || "Hidden number"), el("span", "why", REASON[c.reason] ?? c.reason[0].toUpperCase() + c.reason.slice(1)), el("span", "note", at));
    if (!recorded) {
      const b = el("button", "", c.done ? "Reopen" : "Done");
      b.onclick = async () => {
        await fetch(`api/callbacks/${c.id}`, { method: "POST", headers: { "Content-Type": "application/json", ...(token && { Authorization: `Bearer ${token}` }) }, body: JSON.stringify({ done: !c.done }) });
        refresh();
      };
      row.append(b);
    }
    return row;
  }) : [el("p", "note", "Nobody is waiting for a call.")]));
}
function calls(list) {
  const open = new Set([...document.querySelectorAll("#calls details[open]")].map((d) => d.dataset.id));
  $("calls").replaceChildren(...list.slice(0, 12).map((c) => {
    const box = el("details"), head = el("summary"), said = el("div", "said");
    box.dataset.id = c.id;
    box.open = open.has(c.id);
    head.append(
      el("span", "", new Date(c.started_at).toLocaleString("en-IN", { day: "numeric", month: "short", hour: "numeric", minute: "2-digit" })),
      el("span", "", c.phone), el("span", "", OUTCOMES[c.outcome] ?? c.outcome), el("span", "", `${Math.floor(c.seconds / 60)}:${String(Math.round(c.seconds % 60)).padStart(2, "0")}`));
    said.append(...c.turns.map((t) => el("p", t.who, t.text)));
    box.append(head, said);
    return box;
  }));
}

async function showDay() {
  if (recorded) return schedule((await get("schedules"))[day] ?? { day, open: false });
  schedule(await get(`schedule?day=${day}`));
}
function move(by) {
  const d = new Date(`${day}T12:00Z`);
  d.setUTCDate(d.getUTCDate() + by);
  day = d.toISOString().slice(0, 10);
  firstSchedule = true;
  showDay();
}
$("prev").onclick = () => move(-1);
$("next").onclick = () => move(1);

async function refresh() {
  const [o, c, b] = await Promise.all([get("overview"), get("calls"), get("callbacks")]);
  latest = o;
  figures(o); hours(o); outcomes(o); calls(c); callbacks(b);
  await showDay();
}
let latest = null;
addEventListener("resize", () => latest && hours(latest));
let soon = 0;
function refreshSoon() { clearTimeout(soon); soon = setTimeout(refresh, 250); }

function watch() {
  const socket = new WebSocket(`${location.origin.replace("http", "ws")}/ws/live?token=${encodeURIComponent(token)}`);
  // Calls from real phones appear here as they happen; a call from this page already shows its own words.
  socket.onmessage = ({ data }) => { const e = JSON.parse(data); if (!call && !e.call_id.startsWith("web-")) onEvent(e); };
  socket.onclose = () => setTimeout(watch, 3000);
}

async function start() {
  try { config = await get("config"); } catch { recorded = true; config = await get("config"); }
  today = day = config.today;
  $("clinic").textContent = config.clinic;
  $("subtitle").textContent = `Front desk, answered by ${config.assistant}`;
  $("modes").textContent = recorded ? "Recorded calls, simulated clinic data" : `Speech: ${config.speech === "sarvam" ? "Sarvam AI" : "on this computer"}. Dialogue: ${config.brain === "claude" ? "Claude" : "rules"}.`;
  $("fine").textContent = config.note || "";
  if (recorded) {
    $("line-title").textContent = "Listen to Asha";
    $("line-help").textContent = "Pick a call below. To talk to her yourself, run the project on your computer.";
    $("call").parentElement.hidden = true;
  } else {
    $("tries").replaceChildren("Try saying ", el("b", "", "“मुझे दाँत में दर्द है, कल शाम को दिखाना है”"), ", then change your mind: ", el("b", "", "“नहीं, परसों”"), ".");
    watch();
  }
  await Promise.all([refresh(), recordings()]);
}
start();
