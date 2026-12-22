const $ = id => document.getElementById(id);
const role = location.pathname === "/branch" ? "branch" : "hq";
const labels = {monitoring: "Live monitoring", recording: "Session recording", inference: "SOP live inference"};
const choices = Array(4).fill("");
const tiles = [];
const sessions = new Map();
const pending = new Map();
let devices = [];
let ice = [];
let layout = 1;
let activeSlot = 0;
let selectedMachine = "";
let signedIn = false;
let socket;
let call;
let retry = 1000;
let noticeTimer;
let generation = 0;

function element(tag, content, className) {
  const node = document.createElement(tag);
  if (content !== undefined) node.textContent = content;
  if (className) node.className = className;
  return node;
}

function notify(message) {
  $("notice").textContent = message;
  $("notice").hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => $("notice").hidden = true, 6500);
}

function badge(node, text, online = false) {
  node.textContent = text;
  node.classList.toggle("online", online);
}

async function api(path, body) {
  const response = await fetch("/monitoring/" + path, body === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body),
  });
  const result = await response.json();
  if (!response.ok) {
    const error = new Error(result.detail || "Request failed");
    error.status = response.status;
    throw error;
  }
  return result;
}

function identity() {
  return globalThis.crypto?.randomUUID?.() ?? `p-${Array.from(crypto.getRandomValues(new Uint32Array(4)), value => value.toString(16)).join("-")}`;
}

function signal(message) {
  if (socket?.readyState !== WebSocket.OPEN) return false;
  socket.send(JSON.stringify(message));
  return true;
}

function splitChoice(key) {
  const [machine, camera] = key.split("/");
  const device = devices.find(item => item.machine === machine);
  return [device, device?.state?.cameras?.find(item => item.id === camera)];
}

function registeredCameras() {
  return devices.flatMap(device => (device.state?.cameras || []).map(camera => [device, camera]));
}

function displayName(device, camera) {
  return [camera.appraiser, camera.label, device.label].filter(Boolean).join(" · ");
}

function renderDevices() {
  const list = $("devices");
  const query = $("search").value.trim().toLowerCase();
  const appraiser = $("appraisers").value;
  const items = [];
  for (const device of devices) {
    const cameras = device.state?.cameras || [];
    if (![device.machine, device.label, device.branch].join(" ").toLowerCase().includes(query)) continue;
    if (appraiser && !cameras.some(camera => camera.appraiser === appraiser)) continue;
    const item = element("li");
    const button = element("button", undefined, "device");
    const line = element("span", undefined, "device-head");
    const status = element("span", undefined, "pill");
    badge(status, !device.enabled ? "Disabled" : device.online ? "Online" : "Offline", device.online);
    line.append(element("strong", device.label), status);
    button.append(line, element("small", `${device.branch} / ${device.machine}`));
    button.setAttribute("aria-pressed", String(selectedMachine === device.machine));
    button.addEventListener("click", () => {
      selectedMachine = device.machine;
      const first = cameras.find(camera => !appraiser || camera.appraiser === appraiser);
      if (first) choices[activeSlot] = `${device.machine}/${first.id}`;
      else choices[activeSlot] = "";
      render();
    });
    item.append(button);
    items.push(item);
  }
  list.replaceChildren(...(items.length ? items : [element("li", "No devices match", "muted")]));
  const names = [...new Set(registeredCameras().map(([, camera]) => camera.appraiser).filter(Boolean))].sort();
  updateOptions($("appraisers"), [["", "All appraisers"], ...names.map(name => [name, name])]);
  badge($("online-count"), `${devices.filter(item => item.online).length} online`);
  const selected = devices.find(device => device.machine === selectedMachine);
  $("device-settings").hidden = !selected;
  if (selected) {
    const name = $("device-name");
    if (name.dataset.machine !== selected.machine || document.activeElement !== name) {
      name.value = selected.label;
      name.dataset.machine = selected.machine;
    }
    $("device-toggle").textContent = selected.enabled ? "Disable device" : "Enable device";
  }
}

function updateOptions(select, items) {
  const signature = JSON.stringify(items);
  if (select.dataset.signature === signature) return;
  const previous = select.value;
  select.replaceChildren(...items.map(([value, label]) => new Option(label, value)));
  select.value = items.some(([value]) => value === previous) ? previous : items[0][0];
  select.dataset.signature = signature;
}

function addTile(index) {
  const tile = element("article", undefined, "tile panel");
  const heading = element("div", undefined, "heading");
  const select = element("select");
  const full = element("button", "Full screen");
  const focus = element("button", "Controls");
  const viewer = element("div", undefined, "viewer");
  const video = element("video");
  const message = element("span", "Select a camera");
  select.setAttribute("aria-label", `Camera ${index + 1}`);
  select.addEventListener("change", () => {
    choices[index] = select.value;
    activeSlot = index;
    const [device] = splitChoice(select.value);
    if (device) selectedMachine = device.machine;
    render();
  });
  focus.addEventListener("click", () => {
    activeSlot = index;
    const [device] = splitChoice(select.value);
    if (device) selectedMachine = device.machine;
    render();
  });
  full.addEventListener("click", async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await tile.requestFullscreen();
    } catch {
      notify("Full screen is unavailable in this browser");
    }
  });
  video.autoplay = true;
  video.muted = true;
  video.playsInline = true;
  heading.append(select, focus, full);
  viewer.append(video, message);
  tile.append(heading, viewer);
  $("tiles").append(tile);
  return {tile, select, focus, video, message, id: null, key: "", nextAttempt: 0};
}

function showTile(tile, text) {
  tile.message.textContent = text;
  tile.message.hidden = !text;
}

function clearTile(tile) {
  if (tile.id) endSession(tile.id, true);
  tile.key = "";
  if (tile.video.srcObject) tile.video.srcObject = null;
}

function reconcileTile(index, cameraChoices) {
  const tile = tiles[index];
  tile.tile.hidden = index >= layout;
  if (index >= layout) {
    clearTile(tile);
    return;
  }
  const key = choices[index];
  const [device, camera] = splitChoice(key);
  const selected = device && camera && !cameraChoices.some(([value]) => value === key)
    ? [[key, displayName(device, camera)]] : [];
  updateOptions(tile.select, [["", "Select a camera"], ...selected, ...cameraChoices]);
  tile.select.value = key;
  tile.focus.setAttribute("aria-pressed", String(index === activeSlot));
  if (tile.key !== key) {
    clearTile(tile);
    tile.key = key;
    tile.nextAttempt = 0;
  }
  if (!device || !camera || !device.online || !camera.monitoring || !camera.available || socket?.readyState !== WebSocket.OPEN) {
    if (tile.id) endSession(tile.id, true);
    showTile(tile, !key ? "Select a camera" : !device?.online ? "Branch offline" :
      !camera?.monitoring ? "Live monitoring is off" : !camera?.available ? "Waiting for camera" : "Connecting");
    return;
  }
  if (!tile.id && Date.now() >= tile.nextAttempt) {
    const id = identity();
    tile.id = id;
    showTile(tile, "Connecting to camera");
    sessions.set(id, {kind: "video", tile, pc: null, timer: setTimeout(() => endSession(id, true, "Connection timed out"), 22000)});
    signal({type: "open", id, machine: device.machine, kind: "video", camera: camera.id});
  }
}

function makeControl(key, label, value, detail, onClick, disabled) {
  const button = element("button");
  button.dataset.control = key;
  button.setAttribute("aria-pressed", String(Boolean(value)));
  button.append(element("strong", label), element("small", detail));
  button.disabled = disabled;
  button.addEventListener("click", onClick);
  return button;
}

function renderControls() {
  const [slotDevice, camera] = splitChoice(choices[activeSlot]);
  const device = slotDevice || devices.find(machine => machine.machine === selectedMachine);
  $("device-controls").hidden = !device;
  if (!device) return;
  $("control-title").textContent = camera ? displayName(device, camera) : device.label;
  badge($("control-status"), !device.enabled ? "Disabled" : device.online ? "Online" : "Offline", device.online);
  const sop = device.state?.sop;
  const agent = device.state?.agent;
  const connected = device.online && socket?.readyState === WebSocket.OPEN;
  const items = [];
  for (const [feature, label] of Object.entries(labels)) {
    const hasPending = [...pending.values()].some(item => item.feature === feature && item.machine === device.machine &&
      (feature === "inference" || item.camera === camera?.id));
    const value = feature === "inference" ? sop?.enabled : feature === "monitoring" ? camera?.monitoring : camera?.recording?.active;
    let detail = value ? "On" : "Off";
    if (!device.online) detail = value ? "Last reported on" : "Last reported off";
    else if (feature === "recording" && camera?.recording?.error) detail = "Recording error";
    else if (feature === "recording" && camera?.recording?.finalizing) detail = "Finalizing";
    else if (feature === "inference") detail = sop?.available ? `${detail} · ${sop.state}` : "SOP unavailable";
    else if (!camera) detail = "Select a camera";
    items.push(makeControl(feature, label, value, hasPending ? "Awaiting branch" : detail, () => {
      const id = identity();
      const command = {type: "control", id, machine: device.machine, camera: camera?.id, feature, value: !value};
      if (signal(command)) {
        command.timer = setTimeout(() => settle(id, false, "Branch confirmation timed out"), 14000);
        pending.set(id, command);
        renderControls();
      }
    }, !connected || hasPending || (feature === "inference" ? !sop?.available : !camera)));
  }
  items.push(makeControl("audio", "Audio call", Boolean(call), call ? "Call in progress" : "Call branch", () => startCall(device), !connected || Boolean(call)));
  const grid = $("control-grid");
  const focus = document.activeElement?.dataset.control;
  grid.replaceChildren(...items);
  if (focus) items.find(button => button.dataset.control === focus)?.focus({preventScroll: true});
  $("metrics").textContent = [
    camera ? `Capture ${camera.fps} FPS` : "",
    camera?.recording?.active ? `Recording ${camera.recording.fps} FPS · ${camera.recording.dropped} dropped` : "",
    sop?.analysis_fps != null ? `SOP ${sop.analysis_fps} FPS` : "",
    agent ? `Agent CPU ${agent.cpu}% · RAM ${agent.ram_mib} MiB` : "",
  ].filter(Boolean).join("  |  ");
}

function renderBranch() {
  const device = devices[0];
  if (!device) return;
  $("workspace-title").textContent = device.label;
  $("workspace-subtitle").textContent = `${device.branch} / ${device.machine} · ${device.online ? "Agent online" : "Agent offline"}`;
  const nodes = (device.state?.cameras || []).map(camera => {
    const card = element("div");
    card.append(element("h2", [camera.label, camera.appraiser].filter(Boolean).join(" · ")),
      element("p", `${camera.available ? "Camera available" : "Waiting for camera"} · ${camera.recording?.active ? "Recording" : "Recording off"}`, "muted"));
    return card;
  });
  const sop = device.state?.sop;
  if (sop) nodes.push(element("p", `SOP · ${sop.enabled ? "Enabled" : "Off"} · ${sop.state}`, "muted"));
  $("branch-cameras").replaceChildren(...nodes);
}

function render() {
  if (!signedIn) return;
  if (role === "branch") {
    renderBranch();
    return;
  }
  const appraiser = $("appraisers").value;
  const cameraChoices = registeredCameras().filter(([, camera]) => !appraiser || camera.appraiser === appraiser)
    .map(([device, camera]) => [`${device.machine}/${camera.id}`, displayName(device, camera)]);
  renderDevices();
  $("workspace-subtitle").textContent = selectedMachine ? `Selected machine: ${selectedMachine}` : "Select a device or choose an appraiser";
  $("tiles").dataset.layout = layout;
  for (let index = 0; index < tiles.length; index++) reconcileTile(index, cameraChoices);
  renderControls();
}

function settle(id, ok, message) {
  const item = pending.get(id);
  if (item) {
    clearTimeout(item.timer);
    pending.delete(id);
    if (!ok || message) notify(message || "Branch rejected the change");
    refresh();
  }
}

function waitForIce(pc) {
  if (pc.iceGatheringState === "complete") return Promise.resolve();
  return new Promise(resolve => {
    const complete = () => {
      clearTimeout(timer);
      pc.removeEventListener("icegatheringstatechange", changed);
      resolve();
    };
    const changed = () => {
      if (pc.iceGatheringState === "complete") complete();
    };
    const timer = setTimeout(complete, 6500);
    pc.addEventListener("icegatheringstatechange", changed);
  });
}

function makePeer(id, session) {
  const pc = new RTCPeerConnection({iceServers: ice});
  session.pc = pc;
  pc.addEventListener("track", event => {
    const stream = event.streams[0] || new MediaStream([event.track]);
    if (session.kind === "video") {
      session.tile.video.srcObject = stream;
      session.tile.video.onplaying = () => showTile(session.tile, "");
    } else {
      const audio = $("remote-audio");
      audio.srcObject = stream;
      audio.play().catch(() => audio.controls = true);
    }
  });
  pc.addEventListener("connectionstatechange", () => {
    if (pc.connectionState === "connected") {
      clearTimeout(session.timer);
      clearTimeout(session.disconnectTimer);
      if (session.kind === "audio") $("call-state").textContent = "Connected";
    } else if (pc.connectionState === "failed") endSession(id, true, "Media connection failed");
    else if (pc.connectionState === "disconnected") {
      session.disconnectTimer = setTimeout(() => endSession(id, true, "Media connection interrupted"), 4500);
    }
  });
  if (session.kind === "audio") for (const track of session.stream.getAudioTracks()) pc.addTrack(track, session.stream);
  return pc;
}

async function offer(id, session) {
  const pc = makePeer(id, session);
  if (session.kind === "video") pc.addTransceiver("video", {direction: "recvonly"});
  await pc.setLocalDescription(await pc.createOffer());
  await waitForIce(pc);
  if (sessions.has(id)) signal({type: "offer", id, sdp: pc.localDescription.sdp});
}

function endSession(id, tellPeer, reason) {
  const session = sessions.get(id);
  if (!session) return;
  sessions.delete(id);
  clearTimeout(session.timer);
  clearTimeout(session.disconnectTimer);
  session.pc?.close();
  if (tellPeer) signal({type: "left", id, message: reason});
  if (session.kind === "video") {
    session.tile.id = null;
    session.tile.video.srcObject = null;
    session.tile.nextAttempt = Date.now() + 3500;
    showTile(session.tile, reason || "Camera disconnected");
  } else {
    session.stream?.getTracks().forEach(track => track.stop());
    $("remote-audio").srcObject = null;
    $("remote-audio").controls = false;
    if (call?.id === id) call = null;
    $("call").hidden = true;
    if (reason && reason !== "Session ended") notify(reason);
    if (role === "hq") renderControls();
  }
}

async function microphone() {
  if (!navigator.mediaDevices?.getUserMedia) throw new Error("Microphone access requires localhost or HTTPS");
  return navigator.mediaDevices.getUserMedia({audio: true, video: false});
}

function callPanel(title, text, incoming) {
  $("call").hidden = false;
  $("call-title").textContent = title;
  $("call-state").textContent = text;
  $("accept").hidden = !incoming;
  $("hangup").textContent = incoming ? "Decline" : "End call";
}

async function startCall(device) {
  const id = identity();
  const session = {id, kind: "audio"};
  call = session;
  sessions.set(id, session);
  callPanel(`Audio call · ${device.label}`, "Waiting for microphone permission", false);
  renderControls();
  try {
    const stream = await microphone();
    if (!sessions.has(id)) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    session.stream = stream;
    if (!signal({type: "open", id, kind: "audio", machine: device.machine})) throw new Error("Central connection unavailable");
    $("call-state").textContent = "Calling branch operator";
    session.timer = setTimeout(() => endSession(id, true, "Call unanswered"), 35000);
  } catch (error) {
    endSession(id, true, error.message);
  }
}

$("accept").addEventListener("click", async () => {
  const session = call;
  if (!session || session.stream || $("accept").disabled) return;
  $("accept").disabled = true;
  try {
    const stream = await microphone();
    if (!sessions.has(session.id)) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    session.stream = stream;
    callPanel("Audio call · HQ", "Connecting", false);
    if (!signal({type: "ready", id: session.id})) throw new Error("Central connection unavailable");
  } catch (error) {
    endSession(session.id, true, error.message);
  } finally {
    $("accept").disabled = false;
  }
});

async function receive(message) {
  const {type, id} = message;
  const session = sessions.get(id);
  if (type === "result") settle(id, message.ok, message.message);
  else if (type === "error") {
    if (pending.has(id)) settle(id, false, message.message);
    else if (session) endSession(id, false, message.message);
    else notify(message.message);
  } else if (type === "incoming" && role === "branch" && message.kind === "audio") {
    if (call) return signal({type: "left", id, message: "Branch operator is busy"});
    call = {id, kind: "audio", timer: setTimeout(() => endSession(id, true, "Call unanswered"), 35000)};
    sessions.set(id, call);
    callPanel("Incoming audio call", "HQ is calling", true);
  } else if (session) {
    if (type === "ready") await offer(id, session);
    else if (type === "offer" && (session.kind === "video" || session.stream)) {
      const pc = makePeer(id, session);
      await pc.setRemoteDescription({type, sdp: message.sdp});
      await pc.setLocalDescription(await pc.createAnswer());
      await waitForIce(pc);
      if (sessions.has(id)) signal({type: "answer", id, sdp: pc.localDescription.sdp});
    } else if (type === "answer") await session.pc?.setRemoteDescription({type, sdp: message.sdp});
    else if (type === "candidate") await session.pc?.addIceCandidate(message.candidate);
    else if (type === "left") endSession(id, false, message.message);
  }
}

function connect() {
  if (!signedIn) return;
  const url = new URL("/monitoring/connect", location.origin);
  url.protocol = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(url);
  socket = ws;
  let pulse;
  ws.addEventListener("open", () => {
    retry = 1000;
    badge($("connection"), "Connected", true);
    pulse = setInterval(() => signal({type: "ping"}), 3500);
    refresh();
  });
  ws.addEventListener("message", event => {
    const message = JSON.parse(event.data);
    receive(message).catch(() => endSession(message.id, true, "Media setup failed"));
  });
  ws.addEventListener("close", () => {
    clearInterval(pulse);
    if (socket !== ws) return;
    socket = null;
    for (const id of sessions.keys()) endSession(id, false, "Central connection interrupted");
    for (const id of pending.keys()) settle(id, false, "Branch confirmation interrupted");
    if (signedIn) {
      badge($("connection"), "Reconnecting");
      render();
      const current = generation;
      setTimeout(() => { if (signedIn && generation === current && !socket) connect(); }, retry);
      retry = Math.min(retry * 2, 16000);
    }
  });
}

function signOutView() {
  generation++;
  signedIn = false;
  socket?.close();
  socket = null;
  for (const id of sessions.keys()) endSession(id);
  $("workspace").hidden = true;
  $("logout").hidden = true;
  $("login").hidden = false;
  badge($("connection"), "Signed out");
}

async function refresh() {
  const current = generation;
  try {
    const result = await api("state");
    if (current !== generation) return;
    if (result.role !== role) {
      signOutView();
      return;
    }
    devices = result.devices;
    ice = result.ice;
    if (!signedIn) {
      signedIn = true;
      $("login").hidden = true;
      $("workspace").hidden = false;
      $("logout").hidden = false;
      connect();
    }
    render();
  } catch (error) {
    if (current !== generation) return;
    if (error.status === 401) signOutView();
    else badge($("connection"), "Server unavailable");
  }
}

$("login-title").textContent = role === "hq" ? "HQ sign in" : "Branch sign in";
$("inventory").hidden = role !== "hq";
$("layouts").hidden = role !== "hq";
$("tiles").hidden = role !== "hq";
$("branch-summary").hidden = role !== "branch";
$("workspace").classList.toggle("branch", role === "branch");
if (role === "hq") for (let index = 0; index < 4; index++) tiles.push(addTile(index));

$("login-form").addEventListener("submit", async event => {
  event.preventDefault();
  $("login-error").textContent = "";
  try {
    await api("login", {role, key: $("access-key").value});
    $("access-key").value = "";
    await refresh();
  } catch (error) {
    $("login-error").textContent = error.message;
  }
});
$("logout").addEventListener("click", async () => {
  try {
    await api("logout", {});
    signOutView();
  } catch (error) {
    notify(error.message);
  }
});
$("device-settings").addEventListener("submit", async event => {
  event.preventDefault();
  try {
    await api(`devices/${selectedMachine}`, {label: $("device-name").value});
    await refresh();
  } catch (error) {
    notify(error.message);
  }
});
$("device-toggle").addEventListener("click", async () => {
  const device = devices.find(item => item.machine === selectedMachine);
  if (!device || (device.enabled && !window.confirm(`Disable ${device.label} from HQ monitoring?`))) return;
  try {
    await api(`devices/${device.machine}`, {enabled: !device.enabled});
    await refresh();
  } catch (error) {
    notify(error.message);
  }
});
$("search").addEventListener("input", renderDevices);
$("appraisers").addEventListener("change", () => {
  const filter = $("appraisers").value;
  if (filter) {
    const entry = registeredCameras().find(([, camera]) => camera.appraiser === filter);
    if (entry) {
      const [device, camera] = entry;
      selectedMachine = device.machine;
      choices[activeSlot] = `${device.machine}/${camera.id}`;
    }
  }
  render();
});
$("layouts").addEventListener("click", event => {
  const value = Number(event.target.dataset.layout);
  if (![1, 2, 4].includes(value)) return;
  layout = value;
  if (activeSlot >= layout) activeSlot = 0;
  for (const button of $("layouts").children) button.setAttribute("aria-pressed", String(Number(button.dataset.layout) === layout));
  render();
});
$("hangup").addEventListener("click", () => { if (call) endSession(call.id, true); });
refresh();
setInterval(refresh, 2200);
