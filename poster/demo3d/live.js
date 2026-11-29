// Live mode: added to viewer.html by live.py. Python computes every step; this
// file sends commands and appends the answers to the drive the viewer draws.
"use strict";
(() => {
  const S = DATA.live;
  let pos = S.pos.slice(), facing = [1, 0], target = null, queue = [], again = null, history = [];
  let paused = false, busy = 0, serial = 0, message = "", chain = Promise.resolve(), steered = false;
  const ids = METHODS.map(m => m.id);

  // ------------------------------------------------------------ page
  const style = document.createElement("style");
  style.textContent = `#toast { position: fixed; left: 50%; top: 42%; transform: translateX(-50%); display: none;
      background: rgba(13,19,31,.95); border: 1px solid var(--line); border-radius: 12px; padding: 11px 18px; z-index: 5; }
    #controls { max-width: calc(100% - 616px); }
    #settings { display: none; border-top: 1px solid var(--line); padding-top: 9px; }
    #settings.open { display: flex; }
    #settings input[type=range] { width: 110px; }
    #pad { right: 424px; bottom: 14px; padding: 9px 10px; display: grid; grid-template-columns: repeat(3, 46px); gap: 5px; justify-items: stretch; }
    #pad .cap { grid-column: 1 / -1; text-align: center; font-size: 11px; color: var(--soft); }
    #pad button { height: 34px; padding: 0; font-size: 15px; }
    #pad button:active, #pad button.down { background: rgba(76,157,255,.45); }
    #compass { align-self: center; text-align: center; font-weight: 700; color: var(--accent); }
    @media (max-width: 1100px) { #pad { right: 358px; } #controls { max-width: calc(100% - 372px); } }
    @media (max-width: 1100px) { #pad { bottom: 250px; } }`;
  document.head.appendChild(style);
  const toast = document.createElement("div"); toast.id = "toast"; document.body.appendChild(toast);

  const transport = $("transport"), views = $("views"), speed = $("speed");
  transport.style.display = "none";
  $("drive").style.display = "none";
  const actions = document.createElement("div"); actions.className = "row";
  actions.innerHTML = `<button id="l-practise" class="primary" title="Show every step of this route 50 more times">Practise route &times;50</button>
    <button id="l-pause">Pause</button><button id="l-again">Drive it again</button><button id="l-reset">Reset learning</button>`;
  actions.appendChild(speed);
  const settings = document.createElement("div"); settings.className = "row"; settings.id = "settings";
  settings.innerHTML = `<label>Weather <select id="l-weather"></select></label>
    <label>User reads <select id="l-browse"><option value="pbm">top ranks more often</option><option value="cascade">down to the first click</option></select></label>
    <label title="0 means every rank is examined equally">Position bias <b id="l-eta-v"></b><input type="range" id="l-eta" min="0" max="2" step="0.25"></label>
    <label title="Chance of showing a memory from below the top 5">Exploration <b id="l-exp-v"></b><input type="range" id="l-exp" min="0" max="0.5" step="0.05"></label>
    <span class="note" style="margin:0">Changing how the user reads, or the bias, resets learning.</span>`;
  const toggle = document.createElement("button"); toggle.id = "l-settings"; toggle.innerHTML = "&#9881; Settings";
  views.appendChild(toggle);
  $("controls").insertBefore(actions, views);
  $("controls").appendChild(settings);
  S.regimes.forEach((r, i) => $("l-weather").add(new Option(r.replace("_", " "), i)));

  const pad = document.createElement("div"); pad.id = "pad"; pad.className = "card";
  pad.innerHTML = `<div class="cap">Drive from the rover's seat</div>
    <span></span><button data-drive="forward" title="Forward (up arrow)">&#9650;</button><span></span>
    <button data-drive="left" title="Turn left and move (left arrow)">&#8624;</button><div id="compass" title="The way the rover faces on the map"></div><button data-drive="right" title="Turn right and move (right arrow)">&#8625;</button>
    <span></span><button data-drive="back" title="Reverse (down arrow)">&#9660;</button><span></span>`;
  document.body.appendChild(pad);

  $("legend").insertAdjacentHTML("beforeend", '<span><i class="tag" style="background:#e6dcff"></i>learned, not yet shown</span>');
  $("chart-note").textContent = "Quality is measured over the current route, without exploration. Dashed: no learning. Shaded: practice rounds.";
  $("keys").innerHTML = [["Click", "drive to that tile"], ["↑ ↓", "forward and reverse"], ["← →", "turn to the rover's left or right and move"],
    ["P", "practise the route"], ["Space", "pause or resume"], ["M", "next method"], ["1 – 4", "camera"], ["H", "hide panels"], ["Mouse", "drag to orbit, scroll to zoom"]]
    .map(([k, d]) => `<div class="note"><kbd>${k}</kbd> ${d}</div>`).join("");

  function say(text, ms = 2600) {
    toast.textContent = text; toast.style.display = "block";
    clearTimeout(say.timer);
    if (ms) say.timer = setTimeout(() => toast.style.display = "none", ms);
  }
  function sync() {
    $("l-weather").value = S.regime;
    $("l-browse").value = S.settings.browse;
    $("l-eta").value = S.settings.eta; $("l-eta-v").textContent = S.settings.eta.toFixed(2);
    $("l-eta").disabled = S.settings.browse !== "pbm";
    $("l-exp").value = S.settings.explore_prob; $("l-exp-v").textContent = Math.round(S.settings.explore_prob * 100) + "%";
  }

  // ------------------------------------------------------------ talking to Python
  async function post(name, body = {}) {
    let response;
    try {
      response = await fetch("/api/" + name, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    } catch (e) { throw new Error("No answer from Python. Is live.py still running?"); }
    const reply = await response.json();
    if (!response.ok) throw new Error(reply.error);
    return reply;
  }
  function command(fn) {  // one at a time, in order
    busy++;
    chain = chain.then(fn).catch(e => { queue = []; say(e.message, 4000); }).finally(() => busy--);
    return chain;
  }
  function halt() { queue = []; playing = false; t = T; paused = false; message = ""; }

  // ------------------------------------------------------------ the drive being drawn
  function fresh(goalCell) {
    const hazards = S.hazards[S.regime];
    DATA.drives[0] = { id: ++serial, regime: S.regimes[S.regime], goal: goalCell || pos, reached: false,
      path: [pos.slice()], start: facing.slice(), facing: [], hit: [], hazards, memories: {}, predNone: [],
      runs: Object.fromEntries(ids.map(m => [m, []])) };
    setDrive(0);
    target = goalCell;
    goal.visible = !!goalCell;
    clearGroup(beams); clearGroup(trail);
    $("rank-title").textContent = "No ranking yet";
    $("ranks").innerHTML = '<div class="note">Click any tile and the rover drives there, or steer with the arrows.</div>';
    $("gamma").textContent = ""; $("pred").innerHTML = '<div class="note">Drive to compare predictions.</div>';
    draw();
  }

  function append(reply, reverse) {
    if (drive.preview) fresh(target);
    const move = [reply.to[0] - reply.start[0], reply.to[1] - reply.start[1]];
    facing = reverse ? [-move[0], -move[1]] : move;  // reversing keeps the nose where it was
    Object.assign(drive.memories, reply.memories);
    drive.path.push(reply.to); drive.facing.push(facing); drive.hit.push(reply.hit); drive.predNone.push(reply.predNone);
    for (const m of ids) drive.runs[m].push(reply.rounds[m]);
    history = reply.history; pos = reply.to;
    T = drive.hit.length; $("slider").max = T; t = T - 1; playing = !paused; shownKey = "";
  }

  setInterval(() => {  // ask for the next step once the rover has arrived
    if (busy || paused || !queue.length || t < T) return;
    command(async () => {
      const next = queue.shift();
      if (next) append(await post("step", { move: next.move }), next.reverse);
    });
  }, 30);

  function driveTo(cell) {
    halt();
    command(async () => {
      const reply = await post("plan", { goal: cell });
      fresh(cell); history = []; again = null; draw();
      queue = reply.moves.map(move => ({ move }));
    });
  }
  // directions as the rover sees them; on the map y grows downwards
  const TURN = { forward: ([x, y]) => [x, y], back: ([x, y]) => [-x, -y], left: ([x, y]) => [y, -x], right: ([x, y]) => [-y, x] };
  function steer(way) {
    if (busy || queue.length || t < T) return;
    const move = TURN[way](facing).map(v => v + 0), x = pos[0] + move[0], y = pos[1] + move[1];
    if (x < 0 || y < 0 || x >= W || y >= H || DATA.terrain[y][x] === "rock") {
      say(`Blocked: ${x < 0 || y < 0 || x >= W || y >= H ? "the map ends" : "a rock is"} ${{ forward: "ahead", back: "behind", left: "to the left", right: "to the right" }[way]}.`);
      return;
    }
    if (!steered) { steered = true; setCam("follow"); }  // the rover's view makes left and right obvious
    paused = false; goal.visible = false; target = null; queue = [{ move, reverse: way === "back" }];
  }
  function practise() {
    if (busy || !history.length) return;
    halt();
    command(async () => {
      say("Practising the route 50 times …", 0);
      let reply;
      try { reply = await post("practise", { rounds: 50 }); } finally { toast.style.display = "none"; }
      pos = reply.start; facing = reply.moves[0];
      const end = reply.moves.reduce((p, m) => [p[0] + m[0], p[1] + m[1]], reply.start);
      fresh(end);
      drive.preview = true;
      Object.assign(drive.memories, reply.memories);
      drive.predNone = [reply.predNone];
      for (const m of ids) drive.runs[m] = [reply.rounds[m]];
      history = reply.history; again = reply.moves; shownKey = "";
      message = "practised 50 times, back at the start";
      setTab("charts");
    });
  }
  function driveAgain() {
    if (!again || busy) return;
    const moves = again.slice();
    halt(); again = null; queue = moves.map(move => ({ move }));
    setTab("ranking");
  }
  function change(name, body) {
    halt();
    command(async () => {
      Object.assign(S, await post(name, body), { pos });
      history = []; again = null; sync(); fresh(null);
    });
  }

  // ------------------------------------------------------------ charts over the route's history
  const lineSet = key => (key === "ndcg" ? [{ id: "none", color: "#8d949c" }] : []).concat(METHODS)
    .map(m => ({ id: m.id, color: m.color, values: history.map(p => key === "ndcg" ? p[m.id] : p.gini[m.id]) }));
  chart = (canvas, key) => lines(canvas, lineSet(key), history.length, history.map(p => p.practice));
  scores = () => {
    const p = history[history.length - 1];
    if (!p) { $("score").innerHTML = ""; return; }
    scoreTable([{ id: "none", name: "No learning", color: "#8d949c", ndcg: p.none },
      ...METHODS.map(m => ({ ...m, ndcg: p[m.id], gini: p.gini[m.id] }))]);
    $("score").insertAdjacentHTML("beforeend", `<div class="note">Steps with a memory useful enough to be clicked: ${p.useful} of ${p.steps}` +
      (p.useful ? "" : ". Nothing can be learned here; the score only reflects near-zero differences.") + "</div>");
  };
  function draw() { chart($("c-ndcg"), "ndcg"); chart($("c-gini"), "gini"); scores(); }
  const basePanels = panels;
  panels = step => {
    basePanels(step);
    $("rank-title").textContent = drive.preview ? `Learned ranking at the route start: top ${DATA.k}`
      : `Step ${step + 1}: the top ${DATA.k} memories`;
    if (drive.preview) $("pred").innerHTML = '<div class="note">Press “Drive it again” to see the learned ranking in use.</div>';
  };

  // ------------------------------------------------------------ input
  const ARROWS = { arrowup: "forward", arrowdown: "back", arrowleft: "left", arrowright: "right" };
  const compassName = ([x, y]) => x ? (x > 0 ? "E" : "W") : (y > 0 ? "S" : "N");
  window.LIVE = {
    key(k) {
      if (ARROWS[k]) steer(ARROWS[k]);
      else if (k === " ") pause();
      else if (k === "p") practise();
      else if (k !== "n") return false;
      return true;
    },
    status(hits) {
      const driving = queue.length || t < T;
      const what = paused ? "paused" : driving ? "driving" : message ||
        (target && pos[0] === target[0] && pos[1] === target[1] ? "goal reached" : "click a tile to drive");
      $("l-pause").textContent = paused ? "Resume" : "Pause";
      $("l-again").disabled = !again;
      $("l-practise").disabled = !history.length || busy > 0;
      const heading = compassName(facing);
      if ($("compass").textContent !== heading) $("compass").textContent = heading;
      return [["LIVE", "strong"], drive.regime.replace("_", " "), `cell (${pos[0]}, ${pos[1]})`, `step ${T}`,
        [`hazard hits ${hits}`, hits ? "bad" : ""], [what, "strong"]];
    },
  };
  function pause() { paused = !paused; playing = !paused && t < T; }
  pad.querySelectorAll("[data-drive]").forEach(b => b.onclick = () => { steer(b.dataset.drive); b.blur(); });
  $("l-pause").onclick = pause;
  $("l-practise").onclick = practise;
  $("l-again").onclick = driveAgain;
  $("l-reset").onclick = () => { change("reset", {}); say("Learning reset"); };
  $("l-settings").onclick = () => $("l-settings").classList.toggle("primary", settings.classList.toggle("open"));
  $("l-weather").onchange = e => { change("regime", { regime: +e.target.value }); e.target.blur(); };
  $("l-browse").onchange = e => { change("settings", { browse: e.target.value }); say("Reading style changed: learning reset"); e.target.blur(); };
  $("l-eta").onchange = e => { change("settings", { eta: +e.target.value }); say("Position bias changed: learning reset"); e.target.blur(); };
  $("l-exp").onchange = e => { command(async () => { Object.assign(S, await post("settings", { explore_prob: +e.target.value }), { pos }); sync(); }); e.target.blur(); };
  $("l-eta").oninput = e => $("l-eta-v").textContent = (+e.target.value).toFixed(2);
  $("l-exp").oninput = e => $("l-exp-v").textContent = Math.round(e.target.value * 100) + "%";
  [actions, toggle].forEach(el => el.addEventListener("click", () => document.activeElement.blur()));
  document.querySelectorAll("#methods button").forEach(b => b.addEventListener("click", draw));

  // click a tile (a drag still orbits the camera)
  const ray = new THREE.Raycaster(), pointer = new THREE.Vector2();
  const marker = mesh(new THREE.RingGeometry(.4, .47, 4), new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide }), scene, 0, 0, 0, false);
  marker.rotation.set(-Math.PI / 2, 0, Math.PI / 4); marker.visible = false;
  function cellAt(e) {
    pointer.set(e.clientX / window.innerWidth * 2 - 1, -(e.clientY / window.innerHeight) * 2 + 1);
    ray.setFromCamera(pointer, camera);
    const hit = ray.intersectObjects(ground.children, false)[0];
    if (!hit) return null;
    const x = Math.round(hit.point.x + (W - 1) / 2), y = Math.round(hit.point.z + (H - 1) / 2);
    return x >= 0 && y >= 0 && x < W && y < H ? [x, y] : null;
  }
  let down = null;
  $("scene").addEventListener("pointerdown", e => down = e.button === 0 ? [e.clientX, e.clientY] : null);
  $("scene").addEventListener("pointerup", e => {
    if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 6) { const c = cellAt(e); if (c) driveTo(c); }
    down = null;
  });
  $("scene").addEventListener("pointermove", e => {
    const c = down ? null : cellAt(e);
    marker.visible = !!c && DATA.terrain[c[1]][c[0]] !== "rock";
    if (c) { const [wx, wz] = world(...c); marker.position.set(wx, TOP[cellType(...c)] + .1, wz); }
  });

  sync();
  fresh(null);
})();
