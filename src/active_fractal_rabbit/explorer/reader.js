"use strict";
const $ = id => document.getElementById(id);
const {replay: r, projection: p, trial: t, replications, config_sha256: config} = JSON.parse($("payload").textContent);
const pct = x => (100 * x).toFixed(1) + "%";
const signed = (x, precision = 3) => (x > 0 ? "+" : "") + x.toFixed(precision);
const num = x => x.toLocaleString("en-US");
const nameOf = key => key.replaceAll("_", " ").replace(/^(.)/, s => s.toUpperCase())
  .replace("markov", "Markov").replace("aif", "AIF").replace("hmm", "HMM").replace("Mlp", "MLP")
  .replace("Fractalrabbit", "FractalRabbit");
const safe = s => String(s).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
const datum = (k,v) => `<div class="datum"><dt>${k}</dt><dd>${v}</dd></div>`;
const plot = (box, label, content) =>
  `<svg viewBox="${box}" width="100%" role="img" aria-label="${label}">${content}</svg>`;
const line = (x,y,a,b,stroke="var(--line)") =>
  `<line x1="${x}" y1="${y}" x2="${a}" y2="${b}" stroke="${stroke}"/>`;
const label = (x,y,s,c="var(--muted)",sz=12) =>
  `<text x="${x}" y="${y}" dominant-baseline="middle" text-anchor="middle" fill="${c}" font-size="${sz}">${s}</text>`;

function showSection(key) {
  for (const btn of document.querySelectorAll("nav button")) {
    btn.setAttribute("aria-pressed", btn.dataset.view === key);
    $(btn.dataset.view).hidden = btn.dataset.view !== key;
  }
}
for (const btn of document.querySelectorAll("nav button")) {
  btn.onclick = () => showSection(btn.dataset.view);
}

// Spatial scales use kilometres and row-major cell IDs, with north at the top.
const side = r.side, size = 264, cell = size / side;
const [xmin, xmax, ymin, ymax] = r.bounds_km;
const x = a => size * (a.x - xmin) / (xmax - xmin);
const y = a => size * (ymax - a.y) / (ymax - ymin);
const gridX = i => (i % side) * cell;
const gridY = i => (side - 1 - Math.floor(i / side)) * cell;

function track(reports, last) {
  let svg = "";
  for (let i = 0; i <= side; i++) {
    const z = cell * i;
    svg += line(0,z,size,z) + line(z,0,z,size);
    svg += label(z,size+17, xmin + i * (xmax-xmin)/side);
    svg += label(-17,size-z, ymin + i * (ymax-ymin)/side);
  }
  const points = reports.slice(Math.max(0,last-71), last+1);
  const a = points.at(-1);
  points.forEach((v,i) => {
    svg += `<g opacity="${0.16 + 0.84 * (i+1)/points.length}">`;
    if (i) svg += line(x(points[i-1]),y(points[i-1]),x(v),y(v),"var(--pine)");
    svg += `<circle cx="${x(v)}" cy="${y(v)}" r="2.6" fill="var(--pine)"/></g>`;
  });
  svg += `<circle cx="${x(a)}" cy="${y(a)}" r="10" fill="var(--rust)" opacity=".2"/>
          <circle cx="${x(a)}" cy="${y(a)}" r="6" fill="var(--rust)" stroke="white" stroke-width="2"/>`;
  $("track").innerHTML = plot("-36 -14 316 308",`Last ${points.length} reports in km. Current cell ${a.cell}`,svg);
}

function matrix(probs, actual) {
  let svg = "";
  probs.forEach((q,i) => {
    const a = gridX(i), b = gridY(i);
    const depth = Math.sqrt(q);
    const fill = `color-mix(in srgb, var(--pine) ${100 * depth}%, var(--flat))`;
    const ink = depth >= .64 ? "#fff" : "#0b2623";
    const text = q > 0 && q < .0005 ? "<0.1%" : q < 1 && q > .9995 ? ">99.9%" : pct(q);
    svg += `<rect x="${a+2}" y="${b+2}" rx="5" width="${cell-4}" height="${cell-4}" fill="${fill}"/>`;
    svg += label(a+cell/2,b+cell/2,safe(text),ink,14);
  });
  svg += `<rect x="${gridX(actual)+1.5}" y="${gridY(actual)+1.5}" width="${cell-3}" height="${cell-3}" rx="5" fill="none" stroke-width="3" stroke="var(--rust)"/>`;
  for (let i=0; i<side; i++) {
    svg += label(-16,(i+.5)*cell,side-i-1);
    svg += label((i+.5)*cell,size+17,i);
  }
  $("prob").innerHTML = plot("-36 -14 316 308",probs.map((q,i)=>`Cell ${i} ${pct(q)}`).join(", "),svg);
}

function entropy(reports, j, key) {
  const px = i => 300*i/(reports.length-1);
  const py = i => 72 - 70 * reports[i][key].entropy / Math.log(side*side);
  const path = reports.map((_,i)=>`${px(i)},${py(i)}`).join(" ");
  const svg = line(0,72,300,72) + line(0,2,300,2)
    + `<polyline points="${path}" stroke="var(--pine)" fill="none" stroke-width="1.1"/>`
    + line(px(j),0,px(j),74,"var(--rust)")
    + `<circle cx="${px(j)}" cy="${py(j)}" r="4" fill="var(--rust)"/>`;
  $("trace").innerHTML = plot("-4 -3 308 80","Posterior entropy over the full traveller record",svg);
  $("trace-note").textContent = `All ${reports.length} reports · 0 to ${Math.log(side*side).toFixed(2)} nats`;
}

function replay() {
  const reports = r.travellers[$("person").selectedIndex].reports;
  $("position").max = reports.length;
  const j = $("position").valueAsNumber-1, a = reports[j], key = $("channel").value;
  const m = a[key], meta = r.modes[key];
  const best = m.p.indexOf(Math.max(...m.p));
  $("prev").disabled = j === 0;
  $("next").disabled = j === reports.length - 1;
  $("counter").value = `${j+1} / ${reports.length}`;
  $("coords").textContent = `Day ${a.day.toFixed(3)} · (${a.x}, ${a.y}) km`;
  $("cells").textContent = `True cell ${a.cell} · Most probable cell ${best}`;
  $("mass").textContent = m.p[a.cell] > .9995 && m.p[a.cell] < 1 ? ">99.9%" : pct(m.p[a.cell]);
  $("ranking").textContent = `Cell ${a.cell} ranks ${1+m.p.filter(q=>q>m.p[a.cell]).length} of ${m.p.length} by probability.`;
  $("stats").innerHTML = datum("Report loss",m.loss.toFixed(3)+" nats") +
    datum("Entropy",m.entropy.toFixed(3)+" nats") + datum("Top-1 hits · all reports",`${num(meta.hits)} / ${num(r.n)}`) +
    datum("Time / speed / burst bins",`${a.time_bin} / ${a.speed_bin} / ${a.burst}`);
  $("replay-source").textContent = `${r.source} · ${side} × ${side} grid. Mean predictive loss is ${meta.mean_loss.toFixed(6)} nats for this filter and ${meta.fixed_loss.toFixed(6)} for fixed continuation. Equal scores at ${num(meta.ties)} of ${num(r.n)} reports.`;
  track(reports,j);
  matrix(m.p,a.cell);
  entropy(reports,j,key);
}

r.travellers.forEach((v,i) => $("person").add(new Option("ID "+v.id,i)));
$("person").onchange = $("channel").onchange = $("position").oninput = replay;
$("prev").onclick = () => { $("position").stepDown(); replay(); };
$("next").onclick = () => { $("position").stepUp(); replay(); };
$("trace").onclick = e => {
  const box = $("trace").getBoundingClientRect();
  $("position").value = Math.round(1 + (((e.clientX-box.left)/box.width)*308-4)/300 * ($("position").max-1));
  replay();
};

// Span endpoints come from the analytic intersections. Scores are evaluated
// at the very same logit as the precomputed winner sets, including ties.
const bands = [];
const dmax = p.logits.at(-1);
for (let step=1; step<=p.horizon; step++) {
  $("horizon").add(new Option(step + (step === 1 ? " step" : " steps"),step));
  const band = document.createElement("button");
  band.className = "band";
  const spans = p.intervals.filter(i=>i.step===step && i.reversal);
  const regions = spans.map(s=>`<span style="left:${s.lower*100/dmax}%;width:${(s.upper-s.lower)*100/dmax}%"></span>`).join("");
  const ranges = spans.map(s=>`${s.lower.toFixed(4)} to ${s.upper.toFixed(4)}`).join(", ");
  band.setAttribute("aria-label",`Horizon ${step}. Disagreement intervals ${ranges || "none"}`);
  band.innerHTML = `<span>${step}</span><span class="bar">${regions}<em></em></span>`;
  band.onclick = e => {
    $("horizon").value = step;
    const rect = band.querySelector(".bar").getBoundingClientRect();
    if (e.detail && e.clientX >= rect.left) {
      $("logit").value = Math.round((e.clientX-rect.left)/rect.width*(p.logits.length-1));
    }
    forecast();
  };
  $("spans").append(band);
  bands.push(band);
}
$("spans").insertAdjacentHTML("beforeend",'<div class="haxis"><span></span><div class="ticks"><span>0</span><span>0.5</span><span>1</span><span>1.5</span><span>2</span></div></div>');
$("logit").max = p.logits.length-1;
function forecast() {
  const step=Number($("horizon").value), d=p.logits[$("logit").valueAsNumber];
  $("d").value = d.toFixed(3);
  $("logit").setAttribute("aria-valuetext",String(d));
  const pick = p.decisions.find(row=>row.step===step && row.logit===d);
  bands.forEach((b,i) => {
    b.setAttribute("aria-pressed", i+1 === step);
    b.querySelector("em").style.left = 100*d/dmax + "%";
  });
  $("outcome").textContent = pick.reversal ? "Different optimal controls" : "Shared optimal control";
  $("regret").textContent = pick.regret_nats.toFixed(5);
  const winners = key => pick[key+"_winners"].map(n=>safe(nameOf(n))).join(" or ");
  const limits = p.intervals.filter(i=>i.step===step && i.reversal)
    .map(i=>i.lower.toFixed(4)+" – "+i.upper.toFixed(4)).join(", ");
  $("choices").innerHTML = "<dl>"+datum("Joint",winners("joint"))+datum("Projected",winners("projected"))+
    datum("Disagreement range",limits || "None")+"</dl>";
  $("costs").innerHTML = p.actions.filter(a=>a.step===step).map(a=>{
    const classes = a.joint_speed.length;
    const value = key => {
      const cost = a[key+"_offset"] - d*a[key+"_mass"] + step*Math.log1p(Math.expm1(d)/classes);
      const s = cost.toFixed(5);
      return pick[key+"_winners"].includes(a.action) ? `<b>${s}</b>` : s;
    };
    return `<tr><td>${safe(nameOf(a.action))}</td><td>${value("joint")}</td><td>${value("projected")}</td></tr>`;
  }).join("");
}
$("horizon").onchange = $("logit").oninput = forecast;

t.lanes.forEach((l,i)=>$("lane").add(new Option(nameOf(l.lane),i)));
function repeatPlot(key) {
  if (!replications) return;
  $("repeats").hidden = false;
  const {controls, repeats, lanes} = replications;
  const {summary, replicates} = lanes.find(a=>a.lane === key);
  $("how-many").textContent = repeats+" runs per process";
  const values = replicates.flatMap(a=>Object.values(a.gain_nats));
  const low = Math.min(0,...values), high = Math.max(0,...values);
  const scale = n => 8 + 84 * (n-low) / (high-low || 1);
  const ticks = [low,0,high].filter((v,i,a)=>a.indexOf(v)===i && (!v || Math.abs(scale(v)-scale(0))>16));
  const axis = ticks.map(v=>`<span style="left:${scale(v)}%">${Number(v.toPrecision(2))}</span>`).join("");
  let chart = `<div class="compare legend"><span>Control</span><div class="axis">${axis}</div><span class="value">Mean gain · positive runs</span></div>`;
  for (const c of controls) {
    const s = summary[c];
    const points = replicates.map(a=>`<em class="${a.gain_nats[c] > 0 ? "win" : "loss"}" style="left:${scale(a.gain_nats[c])}%"></em>`).join("");
    chart += `<div class="compare"><span>${safe(nameOf(c))}</span><div class="whisker" role="img"
      aria-label="Gain range ${signed(s.min_gain_nats,4)} to ${signed(s.max_gain_nats,4)}">
      <u style="left:${scale(0)}%"></u><span style="left:${scale(s.min_gain_nats)}%;width:${scale(s.max_gain_nats)-scale(s.min_gain_nats)}%"></span>${points}</div>
      <span class="value">${signed(s.mean_gain_nats,4)} · ${s.n_positive}/${repeats} positive</span></div>`;
  }
  $("strip").innerHTML = chart;
}

function comparison() {
  const lane=t.lanes[$("lane").selectedIndex];
  repeatPlot(lane.lane);
  const [challenger,...rows]=lane.rows;
  rows.sort((a,b)=>a.gain_nats-b.gain_nats);
  const best = rows[0];
  const endpoints=rows.flatMap(a=>[...a.gain_ci,a.gain_nats]);
  const min=Math.min(0,...endpoints), max=Math.max(0,...endpoints), pad=(max-min || 1)*.085;
  const scale=v=>100*(v-min+pad)/(max-min+2*pad);
  $("scope").textContent = `${nameOf(t.mode)} · ${lane.held_out} of ${t.travellers} travellers held out · ${num(lane.n_steps)} predictions`;
  $("summary").textContent = `Region memory scored ${challenger.mean_loss.toFixed(4)} nats. Its gain against ${nameOf(best.name)}, the lowest-loss comparator, was ${signed(best.gain_nats,4)}. Positive values favor region memory.`;
  const ticks = [min,0,max].filter((n,i,a)=>a.indexOf(n)===i && (n===0 || Math.abs(scale(n)-scale(0))>16));
  const axis = ticks.map(v=>`<span style="left:${scale(v)}%">${Number(v.toPrecision(2))}</span>`).join("");
  let chart = `<div class="compare legend"><span>Comparator</span><div class="axis">${axis}</div><span class="value">Gain [95% interval]</span></div>`;
  for (const row of rows) {
    const [lo,hi]=row.gain_ci, g=row.gain_nats;
    const cls=lo>0 ? "win" : hi<0 ? "loss" : "";
    chart+=`<div class="compare"><span>${safe(nameOf(row.name))}</span><div aria-hidden="true" class="whisker ${cls}">
      <u style="left:${scale(0)}%"></u><span style="left:${scale(lo)}%;width:${scale(hi)-scale(lo)}%"></span><em style="left:${scale(g)}%"></em>
      </div><span class="value ${cls}">${signed(g,4)} [${signed(lo,4)}, ${signed(hi,4)}]</span></div>`;
  }
  $("forest").innerHTML=chart;
  $("precision").textContent=`Dots show mean paired gain. Bars show 95% intervals from ${num(t.n_boot)} traveller resamples. The vertical line marks zero. Intervals crossing zero are shown in charcoal.`;
  $("fit").textContent=`${lane.n_states} cells · ${pct(t.flip_probability)} observation flips in expectation. ${num(lane.training_triples)} training triples. Inner validation selected shrinkage ${lane.strength}.`;
  $("scores").innerHTML=[challenger,...rows].map(a=>
    `<tr><td>${safe(nameOf(a.name))}</td><td>${a.mean_loss.toFixed(4)}</td><td>${pct(a.accuracy)}</td><td>${a.brier_per_cell.toFixed(5)}</td><td>${a.ece.toFixed(4)}</td></tr>`).join("");
}
$("lane").onchange=comparison;
$("source").textContent="Synthetic research · Config SHA-256 " + config.slice(0,12);
$("save").onclick=()=>{
  const url=URL.createObjectURL(new Blob([$("payload").textContent+"\n"],{type:"application/json"}));
  const a=document.createElement("a");
  a.href=url;
  a.download="rabbit-snapshot.json";
  a.click();
  setTimeout(()=>URL.revokeObjectURL(url),1500);
};
replay();
forecast();
comparison();
