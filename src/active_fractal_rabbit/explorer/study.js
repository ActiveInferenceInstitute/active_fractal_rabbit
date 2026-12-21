"use strict";
(() => {
  const get = id => document.getElementById(id);
  const data = JSON.parse(get("payload").textContent);
  const text = (id, value) => { get(id).textContent = value; };
  function el(tag, value, cls) {
    const node = document.createElement(tag);
    if (value != null) node.textContent = value;
    if (cls) node.className = cls;
    return node;
  }
  function group(tag, cls, ...children) {
    const node = el(tag, null, cls);
    node.append(...children);
    return node;
  }
  const list = (id, rows) => get(id).replaceChildren(...rows.map(([label, value]) =>
    group("div", "", el("dt", label), el("dd", value))));
  function table(headers, rows) {
    const row = (items, type) => group("tr", "", ...items.map(value => el(type, value)));
    return group("table", "", group("thead", "", row(headers, "th")),
      group("tbody", "", ...rows.map(items => row(items, "td"))));
  }
  const fmt = (n, digits = 3) => Number.isFinite(n) ? n.toFixed(digits) : "—";
  const signed = (n, digits = 3) => (n > 0 ? "+" : "") + fmt(n, digits);
  const range = (bounds, f = fmt) => bounds.map(v => f(v)).join(" to ");
  const human = id => id.replaceAll("_", " ");
  const number = n => n == null ? "—" : n.toLocaleString("en-US");
  const pressed = (root, current) => root.querySelectorAll("button").forEach(
    button => button.setAttribute("aria-pressed", button === current));
  const tabs = [...document.querySelectorAll("nav button")];
  const target = button => button.getAttribute("aria-controls");
  function showTab() {
    const current = tabs.find(t => target(t) === location.hash.slice(1)) || tabs[0];
    tabs.forEach(t => { get(target(t)).hidden = t !== current; });
    pressed(current.parentElement, current);
  }
  tabs.forEach(t => t.addEventListener("click", () => {
    history.pushState(null, "", "#" + target(t));
    showTab();
  }));
  window.addEventListener("hashchange", showTab);
  window.addEventListener("popstate", showTab);
  get("export").onclick = () => {
    const link = el("a");
    link.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], {type: "application/json"}));
    link.download = "rabbit-study.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 2000);
  };

  const ledger = data.comparisons;
  const families = {
    aif_regime: "Primary · Noise regimes",
    sota_lane: "Primary · Generator lanes",
    aif_regime_diagnostic: "Diagnostic · Noise regimes",
    sota_diagnostic: "Diagnostic · Generator lanes"
  };
  const rules = {
    holm: ["holm_survives", "Holm", ledger.alpha],
    bh: ["bh_survives", "Benjamini–Hochberg", ledger.fdr_q],
    individual: ["individually_clears", "Individual interval", null]
  };
  const diagnostic = id => id.endsWith("_diagnostic");
  const label = row => human(row.comparison_id.split("::").slice(1).join(" · "));
  function breakdown(rows) {
    const [key] = rules[get("rule").value];
    return rows.filter(r => r[key]).length + " of " + rows.length;
  }
  let selected;
  function inspect(row, button) {
    selected = row;
    pressed(get("matrix"), button);
    const [key, name, cutoff] = rules[get("rule").value];
    text("family", families[row.family] || human(row.family));
    text("selected", label(row));
    text("decision", name + (row[key] ? " · Clears" : " · Does not clear"));
    const regime = row.family.startsWith("aif_regime");
    const metrics = [
      ["Mean gain (nats)", signed(row.mean_advantage_nats, 6)],
      [regime ? "Lowest interval bound" : "Lower interval bound", signed(row.clustered_ci_low, 6)]
    ];
    if (Number.isFinite(row.clustered_ci_high)) metrics.push(["Upper interval bound", signed(row.clustered_ci_high, 6)]);
    metrics.push([regime ? "Largest one-sided p" : "One-sided p", fmt(row.uncorrected_p, 6)],
      ["Holm p", fmt(row.holm_adjusted_p, 6)], ["BH p", fmt(row.bh_adjusted_p, 6)],
      ["Interval test", row.individually_clears ? "Clears" : "Does not clear"]);
    if (!regime && typeof row.leakage_floor_ok === "boolean") {
      metrics.push(["Leakage screen", row.leakage_floor_ok ? "Passes" : "Fails"],
        ["Lane gate", row.lane_gate_clears ? "Clears" : "Does not clear"]);
    }
    if (cutoff != null) metrics.push(["Adjusted p threshold", fmt(cutoff, 2)]);
    if (row.n_holdout_travellers) metrics.push(["Held-out travellers", number(row.n_holdout_travellers)]);
    list("inspect", metrics);
    text("why", row.leakage_floor_ok === false
      ? "The loss fails the separate leakage screen. This lane cannot qualify the program."
      : !row.individually_clears
      ? "The interval test fails. A small one-sided p-value alone cannot qualify this comparison."
      : row[key] ? "All requirements for this decision are met." : "The interval clears, but the adjusted p-value exceeds the threshold.");
  }
  function matrix() {
    const scope = get("scope").value;
    const [key, name] = rules[get("rule").value];
    const all = ledger.comparisons;
    const primary = all.filter(r => !diagnostic(r.family));
    const diagnostics = all.filter(r => diagnostic(r.family));
    text("headline", name + " across the full family of " + all.length + " tests. " +
      breakdown(primary) + " primary comparisons and " + breakdown(diagnostics) + " diagnostics clear.");
    const visible = {all, primary, diagnostic: diagnostics}[scope];
    text("count", "Cleared in view · " + breakdown(visible));
    const root = get("matrix");
    root.replaceChildren();
    let initial;
    const order = new Set([...Object.keys(families), ...visible.map(r => r.family)]);
    for (const id of order) {
      const rows = visible.filter(r => r.family === id).sort((a, b) => a.uncorrected_p - b.uncorrected_p);
      if (!rows.length) continue;
      const grid = el("div", null, "grid");
      const family = families[id] || human(id);
      root.append(group("div", "family", group("div", "row", el("span", family), el("b", breakdown(rows))), grid));
      rows.forEach((r, i) => {
        const b = el("button", (r[key] ? "✓ " : "· ") + String(i + 1).padStart(2, "0"), r[key] ? "pass" : "");
        b.title = family + " · " + label(r) + (r[key] ? " · Clears" : " · Does not clear");
        b.setAttribute("aria-label", b.title);
        b.onclick = () => inspect(r, b);
        grid.append(b);
        if (!initial || r === selected) initial = b;
      });
    }
    if (initial) initial.click();
    else {
      text("family", "No matching comparisons");
      ["selected", "decision", "inspect", "why"].forEach(id => get(id).replaceChildren());
    }
  }
  get("rule").onchange = get("scope").onchange = matrix;
  matrix();

  const detector = data.integrity;
  const clean = detector.clean_fit_sensitivity;
  const mid = detector.mid_rate.toFixed(4);
  const rates = Object.keys(detector.per_mode.teleport).sort((a, b) => Number(a) - Number(b));
  rates.forEach(k => get("rate").add(new Option(k === mid ? "1 / 6" : fmt(Number(k) * 100, 2) + "%", k)));
  get("rate").value = mid;
  function rail(name, average, [lo, hi], tone) {
    const bar = el("div", null, "rail");
    bar.setAttribute("aria-hidden", "true");
    bar.style.setProperty("--tone", "var(--" + tone + ")");
    const line = el("span"), dot = el("i");
    line.style.left = 100 * lo + "%";
    line.style.width = 100 * (hi - lo) + "%";
    dot.style.left = 100 * average + "%";
    bar.append(line, dot);
    get("detection").append(group("div", "row", el("strong", name),
      el("span", fmt(average) + "  (" + range([lo, hi]) + ")")), bar);
  }
  function integrity() {
    const m = get("mode").value, k = get("rate").value;
    const p = detector.per_mode[m][k], c = clean.per_mode[m][k];
    text("sample", number(detector.n_scored) + " reports × " + detector.seed_order.length + " seeds");
    get("detection").replaceChildren();
    rail("Reported prefix", p.vfe_auc_mean, p.vfe_auc_ci, "accent");
    rail("Markov", p.markov_auc_mean, p.markov_auc_ci, "orange");
    rail("Full clean fit", c.vfe_auc_mean, c.vfe_auc_ci, "blue");
    const direction = {reference_above: "Reference higher", markov_above: "Markov higher", overlap: "Ranges overlap"};
    text("sensitivity", "Reported prefix · " + direction[p.marginal_direction]);
    list("deltas", [
      ["Prefix − Markov", signed(p.vfe_minus_markov_delta_mean, 4)],
      ["Paired seed range", range(p.vfe_minus_markov_delta_ci, signed)],
      ["Full clean fit", direction[c.marginal_direction]],
      ["Clean − Markov", signed(c.vfe_minus_markov_delta_mean, 4)],
      ["Paired seed range", range(c.vfe_minus_markov_delta_ci, signed)]
    ]);
    get("pairs").replaceChildren(table(["Seed", "Prefix", "Markov", "Clean", "Prefix − Markov"],
      detector.seed_order.map((seed, i) => {
        const [a, b] = p.paired_auc_by_seed[i];
        return [seed, fmt(a, 4), fmt(b, 4), fmt(c.paired_auc_by_seed[i][0], 4), signed(a - b, 4)];
      })));
    get("controls").hidden = k !== mid;
    text("joint-gate", "The joint integrity gate " +
      (detector.combined_integrity_gate_passed ? "passes" : "fails") +
      ". Both protocols must clear teleport and label flip at one in six and pass the shuffled-label and injected-score controls.");
    const controls = get("control-scores");
    controls.replaceChildren(el("p", "Seed " + detector.seed_order[0] + ". The gate compares observed AUC with the shuffled 95th percentile. The Monte Carlo p-value includes the observed assignment.", "note"));
    controls.append(table(["Fit", "Observed", "Shuffled 95%", "p-value"],
      [detector, clean].map((protocol, i) => {
        const row = protocol.structure_null[m];
        return [i ? "Clean" : "Prefix", fmt(row.real_auc), fmt(row.null_p95), fmt(row.p_value, 4)];
      })));
    if (m === "teleport") controls.append(el("p", "Adding " + detector.power_check.injected_spike_nats +
      " nats directly to the known positives gives prefix AUC " + fmt(detector.power_check.real_auc) +
      ". This checks score ranking only.", "note"));
  }
  get("mode").onchange = get("rate").onchange = integrity;
  integrity();

  const audit = data.repeats;
  const mark = ok => ok ? "✓ Yes" : "× No";
  const draws = get("draws");
  function inspectDraw(row, b, id) {
    pressed(draws, b);
    const copy = row.duplicate_of_canonical ? " · Fixture copy"
      : row.duplicate_of ? " · Copy of " + human(row.duplicate_of) : "";
    text("draw-id", id + copy);
    const tradeoff = get("tradeoff");
    tradeoff.replaceChildren();
    if (row.status !== "completed") {
      text("joint", "Measurements unavailable");
      return;
    }
    text("joint", row.graceful_degradation_tradeoff ? "Both trends hold" : "Joint trend fails");
    tradeoff.append(table(["Measure", "Finest", "Coarsest"], [
      ["Utility", fmt(row.finest_excess_utility_bits, 4), fmt(row.coarsest_excess_utility_bits, 4)],
      ["Uniqueness", fmt(row.finest_reid_event_uniqueness, 4), fmt(row.coarsest_reid_event_uniqueness, 4)]
    ]), el("strong", row.min_collection_found ? "Minimum collection found" : "No minimum collection found"));
  }
  get("privacy-lead").querySelectorAll("[data-repeat]").forEach(node => {
    node.textContent = audit[node.dataset.repeat];
  });
  text("repeat-verdict", audit.can_claim_graceful_repeated_tradeoff
    ? "The repeated trade-off criterion clears." : "The repeated trade-off criterion fails.");
  list("repeat-counts", [
    ["Completed variance draws", audit.producer_bound_count],
    ["Unavailable variance draws", audit.unavailable_count],
    ["Distinct inputs including the fixture", audit.distinct_draws],
    ["Distinct inputs beyond the fixture", audit.distinct_variance_inputs]
  ]);
  draws.append(group("div", "rowhead", el("span", "Input"), el("span", "Utility"), el("span", "Risk")));
  audit.rows.forEach((r, i) => {
    const id = i ? "Draw " + String(i).padStart(2, "0") : "Fixture";
    const complete = r.status === "completed";
    const utility = complete ? mark(r.utility_monotone_decreasing) : "—";
    const risk = complete ? mark(r.risk_monotone_decreasing) : "—";
    const b = group("button", "", el("span", id + (r.duplicate_of ? " (copy)" : "")),
      el("span", utility), el("span", risk));
    b.setAttribute("aria-label", b.firstChild.textContent + (complete
      ? ", utility " + utility + ", risk " + risk : ", unavailable"));
    b.onclick = () => inspectDraw(r, b, id);
    draws.append(b);
  });
  draws.querySelector("button").click();

  const displayNames = {
    switching_hmm: "Online Markov counts",
    particle_state_space: "Persistence + Markov mixture",
    reference_filter: "Reference filter",
    single_factor_pymdp: "Single-factor pymdp",
    factorial_pymdp: "Factorial pymdp",
    persistence: "Persistence"
  };
  const models = data.factorial;
  for (const target of new Set(models.models.map(r => r.prediction_target))) {
    const rows = models.models.filter(r => r.prediction_target === target);
    get("inventory").append(el("h3", human(target)), table(["Model", "Steps", "Loss"],
      rows.map(r => [displayNames[r.model] || human(r.model), number(r.n_scored_steps),
        r.implemented && Number.isFinite(r.mean_predictive_loss) ? fmt(r.mean_predictive_loss, 4) : "Unavailable"])));
  }
  text("coverage", "Of " + number(models.n_scored_steps) + " factorial steps, " +
    number(models.validated) + " have direct VFE evaluations and " + number(models.proxy) +
    " use a proxy. Policy evaluations cover " + number(models.policy_evaluation_steps) +
    " steps. Cell baselines use sample-wide initial frequencies. A dash indicates no reported measurement.");
  const gaps = data.gaps;
  const gap = gaps.gap_filling, blind = gaps.location_blind_limit;
  text("gaps-source", "Source · " + gaps.source_label + ". Positive Brier skill beats persistence. Negative skill loses to it.");
  list("skills", [["Masked reports", number(gap.n_scored_steps)],
    ["Flat transition", signed(gap.flat_skill_vs_persistence, 4)],
    ["Speed-conditioned", signed(gap.scrp_skill_vs_persistence, 4)],
    ["Location hidden after start", number(blind.n_scored_steps)],
    ["Flat transition", signed(blind.flat_skill_vs_persistence, 4)],
    ["Speed-conditioned", signed(blind.scrp_skill_vs_persistence, 4)]]);
  text("edge", "The change from conditioning on speed is " + signed(gap.speed_clamp_edge, 4) +
    " for masked reports and " + signed(blind.speed_clamp_edge, 4) +
    " with locations hidden. The filters fit the full sequence before masking and retain displacement-derived speed. " +
    "Persistence holds the last reported cell across gaps. In the second test it uses the base rate first, then the previous true cell.");
  list("files", Object.entries(data.sha256));
  showTab();
})();
