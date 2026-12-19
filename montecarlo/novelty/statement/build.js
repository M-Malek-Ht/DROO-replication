const fs = require('fs');
const {Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, AlignmentType,
  BorderStyle, ShadingType, Footer, PageNumber, LevelFormat, HeadingLevel, VerticalAlign, PageBreak} = require('docx');

const FONT = "Times New Roman";
const body = (children, opts = {}) => new Paragraph({ children: Array.isArray(children) ? children : [new TextRun(children)],
  alignment: AlignmentType.JUSTIFIED, keepLines: true, widowControl: true, spacing: { after: 120, line: 264 }, ...opts });
const t = (text, o = {}) => new TextRun({ text, ...o });
const b = (text) => new TextRun({ text, bold: true });
const i = (text) => new TextRun({ text, italics: true });
const h1 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(text)] });
const h2 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(text)] });
const bullet = (children) => new Paragraph({ numbering: { reference: "bul", level: 0 },
  children: Array.isArray(children) ? children : [new TextRun(children)], alignment: AlignmentType.JUSTIFIED, keepLines: true, widowControl: true, spacing: { after: 60, line: 264 } });
const bulletK = (children) => new Paragraph({ numbering: { reference: "bul", level: 0 }, keepNext: true, keepLines: true,
  children, alignment: AlignmentType.JUSTIFIED, spacing: { after: 60, line: 264 } });
const num = (children, ref = "obj") => new Paragraph({ numbering: { reference: ref, level: 0 },
  children: Array.isArray(children) ? children : [new TextRun(children)], alignment: AlignmentType.JUSTIFIED, keepLines: true, widowControl: true, spacing: { after: 60, line: 264 } });

const border = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(widths, rows, caption) {
  const total = widths.reduce((a, c) => a + c, 0);
  const trs = rows.map((r, ri) => new TableRow({ tableHeader: ri === 0, cantSplit: true, children: r.map((c, ci) => new TableCell({
    borders, width: { size: widths[ci], type: WidthType.DXA }, verticalAlign: VerticalAlign.CENTER,
    shading: ri === 0 ? { fill: "E6E6E6", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 50, bottom: 50, left: 100, right: 100 },
    children: [new Paragraph({ keepNext: ri < rows.length - 1, keepLines: true, spacing: { after: 0, line: 240 }, alignment: ci === 0 ? AlignmentType.LEFT : AlignmentType.LEFT,
      children: [new TextRun({ text: c, bold: ri === 0, size: 20 })] })] })) }));
  return [
    new Paragraph({ keepNext: true, alignment: AlignmentType.CENTER, spacing: { before: 120, after: 80 }, children: [b(caption.split(".")[0] + ". "), t(caption.split(". ").slice(1).join(". "))] }),
    new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths, rows: trs }),
    new Paragraph({ spacing: { after: 120 }, children: [] }),
  ];
}

// ---------- cover ----------
const rule = () => new Paragraph({ border: { bottom: { style: BorderStyle.SINGLE, size: 8, color: "000000", space: 1 } }, spacing: { after: 0 }, children: [] });
const c = (text, o = {}, sp = {}) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 0, ...sp }, children: [new TextRun({ text, ...o })] });
const cover = [
  c("American University of Beirut", { size: 32, bold: true }, { before: 600, after: 80 }),
  c("Department of Computer Science", { size: 24 }, { after: 1000 }),
  c("FINAL YEAR PROJECT", { size: 24, bold: true, characterSpacing: 40 }, { after: 200 }),
  c("Statement of Novelty", { size: 28 }, { after: 500 }),
  rule(),
  c("Ranking, Not Search:", { size: 34, bold: true }, { before: 360, after: 40 }),
  c("Why Learned Offloading Fails Under Shared", { size: 34, bold: true }, { after: 40 }),
  c("Edge-Server Capacity, and How to Fix It", { size: 34, bold: true }, { after: 240 }),
  c("A ranking-aware extension of DROO for wireless-powered", { size: 24, italics: true }, { after: 40 }),
  c("mobile-edge computing networks (Part II of the project)", { size: 24, italics: true }, { after: 360 }),
  rule(),
  c("Submitted by", { size: 22, italics: true }, { before: 1500, after: 60 }),
  c("Mohamad Malek Hotait", { size: 28, bold: true }, { after: 440 }),
  c("Submitted to", { size: 22, italics: true }, { after: 60 }),
  c("Prof. Mohamad Zalghout", { size: 28, bold: true }, { after: 1300 }),
  c("19 December 2026", { size: 24 }),
];

const figure = (file, w, h, n, cap) => [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 }, keepNext: true,
    children: [new ImageRun({ type: "png", data: fs.readFileSync(file), transformation: { width: w, height: h },
      altText: { title: "Figure " + n, description: cap, name: "fig" + n } })] }),
  new Paragraph({ alignment: AlignmentType.JUSTIFIED, keepLines: true, spacing: { after: 160, line: 240 }, indent: { left: 300, right: 300 },
    children: [new TextRun({ text: "Figure " + n + ". ", bold: true, size: 20 }), new TextRun({ text: cap, size: 20 })] }),
];
const sub = (x) => t(x, { subScript: true });
const sup = (x) => t(x, { superScript: true });
const eq = (children) => new Paragraph({ alignment: AlignmentType.CENTER, keepLines: true, spacing: { before: 60, after: 120 }, children });

const content = [
  h1("1. Summary"),
  body([t("Part I of this project replicated DROO [1] and showed, with a Monte Carlo study, that its accuracy drops when the wireless devices compete for a shared edge server of limited speed: from 0.999 of the optimum in the paper's setting to 0.931 with a 0.05 GHz server. This statement identifies "), i("why"), t(" this happens in the settings we tested, shows that a small search can recover the loss, and proposes the method that Part II will develop.")]),
  body([b("Claim. "), t("To our knowledge, this is the first study to split the errors of DROO-style learned offloading into "), i("search misses"), t(" (the optimum was within the reach of the candidate generator but was not tried) and "), i("ranking misses"), t(" (no candidate the generator can produce is optimal). In the shared-server settings we tested (N = 10, one AP, 5 seeds, 9,000 frames checked against every possible decision), "), b("none"), t(" of DROO's misses was a search miss: the optimum was never a top-k set of the actor's scores, so no threshold-based candidate could have reached it. Existing DROO variants mainly improve the quantizer or enlarge the candidate set [6]–[9]. Our results suggest that this route is unlikely to remove the error in this setting.")]),
  body([b("Novel contributions.")]),
  num([b("Diagnosis. "), t("A search-versus-ranking test for learned offloading, and evidence that, under shared server capacity, offloading becomes a competition between devices that DROO's per-device actor often ranks wrongly (Section 3).")], "obj"),
  num([b("Evidence that the error is local and learnable. "), t("A critic-guided swap search around DROO's choice, in the spirit of predict-and-search methods [10], [11], recovers 0.9993–1.0000 of the optimum in our tests. Using it to relabel only 10 % of the training frames already lifts DROO itself from 0.931 to 0.965 (Section 4).")], "obj"),
  num([b("Ranking-aware DROO (RA-DROO), the Part II method. "), t("A set-based actor that ranks devices jointly and predicts how many should offload, trained from sparse swap-search labels, so that three candidates per frame suffice. Target, to be tested in Part II: at least 0.99 of the optimum at a fraction of the cost of coordinate descent (Section 5).")], "obj"),
  num([b("Open, reproducible evidence. "), t("Every number in this statement comes from 148 simulation runs and one timing script, all in the project repository and repeatable with one command each [14].")], "obj"),

  h1("2. Setting"),
  body([t("We use the wireless-powered MEC model of [1], [2] as generalised in Part I. An access point (AP) first transfers energy to N devices; each device i then either computes locally (x"), sub("i"), t(" = 0) or offloads its task to the edge server at the AP (x"), sub("i"), t(" = 1). For a given decision x, the time and energy split is a convex problem (P2), solved exactly by our verified solver. The objective is the weighted sum computation rate Q(x).")]),
  body([t("Part I added two physical limits that the original paper leaves out. The edge server has a finite CPU speed f"), sub("s"), t(", shared equally by the devices that offload to it, and each task has a finite size L bits per frame:")]),
  eq([t("r"), sub("i"), t(" ≤ f"), sub("s"), t(" / (φ · n"), sub("off"), t(")   for every offloading device,      r"), sub("i"), t(" · T ≤ L   for every device,")]),
  body([t("where φ is the number of CPU cycles per bit and n"), sub("off"), t(" = Σ"), sub("i"), t(" x"), sub("i"), t(". With these limits, one device's decision changes every other offloading device's rate. In the original model, devices interact only through the shared frame time, so each device's best choice depends mostly on its own channel.")]),
  body([t("DROO's actor maps the channels to one score x̂"), sub("i"), t(" ∈ (0, 1) per device. Its order-preserving quantizer then builds K candidates by thresholding these scores. Every candidate is therefore a "), i("top-k set"), t(" T"), sub("k"), t("(x̂): offload the k devices with the highest scores. The (P2) solver acts as the critic, picks the best candidate, and that candidate becomes the training label.")]),

  h1("3. Finding: Ranking Misses, Not Search Misses"),
  h2("3.1 Test"),
  body([t("For N = 10, the optimum is found by solving all 2"), sup("10"), t(" = 1,024 decisions. On 300 frames from the last 2,000 of each 10,000-frame run, a frame is a "), b("miss"), t(" if DROO is more than 0.01 % below the optimum Q*. A miss is a "), b("search miss"), t(" if some top-k set of the actor's scores is near-optimal, i.e. Q(T"), sub("k"), t("(x̂)) ≥ (1 − 10"), sup("−4"), t(") Q* for some k = 0, …, N. Such a miss could be fixed by a better quantizer or a larger K. Otherwise it is a "), b("ranking miss"), t(": no threshold on the scores can produce the optimum, so the actor's order of devices is wrong.")]),
  h2("3.2 Results"),
  ...table([2300, 1500, 900, 1250, 1250, 1826], [
    ["Setting", "DROO / optimum", "Hits", "Search misses", "Ranking misses", "Optimal no. offloading"],
    ["Server f_s = 0.05 GHz", "0.931 ± 0.012", "35 %", "0 %", "65 %", "1.08"],
    ["Server f_s = 0.1 GHz", "0.955 ± 0.027", "60 %", "0 %", "40 %", "1.39"],
    ["Server f_s = 0.2 GHz", "0.993 ± 0.002", "85 %", "0 %", "15 %", "1.99"],
    ["Task L = 100 kbit", "0.971 ± 0.004", "7 %", "0 %", "93 %", "3.75"],
    ["Task L = 200 kbit", "0.983 ± 0.003", "40 %", "0 %", "60 %", "5.21"],
    ["Paper setting (no limits)", "0.999 ± 0.001", "91 %", "0 %", "9 %", "2.94"],
  ], "Table 1. Classification of DROO's decisions (N = 10, K = N, mean ± std over 5 seeds, 300 evaluation frames per run). The DROO ratios reproduce the Part I Monte Carlo study to the fourth decimal."),
  ...figure('./diagnosis.png', 600, 230, 1, "(a) Share of evaluation frames on which DROO is optimal (hit) or misses, by type; search misses are zero in every setting. (b) Rate relative to the exhaustive optimum for each candidate generator (mean and standard deviation over 5 seeds). The dotted line marks 0.99."),
  h2("3.3 What the results show"),
  bullet([b("More candidates did not help. "), t("Trying every top-k set of the scores (K = N + 1) gives 0.918 ± 0.028 at 0.05 GHz, no better than DROO. This differs from the explanation in QAROO [6], the closest DROO variant that analyses DROO's errors: it attributes them to “homogeneous and redundant candidate actions”. That explanation may well hold in the unlimited-server setting it studies. In our shared-capacity tests, the missing optimum was not among any of the candidates a threshold on the scores can produce. QAROO's own quantizer was not tested here; it is a planned baseline (Table 4).")]),
  bullet([b("Shared capacity turns offloading into a competition. "), t("With a 0.05 GHz server, 93 % of optimal decisions offload exactly one device. DROO chooses the right number of devices (1.11 on average, against 1.08) but still misses the optimum in 65 % of frames, every time with a ranking miss. Which device should win depends on all the channels together, and in our runs DROO's actor, which scores each device separately, did not learn this reliably.")]),
  bullet([b("The labels were mostly not ambiguous. "), t("With a slow server (0.05–0.2 GHz), only 1.2–1.3 decisions on average lie within 1 % of the optimum, so the errors there are not caused by many near-equal answers. With finite tasks (L = 100 kbit) about 11 decisions lie within 1 %, so near-ties may add to the errors in that case.")]),
  bullet([b("DROO may reinforce its own errors. "), t("DROO trains on the best of its own candidates. When none of them is right, it stores a sub-optimal label, which can reinforce the same ranking; Section 4.2 supports this. A simple physical prior (also trying the top-k sets by weight × channel gain) helps, reaching 0.972, but still leaves 46 % of frames as ranking misses.")]),

  h1("4. Evidence That the Error Is Local and Learnable"),
  h2("4.1 Critic-guided swap search"),
  body([t("If the optimum lies just outside DROO's candidate set, a small search around DROO's choice should find it. After DROO's K candidates, the same (P2) solver also scores every single-device flip and every swap of one offloading device with one local device in the best candidate, and keeps the best of all. This is a one-step local search, close to the predict-and-search idea in mixed-integer programming [10], [11] and to the coordinate descent baseline of [2]. We therefore do not claim the search itself as new. We use it as a measuring tool and, in Section 5, as a teacher.")]),
  ...table([3000, 1700, 1900, 2426], [
    ["Setting", "DROO", "DROO + swap search", "Candidates per frame"],
    ["N = 10, f_s = 0.05 GHz", "0.931 ± 0.012", "0.9994 ± 0.0003", "10 → 30"],
    ["N = 10, f_s = 0.1 GHz", "0.955 ± 0.027", "0.9993 ± 0.0003", "10 → 32"],
    ["N = 10, f_s = 0.2 GHz", "0.993 ± 0.002", "0.9999 ± 0.0001", "10 → 35"],
    ["N = 10, L = 100 kbit", "0.971 ± 0.004", "0.9997 ± 0.0001", "10 → 39"],
    ["N = 10, L = 200 kbit", "0.983 ± 0.003", "1.0000 ± 0.0000", "10 → 43"],
    ["N = 30, f_s = 0.1 GHz (vs CD)", "0.929 ± 0.032", "0.9986 ± 0.0006", "30 → 95"],
    ["N = 30, f_s = 0.3 GHz (vs CD)", "0.944 ± 0.020", "0.9992 ± 0.0001", "30 → 128"],
    ["N = 30, paper setting (vs CD)", "0.988 ± 0.001", "0.9994 ± 0.0000", "30 → 177"],
  ], "Table 2. Rate relative to the optimum (N = 10, exhaustive search, 5 seeds) or to coordinate descent (CD, N = 30, 3 seeds, as in [1])."),
  h2("4.2 The actor can learn the right ranking"),
  body([t("To separate better labels from more search, we ran the swap search on only every tenth frame and stored its result as the training label. The other 90 % of frames, including every evaluation frame, used plain DROO. Plain DROO's accuracy then rose from 0.931 ± 0.012 to 0.965 ± 0.012 at 0.05 GHz, and from 0.955 ± 0.027 to 0.992 ± 0.003 at 0.1 GHz. This suggests that the ranking error is not a hard limit of the network, and that part of it comes from DROO training on its own sub-optimal choices.")]),
  h2("4.3 Cost: why the search is not the final method"),
  ...table([3100, 1800, 2100, 2026], [
    ["Setting", "DROO (ms)", "DROO + swap (ms)", "Coordinate descent (ms)"],
    ["N = 10, f_s = 0.05 GHz", "6.2", "11.9", "9.9"],
    ["N = 30, f_s = 0.1 GHz", "30.7", "65.4", "24.5"],
    ["N = 30, f_s = 0.3 GHz", "29.7", "115.6", "43.2"],
    ["N = 30, paper setting", "7.9", "47.6", "215.0"],
  ], "Table 3. Decision time per frame on one CPU core, measured alone."),
  body([t("In the paper's setting, DROO + swap is 4.5 times faster than coordinate descent. With a slow server, however, coordinate descent needs only 4 to 6 solver calls, so it is as fast as DROO, and the swap search is slower than both. "), b("In the shared-capacity settings we measured, DROO had no speed advantage over coordinate descent, as well as lower accuracy."), t(" The method in Section 5 should keep the accuracy of the search while cutting the candidates from N to about three.")]),

  h1("5. Proposed Method: Ranking-Aware DROO (RA-DROO)"),
  body([t("RA-DROO keeps DROO's structure: an actor proposes a few decisions, and the exact (P2) solver chooses among them, so every decision stays feasible. It changes what the actor learns and where its labels come from (Fig. 2).")]),
  ...figure('./fig_method.png', 600, 244, 2, "RA-DROO. Every frame, a set-based actor ranks the devices and predicts how many should offload; three top-k candidates are scored by the (P2) solver. On a decaying fraction p of frames, the swap search improves the chosen action, and the improved action becomes the training label."),
  num([b("Set-based actor. "), t("Each device is described by its channel, weight and, when relevant, the server speed and task size. One or two self-attention layers let every device's score depend on all the others. The network is permutation-equivariant, so the same weights apply to any number of devices. Context such as f"), sub("s"), t(" and L enters as an input, so one model can serve servers of different speeds.")], "rq"),
  num([b("Ranking and count outputs. "), t("The actor outputs a score per device and a distribution over the number k of devices to offload. Candidates are the top-k sets for the predicted k and its two neighbours, so K = 3 instead of K = N.")], "rq"),
  num([b("Ranking loss. "), t("Besides DROO's per-device cross-entropy, a pairwise loss pushes every device in the labelled set above every device outside it, and a cross-entropy loss trains the count. Differentiable sorting and top-k losses [12], [13] are a drop-in alternative.")], "rq"),
  num([b("Sparse search teacher. "), t("The swap search of Section 4 runs on a fraction p of frames and replaces the stored label. p starts near 1 and decays (for example, to 5 %), so the long-run cost stays close to K = 3 solver calls per frame. An optional trigger also runs the search when the actor is uncertain, for example when the top two candidates score within 0.1 %.")], "rq"),
  body([b("Why we expect it to work. "), t("Section 3 shows that, in the tested settings, the optimum is usually a small set whose membership depends on comparing devices, which self-attention handles and independent scores do not. Section 4.2 shows that better labels alone already improve a plain actor. RA-DROO combines both. The planned ablations remove each part in turn: attention, ranking loss, count head and teacher.")]),
  body([b("Estimated cost. "), t("At N = 30, one (P2) solve with a slow server costs about 1 ms in our implementation (Table 3), so three candidates should take about 3–4 ms per frame. If the accuracy target is met, that would be roughly 6 to 14 times faster than coordinate descent under shared capacity (Table 3), with accuracy close to the swap search. This is a target to be measured, not a result.")]),

  h1("6. Relation to Existing Work"),
  body([b("DROO and its variants. "), t("DROO [1] and LyDROO [3] assume a powerful edge server whose computing time is neglected. The integrated optimisation-learning framework of Li et al. [4] names the sharing of limited edge resources as a source of coupling, but does not analyse its effect on the actor. Several DROO variants change the quantizer or the actor: KNN versus order-preserving quantization [5], uncertainty-guided quantization with a recurrent actor in QAROO [6], quantizers adapted to multi-UAV assignment [7], and other DROO variants [8], [9]. As far as we found, they aim at more, or more diverse, candidates, and are evaluated without shared server capacity. Our diagnosis suggests why this route is unlikely to be enough once capacity is shared.")]),
  body([b("DROO with several APs. "), t("DROO-style learning for wireless-powered networks with several APs has been published [15], [16]. As far as their published descriptions show, these works do not model server capacity, and [15] reports more than 95 % of the optimum. Multi-AP alone is therefore not claimed as new here. It is the planned extension of RA-DROO.")]),
  body([b("Predict, then search. "), t("Predict-and-Search [10] and Neural Diving [11] predict binary variables with a neural network and then let a solver search around the prediction. Coordinate descent [2] is DROO's own local-search baseline. The swap search of Section 4 belongs to this family, and we credit it as such. Our new use of it is diagnostic, and as a sparse teacher for the actor.")]),
  body([b("Capacity-limited offloading. "), t("Limited server capacity in wireless-powered MEC has been solved with convex optimisation, without learning [17]. Graph-diffusion methods generate multi-server offloading decisions under per-server capacity by sampling many candidates [18], but, to our knowledge, neither analyses why a learned actor fails nor compares with DROO.")]),
  body([b("Learning to rank. "), t("Ranking models have been used to choose branching variables in mixed-integer solvers [19], and differentiable sorting gives trainable ranking losses [12], [13]. To our knowledge, no offloading method trains its actor with a ranking objective.")]),
  body([t("Our literature check screened the titles of all 1,239 papers that OpenAlex lists as citing DROO (769 in Semantic Scholar) and read the abstracts or full texts of about 20. Paywalled full texts and non-English work may still hold related results, so the novelty is stated “to our knowledge”.")]),

  new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, children: [new TextRun("7. Plan for Part II (January–May 2027)")] }),
  h2("7.1 Research questions"),
  num([t("Why does DROO lose accuracy under shared server capacity? "), i("(Preliminary answer in Section 3: ranking misses; to be confirmed at larger scale.)")], "rq2"),
  num([t("Can RA-DROO reach at least 0.99 of the optimum with three candidates per frame, and be faster than coordinate descent at N = 30?")], "rq2"),
  num([t("Does one trained RA-DROO generalise to unseen numbers of devices and server speeds without retraining?")], "rq2"),
  num([t("How does RA-DROO compare with a newer DRL method (PPO [20]) and with DROO variants for several capacity-limited APs?")], "rq2"),
  h2("7.2 Schedule"),
  ...table([1500, 5226, 2300], [
    ["Weeks", "Task", "Deliverable"],
    ["1–2", "RA-DROO v1: set-based actor and ranking loss, N = 10, one shared server; QAROO-style quantizer [6] as an extra baseline", "First accuracy vs DROO"],
    ["3–4", "Count head, K = 3 candidates, decaying search teacher; timing vs coordinate descent", "RQ2 at N = 10 and N = 30"],
    ["5–6", "Generalisation: train on some N and f_s, test on unseen ones (N = 5–50)", "RQ3"],
    ["7–8", "PPO baseline on the same environment and solver", "RQ4, first half"],
    ["9–10", "Several APs with capacity-limited servers: rank device–AP pairs", "RQ4, second half"],
    ["11–12", "Robustness (moving devices, random placement, time-varying server load) and ablations", "Full Monte Carlo study"],
    ["13–14", "Extension (server cooperation or theory) and conference-paper draft", "Paper draft"],
    ["15–16", "Final report and presentation", "Report, slides, code"],
  ], "Table 4. Planned schedule for Part II."),
  body([t("The first RA-DROO is a few weeks of work, because the simulator, solver, search, evaluation and statistics already exist from Part I and this study. This leaves room for the extensions in weeks 9–14.")]),
  h2("7.3 Possible extensions"),
  bullet([b("Several APs. "), t("Rank device–AP pairs instead of devices, with one count per server. This addresses the multi-AP failures seen in Part I.")]),
  bullet([b("Time-varying server load. "), t("Other traffic changes f"), sub("s"), t(" from frame to frame. Coordinate descent must then re-solve every time, while RA-DROO takes f"), sub("s"), t(" as an input.")]),
  bullet([b("Server cooperation "), t("(the proposal's stretch goal). A busy server forwards work to a neighbour, which adds one more ranked choice per device.")]),
  bullet([b("Theory. "), t("A condition on the coupling under which the optimal set is, or is not, a top-k set of any per-device score. This would explain the finding beyond simulation.")]),
  h2("7.4 Risks and mitigation"),
  bullet([b("The actor may not learn the ranking well enough. "), t("Mitigation: keep the uncertainty-triggered search as a fallback. The result is still a measured accuracy–cost trade-off between DROO, RA-DROO, the search and coordinate descent.")]),
  bullet([b("Coordinate descent is fast in this regime. "), t("Mitigation: report it honestly (Table 3), and test where it is slower: larger N, several APs, and time-varying load.")]),
  bullet([b("Unpublished overlap. "), t("Mitigation: the claim is worded “to our knowledge”, and the literature check is repeated before the paper draft.")]),
  bullet([b("Time. "), t("The extensions are ordered by priority and dropped from the end.")]),
  h2("7.5 Limitations"),
  bulletK([b("Simulation only, "), t("with the model assumptions of the proposal: full channel knowledge at the AP, equal sharing of the server CPU, one task per device per frame.")]),
  bulletK([b("Evidence size. "), t("Exhaustive checks are possible only up to N = 10. Larger networks are compared with coordinate descent, which is near-optimal but not guaranteed optimal. The preliminary results use 3–5 seeds per setting.")]),
  bullet([b("Scope. "), t("The finding concerns shared, limited server capacity and finite tasks, with one AP. A miss is counted when DROO is more than 0.01 % below the optimum, and a search miss is defined relative to top-k sets of the actor's scores, which is exactly the reach of DROO's order-preserving quantizer. In the paper's original setting DROO already reaches 0.999 of the optimum, and we do not claim otherwise.")]),

  new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, children: [new TextRun("References")] }),
  ...[
    "[1] L. Huang, S. Bi, and Y. J. Zhang, “Deep reinforcement learning for online computation offloading in wireless powered mobile-edge computing networks,” IEEE Trans. Mobile Comput., vol. 19, no. 11, pp. 2581–2593, Nov. 2020.",
    "[2] S. Bi and Y. J. Zhang, “Computation rate maximization for wireless powered mobile-edge computing with binary computation offloading,” IEEE Trans. Wireless Commun., vol. 17, no. 6, pp. 4177–4190, Jun. 2018.",
    "[3] S. Bi, L. Huang, H. Wang, and Y. J. Zhang, “Lyapunov-guided deep reinforcement learning for stable online computation offloading in mobile-edge computing networks,” IEEE Trans. Wireless Commun., vol. 20, no. 11, pp. 7519–7537, Nov. 2021.",
    "[4] X. Li, L. Huang, H. Wang, S. Bi, and Y. J. Zhang, “An integrated optimization-learning framework for online combinatorial computation offloading in MEC networks,” IEEE Wireless Commun., 2022 (arXiv:2104.06619).",
    "[5] M. T. Hassan and M. K. Hosain, “A comprehensive analysis of KNN and order preserving techniques for offloading efficiency in MEC networks,” in Proc. Int. Conf. Comput. Inf. Technol. (ICCIT), 2024.",
    "[6] Y. Yao, Y. Yang, H. Shi, C. Zhu, M. Chen, and A. Farouk, “QAROO: AI-driven online task offloading for energy-efficient and sustainable MEC networks,” arXiv:2604.25740, 2026.",
    "[7] J. Wu, Z. Yu, J. Guo, Z. Tang, T. Wang, and W. Jia, “Two-stage deep energy optimization in IRS-assisted UAV-based edge computing systems,” IEEE Trans. Mobile Comput., 2024.",
    "[8] X. Wu, X. Yan, S. Yuan, and C. Li, “Deep reinforcement learning-based adaptive offloading algorithm for wireless power transfer-aided mobile edge computing,” in Proc. IEEE WCNC, 2024.",
    "[9] H. Bayoumi, N. B. Abdel-Hamid, A. A. Eldin, and L. M. Labib, “Energy-harvesting reinforcement learning-based offloading decision algorithm for mobile edge computing networks (EHRL),” PLOS ONE, 2025.",
    "[10] Q. Han et al., “A GNN-guided predict-and-search framework for mixed-integer linear programming,” in Proc. ICLR, 2023.",
    "[11] V. Nair et al., “Solving mixed integer programs using neural networks,” arXiv:2012.13349, 2020.",
    "[12] A. Grover, E. Wang, A. Zweig, and S. Ermon, “Stochastic optimization of sorting networks via continuous relaxations (NeuralSort),” in Proc. ICLR, 2019.",
    "[13] F. Petersen, C. Borgelt, H. Kuehne, and O. Deussen, “Differentiable sorting networks for scalable sorting and ranking supervision,” in Proc. ICML, 2021.",
    "[14] M. M. Hotait, DROO replication, Monte Carlo and novelty study, github.com/M-Malek-Ht/DROO-replication (folder montecarlo/novelty).",
    "[15] S. Zhang, S. Bao, K. Chi, K. Yu, and S. Mumtaz, “DRL-based computation rate maximization for wireless powered multi-AP edge computing,” IEEE Trans. Commun., 2023.",
    "[16] G. Shen, K. Chi, O. Alfarraj, and A. K. R. Tolba, “Task offloading and resource allocation for wireless powered multi-AP mobile edge computing,” IEICE Trans. Fundamentals, 2024.",
    "[17] Y. Ye, L. Shi, X. Chu, R. Q. Hu, and G. Lu, “Resource allocation in backscatter-assisted wireless powered MEC networks with limited MEC computation capacity,” IEEE Trans. Wireless Commun., 2022.",
    "[18] R. Liang, B. Yang, P. Chen, X. Cao, Z. Yu, and M. Debbah, “GDSG: Graph diffusion-based solution generator for optimization problems in MEC networks,” IEEE Trans. Mobile Comput., 2025.",
    "[19] E. B. Khalil, P. Le Bodic, L. Song, G. Nemhauser, and B. Dilkina, “Learning to branch in mixed integer programming,” in Proc. AAAI, 2016.",
    "[20] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, “Proximal policy optimization algorithms,” arXiv:1707.06347, 2017.",
  ].map(s => new Paragraph({ keepLines: true, spacing: { after: 60, line: 252 }, indent: { left: 440, hanging: 440 }, children: [new TextRun({ text: s, size: 20 })] })),
];

const doc = new Document({
  creator: "Mohamad Malek Hotait", title: "Statement of Novelty: Ranking-aware DROO",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 28, bold: true, color: "000000" }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, bold: true, color: "000000" }, paragraph: { spacing: { before: 180, after: 80 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [
    { reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 400, hanging: 260 } } } }] },
    { reference: "rq", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 400, hanging: 300 } } } }] },
    { reference: "rq2", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "RQ%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 560, hanging: 460 } } } }] },
    { reference: "obj", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "C%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 500, hanging: 400 } } } }] },
  ] },
  sections: [
    { properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
      children: cover },
    { properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1300, bottom: 1300, left: 1440, right: 1440 }, pageNumbers: { start: 1 } } },
      footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], size: 20 })] })] }) },
      children: content },
  ],
});
Packer.toBuffer(doc).then(buf => { fs.writeFileSync('./Novelty_Statement.docx', buf); console.log('written'); });
