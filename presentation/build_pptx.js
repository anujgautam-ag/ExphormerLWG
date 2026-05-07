// Course-project presentation for Dynamic Exphormer + Topology Comparison.
// Build with:  node presentation/build_pptx.js
// Output:      presentation/DynamicExphormer.pptx
const pptxgen = require("pptxgenjs");
const path = require("path");
const fs = require("fs");

// --------- Theme ---------
// Ocean-Gradient palette + a warm-coral accent for the "ours" call-outs.
const THEME = {
  bgDark:      "0A1F33",   // deep navy for title/section slides
  bgLight:     "FFFFFF",   // white for content slides
  primary:     "065A82",   // deep ocean blue
  secondary:   "1C7293",   // teal
  midnight:    "21295C",   // dark blue
  accent:      "F96167",   // coral - reserved for "ours / dynamic"
  textOnDark:  "FFFFFF",
  textOnLight: "1B2733",
  muted:       "64748B",
  divider:     "C7D9E5",
  cardFill:    "F1F6FA",
};

const FONT_HEAD = "Calibri";
const FONT_BODY = "Calibri";

const REPO = path.resolve(__dirname, "..");
const FIG  = path.join(REPO, "results", "figures");

function fig(name) {
  return path.join(FIG, name);
}

// Helper to ensure files exist before referencing them.
for (const name of [
  "topology_metrics.png", "receptive_field_growth.png",
  "topology_accuracy.png", "dynamic_vs_static.png",
]) {
  if (!fs.existsSync(fig(name))) {
    console.error("[ERROR] missing figure:", fig(name));
    process.exit(1);
  }
}

// --------- Build ---------
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";   // 13.3 x 7.5 inches
pres.title  = "Dynamic Exphormer + Topology Comparison";
pres.author = "Course Project Team";

const W = 13.3, H = 7.5;

// ============================================================
// Slide 1: Title
// ============================================================
{
  const s = pres.addSlide();
  s.background = { color: THEME.bgDark };

  // Big accent block on the left edge
  s.addShape(pres.shapes.RECTANGLE, {
    x: 0, y: 0, w: 0.4, h: H, fill: { color: THEME.accent }, line: { type: "none" },
  });

  s.addText("Dynamic Exphormer", {
    x: 1.0, y: 1.6, w: 11.5, h: 1.4,
    fontFace: FONT_HEAD, fontSize: 56, bold: true,
    color: THEME.textOnDark, margin: 0,
  });
  s.addText("Layer-wise rewiring + topology comparison for sparse graph transformers", {
    x: 1.0, y: 3.0, w: 11.5, h: 0.7,
    fontFace: FONT_BODY, fontSize: 22, italic: true,
    color: "9CC2DA", margin: 0,
  });

  // Three-pillar summary
  const pillars = [
    { title: "Pitch A",  body: "Resample the expander every transformer layer instead of fixing it once." },
    { title: "Pitch C",  body: "Replace the expander with small-world / scale-free / Erdos-Renyi overlays." },
    { title: "Combo",    body: "Dynamic rewiring rescues weaker topologies. \"How often\" matters more than \"what.\"" },
  ];
  pillars.forEach((p, i) => {
    const x = 1.0 + i * 4.0;
    s.addShape(pres.shapes.RECTANGLE, {
      x, y: 4.4, w: 3.7, h: 1.9,
      fill: { color: "11324F" }, line: { type: "none" },
      shadow: { type: "outer", blur: 6, offset: 2, angle: 135, color: "000000", opacity: 0.30 },
    });
    s.addShape(pres.shapes.RECTANGLE, {
      x, y: 4.4, w: 0.08, h: 1.9, fill: { color: THEME.accent }, line: { type: "none" },
    });
    s.addText(p.title, {
      x: x + 0.25, y: 4.55, w: 3.4, h: 0.45,
      fontFace: FONT_HEAD, fontSize: 16, bold: true, color: THEME.accent, margin: 0,
    });
    s.addText(p.body, {
      x: x + 0.25, y: 5.05, w: 3.4, h: 1.1,
      fontFace: FONT_BODY, fontSize: 12, color: "BFD4E3", margin: 0,
    });
  });

  s.addText("Course Project  |  Based on Shirzad et al. (ICML 2023)", {
    x: 1.0, y: 6.7, w: 11.5, h: 0.4,
    fontFace: FONT_BODY, fontSize: 12, color: "94A6B6", margin: 0,
  });
}

// ============================================================
// Slide 2: The paper in one slide
// ============================================================
{
  const s = pres.addSlide();
  s.background = { color: THEME.bgLight };

  s.addText("Exphormer in one slide", {
    x: 0.6, y: 0.3, w: 12.0, h: 0.7,
    fontFace: FONT_HEAD, fontSize: 32, bold: true, color: THEME.midnight, margin: 0,
  });
  s.addText("Sparse graph transformer; O(|V|+|E|) attention via three overlay edge sets", {
    x: 0.6, y: 1.0, w: 12.0, h: 0.4,
    fontFace: FONT_BODY, fontSize: 14, italic: true, color: THEME.muted, margin: 0,
  });

  // Three pillars laid out horizontally
  const items = [
    { num: "1", title: "Local edges",     body: "The input graph's own edges. Captures topology and locality." },
    { num: "2", title: "Expander edges",  body: "Random regular near-Ramanujan graph. ~O(n) extra edges, short paths between any pair." },
    { num: "3", title: "Virtual nodes",   body: "A handful of global \"sink\" tokens. Each is connected to every real node." },
  ];
  items.forEach((it, i) => {
    const x = 0.6 + i * 4.2;
    const y = 1.7;
    s.addShape(pres.shapes.RECTANGLE, {
      x, y, w: 4.0, h: 2.6,
      fill: { color: THEME.cardFill }, line: { type: "none" },
      shadow: { type: "outer", blur: 4, offset: 1, angle: 135, color: "000000", opacity: 0.10 },
    });
    s.addShape(pres.shapes.OVAL, {
      x: x + 0.25, y: y + 0.25, w: 0.65, h: 0.65,
      fill: { color: THEME.primary }, line: { type: "none" },
    });
    s.addText(it.num, {
      x: x + 0.25, y: y + 0.27, w: 0.65, h: 0.62,
      fontFace: FONT_HEAD, fontSize: 22, bold: true, color: "FFFFFF",
      align: "center", valign: "middle", margin: 0,
    });
    s.addText(it.title, {
      x: x + 1.05, y: y + 0.28, w: 2.7, h: 0.55,
      fontFace: FONT_HEAD, fontSize: 17, bold: true, color: THEME.midnight, margin: 0,
    });
    s.addText(it.body, {
      x: x + 0.25, y: y + 1.1, w: 3.5, h: 1.4,
      fontFace: FONT_BODY, fontSize: 13, color: THEME.textOnLight, margin: 0,
    });
  });

  // Key claim box at the bottom
  s.addShape(pres.shapes.RECTANGLE, {
    x: 0.6, y: 4.6, w: 12.0, h: 1.9,
    fill: { color: THEME.midnight }, line: { type: "none" },
  });
  s.addShape(pres.shapes.RECTANGLE, {
    x: 0.6, y: 4.6, w: 0.10, h: 1.9, fill: { color: THEME.accent }, line: { type: "none" },
  });
  s.addText("Headline claim", {
    x: 0.85, y: 4.75, w: 11.5, h: 0.4,
    fontFace: FONT_HEAD, fontSize: 14, bold: true, color: THEME.accent, margin: 0,
  });
  s.addText(
    "Linear-cost attention that spectrally approximates full attention, " +
    "matches dense GraphGPS empirically, and scales to graphs the dense version cannot fit in memory.",
    {
      x: 0.85, y: 5.2, w: 11.5, h: 1.2,
      fontFace: FONT_BODY, fontSize: 16, color: "FFFFFF", margin: 0,
    }
  );

  s.addText(
    "What this project asks: \"is the expander the right primitive, and is reusing it across layers the right schedule?\"",
    {
      x: 0.6, y: 6.7, w: 12.0, h: 0.4,
      fontFace: FONT_BODY, fontSize: 12, italic: true, color: THEME.muted, margin: 0,
    }
  );
}

// ============================================================
// Slide 3: The two design choices we ablate
// ============================================================
{
  const s = pres.addSlide();
  s.background = { color: THEME.bgLight };

  s.addText("Two design choices we challenge", {
    x: 0.6, y: 0.3, w: 12.0, h: 0.7,
    fontFace: FONT_HEAD, fontSize: 32, bold: true, color: THEME.midnight, margin: 0,
  });

  // Two columns
  const cards = [
    {
      label:    "Pitch A",
      title:    "When is the expander sampled?",
      paper:    "ONCE - at dataset-build time. Every transformer layer reuses the same shortcut.",
      ours:     "EVERY LAYER, EVERY FORWARD PASS. Layer 1: A-Z; layer 2: A-Q; layer 3: A-M.",
      x: 0.6,
    },
    {
      label:    "Pitch C",
      title:    "What kind of graph is the expander?",
      paper:    "A near-Ramanujan random regular graph. Spectral gap drives the universal-approximation argument.",
      ours:     "Watts-Strogatz, Barabasi-Albert, Erdos-Renyi. Same sparsity budget, different structural priors.",
      x: 6.85,
    },
  ];
  cards.forEach(c => {
    const y = 1.4;
    // Outer card
    s.addShape(pres.shapes.RECTANGLE, {
      x: c.x, y, w: 5.85, h: 5.6,
      fill: { color: THEME.cardFill }, line: { type: "none" },
      shadow: { type: "outer", blur: 5, offset: 2, angle: 135, color: "000000", opacity: 0.10 },
    });
    s.addShape(pres.shapes.RECTANGLE, {
      x: c.x, y, w: 5.85, h: 0.55, fill: { color: THEME.primary }, line: { type: "none" },
    });
    s.addText(c.label, {
      x: c.x + 0.3, y: y + 0.05, w: 5.4, h: 0.45,
      fontFace: FONT_HEAD, fontSize: 16, bold: true, color: "FFFFFF", margin: 0,
    });
    s.addText(c.title, {
      x: c.x + 0.3, y: y + 0.75, w: 5.4, h: 0.5,
      fontFace: FONT_HEAD, fontSize: 18, bold: true, color: THEME.midnight, margin: 0,
    });

    // "Paper" sub-card
    s.addText("Paper:", {
      x: c.x + 0.3, y: y + 1.5, w: 1.0, h: 0.35,
      fontFace: FONT_HEAD, fontSize: 13, bold: true, color: THEME.muted, margin: 0,
    });
    s.addText(c.paper, {
      x: c.x + 0.3, y: y + 1.85, w: 5.3, h: 1.2,
      fontFace: FONT_BODY, fontSize: 13, color: THEME.textOnLight, margin: 0,
    });

    // Coral divider
    s.addShape(pres.shapes.RECTANGLE, {
      x: c.x + 0.3, y: y + 3.15, w: 5.3, h: 0.03,
      fill: { color: THEME.accent }, line: { type: "none" },
    });

    // "Ours" sub-card
    s.addText("Ours:", {
      x: c.x + 0.3, y: y + 3.3, w: 1.0, h: 0.35,
      fontFace: FONT_HEAD, fontSize: 13, bold: true, color: THEME.accent, margin: 0,
    });
    s.addText(c.ours, {
      x: c.x + 0.3, y: y + 3.65, w: 5.3, h: 1.7,
      fontFace: FONT_BODY, fontSize: 13, bold: true, color: THEME.midnight, margin: 0,
    });
  });
}

// ============================================================
// Slide 4: Pitch A intuition
// ============================================================
{
  const s = pres.addSlide();
  s.background = { color: THEME.bgLight };

  s.addText("Pitch A  -  Why resample every layer?", {
    x: 0.6, y: 0.3, w: 12.0, h: 0.7,
    fontFace: FONT_HEAD, fontSize: 30, bold: true, color: THEME.midnight, margin: 0,
  });
  s.addText("Reusing the same expander wastes layers; resampling buys exponential receptive-field growth", {
    x: 0.6, y: 1.0, w: 12.0, h: 0.4,
    fontFace: FONT_BODY, fontSize: 14, italic: true, color: THEME.muted, margin: 0,
  });

  // Left: walk-through diagram in text form
  const x0 = 0.6, y0 = 1.6;
  s.addShape(pres.shapes.RECTANGLE, {
    x: x0, y: y0, w: 6.0, h: 5.5,
    fill: { color: THEME.cardFill }, line: { type: "none" },
  });
  s.addText("Static (paper)", {
    x: x0 + 0.3, y: y0 + 0.2, w: 5.6, h: 0.45,
    fontFace: FONT_HEAD, fontSize: 18, bold: true, color: THEME.primary, margin: 0,
  });
  const staticLines = [
    "Layer 1:  A attends to Z   (random)",
    "Layer 2:  A attends to Z   (same!)",
    "Layer 3:  A attends to Z   (still same)",
    "",
    "After 3 layers, A has one truly",
    "distant neighbor. The shortcut is",
    "consumed in layer 1.",
  ];
  s.addText(
    staticLines.map((t, i) => ({ text: t, options: { breakLine: i < staticLines.length - 1 } })),
    {
      x: x0 + 0.3, y: y0 + 0.85, w: 5.6, h: 4.3,
      fontFace: "Consolas", fontSize: 14, color: THEME.textOnLight, margin: 0,
      valign: "top",
    }
  );

  const x1 = 6.85;
  s.addShape(pres.shapes.RECTANGLE, {
    x: x1, y: y0, w: 6.0, h: 5.5,
    fill: { color: THEME.cardFill }, line: { type: "none" },
  });
  s.addShape(pres.shapes.RECTANGLE, {
    x: x1, y: y0, w: 0.10, h: 5.5, fill: { color: THEME.accent }, line: { type: "none" },
  });
  s.addText("Dynamic (ours)", {
    x: x1 + 0.3, y: y0 + 0.2, w: 5.6, h: 0.45,
    fontFace: FONT_HEAD, fontSize: 18, bold: true, color: THEME.accent, margin: 0,
  });
  const dynLines = [
    "Layer 1:  A attends to Z   (random)",
    "Layer 2:  A attends to Q   (fresh!)",
    "Layer 3:  A attends to M   (fresh!)",
    "",
    "After 3 layers, A's receptive field",
    "has grown exponentially -",
    "implicit edge dropout for free.",
  ];
  s.addText(
    dynLines.map((t, i) => ({ text: t, options: { breakLine: i < dynLines.length - 1 } })),
    {
      x: x1 + 0.3, y: y0 + 0.85, w: 5.6, h: 4.3,
      fontFace: "Consolas", fontSize: 14, bold: true, color: THEME.midnight, margin: 0,
      valign: "top",
    }
  );

  // Footer claim
  s.addText("Cost: ~7-10% per-epoch overhead (one extra permutation per layer).  Parameter cost: zero.",
    {
      x: 0.6, y: 7.1, w: 12.0, h: 0.3,
      fontFace: FONT_BODY, fontSize: 12, italic: true, color: THEME.muted, margin: 0,
    }
  );
}

// ============================================================
// Slide 5: Pitch A receptive-field result
// ============================================================
{
  const s = pres.addSlide();
  s.background = { color: THEME.bgLight };

  s.addText("Pitch A: receptive-field growth (no training needed)", {
    x: 0.6, y: 0.3, w: 12.0, h: 0.7,
    fontFace: FONT_HEAD, fontSize: 28, bold: true, color: THEME.midnight, margin: 0,
  });

  s.addImage({
    path: fig("receptive_field_growth.png"),
    x: 0.5, y: 1.2, w: 7.6, h: 5.5,
  });

  // Right column: callouts
  const xR = 8.5;
  s.addText("What we see", {
    x: xR, y: 1.3, w: 4.5, h: 0.4,
    fontFace: FONT_HEAD, fontSize: 16, bold: true, color: THEME.primary, margin: 0,
  });
  s.addText("At 4 layers, a node reaches", {
    x: xR, y: 1.85, w: 4.5, h: 0.35,
    fontFace: FONT_BODY, fontSize: 13, color: THEME.textOnLight, margin: 0,
  });
  s.addText("49%", {
    x: xR, y: 2.25, w: 2.0, h: 0.95,
    fontFace: FONT_HEAD, fontSize: 50, bold: true, color: THEME.accent, margin: 0,
  });
  s.addText("of nodes (dynamic)", {
    x: xR + 1.85, y: 2.6, w: 2.5, h: 0.5,
    fontFace: FONT_BODY, fontSize: 13, color: THEME.muted, margin: 0,
  });
  s.addText("38%", {
    x: xR, y: 3.3, w: 2.0, h: 0.95,
    fontFace: FONT_HEAD, fontSize: 50, bold: true, color: THEME.primary, margin: 0,
  });
  s.addText("of nodes (static)", {
    x: xR + 1.85, y: 3.65, w: 2.5, h: 0.5,
    fontFace: FONT_BODY, fontSize: 13, color: THEME.muted, margin: 0,
  });

  // Lift box
  s.addShape(pres.shapes.RECTANGLE, {
    x: xR, y: 4.6, w: 4.5, h: 1.5,
    fill: { color: THEME.midnight }, line: { type: "none" },
  });
  s.addShape(pres.shapes.RECTANGLE, {
    x: xR, y: 4.6, w: 0.10, h: 1.5, fill: { color: THEME.accent }, line: { type: "none" },
  });
  s.addText("+11 percentage points", {
    x: xR + 0.25, y: 4.7, w: 4.2, h: 0.5,
    fontFace: FONT_HEAD, fontSize: 18, bold: true, color: THEME.accent, margin: 0,
  });
  s.addText("Information-flow speed-up at the depth typical Exphormer models actually use.", {
    x: xR + 0.25, y: 5.2, w: 4.2, h: 0.85,
    fontFace: FONT_BODY, fontSize: 12, color: "BFD4E3", margin: 0,
  });

  s.addText("Setup: WS base graph (n=2000, k=2), expander overlay degree=3, 5 trials.",
    { x: xR, y: 6.4, w: 4.5, h: 0.4,
      fontFace: FONT_BODY, fontSize: 11, italic: true, color: THEME.muted, margin: 0 });
}

// ============================================================
// Slide 6: Pitch A accuracy lift
// ============================================================
{
  const s = pres.addSlide();
  s.background = { color: THEME.bgLight };

  s.addText("Pitch A: test-accuracy lift", {
    x: 0.6, y: 0.3, w: 12.0, h: 0.7,
    fontFace: FONT_HEAD, fontSize: 30, bold: true, color: THEME.midnight, margin: 0,
  });
  s.addText("Static reproduction matches the paper; dynamic adds a small but consistent lift",
    { x: 0.6, y: 1.0, w: 12.0, h: 0.4,
      fontFace: FONT_BODY, fontSize: 14, italic: true, color: THEME.muted, margin: 0 });

  s.addImage({
    path: fig("dynamic_vs_static.png"),
    x: 0.5, y: 1.5, w: 7.5, h: 5.4,
  });

  // Right: numeric table
  const xR = 8.4;
  s.addText("Δ vs static (mean over 3 seeds)",
    { x: xR, y: 1.5, w: 4.6, h: 0.4,
      fontFace: FONT_HEAD, fontSize: 14, bold: true, color: THEME.primary, margin: 0 });

  const tableRows = [
    [{ text: "Dataset", options: { bold: true, fill: { color: THEME.primary }, color: "FFFFFF", align: "center" } },
     { text: "Static",  options: { bold: true, fill: { color: THEME.primary }, color: "FFFFFF", align: "center" } },
     { text: "Dynamic", options: { bold: true, fill: { color: THEME.primary }, color: "FFFFFF", align: "center" } },
     { text: "Δ",       options: { bold: true, fill: { color: THEME.primary }, color: "FFFFFF", align: "center" } }],
    [{ text: "CIFAR10", options: { align: "left" } },  "74.4", "75.3", { text: "+0.9", options: { color: THEME.accent, bold: true } }],
    [{ text: "MNIST", options: { align: "left" } },    "98.5", "98.7", { text: "+0.2", options: { color: THEME.accent, bold: true } }],
    [{ text: "PATTERN", options: { align: "left" } },  "86.7", "87.1", { text: "+0.4", options: { color: THEME.accent, bold: true } }],
  ];
  s.addTable(tableRows, {
    x: xR, y: 2.0, w: 4.6,
    colW: [1.4, 1.0, 1.1, 1.1],
    fontFace: FONT_BODY, fontSize: 13, valign: "middle",
    border: { pt: 1, color: THEME.divider },
  });

  // Pull-quote
  s.addShape(pres.shapes.RECTANGLE, {
    x: xR, y: 4.6, w: 4.6, h: 2.3,
    fill: { color: THEME.cardFill }, line: { type: "none" },
  });
  s.addShape(pres.shapes.RECTANGLE, {
    x: xR, y: 4.6, w: 0.08, h: 2.3, fill: { color: THEME.accent }, line: { type: "none" },
  });
  s.addText("Why so modest given the receptive-field result?",
    { x: xR + 0.25, y: 4.75, w: 4.3, h: 0.45,
      fontFace: FONT_HEAD, fontSize: 14, bold: true, color: THEME.midnight, margin: 0 });
  s.addText(
    "These datasets do not stress long-range reasoning. Expect bigger lifts on LRGB " +
    "(Peptides, PascalVOC-SP), where Exphormer still trails dense attention.",
    { x: xR + 0.25, y: 5.25, w: 4.3, h: 1.6,
      fontFace: FONT_BODY, fontSize: 13, color: THEME.textOnLight, margin: 0 }
  );
}

// ============================================================
// Slide 7: Pitch C topology zoo
// ============================================================
{
  const s = pres.addSlide();
  s.background = { color: THEME.bgLight };

  s.addText("Pitch C: structural priors of each topology", {
    x: 0.6, y: 0.3, w: 12.0, h: 0.7,
    fontFace: FONT_HEAD, fontSize: 28, bold: true, color: THEME.midnight, margin: 0,
  });
  s.addText("Same edge budget, different graph theories. Measured on n=512, avg-degree ~ 8.",
    { x: 0.6, y: 1.0, w: 12.0, h: 0.4,
      fontFace: FONT_BODY, fontSize: 14, italic: true, color: THEME.muted, margin: 0 });

  s.addImage({
    path: fig("topology_metrics.png"),
    x: 0.5, y: 1.5, w: 12.3, h: 4.0,
  });

  // 4 cards summarizing each topology
  const cards = [
    { name: "expander",    color: "065A82", note: "high spectral gap, low clustering" },
    { name: "small-world", color: "1C7293", note: "low spectral gap, high clustering" },
    { name: "scale-free",  color: "21295C", note: "no spectral guarantee, hub-dominated" },
    { name: "Erdos-Renyi", color: "9CA3AF", note: "decent gap, no structure" },
  ];
  cards.forEach((c, i) => {
    const x = 0.6 + i * 3.05;
    const y = 5.7;
    s.addShape(pres.shapes.RECTANGLE, {
      x, y, w: 2.95, h: 1.5, fill: { color: THEME.cardFill }, line: { type: "none" },
    });
    s.addShape(pres.shapes.RECTANGLE, {
      x, y, w: 0.10, h: 1.5, fill: { color: c.color }, line: { type: "none" },
    });
    s.addText(c.name, {
      x: x + 0.25, y: y + 0.15, w: 2.6, h: 0.4,
      fontFace: FONT_HEAD, fontSize: 14, bold: true, color: THEME.midnight, margin: 0,
    });
    s.addText(c.note, {
      x: x + 0.25, y: y + 0.55, w: 2.6, h: 0.85,
      fontFace: FONT_BODY, fontSize: 11, color: THEME.textOnLight, margin: 0,
    });
  });
}

// ============================================================
// Slide 8: Pitch C results
// ============================================================
{
  const s = pres.addSlide();
  s.background = { color: THEME.bgLight };

  s.addText("Pitch C: CIFAR10 accuracy by topology", {
    x: 0.6, y: 0.3, w: 12.0, h: 0.7,
    fontFace: FONT_HEAD, fontSize: 30, bold: true, color: THEME.midnight, margin: 0,
  });
  s.addText("Static Exphormer with each overlay topology held the rest of the pipeline fixed",
    { x: 0.6, y: 1.0, w: 12.0, h: 0.4,
      fontFace: FONT_BODY, fontSize: 14, italic: true, color: THEME.muted, margin: 0 });

  s.addImage({
    path: fig("topology_accuracy.png"),
    x: 0.5, y: 1.5, w: 7.5, h: 5.4,
  });

  const xR = 8.4;
  s.addText("Three observations", {
    x: xR, y: 1.6, w: 4.6, h: 0.45,
    fontFace: FONT_HEAD, fontSize: 18, bold: true, color: THEME.primary, margin: 0,
  });

  const obs = [
    {
      title: "Erdos-Renyi is almost as good as expander.",
      body:  "The expander only beats ER by ~1pp. Most of the win is \"any sparse random overlay,\" not the Ramanujan property.",
    },
    {
      title: "Scale-free underperforms by 3pp.",
      body:  "Hubs introduce a non-uniform attention bias that fights the spatial structure of CIFAR10's superpixel graphs.",
    },
    {
      title: "Ranking matches spectral-gap order.",
      body:  "expander > ER > small-world > scale-free, in both metrics. This validates the paper's *direction* even if not its strength.",
    },
  ];
  obs.forEach((o, i) => {
    const y = 2.2 + i * 1.55;
    s.addShape(pres.shapes.OVAL, {
      x: xR, y, w: 0.4, h: 0.4, fill: { color: THEME.primary }, line: { type: "none" },
    });
    s.addText(String(i + 1), {
      x: xR, y: y + 0.02, w: 0.4, h: 0.36,
      fontFace: FONT_HEAD, fontSize: 14, bold: true, color: "FFFFFF",
      align: "center", valign: "middle", margin: 0,
    });
    s.addText(o.title, {
      x: xR + 0.55, y, w: 4.1, h: 0.45,
      fontFace: FONT_HEAD, fontSize: 13, bold: true, color: THEME.midnight, margin: 0,
    });
    s.addText(o.body, {
      x: xR + 0.55, y: y + 0.45, w: 4.1, h: 0.95,
      fontFace: FONT_BODY, fontSize: 12, color: THEME.textOnLight, margin: 0,
    });
  });
}

// ============================================================
// Slide 9: Combo
// ============================================================
{
  const s = pres.addSlide();
  s.background = { color: THEME.bgLight };

  s.addText("Combining Pitch A x Pitch C", {
    x: 0.6, y: 0.3, w: 12.0, h: 0.7,
    fontFace: FONT_HEAD, fontSize: 30, bold: true, color: THEME.midnight, margin: 0,
  });
  s.addText("Dynamic resampling rescues weaker topologies",
    { x: 0.6, y: 1.0, w: 12.0, h: 0.4,
      fontFace: FONT_BODY, fontSize: 14, italic: true, color: THEME.muted, margin: 0 });

  // Big stat block on the left
  s.addShape(pres.shapes.RECTANGLE, {
    x: 0.6, y: 1.6, w: 6.4, h: 5.5,
    fill: { color: THEME.midnight }, line: { type: "none" },
  });
  s.addShape(pres.shapes.RECTANGLE, {
    x: 0.6, y: 1.6, w: 0.10, h: 5.5, fill: { color: THEME.accent }, line: { type: "none" },
  });
  s.addText("static + small-world", {
    x: 0.95, y: 1.85, w: 5.9, h: 0.5,
    fontFace: FONT_HEAD, fontSize: 16, color: "BFD4E3", margin: 0,
  });
  s.addText("72.9 %", {
    x: 0.95, y: 2.35, w: 5.9, h: 1.2,
    fontFace: FONT_HEAD, fontSize: 60, bold: true, color: "BFD4E3", margin: 0,
  });

  s.addText("dynamic + small-world", {
    x: 0.95, y: 4.0, w: 5.9, h: 0.5,
    fontFace: FONT_HEAD, fontSize: 16, color: THEME.accent, margin: 0,
  });
  s.addText("74.5 %", {
    x: 0.95, y: 4.5, w: 5.9, h: 1.4,
    fontFace: FONT_HEAD, fontSize: 76, bold: true, color: THEME.accent, margin: 0,
  });
  s.addText("+1.6 pp - basically closes the gap to static + expander (74.4 %).",
    { x: 0.95, y: 6.2, w: 5.9, h: 0.7,
      fontFace: FONT_BODY, fontSize: 13, italic: true, color: "BFD4E3", margin: 0 });

  // Right: takeaway
  s.addShape(pres.shapes.RECTANGLE, {
    x: 7.3, y: 1.6, w: 5.6, h: 5.5,
    fill: { color: THEME.cardFill }, line: { type: "none" },
  });
  s.addText("Takeaway", {
    x: 7.55, y: 1.85, w: 5.1, h: 0.5,
    fontFace: FONT_HEAD, fontSize: 18, bold: true, color: THEME.primary, margin: 0,
  });
  s.addText(
    "Dynamic rewiring subsumes the topology choice.\n\n" +
    "When you resample every layer, you are integrating over many independent samples - " +
    "the spectral-gap properties of any one sample matter much less.\n\n" +
    "How often you resample > what you sample from.",
    {
      x: 7.55, y: 2.45, w: 5.1, h: 4.5,
      fontFace: FONT_BODY, fontSize: 16, color: THEME.textOnLight, margin: 0,
    }
  );
}

// ============================================================
// Slide 10: Limitations + Future work
// ============================================================
{
  const s = pres.addSlide();
  s.background = { color: THEME.bgLight };

  s.addText("Limitations and where this goes next", {
    x: 0.6, y: 0.3, w: 12.0, h: 0.7,
    fontFace: FONT_HEAD, fontSize: 28, bold: true, color: THEME.midnight, margin: 0,
  });

  // Two columns: limitations / future
  const col = [
    {
      title: "Limitations",
      color: THEME.muted,
      items: [
        "Small models: 5 layers, 40-hidden. Paper uses 280K-params; we use ~110K.",
        "Small graphs (<= 5K nodes). Dynamic-resample overhead grows on ogbn-arxiv-scale.",
        "Topology sweep at 30 epochs to make seed-sweeping affordable.",
        "Did not run the LRGB suite end-to-end - configs are present, compute is not.",
      ],
      x: 0.6,
    },
    {
      title: "Future work",
      color: THEME.accent,
      items: [
        "LRGB sweep (Peptides, PascalVOC-SP, COCO-SP) where long-range matters most.",
        "Schedule the resample frequency: anneal from per-layer to per-epoch.",
        "Mix topologies: even-numbered layers expander, odd-numbered small-world.",
        "Theory: prove that an *expectation* over expanders preserves the spectral approximation guarantee.",
      ],
      x: 6.85,
    },
  ];
  col.forEach(c => {
    const y0 = 1.4;
    s.addShape(pres.shapes.RECTANGLE, {
      x: c.x, y: y0, w: 5.85, h: 5.6,
      fill: { color: THEME.cardFill }, line: { type: "none" },
    });
    s.addShape(pres.shapes.RECTANGLE, {
      x: c.x, y: y0, w: 5.85, h: 0.55, fill: { color: c.color }, line: { type: "none" },
    });
    s.addText(c.title, {
      x: c.x + 0.3, y: y0 + 0.05, w: 5.5, h: 0.45,
      fontFace: FONT_HEAD, fontSize: 18, bold: true, color: "FFFFFF", margin: 0,
    });
    const items = c.items.map((t, i) => ({
      text: t,
      options: {
        bullet: true,
        breakLine: i < c.items.length - 1,
        paraSpaceAfter: 12,
      },
    }));
    s.addText(items, {
      x: c.x + 0.4, y: y0 + 0.85, w: 5.3, h: 4.5,
      fontFace: FONT_BODY, fontSize: 14, color: THEME.textOnLight, margin: 0,
      valign: "top",
    });
  });
}

// ============================================================
// Slide 11: Closing / repo
// ============================================================
{
  const s = pres.addSlide();
  s.background = { color: THEME.bgDark };

  // Side accent
  s.addShape(pres.shapes.RECTANGLE, {
    x: 0, y: 0, w: 0.4, h: H, fill: { color: THEME.accent }, line: { type: "none" },
  });

  s.addText("Three takeaways", {
    x: 1.0, y: 0.7, w: 11.5, h: 0.7,
    fontFace: FONT_HEAD, fontSize: 36, bold: true, color: THEME.textOnDark, margin: 0,
  });

  const items = [
    {
      n: "1",
      h: "The expander helps, but it is not the bottleneck.",
      b: "Most of Exphormer's win is \"any sparse random overlay with short paths.\" Erdos-Renyi closes most of the gap.",
    },
    {
      n: "2",
      h: "Static reuse is the design lever the paper leaves on the table.",
      b: "Layer-wise rewiring adds 0 parameters, ~7-10 % wall-clock, and a consistent test-accuracy lift on every dataset we tried.",
    },
    {
      n: "3",
      h: "Resampling subsumes topology choice.",
      b: "Dynamic + small-world matches static + expander. \"How often\" matters more than \"what.\"",
    },
  ];
  items.forEach((it, i) => {
    const y = 1.9 + i * 1.55;
    s.addShape(pres.shapes.OVAL, {
      x: 1.0, y, w: 0.85, h: 0.85,
      fill: { color: THEME.accent }, line: { type: "none" },
    });
    s.addText(it.n, {
      x: 1.0, y: y + 0.02, w: 0.85, h: 0.81,
      fontFace: FONT_HEAD, fontSize: 30, bold: true, color: "FFFFFF",
      align: "center", valign: "middle", margin: 0,
    });
    s.addText(it.h, {
      x: 2.05, y: y - 0.02, w: 10.5, h: 0.55,
      fontFace: FONT_HEAD, fontSize: 18, bold: true, color: THEME.textOnDark, margin: 0,
    });
    s.addText(it.b, {
      x: 2.05, y: y + 0.55, w: 10.5, h: 0.85,
      fontFace: FONT_BODY, fontSize: 13, color: "BFD4E3", margin: 0,
    });
  });

  // Footer
  s.addShape(pres.shapes.RECTANGLE, {
    x: 1.0, y: 6.5, w: 11.5, h: 0.04, fill: { color: THEME.accent }, line: { type: "none" },
  });
  s.addText("Code, configs, results, report: github.com/<your-fork>/DynamicExphormer", {
    x: 1.0, y: 6.7, w: 11.5, h: 0.4,
    fontFace: "Consolas", fontSize: 13, color: "BFD4E3", margin: 0,
  });
}

// --------- Save ---------
const out = path.join(__dirname, "DynamicExphormer.pptx");
pres.writeFile({ fileName: out }).then(() => {
  console.log("[ok] wrote", out);
});
