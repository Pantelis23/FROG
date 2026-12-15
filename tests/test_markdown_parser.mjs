import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..");
const html = fs.readFileSync(path.join(ROOT, "static", "index.html"), "utf8");

// Extract parser functions directly from static/index.html
const startMarker = "function esc(s) {";
const endMarker = "async function openSourceModal(idx) {";
const sIdx = html.indexOf(startMarker);
const eIdx = html.indexOf(endMarker);
assert(sIdx !== -1 && eIdx !== -1 && eIdx > sIdx, "Could not locate parser functions in static/index.html");

const parserSrc = html.slice(sIdx, eIdx);
const sandbox = {
  currentSources: {
    1: { index: 1, title: 'Source "One" <test>', url: "https://example.com/1?a=1&b=2", origin: "web" },
    3: { index: 3, title: "Local Doc", url: "doc.pdf", origin: "local" },
    7: { index: 7, title: "Radix — Wiki", url: "https://en.wikipedia.org/wiki/Radix_(mathematics)", origin: "web" },
  },
};
vm.createContext(sandbox);
vm.runInContext(parserSrc, sandbox);

const { esc, renderLatex, inlineMd, renderMarkdown } = sandbox;

let passed = 0;
function test(name, fn) {
  try {
    fn();
    passed++;
  } catch (err) {
    console.error(`FAIL: ${name}`);
    console.error(err);
    process.exitCode = 1;
  }
}

// 1. User's exact failing example
test("exact user example: base-r radix complement", () => {
  const input = "Defined as $(r^n - 1) - N$ for a number $N$ in base-$r$ with $n$ digits [7].";
  const out = renderMarkdown(input);
  assert(!out.includes("$"), `Leaked dollar sign: ${out}`);
  assert(out.includes('class="math-inline"'), out);
  assert(out.includes("<sup><span class=\"math-var\">n</span></sup>"), out);
  assert(out.includes("base-<span class=\"math-inline\"><span class=\"math-var\">r</span></span>"), out);
  assert(out.includes('class="cite"'), out);
});

// 2. Currency & escaped dollars must NOT trigger math
test("currency and escaped dollars stay literal", () => {
  const cases = [
    ["Costs $50 today", "Costs $50 today"],
    ["Range is $5 to $10 per unit", "Range is $5 to $10 per unit"],
    ["Between $100 and $200 total", "Between $100 and $200 total"],
    ["Price: \\$10 and \\$20", "Price: $10 and $20"],
  ];
  for (const [inp, expected] of cases) {
    const out = inlineMd(inp);
    assert(!out.includes("math-inline"), `False math on "${inp}": ${out}`);
    assert.equal(out, expected, `Mismatch on "${inp}"`);
  }
});

// 3. Inline math with *, _, [1], <, >, &, | must not be mangled by markdown
test("math protects *, _, [1], <, >, | from markdown", () => {
  const out = inlineMd("Formula $a * b * c + x_1 + x[1] < y$ and $\\|\\mathbf{q} - \\mathbf{k}\\|^2$");
  assert(!out.includes("<em>"), `Italic leaked into math: ${out}`);
  assert(!out.includes('class="cite"'), `Citation leaked into math: ${out}`);
  assert(out.includes("&lt;"), `Unescaped < in math: ${out}`);
  assert(out.includes("‖"), `Norm bar missing: ${out}`);
  assert(out.includes("<sup>2</sup>"), `Exponent missing: ${out}`);
});

// 4. Display math: single-line, multi-line, \[\], \frac, \sum, \tag, \stackrel
test("display math with frac, sum, stackrel, tag", () => {
  const md = [
    "$$\\textrm{Attention}(\\mathbf{q}, \\mathcal{D}) \\stackrel{\\textrm{def}}{=} \\sum_{i=1}^m \\alpha(\\mathbf{q}, \\mathbf{k}_i) \\mathbf{v}_i, \\tag{10.1.1}$$",
    "",
    "\\[",
    "\\alpha = \\frac{\\exp(x)}{\\sum_j \\exp(x_j)}",
    "\\]",
  ].join("\n");
  const out = renderMarkdown(md);
  assert(!out.includes("$$") && !out.includes("\\["), out);
  assert(out.includes('class="math-block"'), out);
  assert(out.includes("∑"), out);
  assert(out.includes("𝒟"), out);
  assert(out.includes('class="math-tag">(10.1.1)</span>'), out);
  assert(out.includes('class="math-frac"'), out);
  assert(out.includes('class="math-stack"'), out);
});

// 5. Inline code spans protect math, bold, italic, citations, and HTML
test("code spans isolate *, $, [1], HTML, and support double backticks", () => {
  const out = inlineMd("Use `a * b * c`, `$r^n$`, `arr[1]`, `<tag>`, and ``code with ` tick``.");
  assert(out.includes("<code>a * b * c</code>"), out);
  assert(out.includes("<code>$r^n$</code>"), out);
  assert(out.includes("<code>arr[1]</code>"), out);
  assert(out.includes("<code>&lt;tag&gt;</code>"), out);
  assert(out.includes("<code>code with ` tick</code>"), out);
  assert(!out.includes("<em>"), out);
  assert(!out.includes("math-inline"), out);
  assert(!out.includes('class="cite"'), out);
});

// 6. Emphasis, strikethrough, snake_case, backslash escapes
test("emphasis, strikethrough, snake_case safety, escapes", () => {
  const out = inlineMd("***both*** **bold** __b2__ *it* _i2_ ~~del~~ snake_case_var \\*lit\\*");
  assert(out.includes("<strong><em>both</em></strong>"), out);
  assert(out.includes("<strong>bold</strong>"), out);
  assert(out.includes("<strong>b2</strong>"), out);
  assert(out.includes("<em>it</em>"), out);
  assert(out.includes("<em>i2</em>"), out);
  assert(out.includes("<del>del</del>"), out);
  assert(out.includes("snake_case_var"), out);
  assert(out.includes("*lit*"), out);
});

// 7. Links with balanced parens & XSS rejection
test("links handle balanced parens and block javascript: URLs", () => {
  const ok = inlineMd("[Radix](https://en.wikipedia.org/wiki/Radix_(mathematics))");
  assert(ok.includes('href="https://en.wikipedia.org/wiki/Radix_(mathematics)"'), ok);
  assert(ok.includes(">Radix</a>"), ok);

  const bad = inlineMd("[click](javascript:alert(1))");
  assert(!bad.includes("<a "), `XSS link allowed: ${bad}`);
});

// 8. XSS in text, math, code, and citation titles
test("XSS prevented everywhere including quotes in citation title", () => {
  const out = renderMarkdown('Hi <script>alert(1)</script> and $<img src=x onerror=alert(1)>$ [1]');
  assert(!out.includes("<script>"), out);
  assert(!out.includes("<img "), out);
  assert(out.includes("&quot;One&quot;"), `Quote not escaped in citation title: ${out}`);
});

// 9. Headings h1..h6, blockquotes, horizontal rules
test("headings h1-h6, blockquotes, hr", () => {
  const md = "# H1\n#### H4\n###### H6\n\n> Quoted **$x^2$**\n> second line\n\n---";
  const out = renderMarkdown(md);
  assert(out.includes("<h1>H1</h1>"), out);
  assert(out.includes("<h4>H4</h4>"), out);
  assert(out.includes("<h6>H6</h6>"), out);
  assert(out.includes("<blockquote>"), out);
  assert(out.includes("<hr/>"), out);
});

// 10. Nested lists & ordered lists with indented display math
test("nested unordered lists and ordered lists with indented $$ math", () => {
  const md = [
    "*   **Top**",
    "    *   Sub A",
    "        *   Sub Sub",
    "",
    "1.  First",
    "2.  Second:",
    "    $$x = y + 1$$",
    "    where $y > 0$.",
    "3.  Critical line:",
    "    \\[",
    "    \\operatorname{Re}(s)=\\tfrac12,",
    "    \\]",
    "    and zeta:",
    "    \\[",
    "    \\zeta(s)=\\sum_{n=1}^{\\infty} n^{-s}\\; .",
    "    \\]",
  ].join("\n");
  const out = renderMarkdown(md);
  assert(out.includes("<ul><li><strong>Top</strong><ul><li>Sub A<ul><li>Sub Sub</li></ul></li></ul></li></ul>"), out);
  assert(out.includes("<ol><li>First</li><li>Second:<div class=\"math-block\">"), out);
  assert(out.includes("where <span class=\"math-inline\">"), out);
  assert(out.includes('class="math-frac"') && out.includes("ζ") && out.includes("∞"), out);
  assert(!out.includes("\\operatorname") && !out.includes("\\tfrac") && !out.includes("\\zeta"), out);
});

// 11. Tables with escaped pipes, code pipes, math pipes, and alignment
test("tables handle escaped, code, and math pipes + alignment", () => {
  const md = [
    "| Expr | Norm | Code |",
    "|:---|:---:|---:|",
    "| a \\| b | $\\|q - k\\|$ | `x | y` |",
  ].join("\n");
  const out = renderMarkdown(md);
  assert(out.includes('text-align:center'), out);
  assert(out.includes('text-align:right'), out);
  assert(out.includes('>a | b</td>'), out);
  assert(out.includes("<code>x | y</code>"), out);
  assert(out.includes("‖"), out);
});

// 12. Streaming / unclosed delimiters never crash or hang
test("unclosed fences, math, braces, backticks do not crash or leak placeholders", () => {
  const nasty = [
    "```python\nprint(1)",
    "$$\n\\frac{a}{b",
    "Unclosed $x^2 and `code and \\frac{1",
    "$\\left( \\sqrt[3]{x_{1} + {2$",
  ];
  for (const s of nasty) {
    const out = renderMarkdown(s);
    assert(!out.includes("\u0000"), `Placeholder leaked on "${s}": ${out}`);
  }
});

// 13. All real saved reports in reports/
test("all saved FROG reports render cleanly with zero leaked placeholders or raw math", () => {
  const repDir = path.join(ROOT, "reports");
  const files = fs.readdirSync(repDir).sort();
  assert(files.length > 0, "Expected saved reports");
  for (const f of files) {
    const full = fs.readFileSync(path.join(repDir, f), "utf8");
    const texts = f.endsWith(".json")
      ? JSON.parse(full).turns.map((t) => t.answer || "")
      : [full];
    for (const txt of texts) {
      const out = renderMarkdown(txt);
      assert(!out.includes("\u0000"), `Leaked placeholder in ${f}`);
      assert(!out.includes("$$"), `Leaked $$ in ${f}`);
      // Strip code blocks before checking for stray $...$ math
      const noCode = out.replace(/<code>[\s\S]*?<\/code>/g, "");
      assert(!/\$(?:r|N|n|\\mathbf|\\alpha|a\()/.test(noCode), `Leaked LaTeX $ in ${f}`);
    }
  }
});

// 14. Adversarial randomized fuzz test (250 strings)
test("randomized fuzzing (500 nasty inputs) terminates fast with zero XSS or placeholder leaks", () => {
  const tokens = ["$", "$$", "\\$", "\\(", "\\)", "\\[", "\\]", "\\frac{a}{b}", "\\sqrt{x}", "`", "``", "```", "*", "**", "***", "_", "__", "~~", "|", "\\|", "> ", "# ", "1. ", "- ", "[1]", "[x](https://a.b/(c))", "<script>", "{}", "^", "_", "\u0000"];
  let seed = 0x12345678;
  const rand = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 0x100000000;
  };
  const t0 = Date.now();
  for (let k = 0; k < 500; k++) {
    let s = "";
    const len = 10 + Math.floor(rand() * 40);
    for (let j = 0; j < len; j++) {
      s += tokens[Math.floor(rand() * tokens.length)] + (rand() < 0.2 ? "\n" : " ");
    }
    const out = renderMarkdown(s);
    assert(!out.includes("\u0000"), `Fuzz #${k} leaked placeholder`);
    assert(!out.includes("<script>"), `Fuzz #${k} leaked raw <script>`);
  }
  const elapsed = Date.now() - t0;
  assert(elapsed < 2000, `Fuzz too slow: ${elapsed}ms`);
});

// 15. LaTeX matrices, cases, and aligned environments
test("LaTeX pmatrix, bmatrix, cases, and aligned environments", () => {
  const md = [
    "$$\\begin{bmatrix} 1 & 2 \\\\ 3 & \\frac{4}{5} \\end{bmatrix}$$",
    "$$\\begin{aligned} a &= b + c \\\\ d &= e^2 \\end{aligned}$$",
    "$$f(x) = \\begin{cases} 1 & x > 0 \\\\ 0 & x \\le 0 \\end{cases}$$",
  ].join("\n\n");
  const out = renderMarkdown(md);
  assert(out.includes('class="math-matrix"'), out);
  assert(out.includes('class="math-aligned"') || out.includes("math-matrix math-aligned"), out);
  assert(out.includes("math-cases"), out);
  assert(out.includes('class="math-delim">[</span>'), out);
  assert(out.includes('class="math-frac"'), out);
  assert(out.includes("≤"), out);
});

// 16. <think>...</think> collapsible blocks (closed + streaming unclosed)
test("think blocks: closed collapses, unclosed stays open while streaming", () => {
  const closed = renderMarkdown("<think>\nStep 1: check $r^n$.\n</think>\nFinal answer.");
  assert(closed.includes('<details class="think-box"><summary>Thought process</summary>'), closed);
  assert(closed.includes('class="math-inline"'), closed);
  assert(closed.includes("<p>Final answer.</p>"), closed);

  const open = renderMarkdown("<think>\nStill reasoning...");
  assert(open.includes('<details class="think-box" open><summary>Thinking…</summary>'), open);
});

// 17. Code block copy button + SVG sanitization + Mermaid SVG rendering
test("code block copy buttons, sanitized SVG, and zero-CDN Mermaid diagrams", () => {
  const py = renderMarkdown("```python\nx = 1\n```");
  assert(py.includes('class="code-wrap"') && py.includes('class="copy-btn"') && py.includes("python"), py);

  const svg = renderMarkdown('```svg\n<svg viewBox="0 0 100 50"><script>alert(1)</script><rect width="100" height="50" onclick="evil()"/></svg>\n```');
  assert(svg.includes('class="diagram-wrap"'), svg);
  assert(svg.includes('class="diag-toggle-btn"'), svg);
  const stage = svg.slice(svg.indexOf('class="diagram-stage"'), svg.indexOf('class="diagram-src"'));
  assert(!stage.includes("<script>") && !stage.includes("onclick"), `Unsanitized SVG stage: ${stage}`);

  const fc = renderMarkdown("```mermaid\nflowchart LR\n  A[Start] --> B{Check}\n  B -->|yes| C([Done])\n  %% desc: A = Entry point of the pipeline\n  %% desc: B = Validates conditions\n```");
  assert(fc.includes('class="diagram-wrap"') && fc.includes('class="mfc-svg"') && fc.includes("<polygon "), fc);
  assert(fc.includes('data-desc="Entry point of the pipeline"'), fc);
  assert(fc.includes('data-diag-act="reset"'), fc);
  assert(fc.includes('class="diagram-info"'), fc);

  const seq = renderMarkdown("```mermaid\nsequenceDiagram\n  User->>FROG: Ask\n  FROG-->>User: Cited Answer\n```");
  assert(seq.includes('class="diagram-wrap"') && seq.includes("Cited Answer"), seq);

  const pie = renderMarkdown('```mermaid\npie title Share\n  "A" : 60\n  "B" : 40\n```');
  assert(pie.includes('class="diagram-wrap"') && pie.includes("60.0%"), pie);

  // Phantom bare ghost nodes (like lfm2.5:8b emitting stray "X --> N" / "R --> N") are pruned
  const ghostFc = renderMarkdown("```mermaid\nflowchart TD\n  A[Source] --> B[IR]\n  B --> C[Binary]\n  X --> C\n  R --> C\n```");
  assert(!ghostFc.includes('data-nid="X"') && !ghostFc.includes('data-nid="R"'), `Ghost nodes not pruned: ${ghostFc}`);
  assert(ghostFc.includes('data-nid="A"') && ghostFc.includes('data-nid="C"'), ghostFc);
});

// 18. <think> forces code-only blocks (while keeping math), plus Mermaid & multi-node edges and %% ID = desc
test("think blocks force code-only for diagrams while preserving math; Mermaid & edges and short desc comments", () => {
  const md = [
    "<think>",
    "Check math $x^2 + y^2 = z^2$ and draft diagram:",
    "```mermaid",
    "flowchart TD",
    "  A[Draft] --> B[Draft2]",
    "```",
    "```svg",
    "<svg viewBox=\"0 0 10 10\"><rect width=\"10\" height=\"10\"/></svg>",
    "```",
    "</think>",
    "```mermaid",
    "flowchart TD",
    "  A[R&D Input] --> B[Path 1]",
    "  A --> C[Path 2]",
    "  B & C --> D[Merged]",
    "  %% A = Research and development input",
    "  %% D = Combined output stage",
    "```",
  ].join("\n");
  const out = renderMarkdown(md);
  const thinkSplit = out.split("</details>");
  const thinkPart = thinkSplit[0];
  const answerPart = thinkSplit[1] || "";

  // Inside <think>: math renders, diagrams stay lightweight code-only (no diagram-wrap or code-head)
  assert(thinkPart.includes('class="math-inline"'), `Math missing in think: ${thinkPart}`);
  assert(!thinkPart.includes('class="diagram-wrap"'), `Diagram should not render inside think: ${thinkPart}`);
  assert(!thinkPart.includes('class="code-head"'), `No noisy Copy header inside think: ${thinkPart}`);
  assert(thinkPart.includes('class="think-code"') && thinkPart.includes('class="lang-mermaid"') && thinkPart.includes('class="lang-svg"'), thinkPart);

  // Unbalanced bare ``` inside <think> does not invert subsequent prose/code blocks
  const unbalanced = renderMarkdown([
    "<think>",
    "Draft 1:",
    "```",
    "flowchart TD",
    "  A --> B",
    "",
    "We can refine this.",
    "",
    "Alternative:",
    "```",
    "flowchart LR",
    "  C --> D",
    "```",
    "",
    "But note: final prose stays prose.",
    "</think>",
  ].join("\n"));
  assert(unbalanced.includes("<p>We can refine this.</p>"), `Prose swallowed by unclosed fence: ${unbalanced}`);
  assert(unbalanced.includes("<p>But note: final prose stays prose.</p>"), `Trailing prose inverted into code: ${unbalanced}`);
  assert((unbalanced.match(/class="think-code"/g) || []).length === 2, `Expected 2 think-code blocks: ${unbalanced}`);

  // Outside <think>: Mermaid renders with & edges split, R&D intact, and short %% ID = descriptions attached
  assert(answerPart.includes('class="diagram-wrap"') && answerPart.includes('class="mfc-svg"'), answerPart);
  assert(answerPart.includes("R&amp;D Input"), `R&D label mangled: ${answerPart}`);
  assert(answerPart.includes('data-from="B" data-to="D"') && answerPart.includes('data-from="C" data-to="D"'), `Multi-node & edge not split: ${answerPart}`);
  assert(answerPart.includes('data-desc="Research and development input"') && answerPart.includes('data-desc="Combined output stage"'), `Short %% ID = desc missed: ${answerPart}`);
});

// 19. Weird LLM outputs: inline <think>, stray </think>, chained/semicolon/bidir Mermaid, SVG XML preamble & data: XSS
test("weird LLM outputs: inline/stray think tags, chained/semicolon/bidir Mermaid, SVG XML preamble & data: XSS", () => {
  const inlineThink = renderMarkdown("Sure! <think>secret reasoning</think> Final answer.");
  assert(!inlineThink.includes("&lt;think&gt;") && inlineThink.includes('class="think-box"') && inlineThink.includes("Final answer."), inlineThink);

  const strayClose = renderMarkdown("Leaked reasoning without open tag\n</think>\nClean answer.");
  assert(!strayClose.includes("&lt;/think&gt;") && strayClose.includes('class="think-box"') && strayClose.includes("<p>Clean answer.</p>"), strayClose);

  const chained = renderMarkdown("```mermaid\nflowchart LR\n  A[Start] --> B[Mid] --> C[End]\n```");
  assert(chained.includes('data-from="A" data-to="B"') && chained.includes('data-from="B" data-to="C"'), chained);

  const semi = renderMarkdown("```mermaid\nflowchart LR; A[One] --> B[Two]; B --> C[Three]\n```");
  assert(semi.includes('data-nid="A"') && semi.includes('data-nid="C"'), semi);

  const bidir = renderMarkdown("```mermaid\nflowchart LR\n  A[Client] <--> B[Server]\n  B --- C[DB]\n```");
  assert(bidir.includes('data-from="A" data-to="B"') && bidir.includes('data-from="B" data-to="C"'), bidir);

  const xmlSvg = renderMarkdown('```svg\n<?xml version="1.0" encoding="UTF-8"?>\n<svg viewBox="0 0 10 10"><rect width="10" height="10"/></svg>\n```');
  assert(xmlSvg.includes('class="diagram-wrap"'), xmlSvg);

  const xssSvg = renderMarkdown('```svg\n<svg viewBox="0 0 10 10"><use href="data:image/svg+xml,<svg onload=alert(1)>"/></svg>\n```');
  const stage = xssSvg.slice(xssSvg.indexOf('class="diagram-stage"'), xssSvg.indexOf('class="diagram-src"'));
  assert(!stage.includes("data:image/svg+xml") && !stage.includes("onload"), `SVG data: XSS leaked: ${stage}`);
});

// 20. Deep XSS hardening: SVG entity/SMIL hrefs + malicious citation URLs
test("deep XSS hardening: SVG entity/SMIL hrefs stripped and non-http citation URLs blocked", () => {
  const nastySvg = renderMarkdown([
    "```svg",
    '<svg viewBox="0 0 10 10">',
    '  <a href="&#106;avascript:alert(1)"><rect width="10" height="10"/></a>',
    '  <set attributeName="href" to="javascript:alert(1)"/>',
    '  <animate attributeName="href" values="javascript:alert(1)"/>',
    '  <use href="#safe-id"/>',
    "</svg>",
    "```",
  ].join("\n"));
  const stage = nastySvg.slice(nastySvg.indexOf('class="diagram-stage"'), nastySvg.indexOf('class="diagram-src"'));
  assert(!stage.includes("&#106;avascript:") && !stage.includes("javascript:"), `SVG href XSS leaked: ${stage}`);
  assert(!stage.includes("<set") && !stage.includes("<animate"), `SVG SMIL tag leaked: ${stage}`);
  assert(stage.includes('href="#safe-id"'), `Safe local #id ref should be preserved: ${stage}`);

  // Malicious source URL in currentSources must never become href="javascript:..."
  const origSources = sandbox.currentSources;
  sandbox.currentSources = { 1: { title: '"><img src=x onerror=alert(1)>', url: "javascript:alert(1)" } };
  try {
    const cited = renderMarkdown("See claim [1] and bogus [99].");
    assert(!cited.includes("<img src=x"), `Title XSS leaked: ${cited}`);
    assert(!/href\s*=\s*["']\s*javascript:/i.test(cited), `Citation javascript: href leaked: ${cited}`);
    assert(cited.includes('data-cite-idx="1"'), `Missing hover grounding attr: ${cited}`);
    assert(cited.includes('class="cite cite-warn"') && cited.includes("[99?]"), `Out-of-range citation warning missing: ${cited}`);
  } finally {
    sandbox.currentSources = origSources;
  }

  // Ordered list split by a paragraph preserves starting number via <ol start="2">
  const splitOl = renderMarkdown("1. First item\n\nMiddle paragraph.\n\n2. Second item\n3. Third item");
  assert(splitOl.includes("<ol><li>First item</li></ol>"), splitOl);
  assert(splitOl.includes('<ol start="2"><li>Second item</li><li>Third item</li></ol>'), `Lost start="2": ${splitOl}`);
});

// 21. Subtle Markdown fidelity: trailing text after $$...$$, loose lists, code inside list items, arithmetic *, blockquote in think
test("subtle Markdown fidelity: math trailing text, loose lists, list code blocks, arithmetic *, blockquote in think", () => {
  const mathTrail = renderMarkdown("$$E = mc^2$$ [1]\n\nNext paragraph.");
  assert(mathTrail.includes('class="math-block"') && mathTrail.includes('class="cite"') && mathTrail.includes("<p>Next paragraph.</p>"), mathTrail);

  const multiMathTrail = renderMarkdown("$$\nE = mc^2\n$$ [1]");
  assert(multiMathTrail.includes('class="math-block"') && multiMathTrail.includes('class="cite"'), multiMathTrail);

  const looseList = renderMarkdown("1. Top\n\n   - Sub item\n\n2. Second");
  assert(looseList.includes("<ol><li>Top<ul><li>Sub item</li></ul></li><li>Second</li></ol>"), looseList);

  const listCode = renderMarkdown("1. Run:\n   ```bash\n   echo hi\n   ```");
  assert(listCode.includes('class="code-wrap"') && listCode.includes("echo hi"), listCode);

  const arith = renderMarkdown("Compute 2 * 3 * 4 = 24 and *italic* and **bold**.");
  assert(arith.includes("2 * 3 * 4 = 24") && arith.includes("<em>italic</em>") && arith.includes("<strong>bold</strong>"), arith);

  const bqThink = renderMarkdown("<think>\n> ```mermaid\n> flowchart TD\n>   A --> B\n> ```\n</think>");
  assert(!bqThink.includes('class="diagram-wrap"') && bqThink.includes('class="think-code"'), bqThink);
});

if (!process.exitCode) {
  console.log(`ALL ${passed} PARSER TESTS PASSED`);
}
