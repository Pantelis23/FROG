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
  ].join("\n");
  const out = renderMarkdown(md);
  assert(out.includes("<ul><li><strong>Top</strong><ul><li>Sub A<ul><li>Sub Sub</li></ul></li></ul></li></ul>"), out);
  assert(out.includes("<ol><li>First</li><li>Second:<div class=\"math-block\">"), out);
  assert(out.includes("where <span class=\"math-inline\">"), out);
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

if (!process.exitCode) {
  console.log(`ALL ${passed} PARSER TESTS PASSED`);
}
