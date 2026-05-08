"""Convert demo.md into a self-contained demo.html for GitHub Pages.

Run after demo.py:
    python publish.py

Produces:
    demo.html  (single self-contained file with embedded CSS and Pygments
                styles; safe to drop into any static host).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import mistune

CSS = """
:root {
  --fg: #1f2328;
  --muted: #57606a;
  --bg: #ffffff;
  --code-bg: #f6f8fa;
  --border: #d0d7de;
  --accent: #57069c;
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; background: var(--bg); color: var(--fg); }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Helvetica Neue",
               Arial, "Liberation Sans", sans-serif;
  font-size: 16px;
  line-height: 1.6;
}
main {
  max-width: 880px;
  margin: 0 auto;
  padding: 2.5rem 1.5rem 4rem;
}
header.page-header {
  border-bottom: 1px solid var(--border);
  padding-bottom: 1rem;
  margin-bottom: 2rem;
}
header.page-header h1 { margin: 0 0 0.25rem 0; font-size: 1.7rem; }
header.page-header p.tagline { color: var(--muted); margin: 0; font-size: 0.95rem; }
h1, h2, h3 { line-height: 1.25; }
h2 {
  margin-top: 2.5rem;
  border-bottom: 1px solid var(--border);
  padding-bottom: 0.4rem;
}
h3 {
  margin-top: 2rem;
  font-size: 1.15rem;
  color: var(--accent);
}
hr {
  border: 0;
  border-top: 1px solid var(--border);
  margin: 2.25rem 0;
}
p, ul, ol { margin: 0.6rem 0; }
ul, ol { padding-left: 1.4rem; }
strong { color: var(--fg); }
blockquote {
  margin: 0.6rem 0;
  padding: 0.8rem 1.1rem;
  border-left: 3px solid var(--border);
  background: #fafbfc;
  color: var(--fg);
}
blockquote > *:first-child { margin-top: 0; }
blockquote > *:last-child { margin-bottom: 0; }
blockquote h3, blockquote h4 {
  color: var(--fg);
  font-size: 1rem;
  margin-top: 0.9rem;
  margin-bottom: 0.3rem;
  border: none;
  padding: 0;
  font-weight: 600;
}
blockquote h3:first-child, blockquote h4:first-child { margin-top: 0; }
code {
  font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas,
               "Liberation Mono", monospace;
  font-size: 0.92em;
  background: var(--code-bg);
  padding: 0.1em 0.35em;
  border-radius: 3px;
}
pre {
  background: var(--code-bg);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 0.85rem 1rem;
  overflow-x: auto;
  font-size: 0.88rem;
  line-height: 1.5;
}
pre code { background: transparent; padding: 0; border-radius: 0; }
table {
  border-collapse: collapse;
  margin: 0.8rem 0;
  font-size: 0.95rem;
}
th, td {
  border: 1px solid var(--border);
  padding: 0.4rem 0.7rem;
  text-align: left;
}
footer.page-footer {
  margin-top: 3rem;
  padding-top: 1rem;
  border-top: 1px solid var(--border);
  color: var(--muted);
  font-size: 0.9rem;
}
footer.page-footer a { color: var(--accent); }
"""

HEADER = """\
<header class="page-header">
  <h1>R02Pro Tutor — Proof of Concept Demo</h1>
  <p class="tagline">
    Yang Feng, NYU School of Global Public Health.
    Companion artifact to the
    <a href="https://sites.google.com/nyu.edu/seed-grants-call/home">NYU AI in Education Seed Grants</a>
    application.
  </p>
</header>
"""

FOOTER_TEMPLATE = """\
<footer class="page-footer">
  <p>
    Demo generated from <code>demo.md</code> on {today}.
    The tutor is a retrieval-augmented agent grounded in
    <a href="https://r02pro.github.io/"><em>R Programming: Zero to Pro</em></a>
    (102 <code>.Rmd</code> files, 337 chunks, 1,536-dim embeddings via NYU Portkey).
    Generation runs on <code>gpt-4o</code> through the NYU AI Gateway.
    Source code:
    <a href="https://github.com/yangfengstat/r02pro-tutor-poc">github.com/yangfengstat/r02pro-tutor-poc</a>.
  </p>
</footer>
"""


def main() -> None:
    src = Path("demo.md")
    if not src.exists():
        raise SystemExit("demo.md not found; run demo.py first")

    md_text = src.read_text(encoding="utf-8")

    # Strip the H1 in demo.md since we provide our own page header.
    lines = md_text.splitlines()
    if lines and lines[0].startswith("# "):
        # Drop the H1 and the subsequent blank line / tagline paragraph.
        # Keep everything from the first horizontal rule onward.
        try:
            cut = next(i for i, ln in enumerate(lines) if ln.strip() == "---")
        except StopIteration:
            cut = 1
        md_text = "\n".join(lines[cut + 1 :])

    body_html = mistune.html(md_text)

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>R02Pro Tutor — Demo</title>
<style>{CSS}</style>
</head>
<body>
<main>
{HEADER}
{body_html}
{FOOTER_TEMPLATE.format(today=date.today().isoformat())}
</main>
</body>
</html>
"""

    out = Path("demo.html")
    out.write_text(full_html, encoding="utf-8")
    print(f"Wrote {out.resolve()} ({len(full_html):,} bytes)")


if __name__ == "__main__":
    main()
