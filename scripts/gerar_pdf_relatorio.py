"""Compila paper/relatorio.md para paper/relatorio.pdf com Markdown + Playwright Chromium."""
from __future__ import annotations

import pathlib
import re

import markdown
from playwright.sync_api import sync_playwright

RAIZ = pathlib.Path(__file__).resolve().parent.parent
MD_REL = RAIZ / "paper" / "relatorio.md"
PDF_REL = RAIZ / "paper" / "relatorio.pdf"


def _resolver_caminhos_imagens(html: str, base_dir: pathlib.Path) -> str:
    def _sub(m):
        prefixo, src, sufixo = m.group(1), m.group(2), m.group(3)
        if src.startswith(("http://", "https://", "file://", "data:")):
            return m.group(0)
        p = (base_dir / src).resolve()
        return f'{prefixo}{p.as_uri()}{sufixo}'

    return re.sub(r'(<img\s+[^>]*src=["\'])([^"\']+)(["\'])', _sub, html)


def main() -> int:
    text = MD_REL.read_text(encoding="utf-8")
    html = markdown.markdown(text, extensions=["tables", "fenced_code", "toc"])
    html = _resolver_caminhos_imagens(html, MD_REL.parent)

    full_html = f"""<!DOCTYPE html>
<html lang="pt"><head><meta charset="utf-8">
<style>
@page {{
  size: A4;
  margin: 1.7cm 1.6cm 1.8cm 1.6cm;
  @bottom-right {{ content: counter(page) " / " counter(pages); font-size: 8pt; color: #64748b; }}
}}
body {{
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  font-size: 9.4pt;
  line-height: 1.45;
  color: #1e293b;
}}
h1 {{ font-size: 14.5pt; color: #0f172a; border-bottom: 2px solid #1d4ed8; padding-bottom: 5px; margin-top: 0; }}
h2 {{ font-size: 11.2pt; color: #1e3a8a; border-bottom: 1px solid #cbd5e1; padding-bottom: 2px; margin-top: 15px; page-break-after: avoid; }}
h3 {{ font-size: 10pt; color: #0f172a; margin-top: 11px; page-break-after: avoid; }}
p {{ margin-bottom: 6px; text-align: justify; }}
table {{ width: 100%; border-collapse: collapse; margin: 8px 0 10px 0; font-size: 8pt; page-break-inside: avoid; }}
th, td {{ border: 1px solid #cbd5e1; padding: 4px 5px; text-align: left; }}
th {{ background: #eff6ff; color: #0f172a; font-weight: 700; }}
tr:nth-child(even) td {{ background: #f8fafc; }}
img {{ max-width: 100%; height: auto; display: block; margin: 8px auto; border: 1px solid #e2e8f0; border-radius: 3px; }}
blockquote {{ border-left: 3px solid #2563eb; padding-left: 9px; margin: 6px 0; color: #334155; background: #f8fafc; padding: 5px 9px; }}
code {{ font-family: Consolas, monospace; font-size: 8.3pt; background: #f1f5f9; padding: 1px 3px; border-radius: 2px; }}
pre {{ background: #f1f5f9; padding: 8px; border-radius: 4px; overflow-x: auto; font-size: 8pt; }}
hr {{ border: none; border-top: 1px solid #cbd5e1; margin: 12px 0; }}
</style></head><body>{html}</body></html>"""

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.set_content(full_html, wait_until="load")
        page.pdf(path=str(PDF_REL), format="A4", print_background=True)
        browser.close()

    print(f"escrito {PDF_REL} ({PDF_REL.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
