"""Captura a Figura 5 (ecra real da aplicacao Gradio P2-D3) para paper/figuras/fig5_app.png."""
from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

RAIZ = Path(__file__).resolve().parents[1]
SAIDA = RAIZ / "paper" / "figuras" / "fig5_app.png"
LOG_SERV = RAIZ / "runs" / "logs" / "fig5_gradio.log"
PORTA = 7869
URL = f"http://127.0.0.1:{PORTA}/"


def esperar_servidor(url: str, proc: subprocess.Popen, timeout: float = 150.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"servidor Gradio terminou inesperadamente (exit={proc.returncode}); ver {LOG_SERV}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.8)
    raise TimeoutError(f"servidor Gradio nao respondeu em {timeout}s em {url}; ver {LOG_SERV}")


def main() -> int:
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    LOG_SERV.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    with open(LOG_SERV, "w", encoding="utf-8") as fh_log:
        proc = subprocess.Popen(
            [sys.executable, str(RAIZ / "src" / "app.py"), "--servir", "--porta", str(PORTA)],
            cwd=str(RAIZ),
            env=env,
            stdout=fh_log,
            stderr=subprocess.STDOUT,
        )
        try:
            esperar_servidor(URL, proc, timeout=150.0)
            with sync_playwright() as p:
                browser = p.chromium.launch()
                page = browser.new_page(viewport={"width": 1440, "height": 1180})
                page.goto(URL, wait_until="domcontentloaded", timeout=60000)
                # Gradio mantem ligacoes SSE abertas (networkidle nunca fecha): esperar pelo seletor do UI.
                page.wait_for_selector("text=Assistente de Anotação Ativa", timeout=30000)
                page.wait_for_timeout(4500)
                page.screenshot(path=str(SAIDA), full_page=False)
                browser.close()
            print(f"escrito {SAIDA} ({SAIDA.stat().st_size} bytes)")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
