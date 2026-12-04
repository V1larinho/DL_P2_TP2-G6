"""Suite de verificacao do prototipo P2-D3 (app, OOD, loop AL, 6 estrategias, fatiamento e lote).

Uso: python scripts/testar_app.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "scripts"))

import app  # noqa: E402
import comum as C  # noqa: E402
import inferencia  # noqa: E402
import publicar_hf_space  # noqa: E402
import verificar_app_vs_notebook  # noqa: E402


def main() -> int:
    print("1) Verificacao PL10 (app vs treino < 1e-5)...")
    rc = verificar_app_vs_notebook.main(n=5, seed=0)
    assert rc == 0, "verificar_app_vs_notebook falhou"

    print("\n2) Teste de calibracao, fatiamento e detetor OOD...")
    modelo = inferencia.carregar_modelo()
    F, Y, df = app.carregar_caracteristicas()
    pool = np.flatnonzero(df.split.values == "train")
    va = np.flatnonzero(df.split.values == "val")
    Fp = F[pool]

    in_dist = 0
    for idx in va[:5]:
        p_img = C.caminho_imagem(df.path.iloc[idx])
        z = modelo.embedding(p_img)
        p_cal = modelo.prever_calibrado_de_embedding(z)
        assert p_cal.shape == (C.N_CLASSES,) and np.all((p_cal >= 0) & (p_cal <= 1))
        ood = modelo.avaliar_ood(p_img, z, Fp)
        if not ood["ood"]:
            in_dist += 1
    assert in_dist >= 4, f"esperava >=4/5 imagens de validacao dentro da distribuicao, obtive {in_dist}"

    ruido = np.random.default_rng(0).integers(0, 255, (20, 20, 3), dtype=np.uint8)
    z_ood = modelo.embedding(ruido)
    ood_ruido = modelo.avaliar_ood(ruido, z_ood, Fp)
    assert ood_ruido["ood"], f"imagem 20x20 de ruido devia acionar OOD: {ood_ruido}"
    print(f"   validacao in-dist: {in_dist}/5 | ruido 20x20 OOD={ood_ruido['ood']} ({ood_ruido['razoes']})")

    fatias = inferencia.fatiar_imagem(C.caminho_imagem(df.path.iloc[va[0]]), grelha=2)
    assert len(fatias) == 4, len(fatias)

    p_xai = C.caminho_imagem(df.path.iloc[va[0]])
    z_ref = modelo.embedding(p_xai)
    z_hook, mapa = modelo.embedding_e_atencao(p_xai)
    assert np.allclose(z_ref, z_hook, atol=1e-5), "embedding_e_atencao divergiu de embedding"
    assert mapa.shape == (inferencia.TAMANHO, inferencia.TAMANHO)
    assert float(mapa.min()) >= -1e-6 and float(mapa.max()) <= 1.0 + 1e-6
    overlay = inferencia.sobrepor_atencao(p_xai, mapa)
    assert overlay.dtype == np.uint8 and overlay.ndim == 3 and overlay.shape[2] == 3
    print(f"   mapa de atencao DINOv2 OK: shape={mapa.shape}, overlay={overlay.shape}")

    print("\n3) Teste do loop AL da app (6 estrategias, 6.a classe Spallation, saltar/desfazer/persistir, re-treino)...")
    sess = app.criar_sessao(estrategia="entropia", k=10, seed=0)
    m_teste = app.probe.treinar(F, Y, sess["lab"], seed=0, **app.HIPER)
    for est in app.ESTRATEGIAS_APP:
        fila = app._selecionar_fila(
            est,
            m_teste,
            F,
            Y,
            df,
            sess["lab"],
            np.setdiff1d(pool, sess["lab"]),
            n=6,
            seed=0,
            limiares=sess["limiares"],
            temperatura=sess["temperatura"],
        )
        assert len(fila) == 6, (est, len(fila))
        assert fila["razao"].str.len().min() > 5, f"razao vazia em {est}"
    print("   todas as 6 estrategias geraram fila ordenada com razao.")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_csv = Path(tmp) / "anotacoes_teste.csv"
        tmp_estado = Path(tmp) / "estado_teste.json"
        # Anota 3 recortes; o 1.o marca explicitamente apenas a 6.a classe (Spallation)
        # para confirmar que o antigo bug `vals[:-1]` nao volta a acontecer.
        sess, _ = app.registar_anotacao_sessao(
            sess, [False, False, False, False, False, True], revelar=False, anotador="teste", caminho_csv=tmp_csv
        )
        sess, _ = app.registar_anotacao_sessao(
            sess, [False, True, False, True, False, False], revelar=False, anotador="teste", caminho_csv=tmp_csv
        )
        sess, _ = app.registar_anotacao_sessao(
            sess, [True, False, False, False, False, False], revelar=False, anotador="teste", caminho_csv=tmp_csv
        )
        anot_df = pd.read_csv(tmp_csv)
        assert anot_df.iloc[0]["rotulos"] == "Spallation", f"6.a classe falhou: {anot_df.iloc[0]['rotulos']!r}"

        # Testa Saltar (avanca cursor sem alterar len(lab)) e Desfazer (reverte ultima linha do CSV e L)
        n_lab_antes_saltar = len(sess["lab"])
        cur_antes_saltar = sess["cursor"]
        sess, _ = app.saltar_anotacao_sessao(sess)
        assert sess["cursor"] == cur_antes_saltar + 1 and len(sess["lab"]) == n_lab_antes_saltar

        idx_ultimo_anot = int(sess["pilha_undo"][-1]["idx"])
        sess, msg_undo = app.desfazer_ultima_anotacao(sess, caminho_csv=tmp_csv)
        anot_apos_undo = pd.read_csv(tmp_csv)
        assert len(anot_apos_undo) == 2, f"esperava 2 linhas apos desfazer, obtive {len(anot_apos_undo)}"
        assert len(sess["lab"]) == n_lab_antes_saltar - 1
        assert idx_ultimo_anot not in set(sess["lab"].tolist()), msg_undo

        # Persistencia de estado em disco
        app.salvar_estado_sessao(sess, tmp_estado)
        sess_base = app.criar_sessao(estrategia="entropia", k=10, seed=0)
        sess_rest = app.carregar_estado_sessao(sess_base, tmp_estado)
        assert sess_rest["ronda"] == sess["ronda"]
        assert sess_rest["cursor"] == sess["cursor"]
        assert np.array_equal(sess_rest["lab"], sess["lab"])
        assert np.allclose(sess_rest["Y_sessao"], sess["Y_sessao"])
        print("   saltar, desfazer e persistencia JSON OK.")

    n_antes = len(sess["lab"])
    sess, msg, dt = app.retreinar_sessao(sess, estrategia="bald", k=10)
    assert dt < 25.0, f"re-treino lento demais: {dt:.2f}s"
    assert len(sess["historico"]) == 2 and sess["ronda"] == 1
    assert n_antes == len(sess["lab"])
    assert len(sess["pilha_undo"]) == 0
    fig1 = app.figura_curva_val(sess["historico"])
    fig2 = app.figura_composicao_L(sess["Y_sessao"], sess["lab"], sess["pool"])
    assert fig1 is not None and fig2 is not None
    print(f"   re-treino concluido em {dt:.2f}s | {msg}")

    print("\n4) Teste de priorizacao de lote externo ligado ao conjunto L vivo (5 recortes)...")
    caminhos_val = [C.caminho_imagem(df.path.iloc[i]) for i in va[:5]]
    for est in ("entropia", "coreset", "badge"):
        df_lote, gal = app.priorizar_lote_imagens(
            caminhos_val, estrategia=est, k=4, lab_atual=sess["lab"], Y_atual=sess["Y_sessao"]
        )
        assert len(df_lote) == 4 and len(gal) == 4
    print("   lote externo ligado a L OK.")

    print("\n5) Teste do modo empresarial automatico (Aba 1: demo 6 fotos, grelha 2x2, Raio-X, CSV e casos de uso)...")
    assert len(app.CASOS_USO) >= 5
    txt_cs = app.texto_estrategia("coreset")
    assert "DINOv2" in txt_cs and "congelado" in txt_cs, txt_cs

    demo_paths = app.exemplos_demonstracao(df, va)
    assert len(demo_paths) == 6, len(demo_paths)
    dados_fixos_teste = {"F": F, "Y_orig": Y, "df": df, "pool": pool, "va": va}
    with tempfile.TemporaryDirectory() as tmp_auto:
        csv_auto1 = Path(tmp_auto) / "rel1.csv"
        res1 = app.analisar_dataset_automatico(
            demo_paths, estrategia="bald", k=4, grelha=1, lab_atual=sess["lab"], Y_atual=sess["Y_sessao"], caminho_csv=csv_auto1
        )
        assert len(res1["itens"]) == 6
        assert len(res1["df"]) == 4 and len(res1["galeria"]) == 4
        assert csv_auto1.exists() and len(pd.read_csv(csv_auto1)) == 6
        probs_d, xai_d, det_md, df_z1, viz_gal = app.inspecionar_item_detalhe(res1["itens"][0], modelo, dados_fixos_teste, Fp)
        assert len(probs_d) == C.N_CLASSES and xai_d is not None and df_z1.empty and len(viz_gal) == 6
        assert "Prioridade" in det_md

        csv_auto2 = Path(tmp_auto) / "rel2.csv"
        res2 = app.analisar_dataset_automatico(
            demo_paths[:2], estrategia="entropia", k=2, grelha=2, lab_atual=sess["lab"], Y_atual=sess["Y_sessao"], caminho_csv=csv_auto2
        )
        assert len(res2["itens"]) == 2
        _, xai2, _, df_z2, _ = app.inspecionar_item_detalhe(res2["itens"][0], modelo, dados_fixos_teste, Fp)
        assert xai2 is not None and len(df_z2) == 4
    print("   modo automatico (1x1, 2x2, Raio-X, CSV e casos de uso) OK.")

    print("\n6) Teste de compatibilidade Cloud / Hugging Face Space (sem data/raw)...")
    orig_caminho = C.caminho_imagem
    try:
        C.caminho_imagem = lambda rel: Path(RAIZ) / "__inexistente_data_raw__" / str(rel)
        assert app.exemplos_demonstracao(df, va) == []
        _, _, det_cloud, _, viz_cloud = app.inspecionar_item_detalhe(res1["itens"][0], modelo, dados_fixos_teste, Fp)
        assert viz_cloud == [] and "Referências de treino mais próximas" in det_cloud
        img_c, *rest_c = app._renderizar_passo_anotacao(sess, revelar=False)
        nota_c = rest_c[len(C.CLASSES)]
        assert img_c is None and "Modo Cloud" in nota_c
    finally:
        C.caminho_imagem = orig_caminho

    with tempfile.TemporaryDirectory() as tmp_hf:
        hf_dir = Path(tmp_hf) / "hf_space"
        out_dir, mb = publicar_hf_space.preparar_bundle(hf_dir)
        assert mb < 25.0, f"bundle grande demais: {mb:.1f} MB"
        for req in ("Dockerfile", "app.py", "README.md", "modelos/cabeca_vits14.pt", "runs/emb_vits14.npy", "src/app.py"):
            assert (out_dir / req).exists(), f"falta no bundle HF: {req}"
        assert not (out_dir / "data" / "raw").exists(), "data/raw nunca deve ir para o bundle publico"
    print(f"   compatibilidade cloud + bundle HF OK ({mb:.2f} MB).")

    print("\n7) Paridade ONNX Runtime vs PyTorch e fallback NumPy/SciPy de probe...")
    m_pt = inferencia.carregar_modelo(backend="pytorch")
    m_onnx = inferencia.carregar_modelo(backend="onnx")
    assert m_pt.backend == "pytorch" and m_onnx.backend == "onnx"
    max_dz_ox = max_dl_ox = max_dp_ox = max_dc_ox = 0.0
    for idx in va[:5]:
        p_img = C.caminho_imagem(df.path.iloc[idx])
        z_pt, att_pt = m_pt.embedding_e_atencao(p_img)
        z_ox, att_ox = m_onnx.embedding_e_atencao(p_img)
        assert att_ox.shape == (inferencia.TAMANHO, inferencia.TAMANHO)
        assert float(att_ox.min()) >= -1e-6 and float(att_ox.max()) <= 1.0 + 1e-6
        ov_ox = inferencia.sobrepor_atencao(p_img, att_ox)
        assert ov_ox.ndim == 3 and ov_ox.dtype == np.uint8
        l_pt, l_ox = m_pt.logits_de_embedding(z_pt), m_onnx.logits_de_embedding(z_ox)
        p_pt, p_ox = m_pt.prever(p_img), m_onnx.prever(p_img)
        c_pt, c_ox = m_pt.prever_calibrado(p_img), m_onnx.prever_calibrado(p_img)
        assert m_pt.decidir(p_pt) == m_onnx.decidir(p_ox), f"decisao divergiu em {idx}"
        max_dz_ox = max(max_dz_ox, float(np.max(np.abs(z_pt - z_ox))))
        max_dl_ox = max(max_dl_ox, float(np.max(np.abs(l_pt - l_ox))))
        max_dp_ox = max(max_dp_ox, float(np.max(np.abs(p_pt - p_ox))))
        max_dc_ox = max(max_dc_ox, float(np.max(np.abs(c_pt - c_ox))))
    print(
        f"   ONNX parity: max|dz|={max_dz_ox:.2e}  max|dlog|={max_dl_ox:.2e}  "
        f"max|dp|={max_dp_ox:.2e}  max|dcal|={max_dc_ox:.2e}"
    )
    assert max(max_dz_ox, max_dp_ox, max_dc_ox) < 1e-5
    assert max_dl_ox < 1e-4

    # Compara probe._treinar_numpy + SciPy temperatura vs m_teste PyTorch
    lab_ref = sess["lab"]
    cab_pt = app.probe.treinar(F, Y, lab_ref, seed=0, **app.HIPER)
    Pv_pt = app.probe.probabilidades(cab_pt, F[va])
    f1_pt = C.macro_f1(Y[va], Pv_pt, app.probe.limiares_por_classe(Y[va], Pv_pt))
    T_pt = app.probe.temperatura(app.probe.logits_de(cab_pt, F[va]), Y[va])

    cab_np = app.probe._treinar_numpy(F, Y, lab_ref, seed=0, **app.HIPER)
    t_orig = app.probe.torch
    try:
        app.probe.torch = None
        cab_only_np = type(
            "_CabNP",
            (),
            {
                "drop": type("_Drop", (), {"p": 0.0})(),
                "fc": type(
                    "_Linear",
                    (),
                    {
                        "weight": cab_np.fc.weight.detach().cpu().numpy().astype(np.float32),
                        "bias": cab_np.fc.bias.detach().cpu().numpy().astype(np.float32),
                    },
                )(),
            },
        )()
        Pv_np = app.probe.probabilidades(cab_only_np, F[va])
        f1_np = C.macro_f1(Y[va], Pv_np, app.probe.limiares_por_classe(Y[va], Pv_np))
        logits_pt = cab_pt(app.torch_from_test(F[va])) if hasattr(app, "torch_from_test") else None
        T_sp = app.probe.temperatura(app.probe.logits_de(cab_only_np, F[va]), Y[va])
        logits_mesmos = cab_np.fc.weight.detach().cpu().numpy().astype(np.float32)
        T_sp_mesmo = app.probe.temperatura(np.ascontiguousarray(F[va], dtype=np.float32) @ cab_pt.fc.weight.detach().cpu().numpy().T + cab_pt.fc.bias.detach().cpu().numpy(), Y[va])
    finally:
        app.probe.torch = t_orig
    print(f"   probe NumPy F1={f1_np:.4f} (PyTorch={f1_pt:.4f})  T_scipy={T_sp_mesmo:.4f} (LBFGS={T_pt:.4f}, np_head={T_sp:.4f})")
    assert abs(f1_np - f1_pt) < 0.015, f"F1 NumPy divergiu: {f1_np} vs {f1_pt}"
    assert abs(T_sp_mesmo - T_pt) < 1e-3, f"T SciPy divergiu nos mesmos logits: {T_sp_mesmo} vs {T_pt}"
    assert 0.3 < T_sp < 5.0, f"T NumPy fora de gama: {T_sp}"

    print("\n8) Subprocesso isolado SEM PyTorch/timm + modo Cloud + RSS < 450 MB...")
    import subprocess

    script_iso = r"""
import importlib.abc, os, sys
from pathlib import Path

class BloquearPyTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('torch', 'torchvision', 'timm'):
            raise ImportError(f'{fullname} bloqueado no teste isolado')
        return None

sys.meta_path.insert(0, BloquearPyTorch())
os.environ['CODEBRIM_BACKEND'] = 'onnx'
sys.path.insert(0, str(Path('src').resolve()))

import gradio as gr
import numpy as np
from PIL import Image
import socket, urllib.request
import app as app_web
import comum as C
import inferencia

C.caminho_imagem = lambda _rel: Path('data/_raw_bloqueado_/nao_existe.jpg')
m = inferencia.carregar_modelo()
assert m.backend == 'onnx', m.backend

F, Y, df = app_web.carregar_caracteristicas()
pool = np.flatnonzero(df.split.values == 'train')
va = np.flatnonzero(df.split.values == 'val')
dados_fixos = {'F': F, 'Y_orig': Y, 'df': df, 'pool': pool, 'va': va}
Fp = F[pool]

tmp_img = Path('runs/_tmp_cloud_test.png')
Image.fromarray(np.full((180, 240, 3), 120, dtype=np.uint8)).save(tmp_img)
try:
    res = app_web.analisar_dataset_automatico([str(tmp_img)], grelha=2, estrategia='bald', k=1, seed=0)
    assert len(res['df']) == 1 and len(res['itens']) == 1
    probs_d, xai_d, det_md, df_z, viz_gal = app_web.inspecionar_item_detalhe(res['itens'][0], m, dados_fixos, Fp)
    assert len(probs_d) == 6 and xai_d is not None and len(viz_gal) == 0 and len(det_md) > 20
    sess = app_web.criar_sessao(estrategia='bald', k=5, seed=0)
    sess, _, _ = app_web.retreinar_sessao(sess, estrategia='bald', k=5)
    assert sess['ronda'] >= 1
    img_c, *rest_c = app_web._renderizar_passo_anotacao(sess, False)
    assert img_c is None and 'Modo Cloud' in rest_c[len(C.CLASSES)]

    sock = socket.socket()
    sock.bind(('127.0.0.1', 0))
    porta_teste = sock.getsockname()[1]
    sock.close()

    _orig_launch = gr.Blocks.launch
    _blocos = {}
    def _launch_nao_bloq(self, *args, **kwargs):
        kwargs['prevent_thread_lock'] = True
        kwargs['quiet'] = True
        r = _orig_launch(self, *args, **kwargs)
        _blocos['ui'] = self
        return r
    gr.Blocks.launch = _launch_nao_bloq
    try:
        app_web.servir(revelar=False, anotador='render', share=False, porta=porta_teste, cloud=True)
        resp = urllib.request.urlopen(f'http://127.0.0.1:{porta_teste}/', timeout=10)
        assert resp.status == 200, resp.status
    finally:
        if 'ui' in _blocos:
            _blocos['ui'].close()
finally:
    if tmp_img.exists():
        tmp_img.unlink()

try:
    import psutil
    rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)
except Exception:
    import ctypes, ctypes.wintypes
    class MEM(ctypes.Structure):
        _fields_ = [
            ('cb', ctypes.wintypes.DWORD), ('PageFaultCount', ctypes.wintypes.DWORD),
            ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
            ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
            ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
            ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t),
        ]
    mc = MEM()
    mc.cb = ctypes.sizeof(MEM)
    ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(mc), mc.cb)
    rss_mb = mc.WorkingSetSize / (1024 * 1024)

print(f'ISOLADO_OK rss_mb={rss_mb:.1f}')
assert rss_mb < 450.0, f'RSS demasiado alto para Render Free (512 MB): {rss_mb:.1f} MB'
"""
    proc = subprocess.run([sys.executable, "-c", script_iso], cwd=str(RAIZ), capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(f"Subprocesso sem PyTorch falhou:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    linhas_ok = [l for l in proc.stdout.splitlines() if "ISOLADO_OK" in l]
    print(f"   {linhas_ok[-1] if linhas_ok else proc.stdout.strip()}")

    print("\n[OK] Todos os testes da app P2-D3 (PyTorch + ONNX + Cloud sem torch) passaram.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
