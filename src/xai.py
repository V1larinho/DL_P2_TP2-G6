"""Explicabilidade (Grad-CAM CNN + Atencao [CLS] DINOv2) e projecao t-SNE do pool (A5).

Produz:
  - runs/xai_mapas.npz (mapas 224x224 Grad-CAM e atencao DINOv2 nos 6 recortes adquiridos)
  - runs/xai_exemplos.json (metadados e previsoes dos 6 recortes)
  - runs/tsne_pool.npy (6438 x 2) e runs/tsne_meta.json (dispersao 2D das estrategias a 20%)

Uso: python src/xai.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fnn
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import al_ft  # noqa: E402
import comum as C  # noqa: E402
import extrair  # noqa: E402
from backbones import Rede  # noqa: E402
from dados import excluir_sem_rotulo  # noqa: E402


def _selecionar_exemplos_adquiridos(df: pd.DataFrame, Y: np.ndarray) -> list[dict]:
    """Seleciona 6 recortes representativos entre os mais adquiridos por BALD/entropia/BADGE."""
    top_csv = C.PAPEL / "tabelas" / "top10_adquiridos.csv"
    candidatos = pd.read_csv(top_csv) if top_csv.exists() else None
    alvos = [
        ("Efflorescence", "Eflorescência (classe rara)"),
        ("CorrosionStain", "Mancha de Corrosão (crítica)"),
        ("ExposedBars", "Armadura Exposta (crítica)"),
        ("Crack", "Fissura"),
        ("Spallation", "Delaminação"),
        ("Multi", "Multi-rótulo complexo"),
    ]
    escolhidos = []
    usados = set()
    pool = np.flatnonzero(df.split.values == "train")

    for chave, desc in alvos:
        idx_esc = None
        est_orig = "pool"
        if candidatos is not None:
            for _, r in candidatos.iterrows():
                idx = int(r["idx"])
                if idx in usados:
                    continue
                lbl = str(r["label"])
                if chave == "Multi" and int(r["n_defeitos"]) >= 3:
                    idx_esc, est_orig = idx, str(r["estrategia"])
                    break
                if chave != "Multi" and chave in lbl.split("|"):
                    idx_esc, est_orig = idx, str(r["estrategia"])
                    break
        if idx_esc is None:
            for idx in pool:
                if int(idx) in usados:
                    continue
                lbl = str(df.label.iloc[idx])
                if chave == "Multi" and int(Y[idx].sum()) >= 3:
                    idx_esc = int(idx)
                    break
                if chave != "Multi" and chave in lbl.split("|"):
                    idx_esc = int(idx)
                    break
        assert idx_esc is not None, f"nao foi encontrado exemplo para {chave}"
        usados.add(idx_esc)
        escolhidos.append({
            "idx": idx_esc,
            "path": str(df.path.iloc[idx_esc]),
            "label": str(df.label.iloc[idx_esc]),
            "classe_foco": chave if chave != "Multi" else "CorrosionStain",
            "descricao": desc,
            "estrategia_top": est_orig,
        })
    return escolhidos


def _carregar_ou_treinar_cnn(X: np.ndarray, Y: np.ndarray, df: pd.DataFrame) -> Rede:
    ckpt = C.RAIZ / "modelos" / "cnn_effb0_s0.pt"
    rede = Rede("cnn", Y.shape[1], dropout=0.0, pretrained=not ckpt.exists())
    if ckpt.exists():
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        rede.load_state_dict(ck["state_dict"])
        print(f"CNN carregada de {ckpt}")
        return rede.to(al_ft.DISPOSITIVO).eval()
    print("Treinando CNN EfficientNet-B0 (seed 0, 100% pool) para Grad-CAM...")
    pool = np.flatnonzero(df.split.values == "train")
    rede = al_ft.treinar("cnn", X, Y, pool, seed=0, dropout=0.0)
    ckpt.parent.mkdir(exist_ok=True)
    torch.save({"state_dict": rede.state_dict(), "backbone": "cnn", "seed": 0}, ckpt)
    return rede.eval()


def grad_cam_cnn(rede: Rede, x_uint8: np.ndarray, classe_idx: int) -> tuple[np.ndarray, np.ndarray]:
    """Grad-CAM na ultima camada convolucional (`conv_head`) da EfficientNet-B0."""
    alvo_layer = rede.extrator.conv_head
    ativacoes = {}
    gradientes = {}

    def fwd_hook(_m, _inp, out):
        ativacoes["A"] = out

    def bwd_hook(_m, _grad_in, grad_out):
        gradientes["G"] = grad_out[0]

    h1 = alvo_layer.register_forward_hook(fwd_hook)
    h2 = alvo_layer.register_full_backward_hook(bwd_hook)
    try:
        disp = next(rede.parameters()).device
        xb = torch.from_numpy(x_uint8[None]).to(disp)
        rede.zero_grad(set_to_none=True)
        logits = rede(xb)
        probs = torch.sigmoid(logits).detach().cpu().numpy()[0]
        logits[0, classe_idx].backward()

        A = ativacoes["A"].detach()[0]   # (C, H, W)
        G = gradientes["G"].detach()[0]  # (C, H, W)
        pesos = G.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((pesos * A).sum(dim=0, keepdim=True)).unsqueeze(0)  # (1, 1, H, W)
        cam_up = Fnn.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        cam_up = cam_up - cam_up.min()
        if cam_up.max() > 1e-8:
            cam_up = cam_up / cam_up.max()
        return cam_up.astype(np.float32), probs.astype(np.float32)
    finally:
        h1.remove()
        h2.remove()


def atencao_dinov2(net, tf, pil_img: Image.Image) -> np.ndarray:
    """Extrai mapa de atencao [CLS] -> patches (16x16 -> 224x224) do ultimo bloco do DINOv2."""
    captura = {}
    ultimo_bloco = net.blocks[-1]

    def pre_hook(_m, inp):
        captura["x_in"] = inp[0].detach()

    h = ultimo_bloco.attn.register_forward_pre_hook(pre_hook)
    try:
        x = tf(pil_img).unsqueeze(0)
        with torch.no_grad():
            _ = net(x)
            x_in = captura["x_in"]  # (1, N, D)
            attn_mod = ultimo_bloco.attn
            B, N, D = x_in.shape
            qkv = attn_mod.qkv(x_in).reshape(B, N, 3, attn_mod.num_heads, D // attn_mod.num_heads)
            qkv = qkv.permute(2, 0, 3, 1, 4)
            q, k = qkv[0], qkv[1]
            q = attn_mod.q_norm(q) if hasattr(attn_mod, "q_norm") else q
            k = attn_mod.k_norm(k) if hasattr(attn_mod, "k_norm") else k
            attn = (q @ k.transpose(-2, -1)) * attn_mod.scale
            attn = attn.softmax(dim=-1)
            # token CLS (0) sobre os patches espaciais (apos tokens de prefixo/registo)
            prefix = getattr(net, "num_prefix_tokens", 1)
            cls_attn = attn[0, :, 0, prefix:].mean(dim=0)  # (256,)
            lado = int(round(np.sqrt(cls_attn.shape[0])))
            mapa = cls_attn.reshape(1, 1, lado, lado)
            mapa_up = Fnn.interpolate(mapa, size=(224, 224), mode="bicubic", align_corners=False)[0, 0].numpy()
            mapa_up = mapa_up - mapa_up.min()
            if mapa_up.max() > 1e-8:
                mapa_up = mapa_up / mapa_up.max()
            return mapa_up.astype(np.float32)
    finally:
        h.remove()


def calcular_tsne(df: pd.DataFrame) -> dict:
    from sklearn.manifold import TSNE

    F = np.load(C.RUNS / "emb_vits14.npy").astype(np.float32)
    pool = np.flatnonzero(df.split.values == "train")
    Fp = F[pool]

    t0 = time.time()
    tsne = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=0)
    Z = tsne.fit_transform(Fp).astype(np.float32)
    dt = time.time() - t0
    np.save(C.RUNS / "tsne_pool.npy", Z)

    # Mapa indice global -> posicao em pool
    pos_pool = {int(g): i for i, g in enumerate(pool)}
    lab0 = np.load(C.RUNS / "al_porclasse" / "aleatoria" / "seed0" / "lab_r00.npy")
    set_l0 = set(lab0.tolist())

    dispersao = {}
    for est in ("aleatoria", "entropia", "margem", "bald", "coreset", "badge"):
        lab20 = np.load(C.RUNS / "al_porclasse" / est / "seed0" / "lab_r06.npy")
        novos = [pos_pool[int(i)] for i in lab20 if int(i) not in set_l0]
        Zn = Z[novos]
        dists = np.sqrt(((Zn[:, None, :] - Zn[None, :, :]) ** 2).sum(-1))
        np.fill_diagonal(dists, np.inf)
        nn_dist = float(dists.min(axis=1).mean())
        spread = float(np.sqrt(Zn.var(axis=0).sum()))
        dispersao[est] = {
            "n_adquiridos_20pct": len(novos),
            "dist_vizinho_mais_proximo_tsne": round(nn_dist, 3),
            "dispersao_std_tsne": round(spread, 3),
        }

    meta = {"n_pool": int(len(pool)), "perplexity": 30, "segundos": round(dt, 1), "dispersao_20pct_seed0": dispersao}
    C.escrever_json(meta, C.RUNS / "tsne_meta.json")
    print(f"t-SNE calculado em {dt:.1f}s -> runs/tsne_pool.npy {Z.shape}")
    return meta


def main() -> int:
    X, Y, df = al_ft.carregar_imagens(224)
    exemplos = _selecionar_exemplos_adquiridos(df, Y)
    rede_cnn = _carregar_ou_treinar_cnn(X, Y, df)
    net_dino, tf_dino = extrair.construir("dinov2_vits14", 224)

    origs, cams, attns = [], [], []
    for ex in exemplos:
        idx = ex["idx"]
        cls_idx = C.CLASSES.index(ex["classe_foco"])
        cam, probs_cnn = grad_cam_cnn(rede_cnn, X[idx], cls_idx)
        pil_img = Image.open(C.caminho_imagem(ex["path"])).convert("RGB").resize((224, 224))
        att = atencao_dinov2(net_dino, tf_dino, pil_img)

        ex["probs_cnn"] = {c: round(float(p), 3) for c, p in zip(C.CLASSES, probs_cnn)}
        origs.append(np.asarray(pil_img, dtype=np.uint8))
        cams.append(cam)
        attns.append(att)
        print(f"  XAI {Path(ex['path']).name}: foco={ex['classe_foco']}  p_cnn={ex['probs_cnn'][ex['classe_foco']]:.3f}")

    np.savez_compressed(
        C.RUNS / "xai_mapas.npz",
        origs=np.stack(origs),
        cams=np.stack(cams),
        attns=np.stack(attns),
    )
    C.escrever_json({"exemplos": exemplos}, C.RUNS / "xai_exemplos.json")
    calcular_tsne(df)
    print("escrito runs/xai_mapas.npz, runs/xai_exemplos.json e runs/tsne_meta.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
