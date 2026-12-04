"""Exporta o extrator DINOv2 ViT-S/14 para ONNX e a cabeca linear para JSON (sem PyTorch).

Permite executar inferencia identica (`max|dz| < 1e-5`, `max|dp| < 1e-5`) num ambiente
leve apenas com `onnxruntime` + `numpy`/`scipy` (< 300 MB RAM em vez de > 1 GB com PyTorch).

Uso:
  python scripts/exportar_onnx.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from timm.layers import resample_abs_pos_embed

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import comum as C  # noqa: E402
from extrair import construir  # noqa: E402
from inferencia import _preprocessar_numpy, sobrepor_atencao  # noqa: E402


class DinoONNX(nn.Module):
    """DINOv2 congelado com embeddings L2-normalizados e atencao [CLS]->patches 16x16."""

    def __init__(self, net: nn.Module, tamanho: int = 224):
        super().__init__()
        self.net = net
        patch = int(net.patch_embed.patch_size[0])
        grade = tamanho // patch
        with torch.no_grad():
            pe = resample_abs_pos_embed(
                net.pos_embed,
                new_size=(grade, grade),
                num_prefix_tokens=getattr(net, "num_prefix_tokens", 1),
            )
        self.register_buffer("pos_embed_fixo", pe)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.net.patch_embed(x)
        if x.ndim == 4:
            x = x.reshape(x.shape[0], -1, x.shape[-1])
        cls_tok = self.net.cls_token.expand(x.shape[0], -1, -1)
        if getattr(self.net, "no_embed_class", False):
            x = x + self.pos_embed_fixo
            x = torch.cat((cls_tok, x), dim=1)
        else:
            x = torch.cat((cls_tok, x), dim=1) + self.pos_embed_fixo
        x = self.net.patch_drop(x)
        x = self.net.norm_pre(x)
        for blk in self.net.blocks[:-1]:
            x = blk(x)
        last = self.net.blocks[-1]
        x_in = last.norm1(x)
        attn_mod = last.attn
        B, N, D = x_in.shape
        qkv = attn_mod.qkv(x_in).reshape(B, N, 3, attn_mod.num_heads, D // attn_mod.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k = qkv[0], qkv[1]
        q = attn_mod.q_norm(q) if hasattr(attn_mod, "q_norm") else q
        k = attn_mod.k_norm(k) if hasattr(attn_mod, "k_norm") else k
        attn = ((q @ k.transpose(-2, -1)) * attn_mod.scale).softmax(dim=-1)
        prefix = getattr(self.net, "num_prefix_tokens", 1)
        cls_attn = attn[:, :, 0, prefix:].mean(dim=1)
        x = last(x)
        x = self.net.norm(x)
        f = self.net.forward_head(x)
        f = f / f.norm(dim=1, keepdim=True).clamp_min(1e-12)
        return f, cls_attn


def _valor_json(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, dict):
        return {str(k): _valor_json(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [_valor_json(x) for x in v]
    return v


def main(pt_path: Path | None = None, onnx_path: Path | None = None, json_path: Path | None = None) -> int:
    import onnxruntime as ort

    pt_path = pt_path or (RAIZ / "modelos" / "cabeca_vits14.pt")
    onnx_path = onnx_path or (RAIZ / "modelos" / "dinov2_vits14.onnx")
    json_path = json_path or (RAIZ / "modelos" / "cabeca_vits14.json")

    if not pt_path.exists():
        raise FileNotFoundError(f"{pt_path} nao existe. Corre primeiro: python scripts/exportar_modelo.py")

    torch.set_num_threads(min(4, C.thread_count()))
    ck = torch.load(pt_path, map_location="cpu", weights_only=False)
    extrator_nome = ck.get("extrator", "dinov2_vits14")
    tamanho = int(ck.get("tamanho", 224))

    net, tf = construir(extrator_nome, tamanho)
    wrapper = DinoONNX(net, tamanho=tamanho).eval()

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar = Path(str(onnx_path) + ".data")
    if sidecar.exists():
        sidecar.unlink()

    dummy = torch.randn(1, 3, tamanho, tamanho, dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            dummy,
            str(onnx_path),
            input_names=["imagem"],
            output_names=["emb", "cls_attn"],
            dynamic_axes={
                "imagem": {0: "batch"},
                "emb": {0: "batch"},
                "cls_attn": {0: "batch"},
            },
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    if sidecar.exists():
        raise RuntimeError(f"ONNX gerou sidecar externo inesperado: {sidecar}")

    # Converter cabeca + metadados para JSON leve
    sd = ck["cabeca"]
    W = sd["fc.weight"].detach().cpu().numpy().astype(float).tolist()
    b = sd["fc.bias"].detach().cpu().numpy().astype(float).tolist()
    dados_json = {
        "dim": int(ck["dim"]),
        "classes": list(ck["classes"]),
        "limiares": _valor_json(ck["limiares"]),
        "temperatura": float(ck.get("temperatura", 1.0)),
        "limiar_ood_cos": float(ck.get("limiar_ood_cos", 0.55)),
        "mediana_cos_val": float(ck.get("mediana_cos_val", 0.80)),
        "extrator": extrator_nome,
        "tamanho": tamanho,
        "seed": int(ck.get("seed", 0)),
        "n_treino": int(ck.get("n_treino", 0)),
        "f1_val": float(ck.get("f1_val", 0.0)),
        "hiper": _valor_json(ck.get("hiper", {})),
        "commit": str(ck.get("commit", "")),
        "cabeca": {"weight": W, "bias": b},
    }
    json_path.write_text(json.dumps(dados_json, indent=2, ensure_ascii=False), encoding="utf-8")

    # Validar paridade PyTorch vs ONNX Runtime
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = min(2, C.thread_count())
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    amostras: list[Image.Image] = []
    splits_csv = RAIZ / "data" / "splits.csv"
    if splits_csv.exists():
        import pandas as pd

        df = pd.read_csv(splits_csv)
        for rel in df.loc[df.split == "val", "path"].head(5):
            p = C.caminho_imagem(rel)
            if p.exists():
                amostras.append(Image.open(p).convert("RGB"))
    if not amostras:
        rng = np.random.default_rng(42)
        for _ in range(3):
            amostras.append(Image.fromarray(rng.integers(0, 256, (180, 260, 3), dtype=np.uint8)))

    max_dx = 0.0
    max_dz = 0.0
    max_dattn = 0.0
    for pil in amostras:
        x_pt = tf(pil).unsqueeze(0)
        x_np = _preprocessar_numpy(pil, tamanho)
        max_dx = max(max_dx, float(np.abs(x_pt.numpy() - x_np).max()))
        with torch.no_grad():
            z_pt, attn_pt = wrapper(x_pt)
        z_ort, attn_ort = sess.run(["emb", "cls_attn"], {"imagem": x_np})
        max_dz = max(max_dz, float(np.abs(z_pt.numpy() - z_ort).max()))
        max_dattn = max(max_dattn, float(np.abs(attn_pt.numpy() - attn_ort).max()))
        _ = sobrepor_atencao(pil, np.zeros((tamanho, tamanho), dtype=np.float32))

    tam_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"ONNX exportado: {onnx_path} ({tam_mb:.2f} MB)")
    print(f"JSON exportado: {json_path} ({json_path.stat().st_size / 1024:.1f} KB)")
    print(f"Paridade ({len(amostras)} imagens): max|dx|={max_dx:.2e}  max|dz|={max_dz:.2e}  max|dattn|={max_dattn:.2e}")
    if max_dz >= 1e-5 or max_dattn >= 1e-5:
        raise AssertionError(f"Paridade ONNX fora da tolerancia: max|dz|={max_dz:.2e}, max|dattn|={max_dattn:.2e}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", type=Path, default=None)
    ap.add_argument("--onnx", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    raise SystemExit(main(a.pt, a.onnx, a.json))
