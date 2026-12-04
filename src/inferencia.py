"""Codigo de inferencia (PL10 §2.1 e P2-D3), separado do de treino.

O PL10 mostra o exemplo em Keras; este projeto e PyTorch (timm + `probe.Cabeca`), por isso
a mesma ideia fica adaptada: carregar UMA vez, pre-processar como no treino, prever.

Pre-processamento = o de `extrair.py`: `extrair.construir()` e a unica fonte da transformacao
(redimensionar a 224 bicubico, normalizacao ImageNet). Nao se reescreve aqui: duas copias
da transformacao e a causa mais provavel de "a app da piores previsoes que o notebook".

Artefacto: `modelos/cabeca_vits14.pt` (gerado por `scripts/exportar_modelo.py`) com
pesos da cabeca, limiares por classe (escolhidos na VALIDACAO), temperatura, limiar OOD e metadados.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comum as C  # noqa: E402

CAMINHO_MODELO = C.RAIZ / "modelos" / "cabeca_vits14.pt"
CAMINHO_MODELO_JSON = C.RAIZ / "modelos" / "cabeca_vits14.json"
CAMINHO_ONNX = C.RAIZ / "modelos" / "dinov2_vits14.onnx"
URL_ONNX_RELEASE = "https://github.com/V1larinho/DL_P2_TP2-G6/releases/download/v2-onnx/dinov2_vits14.onnx"
MODELO_EXTRATOR = "dinov2_vits14"
TAMANHO = 224

AVISO = (
    "Protótipo experimental; previsões de um classificador de recortes treinado no "
    "CODEBRIM — não substitui a inspeção visual regulamentar nem o relatório formal "
    "de engenharia civil."
)


def _para_pil(img):
    from PIL import Image

    if isinstance(img, (str, Path)):
        return Image.open(img).convert("RGB")
    if isinstance(img, np.ndarray):
        return Image.fromarray(img).convert("RGB")
    return img.convert("RGB")


def _preprocessar_numpy(img, tamanho: int = TAMANHO) -> np.ndarray:
    """Pre-processamento PIL/NumPy equivalente ao transform timm/torchvision do treino."""
    from PIL import Image

    pil = _para_pil(img)
    w0, h0 = pil.size
    short, long = (w0, h0) if w0 <= h0 else (h0, w0)
    nl = int(tamanho * long / short)
    nw, nh = (tamanho, nl) if w0 <= h0 else (nl, tamanho)
    if (nw, nh) != (w0, h0):
        pil = pil.resize((nw, nh), Image.Resampling.BICUBIC)
    left = int(round((nw - tamanho) / 2.0))
    top = int(round((nh - tamanho) / 2.0))
    pil = pil.crop((left, top, left + tamanho, top + tamanho))
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    media = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    desvio = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return np.ascontiguousarray(((arr - media) / desvio).transpose(2, 0, 1)[None], dtype=np.float32)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    pos = x >= 0
    out = np.empty_like(x, dtype=np.float32)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ez = np.exp(x[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _tem_pytorch() -> bool:
    return importlib.util.find_spec("torch") is not None and importlib.util.find_spec("timm") is not None


def fatiar_imagem(img, grelha: int = 2) -> list[tuple[str, object]]:
    """Divide uma imagem inteira numa grelha `grelha x grelha` de recortes."""
    pil = _para_pil(img)
    w, h = pil.size
    if grelha <= 1:
        return [("Recorte único", pil)]
    fatias = []
    for r in range(grelha):
        y0 = int(round(r * h / grelha))
        y1 = int(round((r + 1) * h / grelha))
        for c in range(grelha):
            x0 = int(round(c * w / grelha))
            x1 = int(round((c + 1) * w / grelha))
            fatias.append((f"Fatia L{r + 1}C{c + 1}", pil.crop((x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)))))
    return fatias


def sobrepor_atencao(img, mapa_224: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Sobrepoe o mapa de atencao normalizado (224x224) sobre a imagem original em RGB uint8."""
    import matplotlib
    from PIL import Image

    pil = _para_pil(img)
    w, h = pil.size
    maior = max(w, h)
    if maior < 224:
        escala = 224.0 / max(1, maior)
    elif maior > 448:
        escala = 448.0 / maior
    else:
        escala = 1.0
    w_disp = max(1, int(round(w * escala)))
    h_disp = max(1, int(round(h * escala)))
    if (w_disp, h_disp) != (w, h):
        pil = pil.resize((w_disp, h_disp), Image.Resampling.BICUBIC)

    mapa_u8 = (np.clip(mapa_224, 0.0, 1.0) * 255.0).astype(np.uint8)
    mapa_disp = (
        np.asarray(Image.fromarray(mapa_u8).resize((w_disp, h_disp), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
    )
    cmap = matplotlib.colormaps["inferno"]
    heat_rgb = cmap(mapa_disp)[..., :3].astype(np.float32)
    orig_rgb = np.asarray(pil, dtype=np.float32) / 255.0
    mistura = (1.0 - float(alpha)) * orig_rgb + float(alpha) * heat_rgb
    return (np.clip(mistura, 0.0, 1.0) * 255.0).astype(np.uint8)


class Classificador:
    """Extrator DINOv2 congelado + cabeca linear (PyTorch local ou ONNX Runtime leve)."""

    def __init__(self, caminho: Path | None = None, backend: str = "auto", caminho_onnx: Path | None = None):
        modo = backend.strip().lower()
        if modo == "auto":
            env_backend = os.getenv("CODEBRIM_BACKEND", "").strip().lower()
            if env_backend in ("onnx", "pytorch"):
                modo = env_backend
            elif caminho is not None and Path(caminho).suffix.lower() in (".json", ".onnx"):
                modo = "onnx"
            elif _tem_pytorch() and (Path(caminho) if caminho is not None else CAMINHO_MODELO).exists():
                modo = "pytorch"
            else:
                modo = "onnx"
        self.backend = modo

        if self.backend == "onnx":
            import onnxruntime as ort

            json_path = (
                Path(caminho)
                if (caminho is not None and Path(caminho).suffix.lower() == ".json")
                else CAMINHO_MODELO_JSON
            )
            onnx_path = Path(caminho_onnx) if caminho_onnx is not None else CAMINHO_ONNX
            if not json_path.exists():
                raise FileNotFoundError(
                    f"{json_path} nao existe. Corre: python scripts/exportar_onnx.py"
                )
            if not onnx_path.exists():
                url = os.getenv("CODEBRIM_ONNX_URL", URL_ONNX_RELEASE).strip()
                if not url:
                    raise FileNotFoundError(
                        f"{onnx_path} nao existe. Corre: python scripts/exportar_onnx.py"
                    )
                onnx_path.parent.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(url, str(onnx_path))

            ck = json.loads(json_path.read_text(encoding="utf-8"))
            if list(ck["classes"]) != C.CLASSES:
                raise ValueError("ordem de classes do artefacto != comum.CLASSES")
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = min(2, C.thread_count())
            opts.inter_op_num_threads = 1
            self.sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
            self.tamanho = int(ck.get("tamanho", TAMANHO))
            self.fc_weight = np.asarray(ck["cabeca"]["weight"], dtype=np.float32)
            self.fc_bias = np.asarray(ck["cabeca"]["bias"], dtype=np.float32)
            self.limiares = np.asarray(ck["limiares"], dtype=np.float32)
            self.temperatura = float(ck.get("temperatura", 1.0))
            self.limiar_ood_cos = float(ck.get("limiar_ood_cos", 0.55))
            self.meta = {k: ck[k] for k in ck if k not in ("cabeca",)}
            self.torch = None
            return

        import torch

        from extrair import construir
        from probe import Cabeca

        pt_path = Path(caminho) if caminho is not None else CAMINHO_MODELO
        if not pt_path.exists():
            raise FileNotFoundError(
                f"{pt_path} nao existe. Corre: python scripts/exportar_modelo.py"
            )
        torch.set_num_threads(min(4, C.thread_count()))
        ck = torch.load(pt_path, map_location="cpu", weights_only=False)
        if list(ck["classes"]) != C.CLASSES:
            raise ValueError("ordem de classes do artefacto != comum.CLASSES")
        self.torch = torch
        self.sess = None
        self.tamanho = int(ck.get("tamanho", TAMANHO))
        self.extrator, self.transformacao = construir(ck.get("extrator", MODELO_EXTRATOR), self.tamanho)
        self.cabeca = Cabeca(ck["dim"], len(C.CLASSES))
        self.cabeca.load_state_dict(ck["cabeca"])
        self.cabeca.eval()
        self.limiares = np.asarray(ck["limiares"], dtype=np.float32)
        self.temperatura = float(ck.get("temperatura", 1.0))
        self.limiar_ood_cos = float(ck.get("limiar_ood_cos", 0.55))
        self.meta = {k: ck[k] for k in ck if k not in ("cabeca",)}

    # -- pre-processamento: o MESMO do treino ------------------------------------------------
    def preprocessar(self, img):
        """`img`: PIL.Image, caminho, ou array HxWx3 uint8 (o que o gr.Image(type="numpy") envia)."""
        if self.backend == "onnx":
            return _preprocessar_numpy(img, self.tamanho)
        pil = _para_pil(img)
        return self.transformacao(pil).unsqueeze(0)

    def embedding(self, img) -> np.ndarray:
        """CLS normalizado L2 (384-d): identico ao guardado em runs/emb_vits14.npy."""
        if self.backend == "onnx":
            (f,) = self.sess.run(["emb"], {"imagem": self.preprocessar(img)})
            return np.asarray(f[0], dtype=np.float32)
        torch = self.torch
        with torch.no_grad():
            f = self.extrator(self.preprocessar(img))
            f = f / f.norm(dim=1, keepdim=True).clamp_min(1e-12)
        return f.numpy()[0]

    def embedding_e_atencao(self, img) -> tuple[np.ndarray, np.ndarray]:
        """Devolve embedding L2-normalizado e mapa 224x224 [0,1] da atencao [CLS]->patches do DINOv2."""
        if self.backend == "onnx":
            from PIL import Image

            f, cls_attn = self.sess.run(["emb", "cls_attn"], {"imagem": self.preprocessar(img)})
            vec = np.asarray(cls_attn[0], dtype=np.float32)
            lado = int(round(np.sqrt(vec.shape[0])))
            mapa = vec.reshape(lado, lado)
            mapa_up = np.asarray(
                Image.fromarray(mapa, mode="F").resize((self.tamanho, self.tamanho), Image.Resampling.BICUBIC),
                dtype=np.float32,
            )
            mapa_up = mapa_up - mapa_up.min()
            if mapa_up.max() > 1e-8:
                mapa_up = mapa_up / mapa_up.max()
            return np.asarray(f[0], dtype=np.float32), mapa_up

        torch = self.torch
        import torch.nn.functional as Fnn

        captura: dict = {}
        ultimo_bloco = self.extrator.blocks[-1]

        def pre_hook(_m, inp):
            captura["x_in"] = inp[0].detach()

        h = ultimo_bloco.attn.register_forward_pre_hook(pre_hook)
        try:
            x = self.preprocessar(img)
            with torch.no_grad():
                f = self.extrator(x)
                f = f / f.norm(dim=1, keepdim=True).clamp_min(1e-12)
                x_in = captura["x_in"]
                attn_mod = ultimo_bloco.attn
                B, N, D = x_in.shape
                qkv = attn_mod.qkv(x_in).reshape(B, N, 3, attn_mod.num_heads, D // attn_mod.num_heads)
                qkv = qkv.permute(2, 0, 3, 1, 4)
                q, k = qkv[0], qkv[1]
                q = attn_mod.q_norm(q) if hasattr(attn_mod, "q_norm") else q
                k = attn_mod.k_norm(k) if hasattr(attn_mod, "k_norm") else k
                attn = (q @ k.transpose(-2, -1)) * attn_mod.scale
                attn = attn.softmax(dim=-1)
                prefix = getattr(self.extrator, "num_prefix_tokens", 1)
                cls_attn = attn[0, :, 0, prefix:].mean(dim=0)
                lado = int(round(np.sqrt(cls_attn.shape[0])))
                mapa = cls_attn.reshape(1, 1, lado, lado)
                mapa_up = Fnn.interpolate(mapa, size=(self.tamanho, self.tamanho), mode="bicubic", align_corners=False)[0, 0].numpy()
                mapa_up = mapa_up - mapa_up.min()
                if mapa_up.max() > 1e-8:
                    mapa_up = mapa_up / mapa_up.max()
            return f.numpy()[0], mapa_up.astype(np.float32)
        finally:
            h.remove()

    def logits_de_embedding(self, z: np.ndarray) -> np.ndarray:
        if self.backend == "onnx":
            return np.asarray(z, dtype=np.float32) @ self.fc_weight.T + self.fc_bias
        torch = self.torch
        with torch.no_grad():
            logit = self.cabeca(torch.from_numpy(np.ascontiguousarray(z, dtype=np.float32))[None])
            return logit.numpy()[0]

    def prever_de_embedding(self, z: np.ndarray) -> np.ndarray:
        """Probabilidades brutas sigmoid(z) — coincide <1e-5 com o pipeline de treino."""
        if self.backend == "onnx":
            return _sigmoid_np(self.logits_de_embedding(z))
        torch = self.torch
        with torch.no_grad():
            logit = self.cabeca(torch.from_numpy(np.ascontiguousarray(z, dtype=np.float32))[None])
            return torch.sigmoid(logit).numpy()[0]

    def prever_calibrado_de_embedding(self, z: np.ndarray) -> np.ndarray:
        """Probabilidades calibradas por temperature scaling sigmoid(logit / T*)."""
        T = max(self.temperatura, 1e-3)
        if self.backend == "onnx":
            return _sigmoid_np(self.logits_de_embedding(z) / T)
        torch = self.torch
        with torch.no_grad():
            logit = self.cabeca(torch.from_numpy(np.ascontiguousarray(z, dtype=np.float32))[None])
            return torch.sigmoid(logit / T).numpy()[0]

    def prever(self, img) -> np.ndarray:
        """Probabilidades (6,) por classe, sigmoide independente (multi-rotulo)."""
        return self.prever_de_embedding(self.embedding(img))

    def prever_calibrado(self, img) -> np.ndarray:
        """Probabilidades calibradas por temperatura (6,) para a interface."""
        return self.prever_calibrado_de_embedding(self.embedding(img))

    def decidir(self, probs: np.ndarray) -> list[str]:
        """Classes acima do limiar proprio de cada uma (nao 0,5 fixo)."""
        return [c for c, p, t in zip(C.CLASSES, probs, self.limiares) if p >= t]

    def avaliar_ood(self, img, z: np.ndarray, F_treino: np.ndarray) -> dict:
        """Sinaliza recortes potencialmente fora da distribuicao (resolucao, proporcao ou cosseno)."""
        pil = _para_pil(img)
        w, h = pil.size
        razoes = []
        if min(w, h) < 32:
            razoes.append(f"resolução muito baixa ({w}x{h} px < 32 px)")
        aspecto = max(w / max(h, 1), h / max(w, 1))
        if aspecto > 4.0:
            razoes.append(f"proporção extrema ({w}x{h}, rácio {aspecto:.1f}:1 > 4:1)")
        max_cos = float((F_treino @ z).max())
        if max_cos < self.limiar_ood_cos:
            razoes.append(
                f"similaridade cosseno ao treino baixa ({max_cos:.3f} < limiar p1 {self.limiar_ood_cos:.3f})"
            )
        return {
            "ood": bool(razoes),
            "max_cos": round(max_cos, 4),
            "limiar_cos": round(self.limiar_ood_cos, 4),
            "resolucao": (int(w), int(h)),
            "razoes": razoes,
        }


_CACHE: Classificador | None = None
_CACHE_MAPA: dict[tuple[str, str], Classificador] = {}


def carregar_modelo(caminho: Path | None = None, backend: str = "auto") -> Classificador:
    """Carrega uma vez e reutiliza (singleton de processo por backend/caminho)."""
    global _CACHE
    chave = (str(caminho or ""), backend)
    if chave not in _CACHE_MAPA:
        _CACHE_MAPA[chave] = Classificador(caminho=caminho, backend=backend)
    _CACHE = _CACHE_MAPA[chave]
    return _CACHE


def prever(modelo: Classificador, img) -> np.ndarray:
    return modelo.prever(img)
