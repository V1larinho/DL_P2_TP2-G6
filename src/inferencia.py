"""Codigo de inferencia (PL10 §2.1), separado do de treino.

O PL10 mostra o exemplo em Keras; este projeto e PyTorch (timm + `probe.Cabeca`), por isso
a mesma ideia fica adaptada: carregar UMA vez, pre-processar como no treino, prever.

Pre-processamento = o de `extrair.py`: `extrair.construir()` e a unica fonte da transformacao
(redimensionar a 224 bicubico, normalizacao ImageNet). Nao se reescreve aqui: duas copias
da transformacao e a causa mais provavel de "a app da piores previsoes que o notebook".

Artefacto: `modelos/cabeca_vits14.pt` (gerado por `scripts/exportar_modelo.py`) com
pesos da cabeca, limiares por classe (escolhidos na VALIDACAO), temperatura e metadados.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comum as C  # noqa: E402

CAMINHO_MODELO = C.RAIZ / "modelos" / "cabeca_vits14.pt"
MODELO_EXTRATOR = "dinov2_vits14"
TAMANHO = 224

AVISO = (
    "Protótipo académico de apoio à anotação: não substitui a inspeção visual regulamentar "
    "nem o relatório formal de engenharia civil. Não usar para decisões reais."
)


class Classificador:
    """Extrator DINOv2 congelado + cabeca linear. Instanciar UMA vez por processo."""

    def __init__(self, caminho: Path = CAMINHO_MODELO):
        import torch

        from extrair import construir
        from probe import Cabeca

        if not Path(caminho).exists():
            raise FileNotFoundError(
                f"{caminho} nao existe. Corre: python scripts/exportar_modelo.py"
            )
        torch.set_num_threads(C.thread_count())
        ck = torch.load(caminho, map_location="cpu", weights_only=False)
        if list(ck["classes"]) != C.CLASSES:
            raise ValueError("ordem de classes do artefacto != comum.CLASSES")
        self.torch = torch
        self.extrator, self.transformacao = construir(ck.get("extrator", MODELO_EXTRATOR), ck.get("tamanho", TAMANHO))
        self.cabeca = Cabeca(ck["dim"], len(C.CLASSES))
        self.cabeca.load_state_dict(ck["cabeca"])
        self.cabeca.eval()
        self.limiares = np.asarray(ck["limiares"], dtype=np.float32)
        self.temperatura = float(ck.get("temperatura", 1.0))
        self.meta = {k: ck[k] for k in ck if k not in ("cabeca",)}

    # -- pre-processamento: o MESMO do treino ------------------------------------------------
    def preprocessar(self, img):
        """`img`: PIL.Image, caminho, ou array HxWx3 uint8 (o que o gr.Image(type="numpy") envia)."""
        from PIL import Image

        if isinstance(img, (str, Path)):
            img = Image.open(img)
        elif isinstance(img, np.ndarray):
            img = Image.fromarray(img)
        return self.transformacao(img.convert("RGB")).unsqueeze(0)

    def embedding(self, img) -> np.ndarray:
        """CLS normalizado L2 (384-d): identico ao guardado em runs/emb_vits14.npy."""
        torch = self.torch
        with torch.no_grad():
            f = self.extrator(self.preprocessar(img))
            f = f / f.norm(dim=1, keepdim=True).clamp_min(1e-12)
        return f.numpy()[0]

    def prever(self, img) -> np.ndarray:
        """Probabilidades (6,) por classe, sigmoide independente (multi-rotulo)."""
        return self.prever_de_embedding(self.embedding(img))

    def prever_de_embedding(self, z: np.ndarray) -> np.ndarray:
        torch = self.torch
        with torch.no_grad():
            logit = self.cabeca(torch.from_numpy(np.ascontiguousarray(z, dtype=np.float32))[None])
            return torch.sigmoid(logit).numpy()[0]

    def decidir(self, probs: np.ndarray) -> list[str]:
        """Classes acima do limiar proprio de cada uma (nao 0,5 fixo)."""
        return [c for c, p, t in zip(C.CLASSES, probs, self.limiares) if p >= t]


_CACHE: Classificador | None = None


def carregar_modelo(caminho: Path = CAMINHO_MODELO) -> Classificador:
    """Carrega uma vez e reutiliza (singleton de processo)."""
    global _CACHE
    if _CACHE is None:
        _CACHE = Classificador(caminho)
    return _CACHE


def prever(modelo: Classificador, img) -> np.ndarray:
    return modelo.prever(img)
