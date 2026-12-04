"""Cabeca linear sobre caracteristicas congeladas — usada pelo teto (A2) e pelas rondas (A3).

Um unico treinador para as duas coisas: se o teto e as rondas usassem codigo diferente,
a curva do AL estaria a ser comparada com outro modelo.

Decisoes fixadas em PROTOCOLO.md §3:
  * `BCEWithLogitsLoss` (rotulos nao exclusivos) — nunca softmax.
  * AdamW, epocas 200, lr 0.01, weight_decay 1e-4, batch 64, semente propria.
  * dropout opcional (so a BALD precisa; sem ele a BALD degenera em entropia).
  * limiares por classe escolhidos na VALIDADE e congelados.
"""
from __future__ import annotations

import numpy as np
try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None


if nn is not None:

    class Cabeca(nn.Module):
        def __init__(self, dim: int, n_classes: int, dropout: float = 0.0):
            super().__init__()
            self.drop = nn.Dropout(dropout)
            self.fc = nn.Linear(dim, n_classes)

        def forward(self, x):
            return self.fc(self.drop(x))

else:

    class Cabeca:
        """Cabeca linear NumPy equivalente a probe.Cabeca quando PyTorch nao esta instalado."""

        def __init__(self, dim: int, n_classes: int, dropout: float = 0.0):
            self.drop = type("_Drop", (), {"p": float(dropout)})()
            rng = np.random.default_rng(0)
            lim = 1.0 / np.sqrt(max(1, dim))
            W = rng.uniform(-lim, lim, size=(n_classes, dim)).astype(np.float32)
            b = rng.uniform(-lim, lim, size=(n_classes,)).astype(np.float32)
            self.fc = type("_Linear", (), {"weight": W, "bias": b})()
            self.training = False

        def eval(self):
            self.training = False
            return self

        def train(self, mode: bool = True):
            self.training = bool(mode)
            return self

        def __call__(self, x: np.ndarray) -> np.ndarray:
            arr = np.asarray(x, dtype=np.float32)
            if self.training and self.drop.p > 0.0:
                keep = 1.0 - float(self.drop.p)
                masc = (np.random.random(arr.shape) < keep).astype(np.float32) / keep
                arr = arr * masc
            return arr @ self.fc.weight.T + self.fc.bias


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    pos = x >= 0
    out = np.empty_like(x, dtype=np.float32)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ez = np.exp(x[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _treinar_numpy(
    F: np.ndarray,
    Y: np.ndarray,
    idx: np.ndarray,
    seed: int = 0,
    epocas: int = 200,
    lr: float = 0.01,
    wd: float = 1e-4,
    batch: int = 64,
    dropout: float = 0.0,
) -> Cabeca:
    rng = np.random.default_rng(seed)
    X = np.ascontiguousarray(F[idx], dtype=np.float32)
    T = np.ascontiguousarray(Y[idx], dtype=np.float32)
    dim = X.shape[1]
    n_classes = T.shape[1]
    lim = 1.0 / np.sqrt(max(1, dim))

    modelo = Cabeca(dim, n_classes, dropout=dropout)
    W = rng.uniform(-lim, lim, size=(n_classes, dim)).astype(np.float32)
    b = rng.uniform(-lim, lim, size=(n_classes,)).astype(np.float32)
    if nn is not None:
        with torch.no_grad():
            modelo.fc.weight.copy_(torch.from_numpy(W))
            modelo.fc.bias.copy_(torch.from_numpy(b))
    else:
        modelo.fc.weight = W
        modelo.fc.bias = b

    mW = np.zeros_like(W)
    vW = np.zeros_like(W)
    mb = np.zeros_like(b)
    vb = np.zeros_like(b)
    b1, b2, eps = 0.9, 0.999, 1e-8
    passo = 0
    n = len(X)
    keep = 1.0 - float(dropout) if dropout > 0.0 else 1.0

    for _ in range(epocas):
        ordem = rng.permutation(n)
        for i in range(0, n, batch):
            j = ordem[i : i + batch]
            xb = X[j]
            tb = T[j]
            if dropout > 0.0:
                masc = (rng.random(xb.shape) < keep).astype(np.float32) / keep
                xb = xb * masc
            logits = xb @ W.T + b
            sig = _sigmoid_np(logits)
            dlog = (sig - tb) / float(logits.size)
            gW = dlog.T @ xb
            gb = dlog.sum(axis=0)
            passo += 1
            c1 = 1.0 - b1**passo
            c2 = 1.0 - b2**passo
            W *= 1.0 - lr * wd
            b *= 1.0 - lr * wd
            mW = b1 * mW + (1.0 - b1) * gW
            vW = b2 * vW + (1.0 - b2) * (gW * gW)
            W -= lr * (mW / c1) / (np.sqrt(vW / c2) + eps)
            mb = b1 * mb + (1.0 - b1) * gb
            vb = b2 * vb + (1.0 - b2) * (gb * gb)
            b -= lr * (mb / c1) / (np.sqrt(vb / c2) + eps)

    if nn is not None:
        with torch.no_grad():
            modelo.fc.weight.copy_(torch.from_numpy(W))
            modelo.fc.bias.copy_(torch.from_numpy(b))
    modelo.eval()
    return modelo


def _peso_bias_np(modelo) -> tuple[np.ndarray, np.ndarray]:
    if torch is not None and isinstance(modelo.fc.weight, torch.Tensor):
        with torch.no_grad():
            return (
                modelo.fc.weight.detach().cpu().numpy().astype(np.float32),
                modelo.fc.bias.detach().cpu().numpy().astype(np.float32),
            )
    return np.asarray(modelo.fc.weight, dtype=np.float32), np.asarray(modelo.fc.bias, dtype=np.float32)


def treinar(
    F: np.ndarray,
    Y: np.ndarray,
    idx: np.ndarray,
    seed: int = 0,
    epocas: int = 200,
    lr: float = 0.01,
    wd: float = 1e-4,
    batch: int = 64,
    dropout: float = 0.0,
) -> Cabeca:
    if torch is None:
        return _treinar_numpy(
            F, Y, idx, seed=seed, epocas=epocas, lr=lr, wd=wd, batch=batch, dropout=dropout
        )
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    X = torch.from_numpy(np.ascontiguousarray(F[idx]))
    T = torch.from_numpy(np.ascontiguousarray(Y[idx]))
    modelo = Cabeca(F.shape[1], Y.shape[1], dropout)
    opt = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=wd)
    perda = nn.BCEWithLogitsLoss()
    n = len(idx)
    bs = min(batch, n)
    for _ in range(epocas):
        ordem = torch.randperm(n, generator=g)
        for i in range(0, n, bs):
            b = ordem[i : i + bs]
            opt.zero_grad()
            perda(modelo(X[b]), T[b]).backward()
            opt.step()
    modelo.eval()
    return modelo


def probabilidades(modelo: Cabeca, F: np.ndarray, batch: int = 2048) -> np.ndarray:
    if torch is None or not isinstance(modelo, nn.Module):
        W, b = _peso_bias_np(modelo)
        saida = []
        for i in range(0, len(F), batch):
            z = np.ascontiguousarray(F[i : i + batch], dtype=np.float32) @ W.T + b
            saida.append(_sigmoid_np(z))
        return np.concatenate(saida, axis=0)
    modelo.eval()
    saida = []
    with torch.no_grad():
        for i in range(0, len(F), batch):
            saida.append(torch.sigmoid(modelo(torch.from_numpy(np.ascontiguousarray(F[i : i + batch])))))
    return torch.cat(saida).numpy()


def probabilidades_mc(modelo: Cabeca, F: np.ndarray, T: int = 10, batch: int = 2048) -> np.ndarray:
    """T passagens em modo treino (dropout ativo) -> (T, n, C)."""
    if torch is None or not isinstance(modelo, nn.Module):
        W, b = _peso_bias_np(modelo)
        p_drop = float(getattr(getattr(modelo, "drop", None), "p", 0.0))
        keep = 1.0 - p_drop
        rng = np.random.default_rng(0)
        saida = []
        for _ in range(T):
            partes = []
            for i in range(0, len(F), batch):
                xb = np.ascontiguousarray(F[i : i + batch], dtype=np.float32)
                if p_drop > 0.0:
                    xb = xb * (rng.random(xb.shape) < keep).astype(np.float32) / keep
                partes.append(_sigmoid_np(xb @ W.T + b))
            saida.append(np.concatenate(partes, axis=0))
        return np.stack(saida)
    modelo.train()
    saida = []
    with torch.no_grad():
        for _ in range(T):
            p = []
            for i in range(0, len(F), batch):
                p.append(torch.sigmoid(modelo(torch.from_numpy(np.ascontiguousarray(F[i : i + batch])))))
            saida.append(torch.cat(p).numpy())
    modelo.eval()
    return np.stack(saida)


def entropia_binaria(p: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    p = np.clip(p, eps, 1 - eps)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def incerteza_entropia(P: np.ndarray) -> np.ndarray:
    return entropia_binaria(P).mean(1)


def incerteza_margem(P: np.ndarray) -> np.ndarray:
    """Media de |p-0,5|; MENOR = mais incerto (o chamador ordena ascendente)."""
    return np.abs(P - 0.5).mean(1)


def incerteza_bald(Pmc: np.ndarray) -> np.ndarray:
    media = Pmc.mean(0)
    return entropia_binaria(media).mean(1) - entropia_binaria(Pmc).mean(2).mean(0)


def limiares_por_classe(Y: np.ndarray, P: np.ndarray, grelha: np.ndarray | None = None) -> np.ndarray:
    """Limiar que maximiza o F1 de cada classe na validade. Devolve vetor de 6."""
    from sklearn.metrics import f1_score

    if grelha is None:
        grelha = np.arange(0.05, 0.96, 0.05)
    lim = np.full(Y.shape[1], 0.5, dtype=np.float32)
    for c in range(Y.shape[1]):
        if Y[:, c].sum() == 0:
            continue
        melhor, melhor_t = -1.0, 0.5
        for t in grelha:
            f = f1_score(Y[:, c], (P[:, c] >= t).astype(int), zero_division=0)
            if f > melhor:
                melhor, melhor_t = f, float(t)
        lim[c] = melhor_t
    return lim


def temperatura(logits: np.ndarray, Y: np.ndarray) -> float:
    """Temperature scaling: um T>0 por minimizacao da BCE na validade (Guo et al. 2017)."""
    if torch is None:
        from scipy.optimize import minimize

        z = np.ascontiguousarray(logits, dtype=np.float64)
        t = np.ascontiguousarray(Y, dtype=np.float64)

        def _obj(logT_arr: np.ndarray):
            logT = float(np.clip(logT_arr[0], -5.0, 5.0))
            T = np.exp(logT)
            u = z / T
            bce = np.maximum(u, 0.0) - u * t + np.log1p(np.exp(-np.abs(u)))
            pos = u >= 0
            sig = np.empty_like(u)
            sig[pos] = 1.0 / (1.0 + np.exp(-u[pos]))
            ez = np.exp(u[~pos])
            sig[~pos] = ez / (1.0 + ez)
            grad = float(np.mean((sig - t) * (-u)))
            return float(np.mean(bce)), np.array([grad], dtype=np.float64)

        res = minimize(_obj, x0=np.array([0.0]), jac=True, method="L-BFGS-B", bounds=[(-5.0, 5.0)])
        return float(np.exp(float(res.x[0])))
    z = torch.from_numpy(np.ascontiguousarray(logits)).double()
    t = torch.from_numpy(np.ascontiguousarray(Y)).double()
    logT = torch.zeros(1, requires_grad=True, dtype=torch.double)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=60)
    perda = nn.BCEWithLogitsLoss()

    def fecho():
        opt.zero_grad()
        l = perda(z / torch.exp(logT), t)
        l.backward()
        return l

    opt.step(fecho)
    return float(torch.exp(logT).item())


def logits_de(modelo: Cabeca, F: np.ndarray) -> np.ndarray:
    if torch is None or not isinstance(modelo, nn.Module):
        W, b = _peso_bias_np(modelo)
        return np.ascontiguousarray(F, dtype=np.float32) @ W.T + b
    with torch.no_grad():
        modelo.eval()
        return modelo(torch.from_numpy(np.ascontiguousarray(F))).numpy()
