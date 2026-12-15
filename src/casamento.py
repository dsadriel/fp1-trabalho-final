"""Etapa 2: Casamento de características via ZNCC (Zero-Mean Normalized Cross-Correlation)."""

from __future__ import annotations

import numpy as np


def extrai_descritores(
    cinza: np.ndarray,
    pontos: np.ndarray,
    raio_janela: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Extrai janelas locais (2r+1)x(2r+1) de média zero e norma unitária ao redor dos cantos."""
    h, w = cinza.shape
    validos = []
    descritores = []

    for x, y in pontos:
        xi, yi = int(round(x)), int(round(y))
        if (
            xi < raio_janela
            or xi >= w - raio_janela
            or yi < raio_janela
            or yi >= h - raio_janela
        ):
            continue
        janela = cinza[
            yi - raio_janela : yi + raio_janela + 1,
            xi - raio_janela : xi + raio_janela + 1,
        ].ravel()
        janela = janela - np.mean(janela)
        norma = float(np.linalg.norm(janela))
        if norma > 1e-8:
            validos.append((x, y))
            descritores.append(janela / norma)

    if not validos:
        return np.empty((0, 2), dtype=np.float64), np.empty((0, 0), dtype=np.float64)

    return np.asarray(validos, dtype=np.float64), np.asarray(descritores, dtype=np.float64)


def pareia_cantos_zncc(
    p1: np.ndarray,
    d1: np.ndarray,
    p2: np.ndarray,
    d2: np.ndarray,
    desloc_max: float | None = None,
    zncc_min: float = 0.72,
    razao_max: float = 0.95,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Casa cantos entre imagem 1 e imagem 2 usando ZNCC, verificação cruzada e teste de razão."""
    if len(p1) < 2 or len(p2) < 2:
        vazio = np.empty((0, 2), dtype=np.float64)
        return vazio, vazio, np.empty((0,), dtype=np.float64)

    # Matriz de ZNCC = produto interno dos patches normalizados
    zncc = d1 @ d2.T

    if desloc_max is not None:
        dist = np.linalg.norm(p1[:, None, :] - p2[None, :, :], axis=2)
        zncc = np.where(dist <= desloc_max, zncc, -2.0)

    # Melhor e segundo melhor candidato de 1 -> 2
    melhor_j = np.argmax(zncc, axis=1)
    melhor_s = zncc[np.arange(len(p1)), melhor_j]

    zncc_sem_melhor = zncc.copy()
    zncc_sem_melhor[np.arange(len(p1)), melhor_j] = -2.0
    segundo_s = np.max(zncc_sem_melhor, axis=1)

    # Verificação cruzada mútua (2 -> 1)
    melhor_i = np.argmax(zncc, axis=0)

    q1, q2, scores = [], [], []
    for i in range(len(p1)):
        j = int(melhor_j[i])
        s1 = float(melhor_s[i])
        s2 = float(segundo_s[i])

        if s1 < zncc_min:
            continue
        if int(melhor_i[j]) != i:
            continue

        # Teste de razão adaptado para distância de correlação d = 1 - ZNCC
        d_1 = max(1e-9, 1.0 - s1)
        d_2 = max(1e-9, 1.0 - s2)
        if s2 > -1.5 and (d_1 / d_2) > razao_max:
            continue

        q1.append(p1[i])
        q2.append(p2[j])
        scores.append(s1)

    if not q1:
        vazio = np.empty((0, 2), dtype=np.float64)
        return vazio, vazio, np.empty((0,), dtype=np.float64)

    return (
        np.asarray(q1, dtype=np.float64),
        np.asarray(q2, dtype=np.float64),
        np.asarray(scores, dtype=np.float64),
    )
