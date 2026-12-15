"""Etapa 3: Registro de Conjuntos de Pontos (Kabsch/Procrustes, DLT Normalizado e RANSAC)."""

from __future__ import annotations

import numpy as np


def aplica_transformacao(pontos: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Projeta pontos 2D (N, 2) usando matriz homogênea 3x3."""
    if len(pontos) == 0:
        return np.empty((0, 2), dtype=np.float64)
    hom = np.column_stack([pontos, np.ones(len(pontos), dtype=np.float64)])
    proj = hom @ H.T
    w = proj[:, 2:3]
    w = np.where(np.abs(w) < 1e-12, 1e-12, w)
    return proj[:, :2] / w


def ajusta_rigida_kabsch(origem: np.ndarray, destino: np.ndarray) -> np.ndarray:
    """Estima Transformação Rígida 2D (3 GDL) pelo algoritmo de Kabsch / Procrustes (1976)."""
    co = np.mean(origem, axis=0)
    cd = np.mean(destino, axis=0)

    cov = (origem - co).T @ (destino - cd)
    u, _, vt = np.linalg.svd(cov)

    # Garante det(R) = +1 (rotação pura, sem reflexão)
    d = np.diag([1.0, np.sign(np.linalg.det(vt.T @ u.T))])
    r = vt.T @ d @ u.T
    t = cd - r @ co

    m = np.eye(3, dtype=np.float64)
    m[:2, :2] = r
    m[:2, 2] = t
    return m


def _normaliza_hartley(pontos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalização isotrópica de Hartley (centroide na origem, distância média sqrt(2))."""
    centro = np.mean(pontos, axis=0)
    centrados = pontos - centro
    dist_media = float(np.mean(np.linalg.norm(centrados, axis=1)))
    escala = np.sqrt(2.0) / dist_media if dist_media > 1e-12 else 1.0

    t = np.array(
        [
            [escala, 0.0, -escala * centro[0]],
            [0.0, escala, -escala * centro[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    pontos_norm = aplica_transformacao(pontos, t)
    return pontos_norm, t


def ajusta_homografia_dlt(origem: np.ndarray, destino: np.ndarray) -> np.ndarray:
    """Estima Homografia 2D (8 GDL) via DLT Normalizado de Hartley (Hartley & Zisserman, 2004)."""
    p_orig, t_orig = _normaliza_hartley(origem)
    p_dest, t_dest = _normaliza_hartley(destino)

    n = len(origem)
    a = np.zeros((2 * n, 9), dtype=np.float64)
    for i in range(n):
        x, y = p_orig[i]
        u, v = p_dest[i]
        a[2 * i] = [-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u]
        a[2 * i + 1] = [0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v]

    # Solução de A*h = 0 é o vetor singular direito associado ao menor valor singular
    _, _, vt = np.linalg.svd(a)
    h_norm = vt[-1].reshape(3, 3)

    # Desnormaliza: H = T_dest^-1 * H_norm * T_orig
    h = np.linalg.inv(t_dest) @ h_norm @ t_orig
    if abs(h[2, 2]) > 1e-12:
        h /= h[2, 2]
    return h


def estima_ransac(
    origem: np.ndarray,
    destino: np.ndarray,
    modelo: str = "homografia",
    tolerancia: float = 5.0,
    iteracoes: int = 2000,
    semente: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Estima transformação robusta via RANSAC (Fischler & Bolles, 1981) com refinamento nos inliers."""
    if modelo == "rigida":
        amostra_min = 2
        func_ajuste = ajusta_rigida_kabsch
    elif modelo == "homografia":
        amostra_min = 4
        func_ajuste = ajusta_homografia_dlt
    else:
        raise ValueError(f"Modelo desconhecido: {modelo}")

    n = len(origem)
    if n < amostra_min:
        raise ValueError(f"Pontos insuficientes para {modelo}: {n} < {amostra_min}")

    rng = np.random.default_rng(semente)
    melhor_inliers = np.zeros(n, dtype=bool)
    melhor_qtd = 0
    melhor_erro = np.inf

    for _ in range(iteracoes):
        idx = rng.choice(n, size=amostra_min, replace=False)
        try:
            h_cand = func_ajuste(origem[idx], destino[idx])
        except np.linalg.LinAlgError:
            continue

        if not np.all(np.isfinite(h_cand)) or abs(np.linalg.det(h_cand)) < 1e-10:
            continue

        erros = np.linalg.norm(aplica_transformacao(origem, h_cand) - destino, axis=1)
        inliers = erros < tolerancia
        qtd = int(np.sum(inliers))

        if qtd > melhor_qtd or (qtd == melhor_qtd and qtd > 0 and float(np.mean(erros[inliers])) < melhor_erro):
            melhor_qtd = qtd
            melhor_inliers = inliers
            melhor_erro = float(np.mean(erros[inliers])) if qtd > 0 else np.inf

    if melhor_qtd < amostra_min:
        raise ValueError(f"RANSAC não encontrou consenso suficiente para {modelo} ({melhor_qtd} inliers).")

    # Re-estimação final (mínimos quadrados / SVD) usando todos os inliers
    h_final = func_ajuste(origem[melhor_inliers], destino[melhor_inliers])
    return h_final, melhor_inliers
