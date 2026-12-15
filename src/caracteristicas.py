"""Etapa 1: Filtragem espacial e Detector de Cantos de Harris (Harris & Stephens, 1988)."""

from __future__ import annotations

import numpy as np


def convolucao_1d_horizontal(imagem: np.ndarray, nucleo: np.ndarray) -> np.ndarray:
    """Convolução 1D ao longo das colunas com preenchimento por borda."""
    raio = len(nucleo) // 2
    padded = np.pad(imagem, ((0, 0), (raio, raio)), mode="edge")
    w = imagem.shape[1]
    saida = np.zeros_like(imagem, dtype=np.float64)
    for i, peso in enumerate(nucleo):
        if peso != 0.0:
            saida += peso * padded[:, i : i + w]
    return saida


def convolucao_1d_vertical(imagem: np.ndarray, nucleo: np.ndarray) -> np.ndarray:
    """Convolução 1D ao longo das linhas com preenchimento por borda."""
    raio = len(nucleo) // 2
    padded = np.pad(imagem, ((raio, raio), (0, 0)), mode="edge")
    h = imagem.shape[0]
    saida = np.zeros_like(imagem, dtype=np.float64)
    for i, peso in enumerate(nucleo):
        if peso != 0.0:
            saida += peso * padded[i : i + h, :]
    return saida


def filtro_gaussiano(imagem: np.ndarray, sigma: float) -> np.ndarray:
    """Suavização Gaussiana 2D separável (vertical seguida de horizontal)."""
    raio = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-raio, raio + 1, dtype=np.float64)
    g = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    g /= np.sum(g)
    return convolucao_1d_horizontal(convolucao_1d_vertical(imagem, g), g)


def gradientes_sobel(imagem: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Calcula gradientes espaciais Ix e Iy via operador separável de Sobel."""
    suave = np.array([1.0, 2.0, 1.0], dtype=np.float64)
    deriv = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
    ix = convolucao_1d_horizontal(convolucao_1d_vertical(imagem, suave), deriv)
    iy = convolucao_1d_horizontal(convolucao_1d_vertical(imagem, deriv), suave)
    return ix, iy


def filtro_maximo_2d(imagem: np.ndarray, raio: int) -> np.ndarray:
    """Filtro de máximo local 2D separável (janela (2*raio+1) x (2*raio+1))."""
    if raio <= 0:
        return imagem.copy()

    # Passagem horizontal
    pad_h = np.pad(imagem, ((0, 0), (raio, raio)), mode="edge")
    w = imagem.shape[1]
    max_h = pad_h[:, :w].copy()
    for d in range(1, 2 * raio + 1):
        np.maximum(max_h, pad_h[:, d : d + w], out=max_h)

    # Passagem vertical
    pad_v = np.pad(max_h, ((raio, raio), (0, 0)), mode="edge")
    h = imagem.shape[0]
    max_v = pad_v[:h, :].copy()
    for d in range(1, 2 * raio + 1):
        np.maximum(max_v, pad_v[d : d + h, :], out=max_v)

    return max_v


def detecta_cantos_harris(
    cinza: np.ndarray,
    sigma_suave: float = 1.0,
    sigma_janela: float = 2.0,
    k: float = 0.04,
    raio_nms: int = 7,
    limiar_relativo: float = 0.002,
    max_cantos: int = 600,
) -> np.ndarray:
    """Detecta cantos de Harris na imagem inteira.

    Retorna:
        cantos: array (N, 2) com coordenadas (x, y) ordenadas por força de resposta.
    """
    suavizada = filtro_gaussiano(cinza, sigma_suave)
    ix, iy = gradientes_sobel(suavizada)

    # Tensor de estrutura M suavizado por janela Gaussiana
    s_xx = filtro_gaussiano(ix * ix, sigma_janela)
    s_yy = filtro_gaussiano(iy * iy, sigma_janela)
    s_xy = filtro_gaussiano(ix * iy, sigma_janela)

    # Resposta de Harris: R = det(M) - k * tr(M)^2
    det_m = s_xx * s_yy - s_xy * s_xy
    tr_m = s_xx + s_yy
    resposta = det_m - k * (tr_m ** 2)

    max_resp = float(np.max(resposta))
    if max_resp <= 0.0:
        return np.empty((0, 2), dtype=np.float64)

    # Supressão Não-Máxima (NMS) + limiar relativo
    picos = (resposta == filtro_maximo_2d(resposta, raio_nms)) & (
        resposta > limiar_relativo * max_resp
    )
    ys, xs = np.nonzero(picos)
    forcas = resposta[ys, xs]

    ordem = np.argsort(forcas)[::-1][:max_cantos]
    return np.column_stack([xs[ordem], ys[ordem]]).astype(np.float64)
