"""Etapa 4: Reamostragem (mapeamento inverso + interpolação bilinear), recorte comum e mosaico."""

from __future__ import annotations

import numpy as np

from src.registro import aplica_transformacao


def reprojeta_imagem(
    imagem: np.ndarray,
    H: np.ndarray,
    formato_saida: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Reprojeta uma imagem via mapeamento inverso (H^-1) e interpolação bilinear em NumPy.

    Args:
        imagem: array (H_in, W_in, 3) uint8 ou (H_in, W_in) float/uint8.
        H: matriz 3x3 mapeando coordenadas da imagem de entrada para a saída.
        formato_saida: tupla (altura_saida, largura_saida).

    Retorna:
        saida: imagem reprojetada no mesmo dtype da entrada.
        mascara_valida: array booleano (altura_saida, largura_saida).
    """
    h_out, w_out = formato_saida
    h_in, w_in = imagem.shape[:2]
    h_inv = np.linalg.inv(H)

    # Grade de coordenadas (x, y) da imagem de saída
    xs = np.arange(w_out, dtype=np.float64)
    ys = np.arange(h_out, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys)

    # Mapeamento inverso: (u, v, w) = H^-1 * (x, y, 1)
    w_proj = h_inv[2, 0] * xx + h_inv[2, 1] * yy + h_inv[2, 2]
    w_seguro = np.where(np.abs(w_proj) < 1e-12, 1e-12, w_proj)
    u = (h_inv[0, 0] * xx + h_inv[0, 1] * yy + h_inv[0, 2]) / w_seguro
    v = (h_inv[1, 0] * xx + h_inv[1, 1] * yy + h_inv[1, 2]) / w_seguro

    mascara_valida = (u >= 0.0) & (u <= w_in - 1.0) & (v >= 0.0) & (v <= h_in - 1.0) & (w_proj > 0.0)

    u_clip = np.clip(u, 0.0, w_in - 1.0)
    v_clip = np.clip(v, 0.0, h_in - 1.0)

    u0 = np.floor(u_clip).astype(np.int64)
    v0 = np.floor(v_clip).astype(np.int64)
    u1 = np.minimum(u0 + 1, w_in - 1)
    v1 = np.minimum(v0 + 1, h_in - 1)

    alpha = u_clip - u0
    beta = v_clip - v0

    img_f = imagem.astype(np.float64)
    if img_f.ndim == 3:
        a = alpha[:, :, None]
        b = beta[:, :, None]
        interp = (
            (1.0 - a) * (1.0 - b) * img_f[v0, u0]
            + a * (1.0 - b) * img_f[v0, u1]
            + (1.0 - a) * b * img_f[v1, u0]
            + a * b * img_f[v1, u1]
        )
        interp[~mascara_valida] = 0.0
    else:
        interp = (
            (1.0 - alpha) * (1.0 - beta) * img_f[v0, u0]
            + alpha * (1.0 - beta) * img_f[v0, u1]
            + (1.0 - alpha) * beta * img_f[v1, u0]
            + alpha * beta * img_f[v1, u1]
        )
        interp[~mascara_valida] = 0.0

    if imagem.dtype == np.uint8:
        saida = np.clip(np.round(interp), 0, 255).astype(np.uint8)
    else:
        saida = interp.astype(imagem.dtype)

    return saida, mascara_valida


def calcula_recorte_comum(mascaras_validas: list[np.ndarray]) -> tuple[int, int, int, int]:
    """Encontra o maior retângulo (x0, y0, x1, y1) totalmente contido na interseção das máscaras."""
    intersecao = np.logical_and.reduce(mascaras_validas)
    h, w = intersecao.shape

    # Algoritmo clássico de maior retângulo de 1s em matriz binária (histograma por linha)
    alturas = np.zeros(w, dtype=np.int64)
    melhor_area = 0
    melhor_caixa = (0, 0, w, h)

    for y in range(h):
        alturas = np.where(intersecao[y], alturas + 1, 0)
        pilha: list[tuple[int, int]] = []
        for x in range(w + 1):
            alt_atual = int(alturas[x]) if x < w else 0
            inicio = x
            while pilha and pilha[-1][1] > alt_atual:
                idx, alt = pilha.pop()
                area = alt * (x - idx)
                if area > melhor_area:
                    melhor_area = area
                    melhor_caixa = (idx, y - alt + 1, x, y + 1)
                inicio = idx
            pilha.append((inicio, alt_atual))

    return melhor_caixa


def compoe_mosaico(
    imagens: list[np.ndarray],
    homografias: list[np.ndarray],
    max_lado: int = 4000,
) -> np.ndarray:
    """Junta uma lista de imagens alinhadas em um canvas expandido (mosaico)."""
    cantos_todos = []
    for img, H in zip(imagens, homografias):
        h, w = img.shape[:2]
        cantos = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)
        cantos_todos.append(aplica_transformacao(cantos, H))

    todos = np.vstack(cantos_todos)
    x_min = int(np.floor(np.min(todos[:, 0])))
    y_min = int(np.floor(np.min(todos[:, 1])))
    x_max = int(np.ceil(np.max(todos[:, 0])))
    y_max = int(np.ceil(np.max(todos[:, 1])))

    largura = x_max - x_min + 1
    altura = y_max - y_min + 1

    # Protege contra explosão de canvas em homografias muito distorcidas
    escala_canvas = 1.0
    if max(largura, altura) > max_lado:
        escala_canvas = max_lado / float(max(largura, altura))
        largura = int(round(largura * escala_canvas))
        altura = int(round(altura * escala_canvas))

    t_offset = np.array(
        [
            [escala_canvas, 0.0, -x_min * escala_canvas],
            [0.0, escala_canvas, -y_min * escala_canvas],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    acumulador = np.zeros((altura, largura, 3), dtype=np.float64)
    contagem = np.zeros((altura, largura, 1), dtype=np.float64)

    for img, H in zip(imagens, homografias):
        reproj, valida = reprojeta_imagem(img, t_offset @ H, (altura, largura))
        acumulador[valida] += reproj[valida].astype(np.float64)
        contagem[valida] += 1.0

    contagem_segura = np.where(contagem > 0, contagem, 1.0)
    mosaico = acumulador / contagem_segura
    return np.clip(np.round(mosaico), 0, 255).astype(np.uint8)
