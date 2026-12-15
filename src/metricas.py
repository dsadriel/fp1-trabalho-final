"""Métricas quantitativas de avaliação e validação sintética (ground truth)."""

from __future__ import annotations

from typing import Callable

import numpy as np

from src.entrada_saida import rgb_para_cinza
from src.registro import aplica_transformacao
from src.transformacao import reprojeta_imagem


def metricas_pontos(
    origem: np.ndarray,
    destino: np.ndarray,
    H: np.ndarray,
    mascara_inliers: np.ndarray,
) -> dict[str, float]:
    """Calcula métricas geométricas sobre os pares de pontos casados."""
    erros = np.linalg.norm(aplica_transformacao(origem, H) - destino, axis=1)
    erros_inl = erros[mascara_inliers]
    n_pares = len(origem)
    n_inl = int(np.sum(mascara_inliers))

    return {
        "pares": n_pares,
        "inliers": n_inl,
        "taxa_inliers": (n_inl / n_pares) if n_pares > 0 else 0.0,
        "rmse": float(np.sqrt(np.mean(erros_inl ** 2))) if n_inl > 0 else float("nan"),
        "mediana": float(np.median(erros_inl)) if n_inl > 0 else float("nan"),
    }


def diferenca_media_compensada(
    img_ref: np.ndarray,
    img_alinhada: np.ndarray,
    mascara_valida: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Calcula mapa de diferença absoluta e MAE com compensação mediana de exposição."""
    g1 = rgb_para_cinza(img_ref) * 255.0
    g2 = rgb_para_cinza(img_alinhada) * 255.0

    if not np.any(mascara_valida):
        return np.zeros(g1.shape, dtype=np.uint8), float("nan")

    # Compensa diferença global de brilho entre as capturas
    g2_comp = g2 + float(np.median((g1 - g2)[mascara_valida]))
    dif = np.abs(g1 - g2_comp)
    dif[~mascara_valida] = 0.0

    mae = float(np.mean(dif[mascara_valida]))
    return np.clip(np.round(dif), 0, 255).astype(np.uint8), mae


def zncc_global(
    img_ref: np.ndarray,
    img_alinhada: np.ndarray,
    mascara_valida: np.ndarray,
) -> float:
    """Calcula ZNCC sobre todos os pixels da região válida comum."""
    if not np.any(mascara_valida):
        return float("nan")

    v1 = rgb_para_cinza(img_ref)[mascara_valida]
    v2 = rgb_para_cinza(img_alinhada)[mascara_valida]

    v1 = v1 - np.mean(v1)
    v2 = v2 - np.mean(v2)
    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(v1, v2) / denom)


def _matriz_sintetica(
    h: int,
    w: int,
    angulo_graus: float,
    tx: float,
    ty: float,
    persp_x: float = 0.0,
    persp_y: float = 0.0,
) -> np.ndarray:
    """Monta matriz 3x3 de rotação em torno do centro + translação + perspectiva opcional."""
    cx, cy = w / 2.0, h / 2.0
    t_centro = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=np.float64)
    t_volta = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], dtype=np.float64)

    rad = np.deg2rad(angulo_graus)
    c, s = np.cos(rad), np.sin(rad)
    r = np.array([[c, -s, tx], [s, c, ty], [persp_x, persp_y, 1.0]], dtype=np.float64)
    return t_volta @ r @ t_centro


def executa_validacao_sintetica(
    imagem: np.ndarray,
    func_alinhar: Callable[[np.ndarray, np.ndarray, str], dict],
) -> list[dict]:
    """Aplica transformações conhecidas (ground truth) e mede o erro exato recuperado."""
    h, w = imagem.shape[:2]

    # Grade de pontos internos usada para medir o erro geométrico exato contra o gabarito
    xs = np.linspace(0.15 * w, 0.85 * w, 15)
    ys = np.linspace(0.15 * h, 0.85 * h, 15)
    gx, gy = np.meshgrid(xs, ys)
    pts_teste_ref = np.column_stack([gx.ravel(), gy.ravel()])

    cenarios = [
        ("rigida", _matriz_sintetica(h, w, angulo_graus=4.0, tx=28.0, ty=-18.0)),
        (
            "homografia",
            _matriz_sintetica(h, w, angulo_graus=3.5, tx=24.0, ty=-16.0, persp_x=6e-5, persp_y=-4e-5),
        ),
    ]

    resultados = []
    for modelo, h_gt in cenarios:
        # Deforma a imagem original usando H_gt (ref -> sintetica)
        img_deformada, _ = reprojeta_imagem(imagem, h_gt, (h, w))

        # O pipeline estima H_est levando (sintetica -> ref), logo H_est deve aproximar H_gt^-1
        res = func_alinhar(imagem, img_deformada, modelo)
        h_est = res["H"]

        pts_na_deformada = aplica_transformacao(pts_teste_ref, h_gt)
        pts_recuperados = aplica_transformacao(pts_na_deformada, h_est)
        erros_gt = np.linalg.norm(pts_recuperados - pts_teste_ref, axis=1)

        resultados.append(
            {
                "modelo": modelo,
                "img_deformada": img_deformada,
                "img_alinhada": res["alinhada"],
                "inliers": res["metricas"]["inliers"],
                "pares": res["metricas"]["pares"],
                "erro_gt_rmse": float(np.sqrt(np.mean(erros_gt ** 2))),
                "erro_gt_mediano": float(np.median(erros_gt)),
                "erro_gt_max": float(np.max(erros_gt)),
            }
        )

    return resultados
