"""Leitura/escrita de imagens (Pillow), conversão para cinza e redimensionamento bilinear."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def carrega_imagem(caminho: str | Path) -> np.ndarray:
    """Carrega uma imagem como array NumPy RGB uint8 de formato (H, W, 3)."""
    with Image.open(caminho) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def salva_imagem(imagem: np.ndarray, caminho: str | Path) -> None:
    """Salva um array NumPy RGB uint8 em disco, criando diretórios se necessário."""
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(imagem, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(caminho)


def lista_imagens(pasta: str | Path) -> list[Path]:
    """Lista todas as imagens PNG/JPG ordenadas alfabeticamente em uma pasta."""
    extensoes = {".png", ".jpg", ".jpeg", ".bmp"}
    return [
        p for p in sorted(Path(pasta).iterdir())
        if p.is_file() and p.suffix.lower() in extensoes
    ]


def rgb_para_cinza(imagem: np.ndarray) -> np.ndarray:
    """Converte RGB uint8 para escala de cinza float64 [0, 1] (luminância BT.601)."""
    f = imagem.astype(np.float64) / 255.0
    return 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]


def redimensiona_bilinear(imagem: np.ndarray, largura_alvo: int) -> tuple[np.ndarray, float]:
    """Redimensiona uma imagem 2D (escala de cinza) por interpolação bilinear em NumPy.

    Retorna:
        imagem_redimensionada: array float64 (nova_altura, largura_alvo).
        escala: razão largura_alvo / largura_original.
    """
    h, w = imagem.shape
    if w <= largura_alvo:
        return imagem.astype(np.float64, copy=True), 1.0

    escala = largura_alvo / float(w)
    nova_h = max(1, int(round(h * escala)))
    nova_w = largura_alvo

    # Coordenadas no espaço original correspondentes ao centro de cada pixel de saída
    xs = (np.arange(nova_w, dtype=np.float64) + 0.5) / escala - 0.5
    ys = (np.arange(nova_h, dtype=np.float64) + 0.5) / escala - 0.5
    xs = np.clip(xs, 0.0, w - 1.0)
    ys = np.clip(ys, 0.0, h - 1.0)

    x0 = np.floor(xs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    ax = (xs - x0)[None, :]
    ay = (ys - y0)[:, None]

    i00 = imagem[y0[:, None], x0[None, :]]
    i10 = imagem[y0[:, None], x1[None, :]]
    i01 = imagem[y1[:, None], x0[None, :]]
    i11 = imagem[y1[:, None], x1[None, :]]

    saida = (
        (1.0 - ax) * (1.0 - ay) * i00
        + ax * (1.0 - ay) * i10
        + (1.0 - ax) * ay * i01
        + ax * ay * i11
    )
    return saida, escala
