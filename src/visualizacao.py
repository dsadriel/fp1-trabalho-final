"""Geração de figuras comparativas (modo mosaico/par) e GIF timelapse (modo sequência)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.entrada_saida import salva_imagem
from src.metricas import diferenca_media_compensada


def _mapa_calor(cinza: np.ndarray, vmax: float = 80.0) -> np.ndarray:
    """Converte mapa de diferença (0..vmax) para paleta térmica RGB (preto -> roxo -> laranja -> amarelo)."""
    t = np.clip(cinza.astype(np.float64) / vmax, 0.0, 1.0)
    pontos = np.array([0.0, 0.33, 0.66, 1.0])
    cores = np.array(
        [
            [10, 8, 24],
            [130, 30, 110],
            [235, 115, 35],
            [252, 245, 165],
        ],
        dtype=np.float64,
    )
    r = np.interp(t, pontos, cores[:, 0])
    g = np.interp(t, pontos, cores[:, 1])
    b = np.interp(t, pontos, cores[:, 2])
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def _rotula_painel(imagem: np.ndarray, titulo: str, largura_alvo: int = 640) -> Image.Image:
    """Redimensiona um painel e adiciona barra de título no canto superior esquerdo."""
    h, w = imagem.shape[:2]
    nova_h = max(1, int(round(largura_alvo * h / w)))
    pil = Image.fromarray(imagem, mode="RGB").resize((largura_alvo, nova_h), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(pil)
    largura_caixa = min(largura_alvo - 16, max(180, len(titulo) * 7 + 20))
    draw.rectangle([(8, 8), (8 + largura_caixa, 32)], fill=(15, 23, 42))
    draw.text((16, 14), titulo, fill=(255, 255, 255))
    return pil


def _desenha_correspondencias(
    img_ref: np.ndarray,
    img_alvo: np.ndarray,
    q_ref: np.ndarray,
    q_alvo: np.ndarray,
    inliers: np.ndarray,
    largura_painel: int = 640,
    max_linhas: int = 80,
) -> np.ndarray:
    """Desenha pares casados lado a lado (inliers em verde, outliers em vermelho)."""
    h, w = img_ref.shape[:2]
    escala = largura_painel / float(w)
    nova_h = max(1, int(round(h * escala)))

    p1 = Image.fromarray(img_ref).resize((largura_painel, nova_h), Image.Resampling.BILINEAR)
    p2 = Image.fromarray(img_alvo).resize((largura_painel, nova_h), Image.Resampling.BILINEAR)

    canvas = Image.new("RGB", (largura_painel * 2, nova_h))
    canvas.paste(p1, (0, 0))
    canvas.paste(p2, (largura_painel, 0))
    draw = ImageDraw.Draw(canvas)

    idx_inl = np.where(inliers)[0]
    idx_out = np.where(~inliers)[0]
    if len(idx_inl) > max_linhas:
        idx_inl = idx_inl[np.linspace(0, len(idx_inl) - 1, max_linhas, dtype=int)]
    if len(idx_out) > max_linhas // 3 and len(idx_out) > 0:
        idx_out = idx_out[np.linspace(0, len(idx_out) - 1, max_linhas // 3, dtype=int)]

    for i in list(idx_out) + list(idx_inl):
        x1, y1 = float(q_ref[i, 0] * escala), float(q_ref[i, 1] * escala)
        x2, y2 = float(q_alvo[i, 0] * escala + largura_painel), float(q_alvo[i, 1] * escala)
        cor = (34, 197, 94) if inliers[i] else (239, 68, 68)
        draw.line([(x1, y1), (x2, y2)], fill=cor, width=1)
        draw.ellipse([(x1 - 3, y1 - 3), (x1 + 3, y1 + 3)], outline=cor, width=2)
        draw.ellipse([(x2 - 3, y2 - 3), (x2 + 3, y2 + 3)], outline=cor, width=2)

    draw.rectangle([(8, 8), (340, 32)], fill=(15, 23, 42))
    draw.text(
        (14, 14),
        f"Correspondencias: {int(np.sum(inliers))} inliers (verde) / {len(inliers)} pares",
        fill=(255, 255, 255),
    )
    return np.asarray(canvas, dtype=np.uint8)


def salva_figuras_par(
    img_ref: np.ndarray,
    img_alvo: np.ndarray,
    res_rigida: dict,
    res_homografia: dict,
    pasta_saida: str | Path,
) -> None:
    """Salva figuras comparativas (correspondências, sobreposição 50/50 e mapa de diferença)."""
    pasta = Path(pasta_saida)
    pasta.mkdir(parents=True, exist_ok=True)

    # 1. Correspondências (da homografia)
    fig_corr = _desenha_correspondencias(
        img_ref,
        img_alvo,
        res_homografia["q_ref"],
        res_homografia["q_alvo"],
        res_homografia["inliers"],
    )
    salva_imagem(fig_corr, pasta / "correspondencias.png")

    # 2. Sobreposição 50/50: Original vs Rígida vs Homografia
    mistura_orig = (0.5 * img_ref.astype(np.float32) + 0.5 * img_alvo.astype(np.float32)).astype(np.uint8)
    mistura_rig = (0.5 * img_ref.astype(np.float32) + 0.5 * res_rigida["alinhada"].astype(np.float32)).astype(np.uint8)
    mistura_hom = (0.5 * img_ref.astype(np.float32) + 0.5 * res_homografia["alinhada"].astype(np.float32)).astype(np.uint8)

    paineis_sobrep = [
        _rotula_painel(mistura_orig, "Antes (Original)"),
        _rotula_painel(mistura_rig, "Rigida (Kabsch)"),
        _rotula_painel(mistura_hom, "Homografia (DLT)"),
    ]
    w_p, h_p = paineis_sobrep[0].size
    canvas_sobrep = Image.new("RGB", (w_p * 3, h_p))
    for i, p in enumerate(paineis_sobrep):
        canvas_sobrep.paste(p, (i * w_p, 0))
    canvas_sobrep.save(pasta / "sobreposicao_50_50.png")

    # 3. Mapa de diferença compensada: Original vs Rígida vs Homografia
    valida_orig = np.ones(img_ref.shape[:2], dtype=bool)
    dif_orig, mae_orig = diferenca_media_compensada(img_ref, img_alvo, valida_orig)
    dif_rig, mae_rig = diferenca_media_compensada(img_ref, res_rigida["alinhada"], res_rigida["valida"])
    dif_hom, mae_hom = diferenca_media_compensada(img_ref, res_homografia["alinhada"], res_homografia["valida"])

    paineis_dif = [
        _rotula_painel(_mapa_calor(dif_orig), f"Antes (MAE {mae_orig:.1f})"),
        _rotula_painel(_mapa_calor(dif_rig), f"Rigida (MAE {mae_rig:.1f})"),
        _rotula_painel(_mapa_calor(dif_hom), f"Homografia (MAE {mae_hom:.1f})"),
    ]
    canvas_dif = Image.new("RGB", (w_p * 3, h_p))
    for i, p in enumerate(paineis_dif):
        canvas_dif.paste(p, (i * w_p, 0))
    canvas_dif.save(pasta / "mapa_diferenca.png")


def salva_timelapse(
    caminhos_originais: list[Path],
    caminhos_alinhados: list[Path],
    caminho_gif: str | Path,
    caixa_recorte: tuple[int, int, int, int] | None = None,
    largura_painel: int = 560,
    duracao_ms: int = 160,
) -> None:
    """Gera GIF timelapse comparativo lado a lado (Original vs Alinhada)."""
    quadros: list[Image.Image] = []
    total = len(caminhos_originais)

    for idx, (p_orig, p_ali) in enumerate(zip(caminhos_originais, caminhos_alinhados), start=1):
        im_orig = Image.open(p_orig).convert("RGB")
        im_ali = Image.open(p_ali).convert("RGB")

        if caixa_recorte is not None:
            x0, y0, x1, y1 = caixa_recorte
            im_orig = im_orig.crop((x0, y0, x1, y1))

        w, h = im_ali.size
        nova_h = max(1, int(round(largura_painel * h / w)))
        im_orig = im_orig.resize((largura_painel, nova_h), Image.Resampling.BILINEAR)
        im_ali = im_ali.resize((largura_painel, nova_h), Image.Resampling.BILINEAR)

        canvas = Image.new("RGB", (largura_painel * 2, nova_h))
        canvas.paste(im_orig, (0, 0))
        canvas.paste(im_ali, (largura_painel, 0))

        draw = ImageDraw.Draw(canvas)
        draw.rectangle([(8, 8), (195, 32)], fill=(15, 23, 42))
        draw.text((14, 14), f"Original ({idx:02d}/{total:02d})", fill=(255, 255, 255))
        draw.rectangle([(largura_painel + 8, 8), (largura_painel + 205, 32)], fill=(15, 23, 42))
        draw.text((largura_painel + 14, 14), f"Alinhada ({idx:02d}/{total:02d})", fill=(134, 239, 172))

        quadros.append(canvas.convert("P", palette=Image.Palette.ADAPTIVE, colors=256))

    caminho_gif = Path(caminho_gif)
    caminho_gif.parent.mkdir(parents=True, exist_ok=True)
    if quadros:
        quadros[0].save(
            caminho_gif,
            save_all=True,
            append_images=quadros[1:],
            duration=duracao_ms,
            loop=0,
        )
