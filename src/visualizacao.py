"""Geração de figuras comparativas (modo mosaico/par) e GIF timelapse (modo sequência)."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from src.entrada_saida import salva_imagem
from src.metricas import diferenca_media_compensada
from src.transformacao import reprojeta_imagem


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
    h1, w1 = img_ref.shape[:2]
    h2, w2 = img_alvo.shape[:2]
    escala1 = largura_painel / float(w1)
    escala2 = largura_painel / float(w2)
    nova_h1 = max(1, int(round(h1 * escala1)))
    nova_h2 = max(1, int(round(h2 * escala2)))
    altura_canvas = max(nova_h1, nova_h2)

    p1 = Image.fromarray(img_ref).resize((largura_painel, nova_h1), Image.Resampling.BILINEAR)
    p2 = Image.fromarray(img_alvo).resize((largura_painel, nova_h2), Image.Resampling.BILINEAR)

    canvas = Image.new("RGB", (largura_painel * 2, altura_canvas))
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
        x1, y1 = float(q_ref[i, 0] * escala1), float(q_ref[i, 1] * escala1)
        x2, y2 = float(q_alvo[i, 0] * escala2 + largura_painel), float(q_alvo[i, 1] * escala2)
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
    img_alvo_orig, valida_orig = reprojeta_imagem(img_alvo, np.eye(3, dtype=np.float64), img_ref.shape[:2])
    mistura_orig = (0.5 * img_ref.astype(np.float32) + 0.5 * img_alvo_orig.astype(np.float32)).astype(np.uint8)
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
    dif_orig, mae_orig = diferenca_media_compensada(img_ref, img_alvo_orig, valida_orig)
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
    caminho_saida: str | Path,
    caixa_recorte: tuple[int, int, int, int] | None = None,
    largura_painel: int = 960,
    fps: int = 6,
) -> Path:
    """Gera vídeo MP4 (H.264 alta qualidade via ffmpeg) comparando Original vs. Alinhada.

    Se ffmpeg não estiver disponível no sistema, salva como GIF animado.
    """
    caminho_saida = Path(caminho_saida)
    caminho_saida.parent.mkdir(parents=True, exist_ok=True)
    total = len(caminhos_originais)
    if total == 0:
        return caminho_saida

    # Calcula altura par (exigência do codec H.264 yuv420p)
    with Image.open(caminhos_alinhados[0]) as amostra:
        w, h = amostra.size
    nova_h = max(2, int(round(largura_painel * h / w)))
    nova_h -= nova_h % 2
    largura_total = largura_painel * 2

    def _gera_quadro(idx: int, p_orig: Path, p_ali: Path) -> Image.Image:
        im_orig = Image.open(p_orig).convert("RGB")
        im_ali = Image.open(p_ali).convert("RGB")
        if caixa_recorte is not None:
            x0, y0, x1, y1 = caixa_recorte
            im_orig = im_orig.crop((x0, y0, x1, y1))

        im_orig = im_orig.resize((largura_painel, nova_h), Image.Resampling.BILINEAR)
        im_ali = im_ali.resize((largura_painel, nova_h), Image.Resampling.BILINEAR)

        canvas = Image.new("RGB", (largura_total, nova_h))
        canvas.paste(im_orig, (0, 0))
        canvas.paste(im_ali, (largura_painel, 0))

        draw = ImageDraw.Draw(canvas)
        draw.rectangle([(10, 10), (205, 36)], fill=(15, 23, 42))
        draw.text((18, 17), f"Original ({idx:02d}/{total:02d})", fill=(255, 255, 255))
        draw.rectangle([(largura_painel + 10, 10), (largura_painel + 215, 36)], fill=(15, 23, 42))
        draw.text((largura_painel + 18, 17), f"Alinhada ({idx:02d}/{total:02d})", fill=(134, 239, 172))
        return canvas

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is not None and caminho_saida.suffix.lower() == ".mp4":
        cmd = [
            ffmpeg,
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{largura_total}x{nova_h}",
            "-r", str(fps),
            "-i", "-",
            "-c:v", "libx264",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(caminho_saida),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        assert proc.stdin is not None
        for idx, (p_orig, p_ali) in enumerate(zip(caminhos_originais, caminhos_alinhados), start=1):
            quadro = _gera_quadro(idx, p_orig, p_ali)
            proc.stdin.write(quadro.tobytes())
        proc.stdin.close()
        proc.wait()
        if proc.returncode == 0:
            return caminho_saida

    # Fallback para GIF caso ffmpeg não esteja instalado
    caminho_gif = caminho_saida.with_suffix(".gif")
    quadros = [
        _gera_quadro(idx, p_orig, p_ali).convert("P", palette=Image.Palette.ADAPTIVE, colors=256)
        for idx, (p_orig, p_ali) in enumerate(zip(caminhos_originais, caminhos_alinhados), start=1)
    ]
    quadros[0].save(
        caminho_gif,
        save_all=True,
        append_images=quadros[1:],
        duration=int(round(1000 / fps)),
        loop=0,
    )
    return caminho_gif
