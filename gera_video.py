"""Alinha todas as imagens de uma pasta com a primeira e compila um vídeo.

Uso:
    python gera_video.py video/                       # -> alinhado.mp4
    python gera_video.py video/ -o saida.mp4 --fps 10 --lado-a-lado
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from codigo import (
    aplica_na_imagem,
    carrega_imagem,
    descritores,
    encontra_cantos,
    pareia,
    ransac,
)


def alinha_par(img1, img2, tolerancia=10.0, iteracoes=2000, ref=None, min_pares=8):
    """Alinha img2 com img1. `ref` = (pts1, d1) opcional, para reaproveitar os cantos de img1."""
    if ref is None:
        ref = descritores(img1, encontra_cantos(img1))
    pts1, d1 = ref
    pts2, d2 = descritores(img2, encontra_cantos(img2))
    if len(pts1) == 0 or len(pts2) == 0:
        raise ValueError("sem cantos em uma das imagens")

    q1, q2, scores = pareia(pts1, d1, pts2, d2)
    if len(q1) < min_pares:
        raise ValueError(f"poucos pares ({len(q1)})")

    H, inliers = ransac(q2, q1, tolerancia=tolerancia, iteracoes=iteracoes)
    if inliers.sum() < min_pares:
        raise ValueError(f"poucos inliers ({inliers.sum()})")

    alinhada, valida = aplica_na_imagem(img2, H, img1.shape)
    return {"H": H, "alinhada": alinhada, "valida": valida,
            "q1": q1, "q2": q2, "inliers": inliers}

def rotula(img, texto):
    saida = img.copy()
    cv2.putText(saida, texto, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 4, cv2.LINE_AA)
    cv2.putText(saida, texto, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
    return saida


def main():
    p = argparse.ArgumentParser(description="Alinha as imagens da pasta com a primeira e gera um vídeo.")
    p.add_argument("pasta")
    p.add_argument("-o", "--saida", default="alinhado.mp4")
    p.add_argument("--fps", type=float, default=10.0)
    p.add_argument("--tolerancia", type=float, default=10.0, help="tolerância do RANSAC, em pixels")
    p.add_argument("--iteracoes", type=int, default=2000, help="iterações do RANSAC")
    p.add_argument("--lado-a-lado", action="store_true", help="original à esquerda, alinhada à direita")
    a = p.parse_args()

    caminhos = sorted(Path(a.pasta).glob("img_*.png"))
    if len(caminhos) < 2:
        sys.exit(f"Preciso de pelo menos 2 imagens img_*.png em {a.pasta}")

    ref = carrega_imagem(str(caminhos[0]))
    h, w = ref.shape[:2]
    cantos_ref = descritores(ref, encontra_cantos(ref))        # calculados uma vez só

    largura = 2 * w if a.lado_a_lado else w
    video = cv2.VideoWriter(a.saida, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (largura, h))
    if not video.isOpened():
        sys.exit(f"Não consegui criar o vídeo {a.saida}")

    def escreve(original, alinhada):
        if a.lado_a_lado:
            quadro = np.hstack([rotula(original, "Original"), rotula(alinhada, "Alinhada")])
        else:
            quadro = alinhada
        video.write(quadro)

    escreve(ref, ref)                                          # o primeiro quadro é a referência
    print(f"[1/{len(caminhos)}] {caminhos[0].name}: referência")
    escritos, falhas = 1, []

    for i, caminho in enumerate(caminhos[1:], start=2):
        img = carrega_imagem(str(caminho))
        try:
            if img.shape != ref.shape:
                raise ValueError(f"tamanho diferente da referência {img.shape[:2]}")
            r = alinha_par(ref, img, tolerancia=a.tolerancia, iteracoes=a.iteracoes, ref=cantos_ref)
        except ValueError as e:
            falhas.append(caminho.name)
            print(f"[{i}/{len(caminhos)}] {caminho.name}: IGNORADA ({e})")
            continue
        escreve(img, r["alinhada"])
        escritos += 1
        print(f"[{i}/{len(caminhos)}] {caminho.name}: {r['inliers'].sum()} inliers de {len(r['q1'])} pares")

    video.release()
    print(f"\n{escritos} quadros em {a.saida} ({len(falhas)} ignorados)")


if __name__ == "__main__":
    main()