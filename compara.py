"""Compara duas imagens mostrando o máximo possível, mesmo quando não dá para montar a homografia.

Cada etapa é independente: se uma falha, as figuras das etapas anteriores continuam sendo geradas.
  1. cantos detectados   (sempre, se a leitura das imagens funcionar)
  2. pareamento          (se houver pelo menos 1 par; colorido pelo ZNCC se não houver H)
  3. cantos antes/depois (antes sempre que houver pares; depois só se houver H)
  4. imagem transformada + sobreposição 50/50 (só se houver H)
  5. mapa de erro        (antes só com imagens do mesmo tamanho; depois só se houver H)

Uso:
    python compara_imagens.py img1.png img2.png
    python compara_imagens.py img1.png img2.png --salvar saida/      # salva as figuras em vez de abrir
"""
import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from codigo import (ajusta_homografia, aplica_homografia, aplica_na_imagem, carrega_imagem, descritores,
                         encontra_cantos, pareia, ransac)

MIN_PARES = 4        # mínimo matemático para uma homografia (8 incógnitas, 2 equações por par)
MIN_INLIERS = 4
POUCOS_INLIERS = 15  # abaixo disso, avisa que o resultado é frágil (com 4 a H é exata e nada a valida)


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def lado_a_lado(img1, img2):
    """Junta as imagens horizontalmente, completando com preto se as alturas forem diferentes."""
    h = max(img1.shape[0], img2.shape[0])
    def pad(im):
        return cv2.copyMakeBorder(im, 0, h - im.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return np.hstack([pad(img1), pad(img2)])


# ---------------------------------------------------------------- figuras
def figura_cantos_detectados(img1, img2, pts1, pts2):
    fig, eixos = plt.subplots(1, 2, figsize=(14, 8))
    for ax, im, p, nome, cor in zip(eixos, [img1, img2], [pts1, pts2], ["imagem 1", "imagem 2"], ["blue", "red"]):
        ax.imshow(rgb(im))
        if len(p):
            ax.scatter(*p.T, s=10, c=cor)
        ax.set_title(f"Cantos detectados na {nome}: {len(p)}")
        ax.axis("off")
    fig.tight_layout()
    return fig


def figura_pareamento(img1, img2, q1, q2, scores, inliers):
    """Se `inliers` for None (sem H), as linhas são coloridas pelo ZNCC."""
    w = img1.shape[1]
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.imshow(rgb(lado_a_lado(img1, img2)))
    if inliers is not None:
        for ok, cor, z in [(False, "red", 1), (True, "lime", 2)]:                # outliers por baixo
            for (x1, y1), (x2, y2) in zip(q1[inliers == ok], q2[inliers == ok]):
                ax.plot([x1, x2 + w], [y1, y2], color=cor, lw=0.8, zorder=z)
        titulo = f"Cantos pareados: {inliers.sum()} inliers (verde) e {(~inliers).sum()} outliers (vermelho)"
    else:
        cmap = plt.get_cmap("viridis")
        norm = plt.Normalize(scores.min(), scores.max()) if scores.max() > scores.min() else plt.Normalize(0, 1)
        for (x1, y1), (x2, y2), s in zip(q1, q2, scores):
            ax.plot([x1, x2 + w], [y1, y2], color=cmap(norm(s)), lw=0.9, zorder=2)
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.6, label="ZNCC do par")
        titulo = f"Cantos pareados: {len(q1)} pares (sem homografia, colorido pelo ZNCC)"
    ax.scatter(*q1.T, s=12, c="blue", zorder=3)
    ax.scatter(q2[:, 0] + w, q2[:, 1], s=12, c="red", zorder=3)
    ax.set_title(titulo)
    ax.axis("off")
    fig.tight_layout()
    return fig


def figura_cantos(q1, q2, H, inliers, shape):
    com_H = H is not None
    fig, eixos = plt.subplots(1, 2 if com_H else 1, figsize=(12 if com_H else 6, 9), squeeze=False)
    paineis = [(q2, "antes da transformação")]
    if com_H:
        paineis.append((aplica_homografia(q2, H), "depois da transformação"))
    for ax, (p2, titulo) in zip(eixos[0], paineis):
        ax.scatter(*q1.T, s=25, c="blue", label="imagem 1")
        ax.scatter(*p2.T, s=8, c="red", label="imagem 2")
        if inliers is not None:
            ax.scatter(*q1[~inliers].T, s=140, facecolors="none", edgecolors="black", linewidths=2, label="outliers")
            erro = np.median(np.linalg.norm(p2[inliers] - q1[inliers], axis=1))
            ax.set_title(f"Cantos {titulo}\n(erro mediano dos inliers: {erro:.1f} px)")
        else:
            ax.set_title(f"Cantos {titulo}")
        ax.set_xlim(0, shape[1]); ax.set_ylim(shape[0], 0)
        ax.set_aspect("equal")
        ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def figura_alinhada(img1, alinhada):
    mistura = cv2.addWeighted(img1, 0.5, alinhada, 0.5, 0)
    fig, eixos = plt.subplots(1, 2, figsize=(12, 9))
    for ax, im, titulo in zip(eixos, [alinhada, mistura], ["Imagem 2 transformada", "Sobreposição 50/50"]):
        ax.imshow(rgb(im)); ax.set_title(titulo); ax.axis("off")
    fig.tight_layout()
    return fig


def mapa_erro(img1, img2, valida):
    """Diferença absoluta em cinza, compensando a diferença média de brilho entre as imagens."""
    if not valida.any():                       # H ruim: a imagem 2 caiu toda fora do quadro
        return np.zeros(img1.shape[:2], np.float32), None
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g2 = g2 + np.median((g1 - g2)[valida])
    dif = np.abs(g1 - g2)
    dif[~valida] = 0
    return dif, float(dif[valida].mean())


def figura_erro(img1, img2, alinhada, valida, vmax=60):
    """Mostra só os painéis possíveis: 'antes' exige imagens do mesmo tamanho, 'depois' exige alinhada."""
    paineis = []
    if img1.shape == img2.shape:
        dif, mae = mapa_erro(img1, img2, np.ones(img1.shape[:2], dtype=bool))
        paineis.append((dif, f"Erro antes (média {mae:.1f})"))
    if alinhada is not None:
        dif, mae = mapa_erro(img1, alinhada, valida)
        paineis.append((dif, f"Erro depois (média {mae:.1f})" if mae is not None
                        else "Erro depois: a imagem transformada ficou fora do quadro"))
    if not paineis:
        return None
    fig, eixos = plt.subplots(1, len(paineis), figsize=(6 * len(paineis), 9), squeeze=False)
    for ax, (dif, titulo) in zip(eixos[0], paineis):
        ax.imshow(dif, cmap="inferno", vmin=0, vmax=vmax)
        ax.set_title(titulo); ax.axis("off")
    return fig


# ---------------------------------------------------------------- pipeline tolerante a falhas
def ransac_sem_refinamento(origem, destino, tolerancia, iteracoes, semente=0):
    """Plano B: RANSAC puro, devolve a H do melhor sorteio de 4 pares (sem refazer o ajuste com os inliers)."""
    rng = np.random.default_rng(semente)
    melhor_H, melhor_inl = None, np.zeros(len(origem), dtype=bool)
    for _ in range(iteracoes):
        idx = rng.choice(len(origem), 4, replace=False)
        try:
            H = ajusta_homografia(origem[idx], destino[idx])
        except Exception:
            continue
        if not np.all(np.isfinite(H)):
            continue
        with np.errstate(all="ignore"):
            erro = np.linalg.norm(aplica_homografia(origem, H) - destino, axis=1)
        inl = erro < tolerancia
        if inl.sum() > melhor_inl.sum():
            melhor_H, melhor_inl = H, inl
    return melhor_H, melhor_inl


def tenta_homografia(q1, q2, tolerancia, iteracoes):
    """Devolve (H, inliers, aviso). H só é None se for matematicamente impossível (menos de 4 pares
    ou todos os sorteios degenerados). Se o RANSAC normal falhar, usa o plano B e `aviso` explica."""
    if len(q1) < MIN_PARES:
        return None, None, f"só {len(q1)} par(es); preciso de pelo menos {MIN_PARES}"
    try:
        H, inliers = ransac(q2, q1, tolerancia=tolerancia, iteracoes=iteracoes)
        if np.all(np.isfinite(H)) and inliers.sum() >= MIN_INLIERS:
            return H, inliers, None
        motivo = f"o refinamento ficou com {inliers.sum()} inlier(s)"
    except Exception as e:                                   # lstsq sem solução, amostras degeneradas etc.
        motivo = f"o RANSAC falhou ({type(e).__name__})"

    H, inliers = ransac_sem_refinamento(q2, q1, tolerancia, iteracoes)
    if H is None:
        return None, None, f"{motivo}, e todos os sorteios de 4 pares foram degenerados"
    return H, inliers, f"{motivo}; usei a melhor H de 4 pares sorteados ({inliers.sum()} inliers)"


def main():
    p = argparse.ArgumentParser(description="Compara duas imagens, mostrando o máximo possível.")
    p.add_argument("imagem1")
    p.add_argument("imagem2")
    p.add_argument("--tolerancia", type=float, default=10.0, help="tolerância do RANSAC, em pixels")
    p.add_argument("--iteracoes", type=int, default=2000, help="iterações do RANSAC")
    p.add_argument("--salvar", metavar="PASTA", help="salva as figuras nesta pasta em vez de abrir janelas")
    a = p.parse_args()

    img1, img2 = carrega_imagem(a.imagem1), carrega_imagem(a.imagem2)
    if img1.shape != img2.shape:
        print(f"AVISO: tamanhos diferentes {img1.shape[:2]} e {img2.shape[:2]}; "
              "o mapa de erro 'antes' será omitido.")

    figuras = {}

    # 1) cantos
    pts1, d1 = descritores(img1, encontra_cantos(img1))
    pts2, d2 = descritores(img2, encontra_cantos(img2))
    print(f"cantos: {len(pts1)} na imagem 1, {len(pts2)} na imagem 2")
    figuras["1_cantos_detectados"] = figura_cantos_detectados(img1, img2, pts1, pts2)

    # 2) pareamento
    q1 = q2 = scores = None
    if len(pts1) and len(pts2):
        q1, q2, scores = pareia(pts1, d1, pts2, d2)
    n_pares = 0 if q1 is None else len(q1)
    print(f"pareamento: {n_pares} pares")

    H = inliers = alinhada = valida = None
    if n_pares == 0:
        print("-> sem pares: nada mais a mostrar além dos cantos. "
              "Tente baixar o limiar de cantos ou o zncc_min.")
    else:
        # 3) homografia
        H, inliers, aviso = tenta_homografia(q1, q2, a.tolerancia, a.iteracoes)
        if H is None:
            print(f"-> sem homografia: {aviso}. Mostrando só os pares.")
        else:
            if aviso:
                print(f"   AVISO: {aviso}.")
            erro = np.linalg.norm(aplica_homografia(q2, H) - q1, axis=1)[inliers]
            print(f"homografia: {inliers.sum()} inliers de {n_pares} | erro dos inliers: "
                  f"mediana {np.median(erro):.2f} px, máx {erro.max():.2f} px")
            if inliers.sum() < POUCOS_INLIERS:
                print("   AVISO: poucos inliers, a homografia pode ser pouco confiável.")
            alinhada, valida = aplica_na_imagem(img2, H, img1.shape)
            if not valida.any():
                print("   AVISO: a imagem transformada ficou inteira fora do quadro (H ruim).")

        figuras["2_pareamento"] = figura_pareamento(img1, img2, q1, q2, scores, inliers)
        figuras["3_cantos_antes_depois"] = figura_cantos(q1, q2, H, inliers, img1.shape)
        if alinhada is not None:
            figuras["4_imagem_transformada"] = figura_alinhada(img1, alinhada)

    # 5) erro (com ou sem alinhamento)
    fig_erro = figura_erro(img1, img2, alinhada, valida)
    if fig_erro is not None:
        figuras["5_erro"] = fig_erro

    if a.salvar:
        pasta = Path(a.salvar); pasta.mkdir(parents=True, exist_ok=True)
        for nome, fig in figuras.items():
            fig.savefig(pasta / f"{nome}.png", dpi=100)
        print(f"{len(figuras)} figuras salvas em {pasta}/")
    else:
        plt.show()


if __name__ == "__main__":
    main()