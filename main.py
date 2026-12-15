"""Ponto de entrada do pipeline de Registro de Imagens (INF01046).

Uso:
    python3 main.py mosaico <pasta>
    python3 main.py sequencia <pasta>
    python3 main.py sintetico <imagem>
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from src.caracteristicas import detecta_cantos_harris
from src.casamento import extrai_descritores, pareia_cantos_zncc
from src.entrada_saida import (
    carrega_imagem,
    lista_imagens,
    redimensiona_bilinear,
    rgb_para_cinza,
    salva_imagem,
)
from src.metricas import (
    diferenca_media_compensada,
    executa_validacao_sintetica,
    metricas_pontos,
    zncc_global,
)
from src.registro import estima_ransac
from src.transformacao import calcula_recorte_comum, compoe_mosaico, reprojeta_imagem
from src.visualizacao import salva_figuras_par, salva_timelapse


def extrai_cantos_e_descritores(
    imagem: np.ndarray,
    largura_deteccao: int = 800,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Detecta cantos de Harris e extrai descritores ZNCC em escala reduzida."""
    cinza = rgb_para_cinza(imagem)
    reduzida, escala = redimensiona_bilinear(cinza, largura_deteccao)
    cantos = detecta_cantos_harris(reduzida)
    pontos, desc = extrai_descritores(reduzida, cantos)
    return pontos / escala, desc, escala


def alinha_par(
    img_ref: np.ndarray,
    img_alvo: np.ndarray,
    modelo: str = "homografia",
    desloc_max_frac: float | None = 0.20,
    cache_ref: tuple[np.ndarray, np.ndarray, float] | None = None,
) -> dict:
    """Executa o pipeline completo de alinhamento de img_alvo para o referencial de img_ref."""
    h, w = img_ref.shape[:2]
    p_ref, d_ref, escala = cache_ref if cache_ref is not None else extrai_cantos_e_descritores(img_ref)
    p_alvo, d_alvo, _ = extrai_cantos_e_descritores(img_alvo)

    desloc_max = (desloc_max_frac * max(h, w)) if desloc_max_frac is not None else None
    q_ref, q_alvo, _ = pareia_cantos_zncc(p_ref, d_ref, p_alvo, d_alvo, desloc_max=desloc_max)

    tolerancia = 3.0 / escala
    H, inliers = estima_ransac(q_alvo, q_ref, modelo=modelo, tolerancia=tolerancia)

    alinhada, valida = reprojeta_imagem(img_alvo, H, (h, w))
    met = metricas_pontos(q_alvo, q_ref, H, inliers)
    _, mae = diferenca_media_compensada(img_ref, alinhada, valida)
    met["mae"] = mae
    met["zncc"] = zncc_global(img_ref, alinhada, valida)

    return {
        "H": H,
        "alinhada": alinhada,
        "valida": valida,
        "q_ref": q_ref,
        "q_alvo": q_alvo,
        "inliers": inliers,
        "metricas": met,
    }


def modo_mosaico(pasta: Path) -> None:
    """Alinha imagens da pasta, compara Rígida vs. Homografia e compõe o mosaico final."""
    caminhos = lista_imagens(pasta)
    if len(caminhos) < 2:
        raise SystemExit(f"Preciso de pelo menos 2 imagens em {pasta}.")

    pasta_saida = Path("output/mosaico") / pasta.name
    img_ref = carrega_imagem(caminhos[0])
    img_seg = carrega_imagem(caminhos[1])

    print(f"=== Modo Mosaico: {pasta} ({len(caminhos)} imagens) ===")
    print(f"Comparando Rigida vs. Homografia no par ({caminhos[0].name} <- {caminhos[1].name}):")

    img_seg_orig, valida_orig = reprojeta_imagem(img_seg, np.eye(3, dtype=np.float64), img_ref.shape[:2])
    _, mae_orig = diferenca_media_compensada(img_ref, img_seg_orig, valida_orig)
    zncc_orig = zncc_global(img_ref, img_seg_orig, valida_orig)
    print(f"  Original   | MAE: {mae_orig:5.2f} | ZNCC: {zncc_orig:.4f}")

    # Sem restrição rígida de deslocamento para suportar cenas com grande mudança de vista
    cache_ref = extrai_cantos_e_descritores(img_ref)
    res_rig = alinha_par(img_ref, img_seg, modelo="rigida", desloc_max_frac=None, cache_ref=cache_ref)
    res_hom = alinha_par(img_ref, img_seg, modelo="homografia", desloc_max_frac=None, cache_ref=cache_ref)

    for nome, res in [("Rigida    ", res_rig), ("Homografia", res_hom)]:
        m = res["metricas"]
        print(
            f"  {nome} | pares: {m['pares']:3d} | inliers: {m['inliers']:3d} ({100*m['taxa_inliers']:4.1f}%) "
            f"| RMSE: {m['rmse']:4.2f} px | med: {m['mediana']:4.2f} px "
            f"| MAE: {m['mae']:5.2f} | ZNCC: {m['zncc']:.4f}"
        )

    salva_figuras_par(img_ref, img_seg, res_rig, res_hom, pasta_saida)

    # Compõe mosaico encadeando homografias consecutivas (img_k -> img_k-1 -> ... -> img_0)
    imagens_mosaico = [img_ref, img_seg]
    homografias_mosaico = [np.eye(3, dtype=np.float64), res_hom["H"]]
    h_acumulada = res_hom["H"]
    img_anterior = img_seg

    for caminho in caminhos[2:]:
        img_atual = carrega_imagem(caminho)
        try:
            res_k = alinha_par(img_anterior, img_atual, modelo="homografia", desloc_max_frac=None)
            m = res_k["metricas"]
            if m["inliers"] < 10 or m["zncc"] < 0.45:
                raise ValueError(f"consenso fraco ({m['inliers']} inliers, ZNCC {m['zncc']:.2f})")
            h_acumulada = h_acumulada @ res_k["H"]
            imagens_mosaico.append(img_atual)
            homografias_mosaico.append(h_acumulada)
            img_anterior = img_atual
            print(f"  + {caminho.name}: {m['inliers']} inliers (med {m['mediana']:.2f} px)")
        except ValueError as err:
            print(f"  ! {caminho.name} ignorada no mosaico ({err})")

    mosaico = compoe_mosaico(imagens_mosaico, homografias_mosaico)
    salva_imagem(mosaico, pasta_saida / "mosaico.png")
    print(f"Saidas salvas em {pasta_saida}/")


def modo_sequencia(pasta: Path) -> None:
    """Alinha todas as imagens da pasta à primeira imagem e gera timelapse comparativo."""
    caminhos = lista_imagens(pasta)
    if len(caminhos) < 2:
        raise SystemExit(f"Preciso de pelo menos 2 imagens em {pasta}.")

    pasta_saida = Path("output/sequencia") / pasta.name
    pasta_alinhadas = pasta_saida / "alinhadas"

    img_ref = carrega_imagem(caminhos[0])
    cache_ref = extrai_cantos_e_descritores(img_ref)

    print(f"=== Modo Sequencia: {pasta} ({len(caminhos)} imagens, ref={caminhos[0].name}) ===")

    alinhadas_ok: list[tuple[Path, np.ndarray, np.ndarray]] = [
        (caminhos[0], img_ref, np.ones(img_ref.shape[:2], dtype=bool))
    ]
    falhas = 0

    for idx, caminho in enumerate(caminhos[1:], start=2):
        img_alvo = carrega_imagem(caminho)
        try:
            res = alinha_par(img_ref, img_alvo, modelo="homografia", desloc_max_frac=0.20, cache_ref=cache_ref)
            m = res["metricas"]
            frac_valida = float(np.mean(res["valida"]))
            if m["inliers"] < 8 or frac_valida < 0.70:
                raise ValueError(f"alinhamento instavel ({m['inliers']} inliers, area {100*frac_valida:.0f}%)")
            alinhadas_ok.append((caminho, res["alinhada"], res["valida"]))
            print(
                f"  [{idx:02d}/{len(caminhos):02d}] {caminho.name} | "
                f"inliers: {m['inliers']:3d}/{m['pares']:3d} | med: {m['mediana']:4.2f} px | ZNCC: {m['zncc']:.4f}"
            )
        except ValueError as err:
            falhas += 1
            print(f"  [{idx:02d}/{len(caminhos):02d}] {caminho.name} | FALHA: {err}")

    # Recorte comum sem bordas pretas
    x0, y0, x1, y1 = calcula_recorte_comum([m for _, _, m in alinhadas_ok])
    print(f"Recorte comum valido: ({x0}, {y0}) -> ({x1}, {y1}) [{x1 - x0}x{y1 - y0}]")

    caminhos_orig_ok = []
    caminhos_ali_ok = []
    for caminho, img_ali, _ in alinhadas_ok:
        destino = pasta_alinhadas / caminho.name
        salva_imagem(img_ali[y0:y1, x0:x1], destino)
        caminhos_orig_ok.append(caminho)
        caminhos_ali_ok.append(destino)

    salva_timelapse(
        caminhos_orig_ok,
        caminhos_ali_ok,
        pasta_saida / "timelapse.mp4",
        caixa_recorte=(x0, y0, x1, y1),
    )
    print(f"Concluido: {len(alinhadas_ok)}/{len(caminhos)} alinhadas ({falhas} falhas).")
    print(f"Saidas salvas em {pasta_saida}/")


def modo_sintetico(caminho_imagem: Path) -> None:
    """Executa validação sintética com ground truth conhecido (Rígida e Homografia)."""
    imagem = carrega_imagem(caminho_imagem)
    pasta_saida = Path("output/sintetico")

    print(f"=== Validacao Sintetica (Ground Truth): {caminho_imagem} ===")
    resultados = executa_validacao_sintetica(
        imagem,
        lambda ref, alvo, mod: alinha_par(ref, alvo, modelo=mod, desloc_max_frac=0.25),
    )
    for r in resultados:
        print(
            f"  {r['modelo']:10s} | inliers: {r['inliers']:3d}/{r['pares']:3d} "
            f"| erro GT RMSE: {r['erro_gt_rmse']:.3f} px "
            f"| mediano: {r['erro_gt_mediano']:.3f} px | max: {r['erro_gt_max']:.3f} px"
        )
        salva_imagem(r["img_deformada"], pasta_saida / f"{r['modelo']}_deformada.png")
        salva_imagem(r["img_alinhada"], pasta_saida / f"{r['modelo']}_recuperada.png")

    print(f"Imagens de teste salvas em {pasta_saida}/")


def main() -> None:
    if len(sys.argv) != 3:
        print("Uso:")
        print("  python3 main.py mosaico <pasta>")
        print("  python3 main.py sequencia <pasta>")
        print("  python3 main.py sintetico <imagem>")
        raise SystemExit(1)

    comando = sys.argv[1].lower()
    alvo = Path(sys.argv[2])

    if comando == "mosaico":
        modo_mosaico(alvo)
    elif comando == "sequencia":
        modo_sequencia(alvo)
    elif comando == "sintetico":
        modo_sintetico(alvo)
    else:
        raise SystemExit(f"Comando desconhecido: {comando}")


if __name__ == "__main__":
    main()
