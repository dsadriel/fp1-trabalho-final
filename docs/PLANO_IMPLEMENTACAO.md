# Plano de Implementação (Versão Enxuta)

Arquitetura simplificada com **3 arquivos em Python + NumPy** (e Pillow apenas para abrir/salvar imagens), pensada para ser fácil de ler, apresentar ao vivo e incluir na íntegra no relatório impresso.

---

## 1. Estrutura de Arquivos

```text
fp1-trabalho-final/
├── README.md
├── ENUNCIADO.pdf
├── src/
│   ├── pipeline.py    # Algoritmo completo do zero (Harris, ZNCC, Kabsch, DLT, RANSAC, Warping, Mosaico)
│   └── avaliacao.py   # Métricas (inliers, RMSE/mediana, MAE, ZNCC global) e salvamento de figuras/GIF
└── main.py            # Entrada simples: par, sequencia ou sintetico
```

---

## 2. O que entra em cada arquivo

### `src/pipeline.py` (núcleo do algoritmo — 100% NumPy)
- **Auxiliares:** `carrega_imagem`, `salva_imagem`, `rgb_para_cinza`, `redimensiona_bilinear`.
- **Etapa 1 — Características:** `filtro_gaussiano`, `gradientes_sobel`, `detecta_cantos_harris` (com NMS).
- **Etapa 2 — Casamento:** `extrai_descritores` (patches normalizados) e `pareia_cantos_zncc` (ZNCC + verificação cruzada).
- **Etapa 3 — Registro:** `ajusta_rigida_kabsch` (SVD), `ajusta_homografia_dlt` (DLT normalizado) e `estima_ransac` (para ambos os modelos).
- **Etapa 4 — Reamostragem:** `reprojeta_imagem` (mapeamento inverso + interpolação bilinear + máscara válida) e `compoe_mosaico` (junta as duas imagens num *canvas* expandido).
- **Função principal:** `alinha_imagens(img_ref, img_alvo, modelo="homografia")`.

### `src/avaliacao.py` (métricas e saídas visuais)
- **Métricas:** `metricas_pontos` (*inliers*, RMSE, mediana), `diferenca_media_compensada` (MAE) e `zncc_global`.
- **Visualizações:** `salva_figuras_par` (correspondências, sobreposição 50/50, diferença e mosaico) e `salva_timelapse` (GIF Original vs. Alinhada).

### `main.py` (3 modos diretos, sem excesso de flags)
- `python3 main.py par <img_ref> <img_alvo>` — compara **Rígida vs. Homografia**, imprime métricas e salva figuras + mosaico.
- `python3 main.py sequencia <pasta>` — alinha todas as imagens da pasta usando a primeira como referência, salva as imagens alinhadas e gera o GIF *timelapse*.
- `python3 main.py sintetico <imagem>` — aplica uma transformação conhecida, roda o pipeline e imprime o erro exato contra o gabarito.
