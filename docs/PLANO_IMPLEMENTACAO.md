# Plano de Implementação — Pipeline de Registro de Imagens

Este documento detalha a arquitetura de código, os módulos e a ordem de implementação do pipeline especificado no [README.md](../README.md).

---

## 1. Estrutura de Diretórios Planejada

```text
fp1-trabalho-final/
├── README.md
├── ENUNCIADO.pdf
├── docs/
│   └── PLANO_IMPLEMENTACAO.md
├── src/
│   ├── __init__.py
│   ├── io_utils.py        # Leitura/escrita (PIL), RGB->cinza BT.601, resize bilinear
│   ├── features.py        # Convolução separável, Gaussiana, Sobel, Harris, NMS 2D
│   ├── matching.py        # Patches normalizados, ZNCC, raio máximo, cross-check, teste de razão
│   ├── registration.py    # Rígida (Kabsch/Procrustes), Homografia (DLT Normalizado), RANSAC
│   ├── warping.py         # Mapeamento inverso (H^-1), interpolação bilinear, máscara válida e recorte
│   ├── metrics.py         # Inliers, RMSE, mediana, MAE compensado, ZNCC global, validação sintética
│   └── visualization.py   # Figuras de diagnóstico (modo par) e timelapse GIF (modo sequência)
└── main.py                # CLI com modos: pair, sequence e synthetic
```

**Restrição de dependências:** toda a lógica de processamento de imagens, álgebra linear e *warping* será implementada em **Python 3 + NumPy**. O **Pillow (`PIL`)** será usado exclusivamente para leitura/escrita de arquivos PNG/GIF e desenho de anotações/figuras.

---

## 2. Fases de Implementação

### Fase 1 — Entrada/Saída e Detecção de Características (`io_utils.py`, `features.py`)
- **`io_utils.py`**
  - `load_image_rgb(path)` e `save_image_rgb(image, path)`.
  - `rgb_to_grayscale(image)`: luminância BT.601 ($Y = 0.299R + 0.587G + 0.114B$).
  - `resize_bilinear(image, target_width)`: redimensionamento bilinear em NumPy para acelerar a detecção/casamento (ex.: largura configurável `960 px`, escalando coordenadas de volta à resolução original).
- **`features.py`**
  - `convolve_1d_horizontal` e `convolve_1d_vertical` (convolução separável em NumPy puro).
  - `gaussian_blur(image, sigma)` e `sobel_gradients(image)`.
  - `maximum_filter_2d(image, radius)` (filtro de máximo separável para supressão não-máxima).
  - `detect_harris_corners(gray, ...)`: tensor de estrutura $M$, resposta $R = \det(M) - k \cdot (\mathrm{tr}(M))^2$, NMS e seleção dos cantos mais salientes na imagem inteira.

### Fase 2 — Casamento de Pontos (`matching.py`)
- `extract_normalized_patches(gray, points, patch_radius)`: extrai janelas `(2r+1) × (2r+1)` com média zero e norma unitária.
- `match_corners_zncc(...)`:
  - Matriz completa de ZNCC via produto matricial (`patches_ref @ patches_mov.T`).
  - Restrição de raio espacial (`max_desloc` proporcional às dimensões da imagem).
  - Verificação cruzada mútua (*cross-check*).
  - Teste de razão de Lowe adaptado para distância de correlação (`1 - ZNCC`) e limiar mínimo `min_zncc`.

### Fase 3 — Estimação do Modelo Geométrico (`registration.py`)
- `apply_transform(points, H)`: projeção em coordenadas homogêneas (em NumPy).
- `fit_rigid_kabsch(src, dst)`: algoritmo de Kabsch / Procrustes via SVD, garantindo $\det(R) = +1$ (3 GDL).
- `fit_homography_dlt(src, dst)`: normalização isotrópica de Hartley + DLT ($A\mathbf{h} = \mathbf{0}$ via SVD) + desnormalização (8 GDL).
- `ransac_estimate(src, dst, model, tol, iters)`:
  - Motor RANSAC unificado suportando `model="rigida"` (amostra mínima = 2) e `model="homografia"` (amostra mínima = 4).
  - Re-estimação final do modelo usando todos os *inliers* do melhor consenso.

### Fase 4 — Reamostragem e Recorte (`warping.py`)
- `warp_image(image, H, output_shape)`:
  - Mapeamento inverso vetorizado via $H^{-1}$ sobre a grade de saída.
  - Interpolação bilinear manual nos 3 canais RGB.
  - Retorno simultâneo da imagem alinhada e da **máscara booleana de pixels válidos**.
- `compute_common_crop_box(valid_masks)`: calcula o retângulo interno comum livre de bordas pretas para recorte da sequência alinhada.

### Fase 5 — Métricas, Validação Sintética e Visualizações (`metrics.py`, `visualization.py`)
- **`metrics.py`**
  - Métricas geométricas: contagem e taxa de *inliers*, RMSE e erro mediano de reprojeção.
  - Métricas na imagem final (na máscara válida): MAE com compensação de exposição (`median((g1 - g2)[valida])`) e ZNCC global antes vs. depois.
  - `run_synthetic_validation(image, ...)`: gera uma transformação conhecida ($H_{\mathrm{gt}}$ rígida e projetiva), aplica o *warping* sintético, executa o pipeline completo e mede o erro exato em pixels contra o *ground truth*.
- **`visualization.py`**
  - Modo par: figuras de cantos/correspondências (*inliers* vs. *outliers*), sobreposição 50/50 (*Original* vs. *Rígida* vs. *Homografia*) e mapa de diferença absoluta compensada (com mapa de cores térmico).
  - Modo sequência: geração do GIF *timelapse* comparativo lado a lado (*Original* vs. *Alinhada*).

### Fase 6 — Interface CLI e Testes no Dataset (`main.py`)
- `python3 main.py pair <img_ref> <img_mov> [--out output/pair]` — executa e compara **Rígida vs. Homografia**, imprimindo métricas e salvando figuras.
- `python3 main.py sequence <data_dir> [--ref img_0000.png] [--model homografia] [--out output/sequence]` — alinha todas as imagens da pasta, salva as imagens alinhadas (recortadas) e gera o *timelapse* comparativo.
- `python3 main.py synthetic <img_path> [--out output/synthetic]` — executa a validação sintética com *ground truth* conhecido para ambos os modelos.

---

## 3. Critérios de Validação
- [ ] Zero dependência de funções prontas de registro/warping/filtros (OpenCV / `scipy.ndimage`).
- [ ] Validação sintética atingindo erro médio de reprojeção $< 1.5\text{ px}$ nos dois modelos.
- [ ] Comparativo Rígida vs. Homografia gerado com métricas e visualizações claras em pares reais de `data/janela-rafa/`.
- [ ] Execução em lote das 86 imagens de `data/janela-rafa/` concluída com *timelapse* comparativo e registro honesto de eventuais casos-limite (neblina densa / *lens flare*).
