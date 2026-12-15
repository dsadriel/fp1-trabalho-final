# Plano de Implementação — Pipeline de Registro de Imagens

Este documento detalha a arquitetura de código, os módulos (com arquivos e funções em português) e a ordem de implementação do pipeline especificado no [README.md](../README.md).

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
│   ├── entrada_saida.py     # Leitura/escrita (PIL), RGB->cinza BT.601, redimensionamento bilinear, leitura de H ground truth (XML)
│   ├── caracteristicas.py   # Convolução separável, Gaussiana, Sobel, Harris, NMS 2D
│   ├── casamento.py         # Patches normalizados, ZNCC, raio máximo opcional, verificação cruzada, teste de razão
│   ├── registro.py          # Rígida (Kabsch/Procrustes), Homografia (DLT Normalizado), RANSAC
│   ├── transformacao.py     # Mapeamento inverso (H^-1), interpolação bilinear, máscara válida, recorte comum e mosaico
│   ├── metricas.py          # Inliers, RMSE, mediana, MAE compensado, ZNCC global, validação sintética e erro vs. GT
│   └── visualizacao.py      # Figuras de diagnóstico (modo par) e timelapse GIF (modo sequência)
└── main.py                  # CLI com modos: par, sequencia e sintetico
```

**Restrição de dependências:** toda a lógica de processamento de imagens, álgebra linear e *warping* será implementada em **Python 3 + NumPy**. O **Pillow (`PIL`)** será usado exclusivamente para leitura/escrita de arquivos PNG/GIF e desenho de anotações/figuras.

---

## 2. Fases de Implementação

### Fase 1 — Entrada/Saída e Detecção de Características (`entrada_saida.py`, `caracteristicas.py`)
- **`entrada_saida.py`**
  - `carrega_imagem(caminho)` e `salva_imagem(imagem, caminho)`.
  - `rgb_para_cinza(imagem)`: luminância BT.601 ($Y = 0.299R + 0.587G + 0.114B$).
  - `redimensiona_bilinear(imagem, largura_alvo)`: redimensionamento bilinear em NumPy para acelerar a detecção/casamento (ex.: largura configurável `960 px`, escalando coordenadas de volta à resolução original).
  - `lista_imagens(pasta)`: lista ordenadamente as imagens de um diretório.
- **`caracteristicas.py`**
  - `convolucao_1d_horizontal` e `convolucao_1d_vertical` (convolução separável em NumPy puro).
  - `filtro_gaussiano(imagem, sigma)` e `gradientes_sobel(imagem)`.
  - `filtro_maximo_2d(imagem, raio)` (filtro de máximo separável para supressão não-máxima).
  - `detecta_cantos_harris(cinza, ...)`: tensor de estrutura $M$, resposta $R = \det(M) - k \cdot (\mathrm{tr}(M))^2$, NMS e seleção dos cantos mais salientes na imagem inteira.

### Fase 2 — Casamento de Pontos (`casamento.py`)
- `extrai_descritores(cinza, pontos, raio_janela)`: extrai janelas `(2r+1) × (2r+1)` com média zero e norma unitária.
- `pareia_cantos_zncc(...)`:
  - Matriz completa de ZNCC via produto matricial (`desc_ref @ desc_alvo.T`).
  - Restrição de raio espacial (`desloc_max` proporcional às dimensões da imagem).
  - Verificação cruzada mútua (*cross-check*).
  - Teste de razão de Lowe adaptado para distância de correlação (`1 - ZNCC`) e limiar mínimo `zncc_min`.

### Fase 3 — Estimação do Modelo Geométrico (`registro.py`)
- `aplica_transformacao(pontos, H)`: projeção em coordenadas homogêneas (em NumPy).
- `ajusta_rigida_kabsch(origem, destino)`: algoritmo de Kabsch / Procrustes via SVD, garantindo $\det(R) = +1$ (3 GDL).
- `ajusta_homografia_dlt(origem, destino)`: normalização isotrópica de Hartley + DLT ($A\mathbf{h} = \mathbf{0}$ via SVD) + desnormalização (8 GDL).
- `estima_ransac(origem, destino, modelo, tolerancia, iteracoes)`:
  - Motor RANSAC unificado suportando `modelo="rigida"` (amostra mínima = 2) e `modelo="homografia"` (amostra mínima = 4).
  - Re-estimação final do modelo usando todos os *inliers* do melhor consenso.

### Fase 4 — Reamostragem e Recorte (`transformacao.py`)
- `reprojeta_imagem(imagem, H, formato_saida)`:
  - Mapeamento inverso vetorizado via $H^{-1}$ sobre a grade de saída.
  - Interpolação bilinear manual nos 3 canais RGB.
  - Retorno simultâneo da imagem alinhada e da **máscara booleana de pixels válidos**.
- `calcula_recorte_comum(mascaras_validas)`: calcula o retângulo interno comum livre de bordas pretas para recorte da sequência alinhada.
- `compoe_mosaico(img_ref, img_alvo, H)`: projeta os cantos de `img_alvo` via $H$, cria um *canvas* expandido com deslocamento $T_{\mathrm{offset}}$ que engloba ambas as imagens sem cortes e funde as duas imagens na área de sobreposição (ideal para pares como `data/oxford-graf/`).

### Fase 5 — Métricas, Validação Sintética e Visualizações (`metricas.py`, `visualizacao.py`)
- **`metricas.py`**
  - `erro_reprojecao(origem, destino, H, mascara_inliers)`: contagem e taxa de *inliers*, RMSE e erro mediano em pixels.
  - `diferenca_media_compensada(img_ref, img_alinhada, mascara_valida)`: MAE com compensação de exposição (`median((g1 - g2)[valida])`).
  - `zncc_global(img_ref, img_alinhada, mascara_valida)`: ZNCC sobre todos os pixels da região válida.
  - `executa_validacao_sintetica(imagem, ...)`: gera transformações conhecidas ($H_{\mathrm{gt}}$ rígida e projetiva), aplica o *warping* sintético, executa o pipeline completo e mede o erro exato em pixels contra o *ground truth*.
- **`visualizacao.py`**
  - `desenha_cantos_e_pares(...)`: cantos de Harris e correspondências (*inliers* em verde vs. *outliers* em vermelho).
  - `gera_comparativo_par(...)`: sobreposição 50/50 e mapa de diferença absoluta compensada comparando *Original* vs. *Rígida* vs. *Homografia*.
  - `gera_timelapse_comparativo(...)`: GIF *timelapse* lado a lado (*Original* vs. *Alinhada*).

### Fase 6 — Interface CLI e Testes no Dataset (`main.py`)
- `python3 main.py par <img_ref> <img_alvo> [--saida output/par] [--desloc-max 0.15] [--gt H.xml]` — executa e compara **Rígida vs. Homografia**, gera o **mosaico combinado** (*canvas* expandido), imprime métricas (incluindo erro contra *ground truth* se `--gt` for fornecido) e salva figuras.
- `python3 main.py sequencia <pasta_dados> [--ref img_0000.png] [--modelo homografia] [--saida output/sequencia]` — alinha todas as imagens da pasta, salva as imagens alinhadas (recortadas) e gera o *timelapse* comparativo.
- `python3 main.py sintetico <caminho_imagem> [--saida output/sintetico]` — executa a validação sintética com *ground truth* conhecido para ambos os modelos.

---

## 3. Critérios de Validação
- [ ] Zero dependência de funções prontas de registro/warping/filtros (OpenCV / `scipy.ndimage`).
- [ ] Validação sintética atingindo erro médio de reprojeção $< 1.5\text{ px}$ nos dois modelos.
- [ ] Comparativo Rígida vs. Homografia gerado com métricas e visualizações claras em pares reais de `data/janela-rafa/`.
- [ ] Execução em lote das 86 imagens de `data/janela-rafa/` concluída com *timelapse* comparativo e registro honesto de eventuais casos-limite (neblina densa / *lens flare*).
