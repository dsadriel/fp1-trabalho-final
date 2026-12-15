# Projeto Final — Registro de Imagens (*Image Registration*)

**Disciplina:** INF01046 — Fundamentos de Processamento de Imagem em Visão Computacional (Turma B — 2026/2)

---

## 1. Objetivo

Desenvolver, **do zero** (sem uso de funções prontas de registro/warping de bibliotecas como OpenCV ou MATLAB), um pipeline completo de **Registro de Imagens baseado em Características (*Feature-based Image Registration*)** utilizando **Registro de Conjuntos de Pontos (*Point-Set Registration*)** para alinhar geometricamente fotografias de uma mesma cena capturadas sob pequenas variações de pose da câmera e diferentes condições de iluminação, gerando as imagens finais alinhadas.

O projeto segue as especificações de [ENUNCIADO.pdf](ENUNCIADO.pdf), abrangendo fundamentação teórica, implementação própria, execução ao vivo, análise quantitativa e discussão crítica das limitações.

---

## 2. Dataset Inicial

Como conjunto de dados inicial para desenvolvimento e avaliação, utilizamos uma sequência de fotos urbanas tiradas de uma janela ao longo do tempo (outros conjuntos podem ser adicionados posteriormente):

- **Diretório:** `data/janela-rafa/`
- **Quantidade e formato:** 86 fotografias em PNG (`img_0000.png` a `img_0085.png`), todas com resolução **1920 × 1080** (RGB).
- **Características e desafios da cena:**
  - Os ~60% superiores da imagem correspondem ao **céu**, com variações drásticas entre as capturas (céu limpo, nuvens densas, nublado escuro, sol direto com *lens flare* e nevoeiro fechado).
  - Os ~40% inferiores contêm **estruturas urbanas fixas** (prédios, telhados, janelas, horizonte e morro ao fundo) intercaladas com árvores.
  - Entre as capturas há pequenas variações de posição, rotação e inclinação da câmera, produzindo desalinhamento geométrico.

---

## 3. Pipeline Principal (Baseado na Literatura)

O sistema segue as quatro etapas canônicas de *Feature-based Image Registration* descritas por **Zitová & Flusser (2003)**:

### Pré-processamento
- Conversão RGB $\rightarrow$ escala de cinza por luminância BT.601 ($Y = 0.299R + 0.587G + 0.114B$), aplicada à imagem inteira.

### Etapa 1 — Detecção de Características (*Feature Detection*)
- **Detector de Cantos de Harris** (*Harris & Stephens, 1988*) implementado manualmente:
  - Suavização Gaussiana separável e cálculo de gradientes espaciais $I_x, I_y$ via operador de Sobel.
  - Construção do tensor de estrutura $M$ suavizado por janela Gaussiana.
  - Cálculo da resposta de Harris $R = \det(M) - k \cdot (\mathrm{tr}(M))^2$.
  - **Supressão Não-Máxima (NMS)** e seleção dos cantos mais salientes.

### Etapa 2 — Casamento de Características (*Feature Matching*)
- Extração de janelas locais (*patches*) ao redor de cada canto detectado.
- Comparação via **ZNCC (*Zero-Mean Normalized Cross-Correlation*)**, escolhida por ser invariante a variações lineares de brilho e contraste causadas por clima e iluminação.
- Filtragem de correspondências ambíguas com restrição de raio espacial, **verificação cruzada (*cross-check*)** e **teste de razão**.

### Etapa 3 — Estimação do Modelo Geométrico (*Point-Set Registration*)
Comparamos dois modelos geométricos 2D para avaliar na prática o ganho de modelar perspectiva frente a um movimento puramente rígido:
- **Transformação Rígida 2D (3 graus de liberdade — rotação + translação):** estimada em forma fechada pelo **algoritmo de Kabsch / Procrustes** (*Kabsch, 1976*) via SVD da matriz de covariância centrada, garantindo $\det(R) = +1$ (sem reflexão).
- **Homografia 2D (8 graus de liberdade — matriz $H \in \mathbb{R}^{3 \times 3}$):** modela rotação 3D da câmera e distorção de perspectiva, estimada via **DLT (*Direct Linear Transform*) Normalizado** (*Hartley & Zisserman, 2004*) resolvendo o sistema homogêneo $A\mathbf{h} = \mathbf{0}$ por SVD.
- **RANSAC** (*Fischler & Bolles, 1981*): estimação iterativa robusta aplicada a ambos os modelos para descartar *outliers* (árvores, reflexos, nuvens, estruturas repetitivas), seguida de re-estimação usando todos os *inliers*.

### Etapa 4 — Reamostragem (*Image Warping*)
- **Mapeamento inverso (*backward mapping*):** para cada pixel $(x, y)$ da imagem de destino, projeta-se via $H^{-1}$ para obter a coordenada contínua $(u, v)$ na imagem alvo, evitando buracos na imagem final.
- **Interpolação Bilinear** (*Gonzalez & Woods, 2018*) implementada manualmente sobre os 4 vizinhos mais próximos.
- **Recorte da área comum** (no modo sequência) ou **composição em mosaico** sobre *canvas* expandido (no modo mosaico).

---

## 4. Estrutura e Execução

### Estrutura do Projeto
```text
fp1-trabalho-final/
├── main.py                  # Interface de linha de comando (mosaico, sequencia, sintetico)
├── src/
│   ├── entrada_saida.py     # Leitura/escrita (Pillow), BT.601 e redimensionamento bilinear
│   ├── caracteristicas.py   # Convolução separável, Gaussiana, Sobel, Harris e NMS 2D
│   ├── casamento.py         # Patches normalizados, ZNCC, verificação cruzada e teste de razão
│   ├── registro.py          # Rígida (Kabsch/Procrustes), Homografia (DLT Normalizado) e RANSAC
│   ├── transformacao.py     # Mapeamento inverso (H^-1), interpolação bilinear, recorte e mosaico
│   ├── metricas.py          # Inliers, RMSE/mediana, MAE compensado, ZNCC global e validação sintética
│   └── visualizacao.py      # Figuras comparativas e vídeo timelapse (MP4 / GIF)
├── ENUNCIADO.pdf
└── README.md
```

### Diretrizes de Implementação
- **Linguagem:** Python 3 com **NumPy** para toda a matemática, convoluções, detecção, casamento, RANSAC, DLT e *warping*.
- **Bibliotecas auxiliares:** **Pillow (`PIL`)** restrita estritamente à leitura/escrita de imagens e desenho de figuras; **`ffmpeg`** (opcional) usado apenas para codificar o *timelapse* em MP4 de alta qualidade (com *fallback* automático para GIF).
- **Proibição de caixas-pretas:** sem uso de funções prontas de registro, detecção de cantos, estimação de homografia ou *warping* (ex.: OpenCV, `scipy.ndimage`, MATLAB Image Processing Toolbox).

### Exemplos de Execução

**1. Validação sintética (*ground truth* conhecido):**
```bash
python3 main.py sintetico data/janela-rafa/img_0000.png
```
Aplica transformações conhecidas (Rígida e Homografia), recupera com o pipeline, imprime o erro exato em pixels contra o gabarito e salva as imagens em `output/sintetico/`.

**2. Modo mosaico (comparativo Rígida vs. Homografia + composição em *canvas* expandido):**
```bash
python3 main.py mosaico data/oxford-graf
python3 main.py mosaico data/hpatches/v_posters
```
Compara Rígida vs. Homografia no primeiro par, imprime as métricas e salva `correspondencias.png`, `sobreposicao_50_50.png`, `mapa_diferenca.png` e `mosaico.png` em `output/mosaico/<nome_da_pasta>/`.

**3. Modo sequência (alinhamento em lote + *timelapse* comparativo):**
```bash
python3 main.py sequencia data/janela-rafa
```
Alinha todas as imagens da pasta à primeira imagem, calcula o recorte comum sem bordas pretas, salva as imagens alinhadas em `output/sequencia/<nome_da_pasta>/alinhadas/` e gera o vídeo comparativo `timelapse.mp4` (Original vs. Alinhada).

---

## 5. Avaliação e Entregáveis

### Métricas Quantitativas
- **Geométricas (nos pontos casados):**
  - Número e taxa de *inliers* do RANSAC (pares que concordam com a transformação estimada).
  - Erro de reprojeção nos *inliers* (**RMSE** e **erro mediano** em pixels).
- **Na imagem final (sobre pixels na região válida comum, antes vs. depois):**
  - **Diferença Absoluta Média (MAE)** com compensação de exposição (descontando a diferença mediana de brilho entre as imagens).
  - **ZNCC global** (correlação normalizada sobre os pixels da região válida, invariante a variações lineares de brilho e contraste).
- **Validação sintética (*ground truth*):**
  - Aplicação de uma transformação geométrica conhecida ($H_{\mathrm{gt}}$) sobre uma imagem real para medir o erro exato recuperado pelo pipeline em ambiente controlado, isolando a precisão do algoritmo das variações climáticas da cena.

### Visualizações e Saídas
- **Modo mosaico (comparação Rígida vs. Homografia + composição):**
  - Cantos de Harris detectados e correspondências (*inliers* vs. *outliers*).
  - Sobreposição 50/50 (*Original* vs. *Rígida* vs. *Homografia*).
  - Mapa de diferença absoluta compensada (*Original* vs. *Rígida* vs. *Homografia*).
  - Mosaico combinado em *canvas* expandido.
- **Modo sequência (dataset completo):**
  - Imagens finais alinhadas (com recorte da região comum válida sem bordas pretas).
  - *Timelapse* comparativo lado a lado em MP4 (*Original* vs. *Alinhada*).

### Análise Crítica e Limitações
- Impacto de variações fotométricas severas (nevoeiro fechado, *lens flare*, sombras fortes) no casamento de *patches*.
- Limitações dos modelos geométricos: a transformação Rígida não corrige inclinação/perspectiva; a Homografia assume cena planar ou rotação pura da câmera, sofrendo **paralaxe** quando há deslocamento físico entre objetos próximos e distantes.
- *Trade-off* entre velocidade e precisão na escolha da escala de detecção.

### Entregáveis Acadêmicos *(conforme [ENUNCIADO.pdf](ENUNCIADO.pdf))*
- Código-fonte completo, modular e executável ao vivo durante a apresentação.
- Relatório impresso (grampeado) contendo teoria, justificativa, dados, bibliografia, código, resultados e análise crítica.
- Slides para a apresentação oral (até 40 minutos).

---

## 6. Referências Bibliográficas

- **Fischler, M. A., & Bolles, R. C.** (1981). *Random sample consensus: a paradigm for model fitting with applications to image analysis and automated cartography*. Communications of the ACM, 24(6), 381–395.
- **Gonzalez, R. C., & Woods, R. E.** (2018). *Digital Image Processing* (4th ed.). Pearson.
- **Harris, C., & Stephens, M.** (1988). *A combined corner and edge detector*. Proceedings of the 4th Alvey Vision Conference, 147–151.
- **Hartley, R., & Zisserman, A.** (2004). *Multiple View Geometry in Computer Vision* (2nd ed.). Cambridge University Press.
- **Kabsch, W.** (1976). *A solution for the best rotation to relate two sets of vectors*. Acta Crystallographica Section A, 32(5), 922–923.
- **Szeliski, R.** (2022). *Computer Vision: Algorithms and Applications* (2nd ed.). Springer.
- **Zitová, B., & Flusser, J.** (2003). *Image registration methods: a survey*. Image and Vision Computing, 21(11), 977–1000.
