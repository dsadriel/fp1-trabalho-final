# Projeto Final — Registro de Imagens (*Image Registration*)

**Disciplina:** INF01046 — Fundamentos de Processamento de Imagem em Visão Computacional (Turma B — 2026/2)

---

## 1. Objetivo

Desenvolver, **sem funções prontas de registro, estimação de homografia ou *warping*** (ex.: `cv2.findHomography`, `cv2.warpPerspective`), um pipeline completo de **Registro de Imagens baseado em Características (*Feature-based Image Registration*)** utilizando **Registro de Conjuntos de Pontos (*Point-Set Registration*)** para alinhar geometricamente fotografias de uma mesma cena capturadas sob pequenas variações de pose da câmera e diferentes condições de iluminação, gerando as imagens finais alinhadas.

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
- Conversão BGR $\rightarrow$ escala de cinza (`cv2.cvtColor`, luminância $Y = 0.299R + 0.587G + 0.114B$), aplicada à imagem inteira em resolução original.

### Etapa 1 — Detecção de Características (*Feature Detection*)
- **Detector de Cantos de Harris** (*Harris & Stephens, 1988*), com a resposta calculada manualmente e o OpenCV usado apenas para as filtragens básicas:
  - Suavização Gaussiana 5×5 ($\sigma = 1$) e gradientes espaciais $I_x, I_y$ via operador de Sobel 3×3.
  - Construção do tensor de estrutura $M$ suavizado por janela Gaussiana ($\sigma = 2$).
  - Cálculo da resposta de Harris $R = \det(M) - k \cdot (\mathrm{tr}(M))^2$, com $k = 0{,}04$.
  - **Supressão Não-Máxima (NMS)** por dilatação em janela 15×15, mantendo os picos com $R > 1\%$ do maior $R$.

### Etapa 2 — Casamento de Características (*Feature Matching*)
- Extração de janelas locais (*patches*) 21×21 ao redor de cada canto, com média zero e norma unitária.
- Comparação via **ZNCC (*Zero-Mean Normalized Cross-Correlation*)**, escolhida por ser invariante a variações lineares de brilho e contraste causadas por clima e iluminação. Com os patches normalizados, a matriz de ZNCC entre todos os pares é um único produto matricial.
- Um par é aceito quando passa na **verificação cruzada (*cross-check*)** (cada canto é o melhor candidato do outro) e tem ZNCC ≥ 0,8.

### Etapa 3 — Estimação do Modelo Geométrico (*Point-Set Registration*)
- **Homografia 2D (8 graus de liberdade — matriz $H \in \mathbb{R}^{3 \times 3}$):** modela rotação 3D da câmera e distorção de perspectiva. É estimada fixando $h_{33} = 1$ e resolvendo o sistema linear sobredeterminado resultante (2 equações por par) por **mínimos quadrados** (*Hartley & Zisserman, 2004*).
- **RANSAC** (*Fischler & Bolles, 1981*): 2000 sorteios de 4 pares (semente fixa, resultado reprodutível), tolerância de 10 px, para descartar *outliers* (árvores, reflexos, nuvens, estruturas repetitivas). Depois, a homografia é reajustada com todos os *inliers* e os *inliers* são recalculados, repetindo o ciclo 3 vezes antes do ajuste final.

### Etapa 4 — Reamostragem (*Image Warping*)
- **Mapeamento inverso (*backward mapping*):** para cada pixel $(x, y)$ da imagem de destino, projeta-se via $H^{-1}$ para obter a coordenada contínua $(u, v)$ na imagem alvo, evitando buracos na imagem final.
- **Interpolação Bilinear** (*Gonzalez & Woods, 2018*) implementada manualmente sobre os 4 vizinhos mais próximos; pixels cuja origem cai fora da imagem ficam pretos e são marcados como inválidos.

---

## 4. Estrutura e Execução

> **Nota sobre branches:** esta branch (`main`) contém a implementação principal do grupo (`codigo.py`, `compara.py`, `gera_video.py`). Uma implementação alternativa modular em NumPy puro (com comparativo Rígida vs. Homografia, mosaico e validação sintética) está preservada na branch [`implementacao-alternativa`](../../tree/implementacao-alternativa).

### Estrutura do Projeto
```text
fp1-trabalho-final/
├── codigo.py       # Pipeline principal: Harris, descritores ZNCC, pareamento, RANSAC, homografia e warping bilinear
├── compara.py      # Compara duas imagens gerando figuras de cada etapa (cantos, pares, sobreposição 50/50, mapa de erro)
├── gera_video.py   # Alinha todas as imagens de uma pasta à primeira e compila um vídeo MP4 (ou lado a lado)
├── comandos.txt    # Exemplos rápidos de comandos de execução
├── ENUNCIADO.pdf
└── README.md
```

### Dependências
- Python 3 com `numpy`, `opencv-python` (`cv2`) e `matplotlib`.

### Exemplos de Execução

**1. Alinhar duas imagens diretamente:**
```bash
python3 codigo.py data/janela-rafa/img_0000.png data/janela-rafa/img_0010.png
```

**2. Comparar duas imagens (gerando figuras de cada etapa):**
```bash
python3 compara.py data/janela-rafa/img_0000.png data/janela-rafa/img_0010.png
python3 compara.py data/janela-rafa/img_0000.png data/janela-rafa/img_0010.png --salvar saida/
```

**3. Alinhar uma sequência de imagens e gerar vídeo:**
```bash
python3 gera_video.py data/janela-rafa/ -o saida.mp4 --fps 2
python3 gera_video.py data/janela-rafa/ --lado-a-lado
```

---

## 5. Avaliação e Entregáveis

### Métricas Quantitativas
- **Geométricas (nos pontos casados):**
  - Número de pares casados e de *inliers* do RANSAC (pares que concordam com a homografia estimada).
  - Erro de reprojeção nos *inliers* (**erro mediano** e **erro máximo** em pixels).
- **Na imagem final (sobre os pixels válidos, antes vs. depois):**
  - **Diferença Absoluta Média (MAE)** com compensação de exposição (descontando a diferença mediana de brilho entre as imagens).

### Visualizações e Saídas
- **Comparação de um par (`compara.py`):**
  - Cantos de Harris detectados em cada imagem.
  - Correspondências (*inliers* em verde, *outliers* em vermelho).
  - Posição dos cantos antes e depois da transformação.
  - Imagem transformada e sobreposição 50/50.
  - Mapa de erro absoluto compensado (antes vs. depois).
- **Sequência completa (`gera_video.py`):**
  - Vídeo MP4 com todas as imagens alinhadas à primeira, opcionalmente lado a lado (*Original* vs. *Alinhada*). Imagens com menos de 8 pares ou 8 *inliers* são ignoradas.

### Análise Crítica e Limitações
- Impacto de variações fotométricas severas (nevoeiro fechado, *lens flare*, sombras fortes) no casamento de *patches*.
- O descritor de *patch* não é invariante a rotação nem a escala: o método supõe pequenas variações de pose entre as capturas.
- A homografia assume cena planar ou rotação pura da câmera, sofrendo **paralaxe** quando há deslocamento físico entre objetos próximos e distantes.
- A estimação com $h_{33} = 1$ sem normalização das coordenadas é numericamente menos estável que o DLT normalizado.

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
- **Szeliski, R.** (2022). *Computer Vision: Algorithms and Applications* (2nd ed.). Springer.
- **Zitová, B., & Flusser, J.** (2003). *Image registration methods: a survey*. Image and Vision Computing, 21(11), 977–1000.
