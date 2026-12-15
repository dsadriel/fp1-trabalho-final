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
  - Cálculo da resposta de Harris $R = \det(M) - k\,(\operatorname{tr}(M))^2$.
  - **Supressão Não-Máxima (NMS)** e seleção dos cantos mais salientes.

### Etapa 2 — Casamento de Características (*Feature Matching*)
- Extração de janelas locais (*patches*) ao redor de cada canto detectado.
- Comparação via **ZNCC (*Zero-Mean Normalized Cross-Correlation*)**, escolhida por ser invariante a variações lineares de brilho e contraste causadas por clima e iluminação.
- Filtragem de correspondências ambíguas com restrição de raio espacial, **verificação cruzada (*cross-check*)** e **teste de razão**.

### Etapa 3 — Estimação do Modelo Geométrico (*Point-Set Registration*)
- **Modelo de transformação:** **Homografia 2D** ($H \in \mathbb{R}^{3 \times 3}$, 8 graus de liberdade), adequada para capturas feitas aproximadamente do mesmo ponto de vista (rotação da câmera / cena distante).
- **DLT (*Direct Linear Transform*) Normalizado** (*Hartley & Zisserman, 2004*): normalização isotrópica dos pontos e resolução do sistema linear homogêneo $A\mathbf{h} = \mathbf{0}$ via SVD.
- **RANSAC** (*Fischler & Bolles, 1981*): estimação iterativa robusta para descartar *outliers* (árvores, reflexos, estruturas repetitivas), seguida de re-estimação da homografia usando todos os *inliers*.

### Etapa 4 — Reamostragem (*Image Warping*)
- **Mapeamento inverso (*backward mapping*):** para cada pixel $(x, y)$ da imagem de destino, projeta-se via $H^{-1}$ para obter a coordenada contínua $(u, v)$ na imagem alvo, evitando buracos na imagem final.
- **Interpolação Bilinear** (*Gonzalez & Woods, 2018*) implementada manualmente sobre os 4 vizinhos mais próximos.
- **Recorte da área comum** para eliminar bordas pretas resultantes do alinhamento.

---

## 4. Diretrizes de Implementação

- **Linguagem:** Python 3 com **NumPy** para toda a matemática, convoluções, detecção, casamento, RANSAC, DLT e *warping*.
- **Bibliotecas auxiliares:** **Pillow (`PIL`)** restrita estritamente à leitura/escrita de imagens (PNG/GIF) e desenho de figuras de diagnóstico.
- **Proibição de caixas-pretas:** não utilizar funções prontas de registro, detecção de cantos, estimação de homografia ou *warping* (ex.: OpenCV, `scipy.ndimage`, MATLAB Image Processing Toolbox).

---

## 5. Avaliação e Entregáveis

- *A definir* (métricas de avaliação, visualizações, relatório impresso e apresentação oral conforme [ENUNCIADO.pdf](ENUNCIADO.pdf)).

---

## 6. Referências Bibliográficas

- **Fischler, M. A., & Bolles, R. C.** (1981). *Random sample consensus: a paradigm for model fitting with applications to image analysis and automated cartography*. Communications of the ACM, 24(6), 381–395.
- **Gonzalez, R. C., & Woods, R. E.** (2018). *Digital Image Processing* (4th ed.). Pearson.
- **Harris, C., & Stephens, M.** (1988). *A combined corner and edge detector*. Proceedings of the 4th Alvey Vision Conference, 147–151.
- **Hartley, R., & Zisserman, A.** (2004). *Multiple View Geometry in Computer Vision* (2nd ed.). Cambridge University Press.
- **Szeliski, R.** (2022). *Computer Vision: Algorithms and Applications* (2nd ed.). Springer.
- **Zitová, B., & Flusser, J.** (2003). *Image registration methods: a survey*. Image and Vision Computing, 21(11), 977–1000.
