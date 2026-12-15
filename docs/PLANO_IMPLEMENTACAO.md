# Plano de Implementação

Arquitetura modular (um arquivo por etapa do pipeline da literatura), com funções diretas, poucos parâmetros e **100% implementada em Python + NumPy** (usando Pillow apenas para abrir/salvar imagens).

---

## 1. Estrutura de Arquivos

```text
fp1-trabalho-final/
├── README.md
├── ENUNCIADO.pdf
├── src/
│   ├── __init__.py
│   ├── entrada_saida.py     # Leitura/escrita (PIL), RGB->cinza BT.601, redimensionamento bilinear
│   ├── caracteristicas.py   # Convolução separável, Gaussiana, Sobel, Harris e NMS 2D
│   ├── casamento.py         # Patches normalizados, ZNCC e verificação cruzada
│   ├── registro.py          # Rígida (Kabsch/Procrustes), Homografia (DLT Normalizado) e RANSAC
│   ├── transformacao.py     # Mapeamento inverso (H^-1), interpolação bilinear e mosaico
│   ├── metricas.py          # Inliers, RMSE/mediana, MAE compensado, ZNCC global e validação sintética
│   └── visualizacao.py      # Figuras do modo par e GIF timelapse do modo sequência
└── main.py                  # 3 comandos diretos: par, sequencia e sintetico
```

---

## 2. O que entra em cada módulo

- **`src/entrada_saida.py`**: `carrega_imagem`, `salva_imagem`, `rgb_para_cinza`, `redimensiona_bilinear`, `lista_imagens`.
- **`src/caracteristicas.py`**: `filtro_gaussiano`, `gradientes_sobel`, `filtro_maximo_2d`, `detecta_cantos_harris`.
- **`src/casamento.py`**: `extrai_descritores`, `pareia_cantos_zncc`.
- **`src/registro.py`**: `aplica_transformacao`, `ajusta_rigida_kabsch`, `ajusta_homografia_dlt`, `estima_ransac`.
- **`src/transformacao.py`**: `reprojeta_imagem`, `calcula_recorte_comum`, `compoe_mosaico`.
- **`src/metricas.py`**: `metricas_pontos`, `diferenca_media_compensada`, `zncc_global`, `executa_validacao_sintetica`.
- **`src/visualizacao.py`**: `salva_figuras_par`, `salva_timelapse`.
- **`main.py`**:
  - `python3 main.py par <img_ref> <img_alvo>` — compara Rígida vs. Homografia, imprime métricas e salva figuras + mosaico em `output/par/`.
  - `python3 main.py sequencia <pasta>` — alinha todas as imagens da pasta usando a primeira como referência, salva em `output/sequencia/` e gera o GIF *timelapse*.
  - `python3 main.py sintetico <imagem>` — aplica uma transformação conhecida, roda o pipeline e imprime o erro exato contra o gabarito.
