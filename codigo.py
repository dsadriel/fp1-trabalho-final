import sys
import cv2
import glob
import numpy as np
import matplotlib.pyplot as plt

def carrega_imagem(caminho):
    img = cv2.imread(caminho)
    if img is None:
        raise FileNotFoundError(f"Não consegui ler a imagem: {caminho}")
    return img

# Método de Harris
def encontra_cantos(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    suave = cv2.GaussianBlur(gray, (5, 5), sigmaX=1.0)

    f = suave.astype(np.float32) / 255

    Ix = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    Iy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)

    Ixx, Iyy, Ixy = Ix * Ix, Iy * Iy, Ix * Iy

    Sxx = cv2.GaussianBlur(Ixx, (0,0), 2)
    Syy = cv2.GaussianBlur(Iyy, (0,0), 2)
    Sxy = cv2.GaussianBlur(Ixy, (0,0), 2)

    det = Sxx * Syy - Sxy * Sxy
    trace = Sxx + Syy

    R = det - 0.04 * trace**2

    peak = R == cv2.dilate(R, np.ones((15, 15)))
    ys, xs = np.nonzero(peak & (R > 0.01 * R.max()))
    return np.column_stack([xs, ys])


def desenha_cantos(img, corners):
    img_corners = img.copy()  # fundo cinza, 3 canais
    
    for x, y in corners:
            cv2.circle(img_corners, (int(x), int(y)), 3, (0, 0, 255), -1)  # BGR: vermelho
    return img_corners

# Pareamento de cantos
def descritores(img, cantos, raio=10):
    """Para cada canto, o pedaço (2r+1)x(2r+1) da imagem, com média 0 e norma 1."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    pts, desc = [], []
    for x, y in cantos:
        if x < raio or y < raio or x >= w - raio or y >= h - raio:
            continue                              # o pedaço sairia da imagem
        p = gray[y - raio:y + raio + 1, x - raio:x + raio + 1].astype(np.float32).ravel()
        p -= p.mean()
        n = np.linalg.norm(p)
        if n > 1e-6:                              # descarta pedaços sem textura
            pts.append((x, y))
            desc.append(p / n)
    return np.array(pts), np.array(desc)

def pareia(pts1, d1, pts2, d2, zncc_min=0.8):
    S = d1 @ d2.T                                 # S[i, j]: correlação entre o canto i da 1 e o j da 2
    j = S.argmax(axis=1)                          # melhor canto da 2 para cada canto da 1
    i_do_j = S.argmax(axis=0)                     # melhor canto da 1 para cada canto da 2
    i = np.arange(len(pts1))
    ok = (i_do_j[j] == i) & (S[i, j] >= zncc_min) # os dois se escolhem e a correlação é alta
    return pts1[ok], pts2[j[ok]], S[i[ok], j[ok]]

def desenha_pareamento(img1, img2, q1, q2):
    w = img1.shape[1]
    canvas = np.hstack([img1, img2])
    for (x1, y1), (x2, y2) in zip(q1, q2):
        cv2.line(canvas, (int(x1), int(y1)), (int(x2) + w, int(y2)), (0, 255, 0), 2)
        cv2.circle(canvas, (int(x1), int(y1)), 6, (255, 0, 0), -1)
        cv2.circle(canvas, (int(x2) + w, int(y2)), 6, (0, 0, 255), -1)
    return canvas


# Cálculo da homografia
def ajusta_homografia(origem, destino):
    """H (3x3) que leva `origem` a `destino`, fixando H[2, 2] = 1 (mínimos quadrados)."""
    origem = np.asarray(origem, dtype=np.float64)
    destino = np.asarray(destino, dtype=np.float64)
    M, b = [], []
    for (x, y), (u, v) in zip(origem, destino):
        M.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        M.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    h = np.linalg.lstsq(np.array(M), np.array(b), rcond=None)[0]
    return np.append(h, 1).reshape(3, 3)

def aplica_homografia(pontos, H):
    hom = np.column_stack([pontos, np.ones(len(pontos))])    # (x, y) -> (x, y, 1)
    r = hom @ H.T
    return r[:, :2] / r[:, 2:3]                              # divide por w

def mostra_antes_depois(q1, q2, H, escolhidos, shape, rotulo):
    depois = aplica_homografia(q2, H)

    plt.figure(figsize=(12, 9))
    for k, (p2, titulo) in enumerate([(q2, "antes"), (depois, "depois")], start=1):
        plt.subplot(1, 2, k)
        plt.scatter(*q1.T, s=25, c="blue", label="imagem 1")
        plt.scatter(*p2.T, s=8, c="red", label="imagem 2")
        plt.scatter(*q1[escolhidos].T, s=140, facecolors="none", edgecolors="black",
                    linewidths=2, label=rotulo)
        erro = np.median(np.linalg.norm(p2 - q1, axis=1))
        plt.title(f"{titulo}  (erro mediano {erro:.1f} px)")
        plt.xlim(0, shape[1]); plt.ylim(shape[0], 0)
        plt.gca().set_aspect("equal")
        plt.legend(loc="upper right")
    plt.tight_layout()
    plt.show()

# Ransac 
def ransac(origem, destino, tolerancia=10.0, iteracoes=2000, semente=0):
    """Devolve (H, inliers): a H que leva `origem` a `destino` e a máscara dos pares que concordam com ela."""
    rng = np.random.default_rng(semente)
    n = len(origem)
    melhores_inliers = np.zeros(n, dtype=bool)

    for _ in range(iteracoes):
        idx = rng.choice(n, 4, replace=False)                      # 1) sorteia 4 pares
        H = ajusta_homografia(origem[idx], destino[idx])           # 2) H candidata
        with np.errstate(all="ignore"):                            # amostras ruins podem dar divisão por ~0
            erro = np.linalg.norm(aplica_homografia(origem, H) - destino, axis=1)
        inliers = erro < tolerancia                                # 3) quem concorda (nan conta como não)
        if inliers.sum() > melhores_inliers.sum():                 # 4) guarda a melhor
            melhores_inliers = inliers

    # 5) refaz o ajuste com todos os inliers; depois recalcula os inliers com a H nova e refaz de novo
    inliers = melhores_inliers
    for _ in range(3):
        H = ajusta_homografia(origem[inliers], destino[inliers])
        erro = np.linalg.norm(aplica_homografia(origem, H) - destino, axis=1)
        inliers = erro < tolerancia
    H = ajusta_homografia(origem[inliers], destino[inliers])
    return H, inliers


# Aplicar na imagem 
def aplica_na_imagem(img, H, shape_saida):
    """Mapeamento inverso: o pixel (x, y) da saída vem de H^-1 (x, y) na imagem de entrada."""
    h_out, w_out = shape_saida[:2]
    h_in, w_in = img.shape[:2]
    Hi = np.linalg.inv(H)

    # 1) onde cada pixel da saída cai na imagem de entrada
    xx, yy = np.meshgrid(np.arange(w_out, dtype=np.float32), np.arange(h_out, dtype=np.float32))
    w = Hi[2, 0] * xx + Hi[2, 1] * yy + Hi[2, 2]
    with np.errstate(all="ignore"):
        u = (Hi[0, 0] * xx + Hi[0, 1] * yy + Hi[0, 2]) / w
        v = (Hi[1, 0] * xx + Hi[1, 1] * yy + Hi[1, 2]) / w

    # 2) quais pixels da saída têm origem dentro da imagem de entrada
    valida = (w > 0) & (u >= 0) & (u <= w_in - 1) & (v >= 0) & (v <= h_in - 1)
    u = np.where(valida, u, 0)
    v = np.where(valida, v, 0)

    # 3) interpolação bilinear entre os 4 pixels vizinhos de (u, v)
    u0 = np.floor(u).astype(np.int32); v0 = np.floor(v).astype(np.int32)
    u1 = np.minimum(u0 + 1, w_in - 1); v1 = np.minimum(v0 + 1, h_in - 1)
    a = (u - u0)[..., None]                      # distância horizontal ao vizinho da esquerda
    b = (v - v0)[..., None]                      # distância vertical ao vizinho de cima

    im = img.astype(np.float32)
    if im.ndim == 2:
        im = im[..., None]
    saida = ((1 - a) * (1 - b) * im[v0, u0] + a * (1 - b) * im[v0, u1]
             + (1 - a) * b * im[v1, u0] + a * b * im[v1, u1])
    saida[~valida] = 0
    saida = np.clip(np.round(saida), 0, 255).astype(np.uint8)
    return (saida[..., 0] if img.ndim == 2 else saida), valida



def main(img1, img2):
    cantos1 = encontra_cantos(img1)
    cantos2 = encontra_cantos(img2)
    pts1, d1 = descritores(img1, cantos1)
    pts2, d2 = descritores(img2, cantos2)
    q1, q2, scores = pareia(pts1, d1, pts2, d2)
    # print(f"{len(pts1)} e {len(pts2)} cantos -> {len(q1)} pares, "
    #         f"correlação mediana {np.median(scores):.2f}")

    H, inliers = ransac(q2, q1, tolerancia=10.0)
    # erro = np.linalg.norm(aplica_homografia(q2, H) - q1, axis=1)
    # print(f"RANSAC: {inliers.sum()} inliers de {len(q1)} | "
    #         f"erro nos inliers: mediana {np.median(erro[inliers]):.2f} px, máx {erro[inliers].max():.2f} px")
    # mostra_antes_depois(q1, q2, H, np.where(~inliers)[0], img1.shape, rotulo="outliers")
 
    img2_alinhada, valida = aplica_na_imagem(img2, H, img1.shape)
    return img2_alinhada, valida

if __name__ == "__main__":

    if len(sys.argv) < 3:
        print("Use o caminho de duas imagens!")
        sys.exit(1)
    caminhos = [sys.argv[1], sys.argv[2]]

    img1 = cv2.imread(caminhos[0])
    img2 = cv2.imread(caminhos[1])

    img2_alinhada, _ = main(img1, img2)

    mistura = cv2.addWeighted(img1, 0.5, img2_alinhada, 0.5, 0)

    plt.figure(figsize=(12, 9))
    for k, (im, titulo) in enumerate([(img2_alinhada, "Imagem 2 transformada"),
                                      (mistura, "Sobreposição 50/50")], start=1):
        plt.subplot(1, 2, k)
        plt.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        plt.title(titulo)
        plt.axis("off")
    plt.tight_layout()
    plt.show()






