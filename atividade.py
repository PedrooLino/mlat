from PIL import Image
import numpy as np
import math
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# -------------------------------------------------
# Abrir imagem e garantir 8 bits / RGB
# -------------------------------------------------
img = Image.open("image.png").convert("RGB")
arr = np.array(img)

# Se a imagem já estiver em uint8 (caso comum de PNG/JPG), isso é só uma
# garantia. Se vier em outro range (uint16/float), normalize antes.
if arr.dtype != np.uint8:
    arr = arr.astype(np.float32)
    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-6)
    arr = (arr * 255).astype(np.uint8)

img_original_uint8 = arr.copy()  # guardamos a original em 8 bits para comparação

# -------------------------------------------------
# Converter para float normalizado [0, 1]
# -------------------------------------------------
img_f = arr.astype(np.float32) / 255.0
R = img_f[:, :, 0]
G = img_f[:, :, 1]
B = img_f[:, :, 2]

# -------------------------------------------------
# RGB -> HSI
# -------------------------------------------------
I = (R + G + B) / 3

min_rgb = np.minimum(np.minimum(R, G), B)
S = 1 - (3 / (R + G + B + 1e-6)) * min_rgb

num = 0.5 * ((R - G) + (R - B))
den = np.sqrt((R - G) ** 2 + (R - B) * (G - B)) + 1e-6
theta = np.arccos(np.clip(num / den, -1.0, 1.0))
H = np.where(B <= G, theta, 2 * np.pi - theta)
H = H / (2 * np.pi)  # normalizado em [0, 1]

HSI = np.dstack((H, S, I))
print("Conversão RGB -> HSI concluída! Shape:", HSI.shape)

# -------------------------------------------------
# Função: HSI -> RGB (reconstrução)
# -------------------------------------------------
def hsi_to_rgb(hsi):
    H = hsi[:, :, 0] * 2 * np.pi
    S = hsi[:, :, 1]
    I = hsi[:, :, 2]

    R = np.zeros_like(H)
    G = np.zeros_like(H)
    B = np.zeros_like(H)

    # Setor 1: 0 <= H < 120°
    idx = (H >= 0) & (H < 2 * np.pi / 3)
    B[idx] = I[idx] * (1 - S[idx])
    R[idx] = I[idx] * (
        1 + (S[idx] * np.cos(H[idx])) / (np.cos(np.pi / 3 - H[idx]) + 1e-6)
    )
    G[idx] = 3 * I[idx] - (R[idx] + B[idx])

    # Setor 2: 120° <= H < 240°
    idx = (H >= 2 * np.pi / 3) & (H < 4 * np.pi / 3)
    H2 = H[idx] - 2 * np.pi / 3
    R[idx] = I[idx] * (1 - S[idx])
    G[idx] = I[idx] * (
        1 + (S[idx] * np.cos(H2)) / (np.cos(np.pi / 3 - H2) + 1e-6)
    )
    B[idx] = 3 * I[idx] - (R[idx] + G[idx])

    # Setor 3: 240° <= H <= 360°
    idx = (H >= 4 * np.pi / 3) & (H <= 2 * np.pi)
    H3 = H[idx] - 4 * np.pi / 3
    G[idx] = I[idx] * (1 - S[idx])
    B[idx] = I[idx] * (
        1 + (S[idx] * np.cos(H3)) / (np.cos(np.pi / 3 - H3) + 1e-6)
    )
    R[idx] = 3 * I[idx] - (G[idx] + B[idx])

    rgb = np.stack((R, G, B), axis=-1)
    rgb = np.clip(rgb, 0, 1)
    return (rgb * 255).astype(np.uint8)


# -------------------------------------------------
# Laço: testar valores crescentes de k e medir o erro
# Roda até k_max e guarda o resultado do k em que o erro
# estabilizou (primeira vez) e do último k testado (k_max)
# -------------------------------------------------
k_min = 2
k_max = 30  # ajuste o limite máximo de k que quer testar
limiar_estabilizacao = 0.01  # 1% de variação relativa entre k e k-1

pixels = HSI.reshape((-1, 3))

erros_mse = []        # erro de reconstrução (MSE em RGB) vs k
inercias = []          # inércia do próprio KMeans vs k
valores_k = list(range(k_min, k_max + 1))

resultado_estabilizado = {"k": None, "rgb": None, "mse": None}
resultado_ultimo = {"k": None, "rgb": None, "mse": None}

k_estabilizou = None

for k in valores_k:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(pixels)
    centers = kmeans.cluster_centers_

    clustered_hsi = centers[labels].reshape(HSI.shape)
    rgb8 = hsi_to_rgb(clustered_hsi)

    # Erro de reconstrução: MSE entre a imagem original (8 bits) e a clusterizada
    mse = np.mean(
        (img_original_uint8.astype(np.float32) - rgb8.astype(np.float32)) ** 2
    )

    erros_mse.append(mse)
    inercias.append(kmeans.inertia_)

    print(f"k={k:2d} | MSE={mse:.4f} | inércia={kmeans.inertia_:.4f}")

    # guarda sempre o resultado do k atual como "último testado"
    # (no final do laço, será o resultado de k_max)
    resultado_ultimo = {"k": k, "rgb": rgb8, "mse": mse}

    # detecta a primeira vez que o erro estabiliza (comparando com k anterior)
    if k_estabilizou is None and len(erros_mse) > 1:
        variacao_relativa = abs(erros_mse[-1] - erros_mse[-2]) / (erros_mse[-2] + 1e-6)
        if variacao_relativa < limiar_estabilizacao:
            k_estabilizou = k
            resultado_estabilizado = {"k": k, "rgb": rgb8, "mse": mse}
            print(f"   -> Erro estabilizou aqui (variação de {variacao_relativa*100:.2f}%)")

if k_estabilizou is not None:
    print(f"\nO erro estabilizou pela primeira vez em k = {k_estabilizou}")
else:
    print(f"\nO erro não estabilizou dentro do intervalo testado (k_min={k_min} a k_max={k_max}).")
    # se nunca estabilizou, usamos o próprio k_max como referência de "estabilizado"
    resultado_estabilizado = resultado_ultimo
    k_estabilizou = resultado_ultimo["k"]

# -------------------------------------------------
# Gráfico comparativo: erro (MSE) vs k
# -------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(valores_k, erros_mse, marker="o")
axes[0].set_xlabel("Número de clusters (k)")
axes[0].set_ylabel("MSE (imagem original vs clusterizada)")
axes[0].set_title("Erro de reconstrução vs k")
axes[0].grid(True)
if k_estabilizou:
    axes[0].axvline(k_estabilizou, color="red", linestyle="--", label=f"k≈{k_estabilizou}")
    axes[0].legend()

axes[1].plot(valores_k, inercias, marker="o", color="orange")
axes[1].set_xlabel("Número de clusters (k)")
axes[1].set_ylabel("Inércia (KMeans)")
axes[1].set_title("Inércia vs k")
axes[1].grid(True)

plt.tight_layout()
plt.savefig("comparacao_erro_vs_k.png", dpi=150)
print("\nGráfico salvo em comparacao_erro_vs_k.png")

# -------------------------------------------------
# Comparação final: Original | k que estabilizou | último k testado
# (apenas exibição/plot, nenhuma imagem clusterizada é salva separadamente)
# -------------------------------------------------
mesmo_k = resultado_estabilizado["k"] == resultado_ultimo["k"]

if mesmo_k:
    # erro nunca estabilizou antes do k_max -> só faz sentido mostrar 1 imagem clusterizada
    fig2, axes2 = plt.subplots(1, 2, figsize=(10, 5))
    axes2[0].imshow(img_original_uint8)
    axes2[0].set_title("Original")
    axes2[0].axis("off")

    axes2[1].imshow(resultado_ultimo["rgb"])
    axes2[1].set_title(f"k={resultado_ultimo['k']} (último testado)\nMSE={resultado_ultimo['mse']:.2f}")
    axes2[1].axis("off")
else:
    fig2, axes2 = plt.subplots(1, 3, figsize=(15, 5))
    axes2[0].imshow(img_original_uint8)
    axes2[0].set_title("Original")
    axes2[0].axis("off")

    axes2[1].imshow(resultado_estabilizado["rgb"])
    axes2[1].set_title(f"k={resultado_estabilizado['k']} (estabilizou)\nMSE={resultado_estabilizado['mse']:.2f}")
    axes2[1].axis("off")

    axes2[2].imshow(resultado_ultimo["rgb"])
    axes2[2].set_title(f"k={resultado_ultimo['k']} (último testado)\nMSE={resultado_ultimo['mse']:.2f}")
    axes2[2].axis("off")

plt.tight_layout()
plt.savefig("comparacao_original_vs_clusterizada.png", dpi=150)
print("Comparação visual salva em comparacao_original_vs_clusterizada.png")
plt.show()