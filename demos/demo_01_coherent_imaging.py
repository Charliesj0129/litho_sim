import numpy as np
from optics.core import create_k_grid, create_pupil
import matplotlib.pyplot as plt
from scipy.fft import fftshift

N =  512 
dx = 10e-9
kx , ky = create_k_grid(N, dx)
lambda_ = 193e-9
NA = 0.85
pupil = create_pupil(kx, ky, lambda_, NA)
#建立一個長度為 N (例如 512) 的 1D 陣列 row，讓它有 16 個 1 和 16 個 0 交替的圖案
M_target = np.array([1 if (i // 16) % 2 == 0 else 0 for i in range(N)])
Mask = np.tile(M_target, (N, 1))
Mask_freq = np.fft.fft2(Mask)
Image_freq = Mask_freq * pupil
Image_field = np.fft.ifft2(Image_freq)
def simulate_intensity(M, pupil):
    """
    執行同調成像模擬，回傳「光強度」。
    
    參數:
    M (np.ndarray): 輸入的光罩 (振幅)
    pupil (np.ndarray): 光瞳函數 (在 k 空間)
    
    回傳:
    np.ndarray: 晶圓上的光強度 (Intensity)
    """
    # 1. 將光罩轉換到頻率空間
    M_freq = np.fft.fft2(M)
    
    # 2. 在頻率空間中進行光瞳濾波
    Image_freq = M_freq * pupil
    
    # 3. 將濾波後的結果轉回真實空間，得到「電場」
    Image_field = np.fft.ifft2(Image_freq)
    
    # 4. 回傳「光強度」(Intensity = Amplitude^2)
    Image_intensity = np.abs(Image_field)**2  # <--- 注意：我們用強度 (平方)
    
    return Image_intensity

# -----------------------------------------------
# 步驟 2：定義「成本函數」
# -----------------------------------------------
def calculate_loss(I_sim, I_target):
    """
    計算模擬強度和目標強度之間的均方誤差 (MSE)。
    """
    error = I_sim - I_target
    loss = np.mean(error**2)
    return loss

# -----------------------------------------------
# 步驟 3：定義我們的「目標」和「初始猜測」
# -----------------------------------------------

# 「目標」：我們想要的完美方波 (0或1)。
# (你之前把它叫做 'Mask'，我們重新命名為 I_target)
I_target = np.tile(M_target, (N, 1))

# 「初始猜測」：我們從什麼光罩 M 開始？
# 邏輯上，最好的「第一猜」就是「目標圖案」本身。
M_current = I_target.copy() # .copy() 是好習慣

# -----------------------------------------------
# 步驟 4：計算「初始損失」
# -----------------------------------------------

# 模擬我們的「初始猜測」會得到什麼影像
I_sim_initial = simulate_intensity(M_current, pupil)

# 計算這個影像和「目標」差多遠
initial_loss = calculate_loss(I_sim_initial, I_target)

print(f"--- 最佳化開始前 ---")
print(f"初始猜測 (M_current) 產生的損失值 (Loss): {initial_loss}")

# -----------------------------------------------
# (我們可以再次顯示影像來比較)
plt.figure(figsize=(12, 4))
plt.subplot(1, 3, 1)
plt.imshow(I_target, cmap='gray')
plt.title('I_target ')

plt.subplot(1, 3, 2)
plt.imshow(I_sim_initial, cmap='hot')
plt.title('I_sim_initial )')

plt.subplot(1, 3, 3)
plt.imshow( (I_sim_initial - I_target)**2 , cmap='viridis')
plt.title('Error^2 ')
plt.show()