import numpy as np 
import matplotlib.pyplot as plt

from optics.core import create_k_grid, create_pupil, create_source_annular, sample_source
from solvers.mcmc import solve_sa  # <--- 改用 MCMC 求解器

# --- 參數設定 ---
N = 128  # 為了讓 MCMC 跑快一點，我們先縮小網格到 128x128
dx = 20e-9 
lambda_ = 193e-9
NA = 0.85
sigma_inner = 0.5
sigma_outer = 0.9
J = 16

# --- 建立光學系統 ---
k_x, k_y = create_k_grid(N, dx)
pupil = create_pupil(k_x, k_y, lambda_, NA)
source = create_source_annular(k_x, k_y, lambda_, NA, sigma_inner, sigma_outer)
source_points_rc = sample_source(source, J=J)
weights = [1.0 / J] * J

# --- 建立目標與初始猜測 ---
M_target_1D = np.array([1 if (i // 8) % 2 == 0 else 0 for i in range(N)]) # 調整線寬以配合較小的 N
I_target = np.tile(M_target_1D, (N, 1))
M_init = I_target.copy() # 從目標開始微調

# --- 呼叫 MCMC 求解器 ---
# 參數調整建議：
# T_start: 初始溫度，決定了我們一開始有多"瘋狂"
# cooling_rate: 降溫速度，越接近 1 降得越慢
# iters: MCMC 需要很多步才能看到效果
# k_flip: 每次翻轉多少個像素
M_final, history = solve_sa(
    M_init, pupil, source_points_rc, weights, I_target,
    T_start=0.00001, 
    cooling_rate=0.995, 
    iters=2000, 
    k_flip=5
)

# --- 繪圖 ---
plt.plot(history)
plt.xlabel('Iteration')
plt.ylabel('Loss')
plt.title('MCMC (Simulated Annealing) History')
plt.grid(True)

plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1)
plt.imshow(I_target, cmap='gray')
plt.title('Target')
plt.subplot(1, 3, 2)
plt.imshow(M_init, cmap='gray')
plt.title('Initial Mask')
plt.subplot(1, 3, 3)
plt.imshow(M_final, cmap='gray', vmin=0, vmax=1)
plt.title('MCMC Optimized Mask (Binary)')
plt.show()