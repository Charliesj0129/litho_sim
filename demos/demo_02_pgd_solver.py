import numpy as np 
import matplotlib.pyplot as plt

# 1. 導入我們需要的 "核心" 函數
from optics.core import create_k_grid, create_pupil, create_source_annular, sample_source
# 2. 導入 "部分相干" 模組 (包含模型和梯度)
from optics.partial_coherence import calculate_intensity_partial_coherence, calculate_gradient_partial_coherence
# 3. 導入 "求解器"
from solvers.pgd import solve_pgd

# --- 參數設定 ---
N = 256 
dx = 10e-9 # 10 nm 像素
lambda_ = 193e-9 # 193 nm DUV
NA = 0.85 # 數值孔徑
sigma_inner = 0.6 # 環形光源內圈 (單位less)
sigma_outer = 0.9 # 環形光源外圈 (單位less)
J = 16 # 使用 16 個模態 (取樣點)

# --- 步驟 1: 建立光學系統 (Pupil 和 Source) ---
k_x, k_y = create_k_grid(N, dx)

# 【修正 1】create_pupil 接收 kx, ky, 而不是 N, dx
pupil = create_pupil(k_x, k_y, lambda_, NA)

# 【修正 2】create_source_annular 接收 NA
source = create_source_annular(k_x, k_y, lambda_, NA, sigma_inner, sigma_outer)

# --- 步驟 2: 建立光源取樣點 (J=16) ---
# 【修正 3】sample_source 只回傳 list[tuple]，我們需要手動建立 weights
source_points_rc = sample_source(source, J=J)
weights = [1.0 / J] * J # 每個點的權重都是 1/J

# --- 步驟 3: 建立 "目標" 和 "初始猜測" (最關鍵的修正) ---

# (a) 建立一個 "完美的" 16x16 線條圖案 (M_target)
M_target_1D = np.array([1 if (i // 16) % 2 == 0 else 0 for i in range(N)])
M_target = np.tile(M_target_1D, (N, 1))

# (b) 【修正 4】我們的 "目標強度" I_target *就是* 這個完美圖案
I_target = M_target

# (c) 我們的 "初始光罩" M_init 可以從 M_target 開始
M_init = M_target.copy()
# M_init = np.random.rand(N,N) # 或者從隨機開始也行

# --- 步驟 4: 呼叫 "ODE/PDE 求解器" ---
learning_rate = 1.0 # 學習率 (η)
iters = 100 # 迭代次數 (時間 T)

# 【修正 5】solve_pgd 的參數必須完全匹配我們在 solvers/pgd.py 中的定義
M_final, history = solve_pgd(
    M_init, 
    pupil, 
    source_points_rc, 
    weights, 
    I_target, 
    learning_rate, 
    iters
)

# --- 步驟 5: 繪製結果 ---

# 【修正 6】plt.plot 只需要 history 列表
plt.plot(history, '-o') 
plt.xlabel('Iteration (per 10 steps)')
plt.ylabel('Loss')
plt.title('PGD Optimization History')
plt.grid(True)

plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1)
plt.imshow(I_target, cmap='gray')
plt.title('I_target ')

plt.subplot(1, 3, 2)
plt.imshow(M_init, cmap='gray')
plt.title('M_init')

plt.subplot(1, 3, 3)
plt.imshow(M_final, cmap='gray')
plt.title('M_final ')
plt.show()