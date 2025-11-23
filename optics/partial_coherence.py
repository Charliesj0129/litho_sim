# 在 optics/partial_coherence.py

import numpy as np
from scipy.fft import fft2, ifft2

def forward_Aj(M, pupil, source_point_rc):
    """
    執行單一模態 Aj 的前向運算。
    
    參數:
    M (np.ndarray): 光罩 (N, N)
    pupil (np.ndarray): 光瞳 (N, N)
    source_point_rc (tuple): (row, col) 格式的光源取樣點索引
    
    回傳:
    np.ndarray: 該模態的複數電場 (N, N)
    """
    (row, col) = source_point_rc
    N = M.shape[0]

    # 1. 光罩 M -> 頻率空間
    M_freq = fft2(M)
    
    # 2. 執行平移 (k - k_s)
    #    我們需要將 (row, col) 索引轉換為 np.roll 需要的 shift 量
    #    記住 FFT 的 [0,0] 點在左上角
    shift_rows = np.roll(np.arange(N), -row)[0]
    shift_cols = np.roll(np.arange(N), -col)[0]
    M_freq_shifted = np.roll(M_freq, shift=(shift_rows, shift_cols), axis=(0, 1))

    # 3. 乘上光瞳
    E_freq = M_freq_shifted * pupil
    
    # 4. 轉回真實空間
    E_field = ifft2(E_freq)
    
    return E_field

def calculate_intensity_partial_coherence(M, pupil, source_points_rc, weights):
    """
    計算部分相干光學系統的強度分佈。
    
    參數:
    M (np.ndarray): 光罩 (N, N)
    pupil (np.ndarray): 光瞳 (N, N)
    source_points_rc (list of tuples): 光源取樣點索引列表 [(row1, col1), (row2, col2), ...]
    weights (list of floats): 對應光源取樣點的權重列表 [w1, w2, ...]
    
    回傳:
    np.ndarray: 強度分佈 (N, N)
    """
    intensity = np.zeros_like(M, dtype=np.float64)
    
    for (source_point_rc, weight) in zip(source_points_rc, weights):
        E_field = forward_Aj(M, pupil, source_point_rc)
        intensity += weight * np.abs(E_field)**2
    
    return intensity

def adjoint_Aj(E_field_component, pupil, source_point_rc):
    """
    執行單一模態 Aj 的伴隨運算 (A_j^*)。
    
    參數:
    E_field_component (np.ndarray): 這是 (E_j ⊙ Δ) (N, N, complex)
    pupil (np.ndarray): 光瞳 (N, N)
    source_point_rc (tuple): (row, col) 格式的光源取樣點
    
    回傳:
    np.ndarray: 該模態對梯度的貢獻 (N, N, real)
    """
    (row, col) = source_point_rc
    N = pupil.shape[0]

    # 1. 輸入 -> F 空間
    E_comp_freq = fft2(E_field_component)
    
    # 2. 乘以光瞳 (共軛，但 pupil 是實數)
    E_comp_freq_filtered = E_comp_freq * pupil.conj() 
    
    # 3. 反向平移 (Adjoint of roll is inverse-roll)
    shift_rows = -row
    shift_cols = -col
    E_comp_freq_unrolled = np.roll(E_comp_freq_filtered, shift=(shift_rows, shift_cols), axis=(0, 1))

    # 4. 轉回真實空間
    M_grad_component_complex = ifft2(E_comp_freq_unrolled)
    
    # 5. 取實部
    return np.real(M_grad_component_complex)


def calculate_gradient_partial_coherence(M, pupil, source_points_rc, weights, I_target):
    """
    計算部分相干模型 J 對 M 的梯度 (∇J)。
    這是我們的 "PDE/ODE" 求解器所需要的。
    
    ∇J = 2 * Σ [ w_j * A_j*( (A_j M) ⊙ (I(M) - I_target) ) ]
    """
    N = M.shape[0]
    
    # --- 1. 正向傳播 (Forward Pass) ---
    #    (我們需要所有 E_j 和總強度 I_sim)
    E_fields = []
    I_sim = np.zeros((N,N), dtype=float)
    
    for (sp, w) in zip(source_points_rc, weights):
        E_j = forward_Aj(M, pupil, sp)
        E_fields.append(E_j)
        I_sim += w * np.abs(E_j)**2

    # --- 2. 計算誤差圖 (Error Map) ---
    Delta = I_sim - I_target
    
    # --- 3. 反向傳播 (Backward Pass) ---
    grad_total = np.zeros((N, N), dtype=float)
    
    for j, (sp, w) in enumerate(zip(source_points_rc, weights)):
        E_j = E_fields[j]
        
        # (a) 計算「伴隨源」
        #    adjoint_source = 2 * w * (E_j ⊙ Δ)
        #    (常數 2 可以被學習率吸收，但我們先照數學寫)
        adjoint_source_j = 2.0 * w * E_j * Delta
        
        # (b) 執行伴隨運算 A_j*
        grad_j = adjoint_Aj(adjoint_source_j, pupil, sp)
        
        grad_total += grad_j
        
    return grad_total