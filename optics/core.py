import numpy as np
from scipy.fft import fftfreq, fftshift

def create_k_grid(N, dx):
    """
    建立一個 2D 空間頻率網格 (kx, ky)，與 FFT 對齊。
    
    參數:
    N (int): 網格的像素點數 (N x N)
    dx (float): 空間中的像素大小 (例如 10e-9 公尺)
    
    回傳:
    (np.ndarray, np.ndarray): kx, ky 網格
    """
    df =1/(N * dx)
    # 2. 使用 fftfreq 產生 1D 的頻率座標
    # 提示: fftfreq(N) 會回傳 -0.5 到 0.5 之間的「像素」索引
    k_coords =   fftfreq(N, d=dx) 
    
    # 3. 使用 numpy 的 meshgrid 把它變成 2D 網格
    kx, ky = np.meshgrid(k_coords, k_coords)
    
    return kx, ky

def create_pupil(kx, ky, lambda_, NA):
    """
    根據給定的 k 網格建立一個圓形的孔徑函數 (Pupil Function)。
    
    參數:
    kx (np.ndarray): kx 頻率網格
    ky (np.ndarray): ky 頻率網格
    lambda_ (float): 波長 (例如 193e-9 公尺)
    NA (float): 數值孔徑 (Numerical Aperture)
    
    回傳:
    np.ndarray: 孔徑函數網格 (0 和 1 組成)
    """
    
    # 1. 計算 k 空間的最大半徑
    k_max = NA / lambda_
    
    # 2. 計算每個點的 k 空間半徑
    k_radius = np.sqrt(kx**2 + ky**2)
    
    # 3. 建立孔徑函數 (Pupili)
    #    直接比較 k_radius 和 k_max
    pupil = (k_radius <= k_max).astype(float)
    
    return pupil

def create_source_annular(kx, ky, lambda_, NA, sigma_inner, sigma_outer):
    """
    建立一個環形光源 (Annular Source)。
    
    參數:
    kx, ky (np.ndarray): k 空間網格
    lambda_ (float): 波長
    NA (float): 數值孔徑
    sigma_inner (float): 環形的內圈 sigma (例如 0.6)
    sigma_outer (float): 環形的外圈 sigma (例如 0.9)
    
    回傳:
    np.ndarray: 環形光源遮罩 (0 和 1 組成)
    """
    
    # 1. 計算 k_max (也就是 σ=1 所對應的 k 半徑)
    k_max = NA / lambda_
    
    # 2. 計算每個點的 k 半徑 (這我們在 pupil 函數做過)
    k_radius = np.sqrt(kx**2 + ky**2)
    
    # 3. 計算每個點的 "sigma" 半徑 (也就是正規化的 k 半徑)
    #    提示：如果 k_radius == k_max，那麼 sigma_radius 應該要等於 1
    sigma_radius = k_radius / k_max
    
    # 4. 建立環形 (boolean 遮罩)
    #    提示：我們需要 sigma_radius 介於 inner 和 outer 之間
    source_mask = ( (sigma_radius >= sigma_inner) & (sigma_radius <= sigma_outer) )
    
    return source_mask.astype(float)

def sample_source(source_mask, J):
    """
    從光源遮罩中隨機選取 J 個取樣點。
    
    參數:
    source_mask (np.ndarray): 光源遮罩 (0 或 1)
    J (int): 要取樣的點數 (模態數量)
    
    回傳:
    list[tuple]: 一個包含 J 個 (row, col) 索引的列表
    """
    
    # 1. 找到所有 "亮" 點 (值 > 0) 的索引
    #    提示：np.where() 或 np.argwhere() 很有用
    bright_indices = np.argwhere(source_mask > 0)
    
    # 2. 取得亮點的總數
    num_bright_points = len(bright_indices)
    
    # 3. 從 0 到 (num_bright_points - 1) 中隨機選取 J 個索引
    #    提示：np.random.choice() 是關鍵
    random_indices = np.random.choice(num_bright_points, size=J, replace=False)
    
    # 4. 從 bright_indices 中選出這些隨機點
    selected_points = bright_indices[random_indices]
    
    # 5. (可選) 將它們轉換為 (row, col) 元組的列表
    return [tuple(point) for point in selected_points]