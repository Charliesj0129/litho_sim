import numpy as np
from scipy.ndimage import distance_transform_edt

def calculate_epe(I_sim, I_target, threshold=0.3):
    """
    計算邊緣放置誤差 (Edge Placement Error, EPE)。
    
    參數:
    I_sim: 模擬的晶圓影像 (強度分佈)
    I_target: 目標影像 (0 或 1)
    threshold: 光阻閾值 (預設 0.3，強度大於此值視為曝光)
    
    回傳:
    epe_score: 平均邊緣誤差 (像素單位)
    """
    # 1. 二值化晶圓影像 (模擬光阻顯影)
    #    大於閾值 = 1 (亮/被蝕刻), 小於 = 0 (暗/保留)
    #    (注意：這裡假設是正型光阻或根據具體製程定義)
    I_wafer = (I_sim >= threshold).astype(int)
    Target_binary = (I_target >= 0.5).astype(int)
    
    # 2. 計算差異區域 (XOR)
    #    這些區域是 "本來該亮卻暗" 或 "本來該暗卻亮" 的地方
    diff = I_wafer != Target_binary
    
    # 如果完全沒有差異，EPE 為 0
    if not np.any(diff):
        return 0.0
        
    # 3. 使用距離變換 (Distance Transform)
    #    計算目標邊緣的距離圖。
    #    distance_transform_edt 計算每個像素到最近的 "0" (背景) 的距離
    #    我們對 Target 及其反相做計算，找出邊緣附近的距離場
    
    # 找出目標的邊緣 (透過形態學或簡單的邊緣偵測)
    # 簡單做法：利用差異區域內的像素，去算它離最近的目標邊界有多遠
    
    # 計算 Target 的邊界圖
    # dist_map: 每個像素離最近的 Target 邊界的距離
    dist_in = distance_transform_edt(Target_binary)
    dist_out = distance_transform_edt(1 - Target_binary)
    dist_map = dist_in + dist_out
    
    # 我們只關心 "邊緣" 附近的誤差。
    # 近似算法：計算所有錯誤像素 (diff) 到目標邊界的平均距離
    
    # 為了更精確，通常只計算 diff 區域邊界的距離，但做為專題 MVP，
    # 計算 "錯誤區域內的平均距離偏移" 是一個很好的 EPE 近似。
    
    # 稍微修正：標準 EPE 是算 contour 之間的距離。
    # 這裡我們用 "錯誤像素到目標邊界的平均距離" 作為 EPE 指標。
    
    # 找出 Target 的邊界 (0和1交界處)
    # 這裡我們簡化：計算 diff 區域中，每個點距離 Target 邊界的距離總和，除以邊界長度
    # 但更簡單的物理意義：L1 Error (總亮度差) 其實對應 CD Error。
    
    # 讓我們用最穩健的方法：利用 XOR 區域的平均寬度
    # EPE approx = Total Error Area / Total Edge Length
    
    error_area = np.sum(diff)
    
    # 計算目標圖案的邊長 (像素數)
    gy, gx = np.gradient(Target_binary.astype(float))
    edge_pixels = np.sum(np.hypot(gx, gy) > 0.1)
    
    if edge_pixels == 0:
        return 0.0
        
    epe_score = error_area / edge_pixels
    
    return epe_score