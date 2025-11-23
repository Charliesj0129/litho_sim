# litho_sim

簡單的光學微影 (lithography) 模擬與原型：包含部分相干源模型、投影光學 (pupil)、以及兩種掩模優化方法（梯度式 PGD 與模擬退火 MCMC）。用於快速驗證圖案轉移與基本 OPC 效果。

## 結構
- `optics/`: k 空間網格、pupil、環形光源與部分相干模擬。
- `solvers/`: PGD 梯度下降與 MCMC (模擬退火) 優化器。
- `metrics/`: EPE 計算與示範分析腳本。
- `demos/`: 三個最小可運行的範例腳本。
- `.venv/`: 本地虛擬環境（不需提交）。

## 快速開始
```bash
python -m venv .venv
.venv\\Scripts\\activate      # Windows PowerShell
pip install -r requirements.txt
```

執行範例：
```bash
python demos/demo_01_coherent_imaging.py      # 簡單相干成像
python demos/demo_02_pgd_solver.py            # PGD 掩模優化
python demos/demo_03_mcmc_solver.py           # MCMC / SA 掩模優化
python metrics/analysis_demo.py               # L 型圖案的 EPE 比較
```

## 需求
詳見 `requirements.txt`，主要依賴 `numpy`, `scipy`, `matplotlib`。

## 備註
- `optics.partial_coherence` 與 `solvers` 模組假設輸入掩模為方形矩陣且已正規化至 0–1。
- 範例中參數（網格大小、NA、光源 sigma 等）可依需求調整；建議先從較小網格開始驗證。
