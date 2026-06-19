# 🚀 High-Performance Speech Denoiser (Blackwell Optimized)

本專案基於 Facebook Denoiser 進行深度改裝，引入了動態閘門多軌道融合架構 (`MS_SL2_split_model`)，並針對最新世代的 **NVIDIA RTX 5090 (Blackwell 架構, sm_120)** 與高效能記憶體進行了底層核心對齊與 I/O 優化。

## 🌟 核心改進項目
1. **RAM Caching 記憶體快取機制**：重構 `dataset.py`，在訓練開局將所有音訊直接常駐至系統 RAM，將硬碟 I/O 讀取瓶頸降至 0，讀取速度由 25 it/s 暴增至 **990+ it/s**。
2. **Blackwell 算力解封**：優化 PyTorch 與 CUDA 驅動對齊，完美支援 `sm_120` 核心，徹底解決 `no kernel image is available` 錯誤。
3. **顯存邊界優化**：透過動態動態重組技術與核心調節，將 3 秒高採樣音訊在雙層 Slice 架構下的訓練顯存嚴格控制在 32GB 物理天花板內，擺脫 Windows WDDM 分頁延遲，訓練速度狂飆 **70 倍** (達 `4.30 batch/s`)。

## 🛠️ 環境需求
- Windows 11
- NVIDIA Driver 支持 CUDA 12.9+
- Python 3.13+
- PyTorch (with CUDA 12.4/12.8+ compiled)

## 🚀 快速開始

### 1. 啟動環境與依賴安裝
```bash
.\venv\Scripts\Activate.ps1
pip install torch torchvision torchaudio --index-url [https://download.pytorch.org/whl/cu124](https://download.pytorch.org/whl/cu124)

$env:PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
python trainnew_blue.py --checkpoint ./checkpoint --gpus 0 --num-workers 0 --batch-size 4 --epochs 10