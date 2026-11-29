# 與論文(MSCRED, AAAI 2019, Eq. 3/4/6)對齊的修改

## 模型
- `model/mscred.py`
  - Attention 改為論文 Eq. 4:每個時間步一個純量權重 α(最後一步 hidden state 與各步 hidden state 的內積 / χ,χ=5.0),
    **對時間步** softmax,再對 5 張 feature map 加權和。
    (原版:逐元素相乘、softmax 沒指定 dim(4D 預設對 channel)、對空間維度做 matmul、直接沿時間加總)
  - `Conv_LSTM.last_alpha` 保存各層 α,方便檢查是否退化成 one-hot。
  - 單層 ConvLSTM 需要知道 feature map 邊長(用 `_enc_sizes(n)` 計算,n=30)。
- `model/convolution_lstm.py`
  - peephole 權重 Wci/Wcf/Wco 改為 `nn.Parameter`(原版是 `torch.zeros` 普通 tensor,永遠為 0、不會被訓練)。
  - 不再寫死 `"cuda"`;初始 state 跟著輸入的 device(CPU / GPU 皆可)。
  - 沿時間逐步遞迴,回傳 5 個時間步的 hidden state。

## 評估
- `utils/metrics.py`(新增):事件層級 Precision/Recall/F1、β 掃描、root cause recall@k、S/M/L 嚴重程度。
- `utils/evaluate.py`:改用 metrics;3 個 root cause 全部解析;argparse 浮點型別修正;不再 import torch。
  新增參數 `--anomaly_spans --index_base --sweep --anomaly_csv --output`。

## 其他
- `main.py`:`test()` 明確接收 device、自動建立 `reconstructed_data/` 與 `checkpoints/`;新增 `check_attention()`;
  loss 累加改用 `.item()`。
- `utils/data.py`:自動偵測資料目錄(`./data/matrix_data/` 或 `./utils/data/matrix_data/`)。

## 已知限制
- 本合成資料的驗證期(8000~10000)沒有異常,無法照論文「在驗證期上最大化 F1 選 β」;`--alpha`(β)固定為 1.5。
  `--sweep` 只能當敏感度分析,不可用測試集選 β。
- 事件層級 P/R/F1 的定義是自行選擇(論文未逐字定義)。
- csv 中 sensor 編號從 0 或 1 起算請用 `--index_base` 確認;事件長度請用 `--anomaly_spans` 設定
  (原專案 10,30,90;論文合成資料寫 30,60,90)。
- `main.ipynb` / `utils/*.ipynb` 未更新,請用 `main.py` 與 `utils/*.py`。
- loss 仍用 MSE(論文為平方 Frobenius 範數總和,僅差常數倍)。
