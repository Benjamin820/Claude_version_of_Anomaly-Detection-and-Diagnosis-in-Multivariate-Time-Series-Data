"""MSCRED 評估:異常分數曲線 + 事件層級 P/R/F1 + root cause recall@3 + S/M/L 嚴重程度。

與原版的差異:
- 補上 P/R/F1、root cause recall@k、三個通道(w=10/30/60)的嚴重程度判讀
- 3 個 root cause 全部解析(原版 range(len-1) 漏掉最後一個)
- argparse 的浮點參數型別修正(原本 type=int)
- 不再 import torch(原本只為了一個沒用到的 criterion)
"""
import argparse
import os
import numpy as np
import matplotlib.pyplot as plt

try:                                   # 從專案根目錄執行 / 當成模組
    from utils.metrics import (load_events, event_prf, sweep_beta,
                               root_cause_recall_at_k, severity_report)
except ImportError:                    # 在 utils/ 內執行(notebook 或 python evaluate.py)
    from metrics import (load_events, event_prf, sweep_beta,
                         root_cause_recall_at_k, severity_report)

parser = argparse.ArgumentParser(description='MSCRED evaluation')
parser.add_argument('--thred_broken', type=float, default=0.005, help='broken pixel thred')
parser.add_argument('--alpha', type=float, default=1.5,
                    help='beta in the paper: tau = alpha * max valid anomaly score')
parser.add_argument('--valid_start_point', type=int, default=8000)
parser.add_argument('--valid_end_point', type=int, default=10000)
parser.add_argument('--test_start_point', type=int, default=10000)
parser.add_argument('--test_end_point', type=int, default=20000)
parser.add_argument('--gap_time', type=int, default=10, help='gap time between each segment')
parser.add_argument('--matrix_data_path', type=str, default='./data/matrix_data/')
parser.add_argument('--anomaly_csv', type=str, default='./data/test_anomaly.csv')
parser.add_argument('--anomaly_spans', type=str, default='10,30,90',
                    help='每列異常的持續時間(循環使用);原專案 10,30,90,論文合成資料寫 30,60,90')
parser.add_argument('--index_base', type=int, default=1,
                    help='test_anomaly.csv 的 sensor 編號從 0 或 1 起算(請自行確認)')
parser.add_argument('--sweep', action='store_true',
                    help='印出 beta=1.0~2.0 的 P/R/F1(只能當敏感度分析,不可用測試集選 beta)')
parser.add_argument('--output', type=str, default='./outputs/anomaly_score.jpg')
args = parser.parse_args()
print(args)

thred_b, alpha, gap = args.thred_broken, args.alpha, args.gap_time
valid_start, valid_end = args.valid_start_point // gap, args.valid_end_point // gap
test_start, test_end = args.test_start_point // gap, args.test_end_point // gap
spans = tuple(int(x) for x in args.anomaly_spans.split(','))

matrix_dir = args.matrix_data_path
if not os.path.isdir(matrix_dir) and os.path.isdir('./utils/data/matrix_data/'):
    matrix_dir = './utils/data/matrix_data/'
csv_path = args.anomaly_csv
if not os.path.isfile(csv_path) and os.path.isfile('./utils/data/test_anomaly.csv'):
    csv_path = './utils/data/test_anomaly.csv'

# ---- 1. 載入真實 / 重建矩陣,算 3 個通道的殘差平方 ----
errs = []                                            # 每個元素 (3, n, n)
for i in range(valid_start, test_end):
    gt = np.load(os.path.join(matrix_dir, 'test_data', 'test_data_%d.npy' % i))[-1]          # (3,n,n) 最後一步
    rec = np.load(os.path.join(matrix_dir, 'reconstructed_data', 'reconstructed_data_%d.npy' % i))[0]  # (3,n,n)
    errs.append(np.square(gt - rec))
errs = np.array(errs)                                # (N, 3, n, n)

# ---- 2. 異常分數 = 殘差 > theta 的元素個數(每個通道各一條) ----
scores = (errs > thred_b).sum(axis=(2, 3)).astype(float)     # (N, 3)
nv = valid_end - valid_start
valid_scores, test_scores = scores[:nv], scores[nv:]         # 通道 0/1/2 = w=10/30/60
taus = [alpha * valid_scores[:, c].max() for c in range(3)]

# ---- 3. 事件、指標 ----
events = load_events(csv_path, test_start, gap, spans, args.index_base)
p, r, f1 = event_prf(test_scores[:, 0], events, taus[0])
print('\n[異常偵測, w=10 通道] tau=%.1f (alpha=%.2f)  Precision=%.3f  Recall=%.3f  F1=%.3f'
      % (taus[0], alpha, p, r, f1))
print('  註:alpha(論文的 beta)固定;本合成資料的驗證期沒有異常,無法照論文用 F1 選 beta。')

if args.sweep:
    print('\n[beta 敏感度分析 (w=10)]')
    for b, pp, rr, ff in sweep_beta(valid_scores[:, 0], test_scores[:, 0], events):
        print('  beta=%.1f  P=%.3f  R=%.3f  F1=%.3f' % (b, pp, rr, ff))

res_fn = lambda i: errs[i - valid_start][0]          # i 為絕對 segment 編號,取 w=10 通道
rc = [root_cause_recall_at_k(res_fn, e, thred_b, test_start, k=3) for e in events]
print('\n[Root cause recall@3] 各事件:', ['%.2f' % x for x in rc], ' 平均 %.3f' % np.mean(rc))

sev = severity_report([test_scores[:, c] for c in range(3)], taus, events)
print('\n[嚴重程度] 各事件在 S(w=10) / M(w=30) / L(w=60) 是否偵測到:')
for k, (e, row) in enumerate(zip(events, sev)):
    print('  事件%d (長度 %d 步): S=%s M=%s L=%s' % (k + 1, e[1], *row))

# ---- 4. 畫圖(w=10 通道) ----
fig, axes = plt.subplots()
axes.plot(test_scores[:, 0], color='black', linewidth=2)
axes.plot(np.full(test_end - test_start, taus[0]), color='black', linestyle='--', linewidth=2)
for s, L, _ in events:
    axes.axvspan(s, s + L, color='red', linewidth=2)
plt.xlabel('Test Time', fontsize=25)
plt.ylabel('Anomaly Score', fontsize=25)
axes.spines['right'].set_visible(False)
axes.spines['top'].set_visible(False)
fig.subplots_adjust(bottom=0.25, left=0.25)
plt.title('MSCRED', size=25)
os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
plt.savefig(args.output)
plt.show()
