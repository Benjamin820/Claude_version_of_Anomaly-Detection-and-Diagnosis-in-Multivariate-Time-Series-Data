"""補上論文評估:事件層級 Precision/Recall/F1、β 掃描、root cause recall@k、嚴重程度(S/M/L 通道)。

定義說明(論文沒有逐字定義,以下是我的選擇):
- 事件層級:一個異常事件只要在 [start, start+len] 內有任何警報就算偵測到(recall 分子);
  一段連續警報若與任何異常事件重疊,就算 true positive(precision 分子)。
  論文文字中的 "7/11、7/13" 也是事件計數的形式。
- 所有索引單位都是「segment 步數」(原始時間 / gap_time)。
"""
import numpy as np


def residual_matrix(matrix_dir, i, channel=0):
    """第 i 個 segment 的殘差平方矩陣 (n, n)。channel 0/1/2 = w=10/30/60。"""
    gt = np.load(f"{matrix_dir}/test_data/test_data_{i}.npy")[-1][channel]
    rec = np.load(f"{matrix_dir}/reconstructed_data/reconstructed_data_{i}.npy")[0][channel]
    return (gt - rec) ** 2


def anomaly_scores(res_fn, idx_range, theta):
    """異常分數 = 殘差矩陣中超過 theta 的元素個數。res_fn(i) -> (n,n) 殘差平方矩陣。"""
    return np.array([(res_fn(i) > theta).sum() for i in idx_range], dtype=float)


def load_events(csv_path, test_start, gap=10, spans=(10, 30, 90), index_base=1):
    """讀 test_anomaly.csv -> [(start, length, root_cause_ids_0based)],start 相對於 test 起點。
    原 evaluate.py 只解析 3 個 root cause 中的前 2 個,這裡 3 個都讀。
    index_base:csv 內 sensor 編號從 0 或 1 起算,請用訓練後的殘差矩陣確認(論文/原專案未說明)。
    spans 請依你的資料設定;原專案用 (10,30,90),論文合成資料寫的是 30/60/90。"""
    events = []
    with open(csv_path) as f:
        for r, line in enumerate(f):
            v = [int(x) for x in line.strip().split(",") if x != ""]
            L = spans[r % len(spans)] // gap
            start = v[0] // gap - test_start - L
            events.append((start, L, [x - index_base for x in v[1:]]))
    return events


def _segments(alarm):
    segs, i, n = [], 0, len(alarm)
    while i < n:
        if alarm[i]:
            j = i
            while j + 1 < n and alarm[j + 1]:
                j += 1
            segs.append((i, j))
            i = j + 1
        else:
            i += 1
    return segs


def event_prf(scores, events, tau):
    alarm = scores > tau
    segs = _segments(alarm)
    detected = sum(alarm[s:s + L + 1].any() for s, L, _ in events)
    tp = sum(any(a <= s + L and b >= s for s, L, _ in events) for a, b in segs)
    p = tp / len(segs) if segs else 0.0
    r = detected / len(events) if events else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


def sweep_beta(valid_scores, scores, events, betas=np.arange(1.0, 2.0001, 0.1)):
    """tau = beta * max(valid scores)。回傳 [(beta, P, R, F1), ...]。"""
    m = valid_scores.max()
    return [(float(b), *event_prf(scores, events, b * m)) for b in betas]


def choose_beta(valid_scores, valid_events, betas=np.arange(1.0, 2.0001, 0.1)):
    """論文做法:在「有標註異常的驗證期」上選使 F1 最大的 beta。
    注意:本專案的合成資料驗證期(8000~10000)沒有異常,無法這樣選;
    要嘗試的話得在驗證期也注入異常,否則 sweep_beta 的結果只能當敏感度分析(用測試集選 beta 會洩漏)。"""
    m = valid_scores.max()
    best = max(betas, key=lambda b: event_prf(valid_scores, valid_events, b * m)[2])
    return float(best)


def root_cause_recall_at_k(res_fn, event, theta, test_start, k=3):
    """事件期間內,每個 sensor(殘差矩陣的列)的壞元素數加總,取 top-k 與真實根因比對。"""
    s, L, gt = event
    row = None
    for j in range(s, s + L + 1):
        bad = (res_fn(j + test_start) > theta).sum(axis=1)
        row = bad if row is None else row + bad
    top = set(np.argsort(-row, kind="stable")[:k].tolist())
    return len(top & set(gt)) / len(gt)


def severity_report(scores_by_channel, taus, events):
    """每個事件在 S/M/L 三個通道是否偵測到。越多通道都偵測到 -> 越可能是長時間異常。"""
    rows = []
    for s, L, _ in events:
        rows.append([bool((sc[s:s + L + 1] > t).any()) for sc, t in zip(scores_by_channel, taus)])
    return rows
