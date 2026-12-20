# 測試期價格路徑
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
for f in ["Microsoft JhengHei", "WenQuanYi Zen Hei", "Noto Sans CJK TC", "PingFang TC"]:
    if any(f == x.name for x in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False

SIGMA = 0.10
ANCHOR_DAYS = [1, 20, 40, 60]

def segment(p0, p1, n, rng):
    t = np.arange(n + 1) / n
    w = np.concatenate([[0.0], np.cumsum(rng.normal(0, SIGMA / np.sqrt(252), n))])
    b = w - t * w[-1]
    return np.exp(np.log(p0) + t * np.log(p1 / p0) + b)

def path(amp, up_first, seed):
    rng = np.random.default_rng(seed)
    hi, lo = 100 * (1 + amp), 100 * (1 - amp)
    anchors = [100, hi, lo, 100] if up_first else [100, lo, hi, 100]
    out = [100.0]
    for k in range(3):
        n = ANCHOR_DAYS[k + 1] - ANCHOR_DAYS[k]
        out += list(segment(anchors[k], anchors[k + 1], n, rng)[1:])
    return np.round(np.array(out), 1), hi, lo

def pick(amp, up_first):
    for seed in range(1, 100000):
        p, hi, lo = path(amp, up_first, seed)
        if abs(p.max() - hi) < 0.05 and abs(p.min() - lo) < 0.05:
            return p, seed
    raise RuntimeError

fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True)
days = np.arange(1, 61)
for i, (name, amp) in enumerate([("盤整", 0.05), ("高波動", 0.10)]):
    for j, up in enumerate([True, False]):
        p, seed = pick(amp, up)
        ax = axes[i, j]
        gain = p > 100
        ax.plot(days, p, lw=1.6, color="#555")
        ax.fill_between(days, 100, p, where=gain, color="#c0392b", alpha=0.25, label="賺錢的日子")
        ax.fill_between(days, 100, p, where=p < 100, color="#2e86c1", alpha=0.25, label="賠錢的日子")
        ax.axhline(100, color="gray", lw=0.8, ls="--")
        for d in ANCHOR_DAYS[1:3]:
            ax.axvline(d, color="gray", lw=0.6, ls=":")
        ax.set_ylim(88, 112)
        ax.grid(alpha=0.3)
        ax.set_title(f"{name} ±{int(amp * 100)}%｜{'先漲後跌' if up else '先跌後漲'}｜種子 {seed}", fontsize=11)
        n_gain, n_loss = int((p[1:] > 100).sum()), int((p[1:] < 100).sum())
        ax.text(0.02, 0.04, f"第 2～60 天：賺錢 {n_gain} 天、賠錢 {n_loss} 天", transform=ax.transAxes, fontsize=9)
        print(f"{name} {'先漲' if up else '先跌'} seed={seed} 賺{n_gain} 賠{n_loss} max={p.max()} min={p.min()}")
axes[0, 0].legend(loc="upper right", fontsize=8)
for ax in axes[1]:
    ax.set_xlabel("第幾天")
for ax in axes[:, 0]:
    ax.set_ylabel("股價（元）")
fig.suptitle("測試期候選路徑：100 → 第 20 天轉折 → 第 40 天轉折 → 第 60 天回到 100", fontsize=13)
fig.tight_layout()
fig.savefig("測試期路徑候選.png", dpi=150)
print("已存成 測試期路徑候選.png")
