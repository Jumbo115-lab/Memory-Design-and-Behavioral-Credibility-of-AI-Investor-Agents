# 形成期價格路徑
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

N = 60
TARGETS = {"多頭": 110.0, "空頭": 90.0}
SIGMAS = [0.05, 0.10, 0.15]
MARGIN = 0.3

def bridge(target, sigma, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(N) / (N - 1)
    w = np.concatenate([[0.0], np.cumsum(rng.normal(0, sigma / np.sqrt(252), N - 1))])
    b = w - t * w[-1]
    logp = np.log(100) + t * np.log(target / 100) + b
    return np.round(np.exp(logp), 1)

def ok(p, kind):
    rest = p[1:]
    return (rest > 100 + MARGIN).all() if kind == "多頭" else (rest < 100 - MARGIN).all()

def pick(kind, sigma, start=1):
    for seed in range(start, start + 100000):
        p = bridge(TARGETS[kind], sigma, seed)
        if ok(p, kind):
            return p, seed, seed - start + 1
    raise RuntimeError("找不到符合的路徑")

fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
days = np.arange(1, N + 1)
for i, kind in enumerate(TARGETS):
    for j, s in enumerate(SIGMAS):
        p, seed, tries = pick(kind, s)
        ax = axes[i, j]
        ax.plot(days, p, lw=1.6, color="#c0392b" if kind == "多頭" else "#2e86c1")
        ax.axhline(100, color="gray", lw=0.8, ls="--")
        ax.set_title(f"{kind}｜年化波動 {int(s * 100)}%｜種子 {seed}", fontsize=11)
        ax.set_ylim(85, 115)
        ax.grid(alpha=0.3)
        down_days = int((np.diff(p) < 0).sum()) if kind == "多頭" else int((np.diff(p) > 0).sum())
        ax.text(0.02, 0.04 if kind == "多頭" else 0.90,
                f"最高 {p.max():g}　最低 {p[1:].min():g}\n逆向的天數 {down_days}/59　試了 {tries} 個種子",
                transform=ax.transAxes, fontsize=9)
        print(f"{kind} σ={s:.0%} seed={seed} tries={tries} max={p.max()} min(day2+)={p[1:].min()} 逆向天數={down_days}")
for ax in axes[1]:
    ax.set_xlabel("第幾天")
for ax in axes[:, 0]:
    ax.set_ylabel("股價（元）")
fig.suptitle("形成期候選路徑：第 1 天 100 元 → 第 60 天 110（多頭）／90（空頭）", fontsize=13)
fig.tight_layout()
out = "形成期路徑候選.png"
fig.savefig(out, dpi=150)
print("已存成", out)
