# 圖 2
import csv, re, sys, logging, matplotlib
matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Times New Roman", "Liberation Serif", "PMingLiU", "MingLiU", "Noto Serif CJK TC", "serif"]
plt.rcParams["mathtext.fontset"] = "stix"
src = sys.argv[1] if len(sys.argv) > 1 else "../docs/report/表2_主要結果.csv"
out = sys.argv[2] if len(sys.argv) > 2 else "../docs/report/圖2_黑白版.png"
rows = list(csv.DictReader(open(src, encoding="utf-8-sig")))
lab, r, lo, hi = [], [], [], []
for row in rows:
    a, b, c = map(float, re.findall(r"[\d.]+", row["比值"]))
    lab.append(row["組別"].replace("（", " (").replace("）", ")")); r.append(a); lo.append(b); hi.append(c)
n = len(lab); y = list(range(n - 1, -1, -1))
top = n - 0.35
fig, ax = plt.subplots(figsize=(7.7, 5.1), dpi=300)
ax.fill_between([2.63, 4.05], -0.6, top, color="#ececec", lw=0, zorder=0)
for v in (2.63, 4.05): ax.plot([v, v], [-0.6, top], color="black", lw=1.2, zorder=1)
ax.plot([1, 1], [-0.6, top], color="black", lw=0.9, ls=(0, (4, 3)), zorder=1)
for yi, a, l, h in zip(y, r, lo, hi):
    ax.errorbar(a, yi, xerr=[[a - l], [h - a]], fmt="o", color="black", ms=8, capsize=4, lw=1.3, zorder=3)
    if h < 1: ax.text(l - 0.07, yi, f"{a:.2f}", va="center", ha="right", fontsize=13)
    else: ax.text(h + 0.07, yi, f"{a:.2f}", va="center", fontsize=13)
for x, t, dy in [(1, "1 = 無處分效果", 0.55), (2.63, "台灣散戶整體\n2.63 倍", 0.95), (4.05, "個人平均\n4.05 倍", 0.95)]:
    ax.annotate(t, xy=(x, top), xytext=(x, top + dy), ha="center", va="bottom", fontsize=13,
                arrowprops=dict(arrowstyle="->", lw=1, color="black"), annotation_clip=False)
ax.set_yticks(y); ax.set_yticklabels(lab, fontsize=13)
ax.set_xticks([0, 1, 2, 3, 4]); ax.tick_params(axis="x", labelsize=13)
ax.set_xlim(0, 4.3); ax.set_ylim(-0.6, top)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
for s in ["left", "bottom"]: ax.spines[s].set_linewidth(1.2)
fig.tight_layout()
fig.savefig(out, facecolor="white", bbox_inches="tight", pad_inches=0.15)
print(out)
