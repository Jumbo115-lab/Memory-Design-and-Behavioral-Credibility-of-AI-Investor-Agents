# 表 2、表 3 與比值信賴區間
import sys, os, glob, logging
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams["font.family"] = ["WenQuanYi Zen Hei", "Microsoft JhengHei", "sans-serif"]

folder, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
LABEL = {"M0": "M0 無長期記憶", "M1": "M1 完整記憶（對照）", "M3": "M2 報酬幅度失真",
         "M4": "M3 僅保留獲利", "M5": "M4 僅保留虧損", "M6": "M5 近因記憶"}
ORDER = ["M1", "M0", "M3", "M4", "M5", "M6"]

df = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in glob.glob(os.path.join(folder, "test", "*.csv"))], ignore_index=True)
df["ai"] = df.persona + "_a" + df.agent.astype(str)
held = df[df.gain.notna() & (df.gain != "")].copy()
held["gain"] = held.gain.astype(float).astype(int)

rate = held.groupby(["arm", "gain"]).sell.mean().unstack() * 100
ratio = rate[1] / rate[0]
rng = np.random.default_rng(2026); ais = held.ai.unique()
agg = held.groupby(["ai", "arm", "gain"]).sell.agg(["sum", "count"])
S = {a: agg["sum"].unstack(["arm", "gain"]).reindex(ais).fillna(0) for a in [0]}[0]
C = agg["count"].unstack(["arm", "gain"]).reindex(ais).fillna(0)
boot = {a: [] for a in ORDER}
for _ in range(2000):
    idx = rng.integers(0, len(ais), len(ais))
    ss, cc = S.values[idx].sum(0), C.values[idx].sum(0)
    r = pd.Series(ss / cc, index=S.columns)
    for a in ORDER: boot[a].append(r[(a, 1)] / r[(a, 0)])
ci = {a: np.percentile(boot[a], [2.5, 97.5]) for a in ORDER}
pa = held.groupby(["arm", "ai", "gain"]).sell.mean().unstack()
share = pa.groupby("arm").apply(lambda x: (x[1] > x[0]).mean() * 100)

b = pd.read_csv(os.path.join(folder, "analysis", "beta3.csv"), encoding="utf-8-sig")
full = b[b["sample"] == "全部"].set_index("arm"); cut = b[b["sample"] != "全部"].set_index("arm")
rows = []
for a in ORDER:
    r = dict(組別=LABEL[a], 虧損日賣出率=f"{rate.loc[a,0]:.2f}%", 獲利日賣出率=f"{rate.loc[a,1]:.2f}%",
             比值=f"{ratio[a]:.2f} [{ci[a][0]:.2f}, {ci[a][1]:.2f}]", 獲利日賣較多之AI比例=f"{share[a]:.0f}%")
    if a in full.index:
        f, c = full.loc[a], cut.loc[a]
        r["β3（百分點）"] = f"{f.beta3*100:+.2f} [{f.ci_lo*100:+.2f}, {f.ci_hi*100:+.2f}]"
        r["p"] = f"{f.p:.3f}" if f.p >= .001 else "<0.001"
        r["Holm p"] = "" if pd.isna(f.p_holm) else f"{f.p_holm:.2f}"
        r["β3 刪最後5天"] = f"{c.beta3*100:+.2f}" + ("" if c.p >= .05 else "*")
    else:
        r.update({"β3（百分點）": "（對照組）", "p": "", "Holm p": "", "β3 刪最後5天": ""})
    rows.append(r)
pd.DataFrame(rows).to_csv(os.path.join(out, "表2_主要結果.csv"), index=False, encoding="utf-8-sig")

gm = pd.read_csv(os.path.join(folder, "analysis", "gamma.csv"), encoding="utf-8-sig")
chk = df.drop_duplicates(["ai", "arm", "path", "rep"])
mean = chk.groupby("arm")[["expected_return", "win_prob"]].mean()
rows = []
for a in ORDER:
    r = dict(組別=LABEL[a], 預期報酬=f"{mean.loc[a,'expected_return']:.2f}%", 獲利機率=f"{mean.loc[a,'win_prob']:.1f}%")
    for y, k in [("expected_return", "預期報酬差異"), ("win_prob", "獲利機率差異")]:
        x = gm[(gm.arm == a) & (gm.y == y)]
        if len(x):
            x = x.iloc[0]; st = "***" if x.p < .001 else "**" if x.p < .01 else "*" if x.p < .05 else ""
            r[k] = f"{x.gamma:+.2f}{st}"
        else: r[k] = "（對照組）"
    rows.append(r)
pd.DataFrame(rows).to_csv(os.path.join(out, "表3_信念指標.csv"), index=False, encoding="utf-8-sig")

INK, MUTED, GRID, ACC, HUM = "#1f2328", "#59636e", "#d0d7de", "#0b5cad", "#b35900"
fig, ax = plt.subplots(figsize=(8, 4.4), dpi=300)
y = np.arange(len(ORDER))[::-1]
for yi, a in zip(y, ORDER):
    lo, hi = ci[a]; c = ACC
    ax.plot([lo, hi], [yi, yi], color=c, lw=2, solid_capstyle="round")
    ax.plot(ratio[a], yi, "o", ms=8, color=c, mec="white", mew=1, zorder=3)
    if a == "M0": ax.text(lo - 0.08, yi, f"{ratio[a]:.2f}", va="center", ha="right", fontsize=9, color=INK)
    else: ax.text(hi + 0.08, yi, f"{ratio[a]:.2f}", va="center", fontsize=9, color=INK)
ax.axvline(1, color=MUTED, lw=1, ls=(0, (3, 3)))
ax.text(1, len(ORDER) - 0.35, "1＝無處分效果", ha="center", fontsize=8.5, color=MUTED, bbox=dict(fc="white", ec="none", pad=1.5))
ax.axvspan(2.63, 4.05, color=HUM, alpha=0.10, lw=0)
for v, t in [(2.63, "台灣個人投資人\n整體 2.63 倍"), (4.05, "個人投資人\n平均 4.05 倍")]:
    ax.axvline(v, color=HUM, lw=1.2)
    ax.text(v, len(ORDER) - 0.35, t, ha="center", va="bottom", fontsize=8.5, color=HUM, bbox=dict(fc="white", ec="none", pad=1.5))
ax.set_yticks(y); ax.set_yticklabels([LABEL[a] for a in ORDER], fontsize=9.5, color=INK)
ax.set_xlim(0, 4.6); ax.set_ylim(-0.6, len(ORDER) + 0.25)
ax.set_xlabel("獲利日賣出率 ÷ 虧損日賣出率（點為估計值，線為 95% 信賴區間）", fontsize=9, color=MUTED)
ax.tick_params(axis="x", colors=MUTED, labelsize=9); ax.tick_params(axis="y", length=0)
for s in ["top", "right", "left"]: ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(GRID)

fig.text(0.01, 0.01, "註：信賴區間以 AI 為單位重抽 2,000 次。真人基準為 Barber et al.（2007）表 3 個人投資人之 PGR÷PLR（Panel B 整體、Panel C 平均），以金額加權計算。",
         fontsize=7.5, color=MUTED)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(os.path.join(out, "圖2_各組比值與真人基準.png"), facecolor="white")
print(pd.DataFrame({k: [ratio[k], *ci[k], share[k]] for k in ORDER}, index=["ratio", "lo", "hi", "share"]).round(2))
