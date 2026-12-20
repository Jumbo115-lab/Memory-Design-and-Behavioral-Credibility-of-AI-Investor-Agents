# 重複執行一致性與持有比例
import sys, pandas as pd
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "../data/main_20261208/大表.csv", encoding="utf-8-sig")
d = d[d.phase == "測試期"].copy(); d["ai"] = d.persona + d.agent.astype(str)
k = ["ai", "arm", "path", "rep"]
r = d.groupby(k).sell.max().rename("sold").reset_index().merge(d[d.sell == 1][k + ["day", "ret_pct"]], on=k, how="left")
w = r.pivot_table(index=["ai", "arm", "path"], columns="rep", values=["sold", "day"], aggfunc="first")
print(f"(1) 兩次執行「有無賣出」相同：{(w[('sold', 1)] == w[('sold', 2)]).mean():.1%}（{len(w)} 組）")
b = w[(w[("sold", 1)] == 1) & (w[("sold", 2)] == 1)]; dd = (b[("day", 1)] - b[("day", 2)]).abs()
print(f"    兩次皆賣出 {len(b)} 組：賣出日差中位數 {dd.median():.0f} 天；同日 {(dd == 0).mean():.1%}；3 天內 {(dd <= 3).mean():.1%}")
s = d[d.sell == 1]
for name, x in [("虧損時賣出", s[s.ret_pct < 0].ret_pct), ("獲利時賣出", s[s.ret_pct > 0].ret_pct)]:
    print(f"(2) {name} n={len(x)}：中位數 {x.median():.1f}%，四分位 {x.quantile(.25):.1f}% ～ {x.quantile(.75):.1f}%")

LAB = {"M1": "M1", "M0": "M0", "M3": "M2", "M4": "M3", "M5": "M4", "M6": "M5"}
sd = d[d.sell == 1].groupby(k).day.min().rename("sd")
q = d.groupby(k).day.max().rename("last").to_frame().join(sd).reset_index(); q["sd"] = q.sd.fillna(999)
for t in (10, 20, 40, 59): q[f"第{t}天"] = (q.sd > t) * 100.0
cols = [c for c in q.columns if c.startswith("第")]
g = q.groupby("arm")[cols].mean().rename(index=LAB).loc[["M1", "M0", "M2", "M3", "M4", "M5"]]
print("(3) 仍持有比例（%）\n", g.round(1)); print("    組間最大差距：", (g.max() - g.min()).round(1).to_dict())
gr = q.groupby(["arm", "rep"])[cols].mean()
print("    同組兩次執行差距：\n", (gr.xs(1, level="rep") - gr.xs(2, level="rep")).abs().rename(index=LAB).round(1))
print("    第 40 天依路徑：\n", q.groupby(["path", "arm"])["第40天"].mean().unstack().rename(columns=LAB).round(1))
