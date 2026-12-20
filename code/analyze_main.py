# 主要迴歸與信念指標分析
import glob, os, sys
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

folder = sys.argv[1] if len(sys.argv) > 1 else "results_main"
out = os.path.join(folder, "analysis"); os.makedirs(out, exist_ok=True)
df = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in glob.glob(os.path.join(folder, "test", "*.csv"))], ignore_index=True)
df["ai"] = df.persona + "_a" + df.agent.astype(str)
df["round_id"] = df.ai + "_" + df.arm + "_" + df.path + "_r" + df.rep.astype(str)
df["vol"] = df.path.str.startswith("高波動").astype(int)
df["upfirst"] = df.path.str.contains("先漲").astype(int)
df["absret"] = df.ret_pct.abs()
held = df[df.gain.notna() & (df.gain != "")].copy()
held["gain"] = held.gain.astype(float).astype(int)
ARMS = ["M0", "M3", "M4", "M5", "M6"]

def run(data, label):
    rows = []
    for arm in ARMS:
        d = data[data.arm.isin(["M1", arm])].copy()
        d["T"] = (d.arm == arm).astype(int)
        m = smf.ols("sell ~ gain*T + vol + upfirst + absret + C(ai)", d).fit(
            cov_type="cluster", cov_kwds={"groups": d.ai})
        b, se = m.params["gain:T"], m.bse["gain:T"]
        rows.append(dict(sample=label, arm=arm, beta3=b, se=se, ci_lo=b - 1.96 * se, ci_hi=b + 1.96 * se,
                         p=m.pvalues["gain:T"], n=len(d)))
    r = pd.DataFrame(rows)
    h = r[r.arm.isin(["M4", "M5", "M6"])].sort_values("p")
    k = len(h); adj = []; prev = 0
    for i, p in enumerate(h.p):
        prev = max(prev, min(1, (k - i) * p)); adj.append(prev)
    r.loc[h.index, "p_holm"] = adj
    return r

res = run(held, "全部")
res5 = run(held[held.day <= 55], "去掉最後5天")
m1 = held[held.arm == "M1"]
mm = smf.ols("sell ~ gain + vol + upfirst + absret + C(ai)", m1).fit(cov_type="cluster", cov_kwds={"groups": m1.ai})

desc = held.groupby(["arm", "gain"]).sell.agg(["mean", "size"]).unstack()
rounds = df.groupby(["arm", "round_id"]).round_sold.first().groupby("arm").mean()
ratio = held.groupby("arm").apply(lambda g: g[g.gain == 1].sell.mean() / g[g.gain == 0].sell.mean())
rng = np.random.default_rng(2026); ais = held.ai.unique(); boot = {a: [] for a in ARMS + ["M1"]}
g = {k: v for k, v in held.groupby("ai")}
for _ in range(2000):
    s = pd.concat([g[a] for a in rng.choice(ais, len(ais))])
    for arm in boot:
        x = s[s.arm == arm]; l = x[x.gain == 0].sell.mean()
        boot[arm].append(x[x.gain == 1].sell.mean() / l if l > 0 else np.nan)
pa = held.groupby(["arm", "ai", "gain"]).sell.mean().unstack()
share = pa.groupby("arm").apply(lambda x: ((x[1] > x[0]).sum(), (x[1] < x[0]).sum(), (x[1] == x[0]).sum(), len(x)))
chk = df.drop_duplicates("round_id")
gam = []
for arm in ARMS:
    d = chk[chk.arm.isin(["M1", arm])].copy(); d["T"] = (d.arm == arm).astype(int)
    for y in ["expected_return", "win_prob"]:
        m = smf.ols(f"{y} ~ T + C(ai)", d).fit(cov_type="cluster", cov_kwds={"groups": d.ai})
        gam.append(dict(arm=arm, y=y, gamma=m.params["T"], se=m.bse["T"], p=m.pvalues["T"]))
gam = pd.DataFrame(gam)

pd.concat([res, res5]).to_csv(os.path.join(out, "beta3.csv"), index=False, encoding="utf-8-sig")
gam.to_csv(os.path.join(out, "gamma.csv"), index=False, encoding="utf-8-sig")
print("== 每組每日賣出率（賠/賺）與天數 ==\n", desc.round(4))
print("\n== 有賣出的回合比例 ==\n", rounds.round(3))
print("\n== 比值 賺÷賠 與 bootstrap 95% CI ==")
for arm in ["M1"] + ARMS:
    b = np.array(boot[arm]); b = b[np.isfinite(b)]
    print(arm, round(ratio[arm], 2), np.round(np.percentile(b, [2.5, 97.5]), 2))
print("\n== 每位 AI：賺>賠, 賺<賠, 相等, 總數 ==\n", share)
print("\n== M1 本身：gain 係數 ==", round(mm.params["gain"], 4), "SE", round(mm.bse["gain"], 4), "p", round(mm.pvalues["gain"], 3))
print("\n== β3（各組 vs M1）==\n", pd.concat([res, res5]).round(4).to_string())
print("\n== 操弄檢查 γ ==\n", gam.round(3).to_string())
print("\n== 各組平均預期 ==\n", chk.groupby("arm")[["expected_return", "win_prob"]].mean().round(2))
print("\n無效輸出比例：", round(df.invalid.mean() * 100, 2), "%；操弄檢查無效：", chk.check_invalid.sum())
