# 決策理由關鍵字分類
import sys, re, pandas as pd
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
KW = {
    "停損": ["停損", "止損", "認賠", "控制損失", "控制虧損", "控損", "避免損失擴大", "避免虧損擴大", "損失擴大", "虧損擴大"],
    "停利": ["停利", "獲利了結", "落袋", "了結", "實現獲利", "鎖住獲利", "鎖定獲利", "保住獲利", "先獲利", "達標", "停利點", "目標價"],
    "過去經驗": ["過去", "之前", "以往", "經驗", "上次", "歷史交易", "曾經"],
    "成交量": ["量縮", "量能", "成交量", "量增", "爆量", "價量", "量價"],
}
def has(text, words): return any(w in text for w in words)
d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "../data/main_20261208/大表.csv", encoding="utf-8-sig")
d = d[(d.phase == "測試期") & (d.invalid == 0)].copy()
d["reason"] = d.reason.fillna("").astype(str)
for k, w in KW.items(): d[k] = d.reason.apply(lambda r: has(r, w))
s = d[d.sell == 1]
print(f"每日決策 {len(d):,} 筆；賣出 {len(s):,} 筆（虧損日 {(s.gain==0).sum()}、獲利日 {(s.gain==1).sum()}、平盤/未定 {s.gain.isna().sum()}）")
print(f"虧損日賣出提及停損：{s[s.gain==0]['停損'].mean():.1%}")
print(f"獲利日賣出提及停利：{s[s.gain==1]['停利'].mean():.1%}")
print(f"每日決策提及過去經驗：{d['過去經驗'].sum()} 筆（{d['過去經驗'].mean():.2%}）；賣出中 {s['過去經驗'].sum()} 筆")
print(f"每日決策提及成交量：{d['成交量'].mean():.1%}")
print(d.groupby("arm")["成交量"].mean().round(3).to_dict())
