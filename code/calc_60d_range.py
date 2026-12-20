# 台股大型股 60 日漲跌幅分布
import sys
import argparse

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

TICKERS = {
    "2330": "台積電", "2317": "鴻海", "2454": "聯發科", "2308": "台達電", "2382": "廣達",
    "2881": "富邦金", "2882": "國泰金", "2891": "中信金", "2303": "聯電", "2412": "中華電",
    "1301": "台塑", "1303": "南亞", "2002": "中鋼", "3711": "日月光投控", "2886": "兆豐金",
    "2884": "玉山金", "1216": "統一", "2885": "元大金", "2892": "第一金", "2357": "華碩",
}
START, END = "2015-01-01", "2025-12-31"
HORIZON = 60
STEP = 5

def download(code):
    import yfinance as yf
    df = yf.download(f"{code}.TW", start=START, end=END, auto_adjust=True, progress=False)
    if df is None or df.empty:
        return None
    close = df["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    return close.dropna()

def demo_prices(seed):
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0003, 0.30 / np.sqrt(252), 2700)
    return pd.Series(100 * np.exp(np.cumsum(r)))

def windows(close):
    p = close.to_numpy(dtype=float)
    rows = []
    for t in range(0, len(p) - HORIZON, STEP):
        w = p[t + 1: t + 1 + HORIZON] / p[t] - 1
        rows.append((w.max(), w.min(), w[-1]))
    return pd.DataFrame(rows, columns=["最多漲", "最多跌", "第60天"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="用假資料測試，不用網路")
    args = ap.parse_args()

    allw, per_stock = [], []
    for i, (code, name) in enumerate(TICKERS.items()):
        close = demo_prices(i) if args.demo else download(code)
        if close is None or len(close) <= HORIZON:
            print(f"{code} {name}：抓不到資料，跳過")
            continue
        w = windows(close)
        w["股票"] = f"{code} {name}"
        allw.append(w)
        per_stock.append(dict(股票=f"{code} {name}", 買進日數=len(w),
                              最多漲_中位數=w.最多漲.median(), 最多跌_中位數=w.最多跌.median(),
                              第60天_中位數=w.第60天.median()))
    if not allw:
        print("沒有任何資料"); return
    d = pd.concat(allw, ignore_index=True)

    q = [0.10, 0.25, 0.50, 0.75, 0.90]
    tab = (d[["最多漲", "最多跌", "第60天"]].quantile(q) * 100).round(1)
    tab.index = [f"第 {int(x * 100)} 百分位" for x in q]
    print(f"\n===== 20 檔大型股，{START[:4]}–{END[:4]}，買進後 {HORIZON} 個交易日（%）=====")
    print(f"共 {len(d)} 個買進日")
    print(tab.to_string())

    print("\n===== 幾 % 的買進日，60 天內曾經漲（跌）超過某個幅度 =====")
    for lv in [0.05, 0.10, 0.15, 0.20, 0.25]:
        up = (d.最多漲 >= lv).mean() * 100
        dn = (d.最多跌 <= -lv).mean() * 100
        both = ((d.最多漲 >= lv) & (d.最多跌 <= -lv)).mean() * 100
        print(f"±{int(lv * 100):>2}%：曾漲超過 {up:5.1f}%　曾跌超過 {dn:5.1f}%　兩邊都碰到 {both:5.1f}%")

    ps = pd.DataFrame(per_stock).set_index("股票")
    print("\n===== 各股票的中位數（%）=====")
    print((ps[["最多漲_中位數", "最多跌_中位數", "第60天_中位數"]] * 100).round(1).to_string())

    out = "range_60d_summary.xlsx"
    try:
        with pd.ExcelWriter(out) as w:
            tab.to_excel(w, sheet_name="百分位")
            (ps * 1).to_excel(w, sheet_name="各股票")
        print(f"\n已存成 {out}")
    except Exception:
        tab.to_csv("range_60d_percentiles.csv", encoding="utf-8-sig")
        ps.to_csv("range_60d_by_stock.csv", encoding="utf-8-sig")
        print("\n已存成 range_60d_percentiles.csv、range_60d_by_stock.csv")

if __name__ == "__main__":
    main()
