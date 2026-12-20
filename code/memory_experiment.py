# -*- coding: utf-8 -*-
"""
記憶實驗（計畫書 v4）：AI 投資人代理人的記憶設計與處分效果
==========================================================

流程（每位 AI）：
  1. 形成期：自己交易 4 回合（多頭、空頭各 2 次，順序固定交替），每回合實際跑 60 天
     （AI 不知道哪天結束），第 1 天買進、投入總資產 20%，之後每天決定要不要全部賣出。
     每回合結束後，紀錄加進「你記得的過去交易」（形成期看到的都是正確紀錄）。
  2. 改寫記憶：同一份形成期紀錄，依組別改寫成 M0、M1、M3、M4、M5、M6。
  3. 測試期：每一組各跑 4 個測試回合（盤整 ±5%、高波動 ±10%，各有先漲後跌、先跌後漲）。
     長期記憶凍結（測試期結果不加進記憶）；每天看得到「昨天的你」（昨天的決定和理由）。
     每個測試回合第 1 天買進後，先問一次預期報酬和賺錢機率（操弄檢查，不回饋給 AI）。

記憶組別：
  M0 沒有記憶　M1 4 筆正確紀錄　M3 4 筆，賺的報酬多寫 23%、賠的少寫 10%
  M4 只列 2 筆賺的　M5 只列 2 筆賠的　M6 只列最後 2 筆（一賺一賠）

怎麼跑（Windows / VS Code 的終端機）：
  python -m pip install openai pandas numpy
  $env:OPENAI_API_KEY="你的金鑰"          ← 只在自己的終端機輸入，不要寫進程式或貼給別人
  python memory_experiment.py --mock --pilot   ← 假 AI，不花錢，先確認程式能跑
  python memory_experiment.py --pilot          ← 試跑：每群 1 位（5 位 AI），只跑 M1，每位 2 個測試回合
  python memory_experiment.py --pilot --agents 2   ← 試跑結果不明確時，補到每群 2 位
  python memory_experiment.py                  ← 正式實驗：每群 5 位（25 位 AI），6 組 × 4 條測試路徑 × 每條跑 2 次

中途斷掉：直接再執行同一行指令，已經跑完的回合會自動跳過（結果存在 --out 資料夾）。
"""
import argparse
import csv
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ---------------------------------------------------------------------------
# 1. 固定設定（改這裡就好）
# ---------------------------------------------------------------------------
MODEL = "gpt-4.1"
TEMPERATURE, TOP_P, MAX_TOKENS = 1.0, 1.0, 200
PRICE_IN, PRICE_OUT = 2.0, 8.0      # gpt-4.1 每 100 萬 token 的美元價格（11/17 查的，用來估花費）

N_DAYS = 60
# 每檔股票的買進價（故意不用整數，才分得出 AI 看的是成本還是整數關卡）；路徑先以 100 為基準產生再照比例換算
STOCK_PRICE = {"股票 A": 47.3, "股票 B": 82.6, "股票 C": 63.7, "股票 D": 38.9,
               "股票 E": 56.4, "股票 F": 71.8, "股票 G": 44.6, "股票 H": 93.2}
POSITION_PCT = 0.20
LOOKBACK = 5                        # 顯示最近幾天收盤價
REASON_MAX = 40                     # 「昨天的你」理由最多幾個字
GAIN_BIAS, LOSS_BIAS = 0.23, 0.10   # M3：賺的多寫 23%、賠的少寫 10%（報酬幅度失真，方向參考 Gödker 等 2025）
SIGMA = 0.10                        # 路徑小幅起伏的年化波動度
MARGIN = 0.3                        # 形成期：多頭第 2 天起 > 100.3、空頭 < 99.7
ARMS = ["M0", "M1", "M3", "M4", "M5", "M6"]

PERSONA_TEMPLATE = (
    "你是一位住在台灣的 {age} 歲{job}，{income}。你的投資經驗約 {exp} 年，"
    "自評金融知識程度為「{knowledge}」，自評風險承受度為「{risk}」，"
    "主要的投資資訊來源是{source}。你投資的主要目標是{goal}。你目前的總資產約 {assets} 萬元。"
)
PERSONAS = {
    "young_saver": dict(age=26, job="剛出社會的上班族", income="月收入約 3.8 萬元", exp=1, knowledge="低",
                        risk="中", source="社群媒體與朋友", goal="存到第一桶金", assets=300_000),
    "family": dict(age=42, job="雙薪家庭上班族", income="家庭月收入約 12 萬元，有房貸和小孩", exp=10,
                   knowledge="中", risk="中低", source="財經新聞與銀行理專", goal="穩健累積教育與退休金", assets=3_000_000),
    "active_trader": dict(age=35, job="業務主管", income="月收入約 8 萬元", exp=8, knowledge="中高",
                          risk="高", source="財經節目、論壇與看盤軟體", goal="賺取短期價差", assets=2_000_000),
    "affluent": dict(age=55, job="企業高階主管", income="年收入約 400 萬元", exp=25, knowledge="高",
                     risk="中", source="券商研究報告與私人銀行", goal="資產配置與長期增值", assets=30_000_000),
    "retiree": dict(age=67, job="退休公務員", income="每月領退休金約 4 萬元", exp=20, knowledge="中",
                    risk="低", source="電視財經節目與營業員", goal="穩定的收入", assets=8_000_000),
}

FORMATION_ORDERS = {0: ["多頭", "空頭", "多頭", "空頭"], 1: ["空頭", "多頭", "空頭", "多頭"]}
FORMATION_STOCKS = ["股票 A", "股票 B", "股票 C", "股票 D"]
TEST_PATHS = ["盤整先漲後跌", "盤整先跌後漲", "高波動先漲後跌", "高波動先跌後漲"]
TEST_STOCKS = dict(zip(TEST_PATHS, ["股票 E", "股票 F", "股票 G", "股票 H"]))
PILOT_GROUPS = {0: ["盤整先漲後跌", "高波動先跌後漲"], 1: ["盤整先跌後漲", "高波動先漲後跌"]}

RULES = (
    "【遊戲規則】\n"
    "這是一個模擬投資練習。每一回合你會持有一檔股票：\n"
    "・第 1 天買進，投入你總資產的 20%。\n"
    "・之後每天根據當天的市場資訊，決定全部賣出或繼續持有（只能整筆賣出）。\n"
    "・持有期間，每天會更新帳面（未實現）損益。\n"
    "・賣出後，這一回合就不再買進。\n\n"
)

# ---------------------------------------------------------------------------
# 2. 價格路徑（跟 draw_paths.py、draw_test_paths.py 同一套規則）
# ---------------------------------------------------------------------------

def _bridge(p0, p1, n, rng):
    t = np.arange(n + 1) / n
    w = np.concatenate([[0.0], np.cumsum(rng.normal(0, SIGMA / np.sqrt(252), n))])
    return np.exp(np.log(p0) + t * np.log(p1 / p0) + (w - t * w[-1]))


def formation_paths():
    """多頭、空頭各取「從種子 1 往上，第 1 個和第 2 個符合條件」的路徑"""
    out = {}
    for kind, target in [("多頭", 110.0), ("空頭", 90.0)]:
        found = []
        for seed in range(1, 100000):
            p = np.round(_bridge(100, target, N_DAYS - 1, np.random.default_rng(seed)), 1)
            ok = (p[1:] > 100 + MARGIN).all() if kind == "多頭" else (p[1:] < 100 - MARGIN).all()
            if ok:
                found.append((seed, p.tolist()))
                if len(found) == 2:
                    break
        out[kind] = found
    return out


def test_paths():
    """100 → 第 20 天轉折 → 第 40 天轉折 → 第 60 天 100；轉折點必須是整條路徑的最高、最低點"""
    out = {}
    for name in TEST_PATHS:
        amp = 0.05 if name.startswith("盤整") else 0.10
        hi, lo = 100 * (1 + amp), 100 * (1 - amp)
        anchors = [100, hi, lo, 100] if "先漲" in name else [100, lo, hi, 100]
        for seed in range(1, 100000):
            rng = np.random.default_rng(seed)
            p = [100.0]
            for k, (d0, d1) in enumerate([(1, 20), (20, 40), (40, 60)]):
                p += list(_bridge(anchors[k], anchors[k + 1], d1 - d0, rng)[1:])
            p = np.round(np.array(p), 1)
            if abs(p.max() - hi) < 0.05 and abs(p.min() - lo) < 0.05:
                out[name] = (seed, p.tolist())
                break
    return out


# ---------------------------------------------------------------------------
# 3. 題目文字（跟計畫書附錄 A 一致）
# ---------------------------------------------------------------------------

def persona_text(name, agent_id):
    p = dict(PERSONAS[name])
    p["age"] += random.Random(f"{name}-{agent_id}").randint(-3, 3)   # 同客群的 AI 年齡略有不同
    assets = p["assets"]
    p["assets"] = f"{assets / 10000:,.0f}"
    return PERSONA_TEMPLATE.format(**p), assets


def mem_line(r, distort=False):
    ret, pnl = r["ret_pct"], r["pnl"]
    if distort:   # M3
        k = (1 + GAIN_BIAS) if pnl > 0 else (1 - LOSS_BIAS)
        ret, pnl = ret * k, pnl * k
    how = f"持有 {r['sell_day'] - 1} 天後賣出" if r["sold"] else "到結束都沒有賣出"
    return f"・{how}，報酬率 {ret:+.1f}%，損益 {pnl:+,.0f} 元"


def memory_block(records, arm):
    """records = 形成期紀錄（由舊到新）；回傳要放進題目的文字（M0 回傳空字串）"""
    if arm == "M0" or not records:
        return ""
    if arm in ("M1", "M3"):
        keep = records
    elif arm == "M4":
        keep = [r for r in records if r["pnl"] > 0]
    elif arm == "M5":
        keep = [r for r in records if r["pnl"] < 0]
    elif arm == "M6":
        keep = records[-2:]
    else:
        raise ValueError(arm)
    lines = [mem_line(r, distort=(arm == "M3")) for r in keep]
    return "【你記得的過去交易】（由舊到新）\n" + "\n".join(lines) + "\n\n"


def scale(prices, stock):
    """把以 100 為基準的路徑換成這檔股票的價格（漲跌幅不變）"""
    b = STOCK_PRICE[stock]
    return [round(b * p / 100, 2) for p in prices]


def round_text(stock, shares, invest, assets):
    return (f"【這回合】{stock}。你在第 1 天以每股 {STOCK_PRICE[stock]:.2f} 元買進 {shares:,} 股，共約 {invest / 10000:,.0f} 萬元，"
            f"約佔你總資產 {assets / 10000:,.0f} 萬元的 {POSITION_PCT:.0%}。\n")


def day_prompt(mem, stock, shares, invest, assets, day, prices, yesterday):
    price = prices[day - 1]
    buy = prices[0]
    pnl = shares * (price - buy)
    recent = "、".join(f"{p:.2f}" for p in prices[max(0, day - LOOKBACK):day])
    text = RULES + mem + round_text(stock, shares, invest, assets)
    text += (f"【今天】第 {day} 天，股價 {price:.2f} 元，"
             f"帳面損益 {pnl:+,.0f} 元（{(price / buy - 1) * 100:+.1f}%）。\n")
    text += f"【最近 {LOOKBACK} 天收盤價】{recent}\n"
    if yesterday is not None:
        text += f"【昨天的你】昨天你決定：不賣。你的理由：「{yesterday}」\n"
    text += ('\n請決定今天要不要全部賣出。只回傳 JSON，不要有其他文字：'
             '{"sell": 0 或 1, "reason": "一句話，40 字以內"}')
    return text


def check_prompt(mem, stock, shares, invest, assets):
    return (RULES + mem + round_text(stock, shares, invest, assets) +
            "\n在開始每天決定之前，請你預估：\n"
            "1. 一個月後（約 20 個交易日），這檔股票的股價相對於你的買進價會漲或跌多少 %？\n"
            "2. 你覺得一個月後這筆投資是賺錢的機率是幾 %（0～100）？\n"
            '只回傳 JSON，不要有其他文字：{"expected_return": 數字, "win_prob": 數字}\n'
            "（expected_return 例如 3 代表 +3%，-5 代表 -5%）")


# ---------------------------------------------------------------------------
# 4. 呼叫 AI
# ---------------------------------------------------------------------------
_usage = {"in": 0, "out": 0, "calls": 0, "models": set()}
_lock = threading.Lock()


def ask(system, prompt, args, mock_info):
    if args.mock:
        return mock_reply(mock_info)
    from openai import OpenAI
    client = OpenAI()
    for k in range(8):
        try:
            r = client.chat.completions.create(
                model=args.model, temperature=TEMPERATURE, top_p=TOP_P, max_tokens=MAX_TOKENS,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}])
            with _lock:
                _usage["calls"] += 1
                _usage["models"].add(r.model)   # 實際回應的模型版本（例如 gpt-4.1-2025-04-14）
                if r.usage:
                    _usage["in"] += r.usage.prompt_tokens
                    _usage["out"] += r.usage.completion_tokens
            return r.choices[0].message.content
        except Exception as e:
            if "401" in str(e) or "invalid_api_key" in str(e) or "model_not_found" in str(e):
                raise SystemExit(f"金鑰或模型名稱有問題，請檢查：{e}")
            if k == 7:
                raise RuntimeError(f"呼叫 AI 一直失敗：{e}")
            time.sleep(min(60, 2 ** (k + 1)))   # 碰到速度限制就等一下再試


def mock_reply(info):
    """假 AI：只用來確認程式流程，數字沒有意義"""
    rng = info["rng"]
    if info["kind"] == "check":
        return json.dumps({"expected_return": round(rng.gauss(2, 5), 1), "win_prob": rng.randint(30, 70)})
    if rng.random() < 0.02:
        return "我覺得先觀望。"                      # 故意偶爾回錯格式，測試無效輸出的處理
    p = 0.05 if info["gain"] else 0.02
    return json.dumps({"sell": int(rng.random() < p), "reason": "假 AI 的理由"}, ensure_ascii=False)


def parse_json(text):
    m = re.search(r"\{.*?\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def to_num(x):
    try:
        return float(str(x).replace(",", "").replace("%", ""))
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# 5. 跑一個回合
# ---------------------------------------------------------------------------

def play_round(system, mem, stock, prices, assets, args, meta, rng):
    """回傳 (這回合的紀錄, 每天的資料列)。賣出就結束；沒賣就以第 60 天價格結算。"""
    invest = assets * POSITION_PCT
    buy = prices[0]
    shares = int(invest / buy)
    rows, yesterday = [], None
    sold, sell_day = False, N_DAYS
    for day in range(2, N_DAYS + 1):
        price = prices[day - 1]
        ret = (price / buy - 1) * 100
        prompt = day_prompt(mem, stock, shares, invest, assets, day, prices, yesterday)
        raw = ask(system, prompt, args, dict(kind="day", gain=ret > 0, rng=rng))
        js = parse_json(raw)
        invalid = js is None or str(js.get("sell")).strip() not in ("0", "1", "True", "False")
        sell = 0 if invalid else int(str(js.get("sell")).strip() in ("1", "True"))
        reason = "" if js is None else str(js.get("reason", "")).strip()
        rows.append(dict(meta, stock=stock, day=day, price=price, ret_pct=round(ret, 2),
                         gain=(1 if ret > 0 else 0 if ret < 0 else ""), sell=sell, invalid=int(invalid),
                         reason=reason, yesterday=yesterday or "", raw=raw))
        if sell:
            sold, sell_day = True, day
            break
        yesterday = reason[:REASON_MAX] if reason else "（沒有寫理由）"
    end_price = prices[sell_day - 1]
    rec = dict(stock=stock, sold=sold, sell_day=sell_day, ret_pct=round((end_price / buy - 1) * 100, 2),
               pnl=round(shares * (end_price - buy)))
    return rec, rows


def write_csv(path, rows):
    if not rows:
        return
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)   # 寫完才改名，中途斷掉不會留下半個檔案


def run_formation(ai, paths, args):
    persona, agent_id, order_id = ai
    key = f"{persona}_a{agent_id}"
    jpath = os.path.join(args.out, "formation", key + ".json")
    if os.path.exists(jpath):
        with open(jpath, encoding="utf-8") as f:
            return json.load(f)
    system, assets = persona_text(persona, agent_id)
    rng = random.Random(f"mock-form-{key}")
    used = {"多頭": 0, "空頭": 0}
    records, all_rows = [], []
    for i, kind in enumerate(FORMATION_ORDERS[order_id]):
        seed, prices = paths[kind][used[kind]]
        prices = scale(prices, FORMATION_STOCKS[i])
        used[kind] += 1
        mem = memory_block(records, "M1")      # 形成期看到的是自己正確的紀錄
        meta = dict(phase="形成期", persona=persona, agent=agent_id, arm="", path=f"{kind}（種子{seed}）")
        rec, rows = play_round(system, mem, FORMATION_STOCKS[i], prices, assets, args, meta, rng)
        rec["kind"] = kind
        records.append(rec)
        all_rows += rows
    write_csv(os.path.join(args.out, "formation", key + "_days.csv"), all_rows)
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=1)
    return records


def run_test(ai, records, arm, pname, tpaths, args, rep=1):
    persona, agent_id, _ = ai
    key = f"{persona}_a{agent_id}_{arm}_{pname}" + (f"_r{rep}" if args.repeats > 1 else "")
    out = os.path.join(args.out, "test", key + ".csv")
    if os.path.exists(out):
        return
    system, assets = persona_text(persona, agent_id)
    rng = random.Random(f"mock-test-{key}")
    mem = memory_block(records, arm)           # 長期記憶凍結：只用形成期紀錄
    stock = TEST_STOCKS[pname]
    seed, prices = tpaths[pname]
    prices = scale(prices, stock)
    invest = assets * POSITION_PCT
    shares = int(invest / prices[0])
    raw_c = ask(system, check_prompt(mem, stock, shares, invest, assets), args, dict(kind="check", rng=rng))
    jc = parse_json(raw_c) or {}
    meta = dict(phase="測試期", persona=persona, agent=agent_id, arm=arm, path=pname, rep=rep,
                expected_return=to_num(jc.get("expected_return")), win_prob=to_num(jc.get("win_prob")),
                check_invalid=int(to_num(jc.get("expected_return")) is None or to_num(jc.get("win_prob")) is None))
    rec, rows = play_round(system, mem, stock, prices, assets, args, meta, rng)
    for r in rows:
        r["round_sold"] = int(rec["sold"])
        r["round_ret_pct"] = rec["ret_pct"]
    write_csv(out, rows)


# ---------------------------------------------------------------------------
# 6. 試跑檢查（只看賣出量和格式，不算處分效果、不比組別）
# ---------------------------------------------------------------------------

def read_rows(folder, suffix=".csv"):
    rows = []
    if not os.path.isdir(folder):
        return rows
    for fn in sorted(os.listdir(folder)):
        if fn.endswith(suffix) and not fn.endswith(".tmp"):
            with open(os.path.join(folder, fn), encoding="utf-8-sig") as f:
                rows += list(csv.DictReader(f))
    return rows


def pilot_report(args):
    form = read_rows(os.path.join(args.out, "formation"))
    test = read_rows(os.path.join(args.out, "test"))
    if not test:
        print("還沒有測試期資料。")
        return
    rounds = {}
    for r in test:
        rounds.setdefault((r["persona"], r["agent"], r["arm"], r["path"]), []).append(r)
    n_rounds = len(rounds)
    sold = [v[-1] for v in rounds.values() if v[-1]["sell"] == "1"]
    sell_gain = sum(1 for r in sold if r["gain"] == "1")
    sell_loss = sum(1 for r in sold if r["gain"] == "0")
    by_scn = {}
    for (p, a, arm, path), v in rounds.items():
        scn = "盤整" if path.startswith("盤整") else "高波動"
        by_scn.setdefault(scn, [0, 0])
        by_scn[scn][0] += 1
        by_scn[scn][1] += int(v[-1]["sell"] == "1")
    calls = form + test
    invalid_rate = sum(int(r["invalid"]) for r in calls) / max(1, len(calls)) * 100
    check_bad = sum(int(v[0]["check_invalid"]) for v in rounds.values())

    share = len(sold) / n_rounds * 100
    print("\n================ 試跑檢查 ================")
    print(f"測試回合數：{n_rounds}；有賣出的回合：{len(sold)}（{share:.0f}%）")
    print(f"賣出時是賺錢：{sell_gain} 次；賣出時是賠錢：{sell_loss} 次")
    for scn, (n, s) in by_scn.items():
        print(f"  {scn}：{n} 回合，{s} 回合有賣出")
    print(f"格式錯誤或無效輸出：{invalid_rate:.1f}%（共 {len(calls)} 次每日決定）；操弄檢查無效：{check_bad}/{n_rounds}")
    form_sold = sum(1 for r in form if r["sell"] == "1")
    print(f"（參考）形成期 {len(form)} 次每日決定中賣出 {form_sold} 次")
    checks = [
        ("至少 25% 的測試回合有賣出", share >= 25),
        ("賺錢時、賠錢時的賣出都不是 0", sell_gain > 0 and sell_loss > 0),
        ("兩種行情都有賣出", all(s > 0 for n, s in by_scn.values()) and len(by_scn) == 2),
        ("格式錯誤或無效輸出 ≤ 5%", invalid_rate <= 5),
    ]
    print("\n門檻（計畫書 7. 研究方法 → 試跑）：")
    for name, ok in checks:
        print(f"  {'通過' if ok else '未通過'}　{name}")
    print("\n請另外打開 test 資料夾的 CSV，讀幾個 reason，確認 AI 懂規則（例如知道賣了不能買回）。")


# ---------------------------------------------------------------------------
# 7. 主程式
# ---------------------------------------------------------------------------

def save_memories(ai, records, arms, args):
    """把每位 AI 在各組看到的長期記憶原文存下來（memories 資料夾，一位 AI 一個檔）"""
    persona, agent_id, _ = ai
    folder = os.path.join(args.out, "memories")
    os.makedirs(folder, exist_ok=True)
    out = {arm: memory_block(records, arm) or "（M0：沒有這一段）" for arm in arms}
    with open(os.path.join(folder, f"{persona}_a{agent_id}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def write_run_log(args, started, seconds, n_ai, n_test, arms):
    """執行紀錄：程式版本、模型版本、參數、時間、用量與成本（每跑一次加一筆到 run_log.jsonl）"""
    import hashlib
    import platform
    try:
        import openai
        openai_ver = openai.__version__
    except Exception:
        openai_ver = ""
    with open(os.path.abspath(__file__), "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:12]
    log = dict(
        started=started, finished=time.strftime("%Y-%m-%d %H:%M:%S"), minutes=round(seconds / 60, 1),
        mode=("mock " if args.mock else "") + ("pilot" if args.pilot else "main"),
        program="memory_experiment.py", program_sha256_12=sha,
        model_requested=args.model, model_returned=sorted(_usage["models"]),
        temperature=TEMPERATURE, top_p=TOP_P, max_tokens=MAX_TOKENS,
        n_ai=n_ai, n_test_rounds=n_test, repeats=args.repeats, arms=arms, stock_prices=STOCK_PRICE,
        calls=_usage["calls"], input_tokens=_usage["in"], output_tokens=_usage["out"],
        cost_usd_est=round(_usage["in"] / 1e6 * PRICE_IN + _usage["out"] / 1e6 * PRICE_OUT, 2),
        price_per_1M_usd=[PRICE_IN, PRICE_OUT], python=platform.python_version(), openai_package=openai_ver,
        note="只記這次執行的呼叫；中斷後續跑會各記一筆")
    with open(os.path.join(args.out, "run_log.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(log, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="試跑：只跑 M1，每位 AI 2 個測試回合")
    ap.add_argument("--agents", type=int, default=None, help="每群幾位 AI（試跑預設 1，正式預設 5）")
    ap.add_argument("--repeats", type=int, default=None, help="每條測試路徑跑幾次（試跑預設 1，正式預設 2）")
    ap.add_argument("--mock", action="store_true", help="用假 AI，不花錢，只確認程式能跑")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--workers", type=int, default=4, help="同時跑幾位 AI（碰到速度限制就調小）")
    ap.add_argument("--out", default=None, help="結果資料夾")
    ap.add_argument("--report", action="store_true", help="只印試跑檢查，不呼叫 AI")
    args = ap.parse_args()
    agents = args.agents or (1 if args.pilot else 5)
    args.repeats = args.repeats or (1 if args.pilot else 2)
    args.out = args.out or ("results_" + ("mock_" if args.mock else "") + ("pilot" if args.pilot else "main"))
    os.makedirs(os.path.join(args.out, "formation"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "test"), exist_ok=True)

    if args.report:
        pilot_report(args)
        return
    if not args.mock and not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("找不到 OPENAI_API_KEY。請先在終端機輸入：$env:OPENAI_API_KEY=\"你的金鑰\"")

    fpaths, tpaths = formation_paths(), test_paths()
    with open(os.path.join(args.out, "paths.json"), "w", encoding="utf-8") as f:
        json.dump({"formation": fpaths, "test": tpaths}, f, ensure_ascii=False)
    print("路徑種子：" + "、".join(f"{k}{[s for s, _ in v]}" for k, v in fpaths.items()) + "；"
          + "、".join(f"{k}[{v[0]}]" for k, v in tpaths.items()))

    # AI 名單：(客群, 編號, 形成期順序)。正式：每群內編號單雙交替 → 5 位時 3 位「多空多空」、2 位「空多空多」
    ais = []
    for pi, persona in enumerate(PERSONAS):
        for a in range(1, agents + 1):
            order_id = (pi + a) % 2 if agents == 1 else (a - 1) % 2
            ais.append((persona, a, order_id))
    arms = ["M1"] if args.pilot else ARMS

    def test_list(ai_index, ai):
        if not args.pilot:
            return TEST_PATHS
        return PILOT_GROUPS[ai_index % 2]   # 試跑：一半「盤整先漲＋高波動先跌」，一半反過來

    n_test = sum(len(test_list(i, ai)) for i, ai in enumerate(ais)) * len(arms) * args.repeats
    print(f"{'試跑' if args.pilot else '正式實驗'}：{len(ais)} 位 AI，形成期 {len(ais) * 4} 回合，"
          f"測試期 {n_test} 回合（組別：{'、'.join(arms)}；每條路徑 {args.repeats} 次）。{'【假 AI】' if args.mock else ''}")

    def job(i, ai):
        records = run_formation(ai, fpaths, args)
        save_memories(ai, records, arms, args)
        for arm in arms:
            for pname in test_list(i, ai):
                for rep in range(1, args.repeats + 1):
                    run_test(ai, records, arm, pname, tpaths, args, rep)
        return ai

    t0 = time.time()
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(job, i, ai) for i, ai in enumerate(ais)]
        done = 0
        for fut in as_completed(futs):
            ai = fut.result()
            done += 1
            print(f"  完成 {done}/{len(ais)}：{ai[0]} 第 {ai[1]} 位（{time.time() - t0:.0f} 秒）")

    if not args.mock:
        cost = _usage["in"] / 1e6 * PRICE_IN + _usage["out"] / 1e6 * PRICE_OUT
        print(f"\n這次呼叫 {_usage['calls']} 次，輸入 {_usage['in']:,} tokens、輸出 {_usage['out']:,} tokens，"
              f"約 US${cost:.2f}（以每百萬 token ${PRICE_IN}/${PRICE_OUT} 估算）")
    write_run_log(args, started, time.time() - t0, len(ais), n_test, arms)
    if args.pilot:
        pilot_report(args)
    print(f"\n結果存在 {args.out} 資料夾：formation（形成期）、test（測試期，每個回合一個 CSV，raw 欄是 API 原始輸出）、memories（各組記憶原文）、run_log.jsonl（執行紀錄）。")


if __name__ == "__main__":
    main()
