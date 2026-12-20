# 重現資料包：AI 投資人代理人的記憶設計與行為可信度

本資料包包含實驗程式、原始輸出與分析程式，可重現報告中的表 2、表 3、圖 2 與第三節之描述性分析。

## 環境
- Python 3.9 以上；套件：`pip install openai pandas numpy statsmodels matplotlib openpyxl`
- 模型：OpenAI GPT-4.1（gpt-4.1-2025-04-14），temperature = 1、top_p = 1、max_tokens = 200
- 實驗執行日：2026-12-08；共 35,489 次 API 呼叫，格式錯誤率幾乎為 0%（見 `data/run_log.jsonl`）

## 組別代號對照（重要）
報告與程式的組別代號不同：

| 報告 | 程式／資料 | 記憶條件 |
|---|---|---|
| M0 | M0 | 無長期記憶 |
| M1 | M1 | 完整記憶（對照組） |
| M2 | M3 | 報酬幅度失真（獲利多記 23%、虧損少記 10%） |
| M3 | M4 | 僅保留獲利 |
| M4 | M5 | 僅保留虧損 |
| M5 | M6 | 近因記憶 |

## 檔案
**code/**
- `memory_experiment.py`：主實驗（形成期 → 六種記憶 → 測試期）。需自行設定環境變數 `OPENAI_API_KEY`；`--mock` 可不呼叫 API 測試流程。
- `analyze_main.py`：主要迴歸（β3、Holm 校正、刪除最後 5 天）與信念指標（γ）→ `analysis/beta3.csv`、`gamma.csv`
- `report_section3.py`：表 2、表 3 與比值的 bootstrap 信賴區間（以 AI 為單位重抽 2,000 次，seed 2026）
- `draw_fig2_bw.py`：圖 2
- `reason_keywords.py`：決策理由關鍵字分類（第三節（三）、附錄 C）
- `descriptive_extra.py`：重複執行一致性、賣出時帳面報酬、固定日期持有比例
- `calc_60d_range.py`：台股大型股 60 日漲跌幅分布（價格路徑幅度依據）
- `power_sim.py`：樣本數之檢定力模擬
- `draw_paths.py`、`draw_test_paths.py`：形成期與測試期價格路徑

**data/**
- `results_main.zip`：實驗原始輸出（解壓後為 `results_main/`，含形成期紀錄、記憶文字、1,200 個測試回合逐日結果）
- `大表.csv`：測試期逐日決策合併表（每列一個 AI × 回合 × 日）
- `paths.json`：所有價格路徑；`run_log.jsonl`：執行紀錄（程式雜湊、模型版本、token 與費用）
- `analysis/`：迴歸結果；`台股大型股60天漲跌幅.xlsx`：路徑幅度依據；`客群設定表.xlsx`：表 1

**資料來源與授權**：本資料包不含任何經學校或機構授權取得之非公開資料（如 TEJ、AREMOS）。
- 實驗資料（`results_main.zip`、`大表.csv`、`run_log.jsonl`）：本研究呼叫 OpenAI API（gpt-4.1-2025-04-14）自行產生。
- 價格路徑（`paths.json`）：程式依固定種子模擬產生，非真實股價。
- `台股大型股60天漲跌幅.xlsx`：由 `calc_60d_range.py` 透過 yfinance 下載 Yahoo Finance 公開日收盤價（20 檔大型股，2015–2025）計算之彙總統計，未附原始價格。
- `客群設定表.xlsx`：研究者自行設定之客群參數。

## 重現步驟
```
cd code
unzip ../data/results_main.zip -d ../data
python analyze_main.py ../data/results_main            # β3、γ
python report_section3.py ../data/results_main ../out  # 表 2、表 3
python draw_fig2_bw.py ../out/表2_主要結果.csv ../out/圖2.png
python reason_keywords.py ../data/大表.csv             # 決策理由分類
python descriptive_extra.py ../data/大表.csv           # 穩定性與持有比例
```
不需重新呼叫 API 即可重現所有分析結果。重新執行實驗（`python memory_experiment.py`）約需 US$46，因 temperature = 1，結果會有隨機差異。
