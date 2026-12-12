# 晶圓缺陷 AI 初判＋人工複判工作站

## 線上 Demo（任何電腦打開網址即可）
- **程式碼 Demo（Google Colab）**：[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lululu525/wafer-review-station/blob/main/02_live_demo.ipynb)　打開後按「執行階段 → 全部執行」
- **工作站網頁（Streamlit）**：https://wafer-review-station.streamlit.app　（一段時間沒人用會休眠，打開後按「Yes, get this app back up」等約 30 秒）


用 WM-811K 晶圓圖資料，模擬晶圓廠良率工程部門的日常：每天幾千片晶圓圖要分類缺陷圖樣，
**AI 先判一輪，有把握的直接結案，沒把握的才交給人複判**，並且用人力與成本決定門檻要設多高。

## 專案結構

```
01_train_wm811k.ipynb   Colab 訓練 notebook：讀資料 → 依 lot 切分 → CNN → 溫度校正 → 匯出 artifacts
app.py                  Streamlit 工作站（5 個分頁）
core.py                 分流、成本、警示等計算邏輯（不含 UI）
artifacts/              notebook 產出的檔案放這裡（predictions.csv / maps.npz / meta.json）
logs/review_log.csv     複判紀錄（執行後自動產生）
tools/                  開發用小工具（產生模擬資料、重建 notebook、本機跑 notebook）
VIBE_LOG.md             vibe coding 開發紀錄範本
```

## 快速開始

### 1. 訓練模型（Colab，約 15–25 分鐘）
1. 把 `01_train_wm811k.ipynb` 上傳到 Colab
2. 執行階段類型選 **T4 GPU** → 全部執行
3. 跑完會下載 `artifacts.zip`，解壓縮到本專案的 `artifacts/`（覆蓋掉裡面的模擬資料版本）

> 如果 kagglehub 下載失敗，照 notebook 第 1 節的說明手動上傳 `LSWMD.pkl` 到 Google Drive。

### 2. 開啟工作站
```bash
pip install -r requirements.txt
streamlit run app.py
```

> `artifacts/` 裡已經是 **真資料（WM-811K 全部 81 萬張）** 訓練好的結果（RTX 3050，64×64，15 epochs），訓練紀錄在 `artifacts/train_log.txt`。

### 在自己的 Windows 電腦用 GPU 訓練（不用 Colab）
把 `LSWMD.pkl` 放到 `data/`，雙擊 `tools/windows/setup_and_train.bat`（會建立 `.venv` 並安裝 GPU 版 PyTorch，約 2.6 GB），進度寫在 `train_log.txt`。

## 真資料結果摘要（與報告書定稿一致）

測試集 34,447 片，來自 2,153 個訓練時沒看過的 lot；分流結果皆套用「預測為 Near-full 一律送人工」規則。

| 指標 | 數值 |
|---|---|
| 整體準確率 | 96.1% |
| macro-F1 | 0.834 |
| ECE（溫度校正） | 驗證集 0.035 → 0.007；測試集 0.037 → 0.006 |
| 最難的類別 | Scratch（F1 0.665）、Loc（0.680） |

| 門檻 τ | 自動結案 | 送人工 | 自動結案部分錯判率 |
|---|---|---|---|
| 0.90（工作站預設） | 89.4% | 10.6% | 0.70% |
| 0.98（驗證集選定） | 76.4% | 23.6% | 0.15% |

每日 2,000 片的情境推估（假設人工準確率 97%）：τ=0.90 每天複判約 212 片，錯判比全部人工少約 68.5%，人力少 89%。
未標註晶圓：τ=0.90 時自動結案 53.7%（測試集 89.4%），每天約需複判 925 片。

所有表格可用 `python tools/make_report_tables.py artifacts report_tables` 從逐片預測重算。

## 工作站功能

| 分頁 | 做什麼 | Demo 時可以講的重點 |
|---|---|---|
| 📊 今日總覽 | 今天這批晶圓：自動放行幾片、要人工看幾片、要幾個人、預估錯判與成本 | 「全部人工／全部 AI／AI＋人工」三種做法並排比較 |
| 🎚️ 門檻決策 | 掃過所有門檻，畫出「人工量 vs 錯判率」與「成本 vs 門檻」曲線 | 調高漏判成本，最佳門檻會往右移（更保守），一鍵套用 |
| 🔍 複判佇列 | 信心最低的排最前面，看圖、看模型前三名建議，一次確認 8 片 | 人看過的結果存成紀錄，可回流當重新訓練資料 |
| 🏭 良率看板 | 依 lot 統計缺陷圖樣，異常就警示並提示可能的製程方向 | 例如某 lot Scratch 集中 → 提醒查搬運／CMP |
| 📝 複判紀錄 | 推翻模型比例、哪些類別最常被推翻、下載 CSV | 被推翻最多的類別 = 下一輪最該補資料的地方 |

側邊欄可以調整：每日進料量、門檻 τ、「某些類別一律人工確認」、每片複判秒數、時薪、人工準確率、三種錯判成本。

## 設計上貼近現實的地方
- **依 lot 切分資料**：測試集的 lot 訓練時完全沒看過，等同新批次進線
- **測試集保留真實比例**：大部分是 none，跟產線一樣
- **信心有先校正**（temperature scaling），門檻 0.9 才真的接近「九成把握」
- **錯判分三種成本**：漏判（最貴）、錯類、誤報，而不是只看準確率
- **高風險類別強制人工**：例如 Near-full 就算模型很確定也要人看

## 假設與限制（報告要寫）
- 人工複判準確率是假設值，沒有真人實測；可以做敏感度分析（例如 0.90／0.95／1.0）
- 成本數字是假設，重點是「方法」：換成廠內真實數字就能直接用
- WM-811K 的標註本身也可能有錯，模型被「推翻」不一定是模型錯
- 缺陷圖樣 → 製程方向的對應只是常見推測，真實追查要搭配 FDC／機台資料

## 本機開發小工具
```bash
python tools/make_demo_pkl.py --n 20000 --out data/LSWMD_demo.pkl   # 產生模擬資料
python tools/build_notebook.py                                       # 改完 notebook 內容後重建 .ipynb
WAFER_DATA=data/LSWMD_demo.pkl WAFER_EPOCHS=5 python tools/run_notebook_as_script.py 01_train_wm811k.ipynb
```

## 補充實驗（tools/experiments.py，結果在 results/）
同一組 lot 切分、測試集只評估一次：

| 模型／設定 | Accuracy | Macro-F1 | 漏判率 | 每 2,000 片錯判成本 |
|---|---|---|---|---|
| Random Forest（16×16 特徵） | 94.5% | 0.684 | 33.5% | NT$2,987,082 |
| 基礎 CNN | 96.9% | 0.821 | 11.3% | NT$1,172,700 |
| ＋none 抽樣 | 97.2% | 0.855 | 7.1% | NT$807,734 |
| ＋類別加權 | 96.4% | 0.838 | 4.1% | NT$605,220 |
| ＋資料增強（正式模型） | 96.1% | 0.834 | 3.8% | NT$588,266 |
| 正式做法＋Focal Loss | 95.9% | 0.834 | 3.7% | NT$596,394 |
| 正式做法，訓練 30 輪 | 96.8% | 0.853 | 4.1% | NT$571,777 |

- 工作站新增「📤 上傳檢測」：上傳晶圓圖 CSV／TXT／NPY，用 ONNX 模型（artifacts/wafer_cnn.onnx）現場推論，附 Grad-CAM 熱力圖（tools/gradcam.py）與分流建議，可匯出 CSV。示範檔在 samples/。
