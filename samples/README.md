# 示範用晶圓圖

從**測試集**（訓練時沒看過的 lot）抽出的原始晶圓圖，每個 CSV 是 0／1／2 組成的矩陣（0 晶圓外、1 良品 die、2 不良 die），可直接上傳到工作站的「📤 上傳檢測」。

| 檔案 | lot | 原始尺寸 | 標準答案 |
|---|---|---|---|
| sample_01.csv | lot46335 | 42×44 | Scratch |
| sample_02.csv | lot11910 | 30×30 | Center |
| sample_03.csv | lot41091 | 30×34 | none |
| sample_04.csv | lot11885 | 38×38 | Edge-Ring |
| sample_05.csv | lot17127 | 41×42 | Donut |
| sample_06.csv | lot45256 | 27×25 | Loc |
| sample_07.csv | lot45955 | 41×42 | Edge-Loc |
| sample_08.csv | lot40560 | 26×26 | Random |
