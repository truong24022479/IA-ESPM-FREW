# Industry-Aware Emerging Sequential Pattern Mining for Financial Risk Early Warning

> Khai phá **mẫu tuần tự nổi bật** (Emerging Sequential Patterns, ESP) **có nhận biết ngành** để
> **cảnh báo sớm phá sản** của doanh nghiệp niêm yết 1–2 năm trước khi nộp đơn, trên **dữ liệu thật**:
> 8.682 doanh nghiệp NYSE/NASDAQ, 1999–2018, 595 vụ nộp đơn phá sản Chapter 7/11.

![tests](https://img.shields.io/badge/tests-16%20passed-brightgreen) ![python](https://img.shields.io/badge/python-3.10%2B-blue) ![lint](https://img.shields.io/badge/lint-ruff-informational)

**Gồm:** thư viện Python `iaesp` (bộ khai phá tuần tự tự viết, vector hóa) · bộ chuyển đổi dữ liệu công khai
(`iaesp data us`) · thực nghiệm tái lập được bằng một lệnh · 5 notebook nghiên cứu · **REST API (FastAPI, OpenAPI)** ·
**web app đơn trang** gồm phần ứng dụng và khu Data Mining Lab · 16 test · CI · Docker.

### Hai phần của dự án

| | **Phần ứng dụng: Risk Radar** | **Phần nghiên cứu Data Mining** |
|---|---|---|
| Mục tiêu | Công cụ cảnh báo sớm dùng được: giám sát danh mục, giải thích cảnh báo, chấm điểm DN mới | Thuật toán, thống kê và thực nghiệm có kiểm chứng: vì sao và đến đâu thì khai phá mẫu tuần tự giúp dự báo |
| Thư mục | [`app/`](app/): `riskradar/` (FastAPI + SPA) | [`research/`](research/): `iaesp/` (thư viện), `notebooks/` (01–05), `tests/`, `data/`, `outputs/` |
| Trên web | Nhóm **Ứng dụng**: Tổng quan, Danh sách cảnh báo, Chấm điểm, Thư viện tín hiệu, Mô hình | Nhóm **Data Mining Lab**: 5 chương, từ dữ liệu đến E1–E7 |
| Chạy | `iaesp serve` | `iaesp run` · `iaesp experiments` · `iaesp e7` · `jupyter lab research/notebooks/` |

**Câu hỏi nghiên cứu.** Một doanh nghiệp thường không sụp đổ trong một năm mà đi qua một **chuỗi triệu chứng có
thứ tự**. Dự án trả lời bốn câu hỏi:

1. **Thuật toán:** làm sao đếm support của mọi mẫu tuần tự ở mọi tầng (ngành × lớp) vừa chính xác vừa đủ nhanh?
2. **Dự báo:** mẫu tuần tự khai phá từ tỷ số tài chính có dự báo được phá sản không, so với logistic và GBDT thì sao?
3. **Mức khai phá:** nên khai phá riêng từng ngành hay gộp toàn thị trường?
4. **Thứ tự thời gian** của các triệu chứng có mang thông tin không?

**Trả lời ngắn (chi tiết ở mục 3):**

1. Bộ khai phá phân tầng tự viết cho kết quả **trùng 100%** với brute-force và với thư viện chuẩn **SPMF (CM-SPAM)**.
   Một lượt cho cả 11 tầng nhanh hơn khoảng 1,7 lần so với khai phá từng tầng rồi đếm lại (E7, mục 3.2).
2. **Có.** Mô hình chỉ dùng mẫu (M1) đạt PR-AUC 0.143, gần 7 lần tỉ lệ nền, khoảng tin cậy tách hẳn logistic (0.062).
   GBDT trên số liệu thô vẫn mạnh nhất (0.181); đổi lại, mẫu giải thích được từng cảnh báo.
3. Với lượng dữ liệu này, **khai phá gộp tốt hơn**. Ngành có mang tín hiệu thật (tốt hơn chia nhóm ngẫu nhiên),
   nhưng chia 725 chuỗi phá sản thành 10 tầng làm mẫu nhiễu, thiệt hại lớn hơn phần lợi (E1–E6, mục 3.1).
4. Có, nhưng đóng góp nhỏ.

---

## 1. Dữ liệu

**Nguồn:** Lombardo, Pellegrino, Adosoglou, Cagnoni, Pardalos & Poggi (2022), *Machine Learning for Bankruptcy
Prediction in the American Stock Market: Dataset and Benchmarks*, Future Internet 14(8):244.
<https://github.com/sowide/bankruptcy_dataset> (CC BY 4.0). 78.682 năm-doanh nghiệp, 18 khoản mục kế toán
(Compustat), mã ngành SIC.

`iaesp data us` tải file gốc và ghi `research/data/us_firms.csv`. Khi kiểm tra, chúng tôi phát hiện và sửa **hai lỗi
của file công bố**, cả hai đều kiểm chứng trên chính dữ liệu (`research/iaesp/datasets/us.py`):

| Lỗi | Cách phát hiện | Cách sửa |
|---|---|---|
| Khoảng 30% ô bị **mất dấu thập phân** (`511.267` thành `511267`) | Các đẳng thức kế toán chỉ đúng ở 41–96% số dòng | Ô có dấu chấm giữ nguyên, ô không có chia 1000 (đơn vị: triệu USD). Sau khi sửa, 4 đẳng thức đúng **100%** |
| **Thứ tự cột X1..X18 khác bảng mô tả trong bài báo** | Theo bảng của bài báo thì "phải thu = lợi nhuận ròng + tồn kho" đúng ở 99,9% số dòng, điều vô lý | Xác định lại từng cột bằng 4 đẳng thức (doanh thu = giá vốn + lãi gộp; doanh thu = chi phí hoạt động + EBITDA; EBITDA = EBIT + khấu hao; doanh thu thuần = tổng doanh thu), quan hệ lớn–nhỏ giữa các khoản mục, dấu và số chữ số thập phân |

**Nhãn.** Theo định nghĩa của bộ dữ liệu, năm tài chính cuối của một doanh nghiệp phá sản là năm **trước** năm
nộp đơn, và báo cáo năm đó đã công bố trước khi nộp đơn. Vì vậy năm sự kiện là năm nộp đơn F = năm tài chính cuối + 1.
Mọi năm tài chính đều là quan sát, nhãn y = 1 nếu F ∈ (t, t+2]. Báo cáo cuối cùng cũng cho biết doanh nghiệp có nộp
đơn trong năm kế tiếp hay không, nên kết cục được coi là đã biết thêm 1 năm sau báo cáo cuối (`outcome_lag = 1`).

**Ngành.** Mã SIC 2 chữ số gộp thành 10 nhóm ngành. Loại ngân hàng, bảo hiểm, bất động sản (SIC 60–67) như thông lệ
của các nghiên cứu phá sản. Xây dựng chỉ có 2 vụ phá sản nên gộp vào "Services & Other".

**12 tỷ số:** ROA, biên lợi nhuận ròng, thanh toán hiện hành, đòn bẩy (tổng nợ/tổng tài sản), vòng quay tài sản,
tăng trưởng doanh thu, số ngày phải thu, số ngày tồn kho, lợi nhuận giữ lại/tổng tài sản, vốn lưu động/tổng tài sản,
vốn hóa/tổng nợ, EBITDA/tổng nợ (4 tỷ số cuối theo tinh thần Altman Z).

| | Năm quan sát t | Cửa sổ | Dương (nộp đơn trong 2 năm) |
|---|---|---|---|
| Train | ≤ 2010 | 40.483 | 725 (1,8%) |
| Validation | 2011–2013 | 8.794 | 152 (1,7%) |
| Test | 2014–2017 | 10.941 | 226 (2,1%) |

---

## 2. Phương pháp

```mermaid
flowchart LR
    A[Báo cáo tài chính<br/>NYSE/NASDAQ 1999-2018] --> B[Làm sạch + 12 tỷ số<br/>ngành SIC, nhãn nộp đơn]
    B --> C[Ký hiệu hóa theo ngành<br/>percentile trong ngành-năm<br/>→ LEV_hi, MVL_lo ...]
    C --> D[Cửa sổ chuỗi W năm<br/>nhãn: nộp đơn trong h năm tới<br/>chia train/valid/test theo thời gian]
    D --> E[Khai phá tuần tự phân tầng<br/>SPADE-style, 1 lượt cho mọi ngành × lớp]
    E --> F[Thống kê tương phản<br/>GR + Bayesian shrinkage<br/>Fisher + BH-FDR, productivity<br/>Cochran Q: universal vs industry-specific]
    F --> G[Mô hình cảnh báo<br/>CAEP · ESP-LR · Hybrid GBDT]
    G --> H[Đánh giá<br/>PR-AUC, bootstrap CI, paired test<br/>lead time, ablation]
    H --> I[REPORT.md + hình<br/>model_bundle.pkl]
    I --> J[FastAPI REST API<br/>+ Web app giám sát]
```

| Bước | File | Nội dung chính |
|---|---|---|
| 0 | `research/iaesp/config.py` | Mọi siêu tham số ở một chỗ, được lưu ra `research/outputs/results.json` |
| 1 | `research/iaesp/datasets/us.py`, `data_io.py` | Tải, sửa lỗi, tính tỷ số, gán ngành và nhãn; đọc CSV theo schema chung |
| 2 | `research/iaesp/symbolize.py` | Winsorize, YoY change, **percentile rank trong (ngành, năm)**, back-off khi nhóm nhỏ |
| 3 | `research/iaesp/sequences.py` | Cửa sổ chuỗi căn phải, nhãn `t < F ≤ t+h`, loại quan sát bị kiểm duyệt (censored) |
| 4 | `research/iaesp/miner.py` | Bộ khai phá tuần tự vector hóa, ràng buộc gap, đếm support **mọi tầng trong một lượt** |
| 5 | `research/iaesp/contrast.py` | Growth rate, shrinkage, Fisher exact, BH-FDR, lọc productive, Cochran Q |
| 6 | `research/iaesp/models.py` | 4 baseline + 4 mô hình dựa trên mẫu |
| 7 | `research/iaesp/pipeline.py` | Điều phối 9 bước, **chọn W × ρ × top_k trên validation**, ghi artefact |
| 8 | `research/iaesp/evaluate.py` | Metric, bootstrap theo doanh nghiệp, kiểm định cặp, lead time |
| 8b | `research/iaesp/experiments.py` | Thực nghiệm chẩn đoán E1–E6, biến thể phân cấp HB-ESP-LR |
| 8c | `research/iaesp/scalability.py` | E7: tính đúng của bộ khai phá so với brute-force và SPMF, một lượt so với từng tầng, khả năng mở rộng |
| 9 | `research/iaesp/plots.py`, `report.py` | Hình và báo cáo tự sinh (mọi con số đọc từ lần chạy) |
| 10 | `app/riskradar/scoring.py` | Chấm điểm **một doanh nghiệp mới** từ lịch sử tỷ số |
| 11 | `app/riskradar/` | FastAPI (`api.py`, `lab.py`) + SPA thuần ES module, biểu đồ SVG tự vẽ, sáng/tối |
| 12 | `research/notebooks/*.ipynb` | 5 notebook nghiên cứu (code, bảng, hình, nhận xét), đã chạy sẵn |
| ✓ | `research/tests/` | brute-force miner, FDR/Fisher, nhãn & censoring, peer rank, giải mã dữ liệu, pipeline → scoring → API |

### 2.1 Bài toán
Cho panel $\{(i, t, g_i, \mathbf{x}_{it})\}$ với $g_i$ là ngành, $\mathbf{x}_{it}$ là vector tỷ số và $F_i$ là năm nộp
đơn (nếu có). Tại năm $t$ ước lượng $P(t < F_i \le t+h \mid \mathbf{x}_{i,t-W+1..t}, g_i)$ với $h = 2$, **chỉ dùng
thông tin đến năm $t$**.

### 2.2 Ký hiệu hóa có nhận biết ngành
Với mỗi tỷ số $r$ và mỗi thay đổi $\Delta r$, tính hạng phần trăm **trong nhóm cùng ngành và cùng năm**. Sinh sự kiện
`R_lo` nếu hạng ≤ 0.2, `R_hi` nếu ≥ 0.8, `R_dn`/`R_up` tương tự cho $\Delta r$. Nhóm dưới 30 doanh nghiệp thì dùng hạng
toàn thị trường của năm đó. Mỗi năm-doanh nghiệp là một **itemset**, mỗi cửa sổ W năm là một **chuỗi itemset**.

### 2.3 Mẫu tuần tự và growth rate
Mẫu $P = \langle E_1, \dots, E_k\rangle$ được chứa trong chuỗi $S$ nếu có $p_1<\dots<p_k$ với $E_j \subseteq S_{p_j}$
và $p_{j+1}-p_j \le$ `max_gap`. Với tầng $g$:

$$GR_g(P) = \frac{\mathrm{supp}_g(P \mid \text{phá sản})}{\mathrm{supp}_g(P \mid \text{bình thường})}$$

(Dong & Li, 1999). $P$ là **ESP của tầng $g$** nếu: (i) $GR_g \ge \rho$; (ii) support trong lớp phá sản ≥ minsup;
(iii) Fisher exact một phía, hiệu chỉnh **Benjamini–Hochberg FDR** trên toàn bộ (mẫu × tầng); (iv) **productive**:
GR vượt GR của mọi mẫu con trực tiếp ít nhất 10% (Webb, 2007).

### 2.4 Ba thành phần "industry-aware"
1. **Ký hiệu theo nhóm cùng ngành.** Loại bỏ khác biệt mức nền giữa các ngành.
2. **Khai phá phân tầng trong một lượt.** `state[s,p]` lưu *mọi* vị trí kết thúc nên i-extension (`state & X_j`) và
   s-extension (`reach & X_j`) đều chính xác. Support của tất cả (ngành × lớp) tính bằng **một phép nhân ma trận**.
   Điều kiện cắt tỉa "∃ tầng g: support ≥ ngưỡng" là anti-monotone nên **không bỏ sót mẫu**.
3. **Bayesian shrinkage cho ngành nhỏ:** $\hat s_g = (c_g + m\,\hat s_{ALL})/(n_g + m)$. **Cochran's Q** trên log-odds-ratio
   phân loại mẫu thành *universal*, *shared* hay *industry-specific*.

### 2.5 Mô hình
| Mã | Mô hình | Vai trò |
|---|---|---|
| B1 | Logistic trên tỷ số năm hiện tại | baseline cổ điển kiểu Altman/Ohlson |
| B2 | GBDT trên tỷ số thô + 2 năm trước | baseline ML mạnh |
| B3 | GBDT trên z-score theo ngành-năm + năm trước | baseline có chuẩn hóa ngành |
| B4 | GBDT trên B2 ∪ B3 | đối chứng trực tiếp của M4 |
| M1 | G-ESP + CAEP: mẫu khai phá gộp toàn thị trường | thuần mẫu, khai phá gộp |
| M2 | IA-ESP + CAEP (Dong et al., 1999) | thuần mẫu, khai phá theo ngành |
| M3 | IA-ESP-LR: chỉ báo (mẫu × ngành) → logistic | theo ngành, **giải thích được bằng hệ số** |
| M4 | Hybrid = B4 + đặc trưng IA-ESP | kết hợp tỷ số và mẫu |

### 2.6 Giao thức đánh giá chống rò rỉ
* Chia **theo thời gian**. Khai phá và huấn luyện **chỉ trên train**. Tập test chỉ dùng một lần.
* **Chọn trên validation:** W ∈ {3,4,5}, ρ ∈ {1.5, 2, 3, 5}, top_k ∈ {10, …, 300}. Kết quả chọn: **W = 3, ρ = 1.5, top_k = 40**.
  minsup = 0.25 được cố định từ trước vì lý do tính toán (ở 0.15 số mẫu bùng nổ do các triệu chứng tương quan mạnh),
  không tinh chỉnh.
* Ngưỡng cảnh báo đặt trên validation (tỉ lệ báo động giả 10%) rồi áp nguyên lên test.
* Metric chính là **PR-AUC** (tỉ lệ dương test chỉ 2,1%). Kèm ROC-AUC, KS, Brier, Recall/Precision/Lift@5%.
* **Bootstrap theo doanh nghiệp** (500 lần) cho CI 95% và kiểm định cặp.

---

## 3. Kết quả (tập test, năm quan sát 2014–2017)

10.941 cửa sổ, 226 dương (2,1%). CI 95% bootstrap theo doanh nghiệp. Chỉ giữ cửa sổ có đủ 2 năm kết cục trong dữ liệu (t ≤ 2017) cho **cả hai lớp**.

| Mô hình | ROC-AUC | PR-AUC [CI 95%] | Recall@5% | Lift@5% |
|---|---|---|---|---|
| B1 Logit-Ratios | 0.783 | 0.062 [0.049, 0.079] | 0.195 | 3.9 |
| **B2 GBDT-Raw+Lags** | **0.887** | **0.181** [0.138, 0.237] | 0.407 | 8.1 |
| B3 GBDT-IndNorm+Lags | 0.871 | 0.160 [0.119, 0.218] | 0.363 | 7.3 |
| B4 GBDT-Raw+IndNorm | 0.873 | 0.163 [0.120, 0.214] | 0.403 | 8.1 |
| M1 G-ESP (CAEP, toàn cục) | 0.860 | 0.143 [0.102, 0.197] | 0.354 | 7.1 |
| M2 IA-ESP (CAEP) | 0.812 | 0.133 [0.092, 0.191] | 0.305 | 6.1 |
| M3 IA-ESP-LR | 0.800 | 0.100 [0.073, 0.143] | 0.243 | 4.9 |
| M4 Hybrid (B4 + IA-ESP) | 0.867 | 0.148 [0.112, 0.199] | 0.367 | 7.3 |

**Kiểm định cặp (Δ PR-AUC, CI 95%):**

| So sánh | Δ | CI 95% | Kết luận |
|---|---|---|---|
| M3 − B1 (mẫu so với logistic) | +0.040 | [+0.011, +0.076] | mẫu **tốt hơn** có ý nghĩa |
| M3 − M1 (theo ngành so với toàn cục) | −0.043 | [−0.084, −0.001] | theo ngành **kém hơn** có ý nghĩa |
| M3 − B4 | −0.060 | [−0.104, −0.020] | kém hơn có ý nghĩa |
| M4 − B4 (thêm mẫu vào GBDT) | −0.014 | [−0.040, +0.010] | không khác biệt |
| M4 − B2 | −0.035 | [−0.070, +0.001] | không khác biệt |

**Ablation** (bỏ từng thành phần, khai phá lại trên train, PR-AUC của M3 trên test):

| Biến thể | PR-AUC | Số mẫu phổ biến |
|---|---|---|
| Đầy đủ | 0.100 | 28.624 |
| − khai phá riêng từng ngành | **0.138** | 1.403 |
| − ký hiệu theo ngành (xếp hạng toàn thị trường) | **0.114** | 65.528 |
| − lọc productive | **0.113** | 28.624 |
| − FDR | 0.100 | 28.624 |
| − Bayesian shrinkage | 0.096 | 28.624 |
| − thứ tự thời gian (gộp cửa sổ thành một itemset) | 0.092 | 36.451 |

**Lead time** (ngưỡng đặt trên validation ở tỉ lệ báo động giả 10%, áp lên test):

| Mô hình | Trước 1 năm | Trước 2 năm | Trước 3 năm | Báo động giả |
|---|---|---|---|---|
| B1 | 57% | 32% | 23% | 10,3% |
| B2 | 74% | 52% | 44% | 9,9% |
| B4 | 66% | 51% | 37% | 9,7% |
| M1 | 63% | 39% | 31% | 8,7% |
| M3 | 51% | 35% | 29% | 9,0% |
| M4 | 62% | 45% | 40% | 9,0% |

**Kết luận:**
1. **Mẫu tuần tự có giá trị dự báo.** M1, chỉ dùng mẫu khai phá gộp, đạt 0.143 [0.102, 0.197]: khoảng tin cậy tách
   hẳn logistic B1 (0.062 [0.049, 0.079]). Mô hình mẫu theo ngành M3 cũng vượt B1 có ý nghĩa (+0.040 [+0.011, +0.076]).
   **GBDT trên số liệu thô vẫn mạnh nhất** (0.181), và thêm mẫu vào GBDT (M4) không cải thiện.
2. **Nên khai phá gộp.** Khai phá theo ngành kém khai phá gộp: M3 − M1 = −0.043 [−0.084, −0.001]. Ablation chỉ cùng
   hướng: bỏ khai phá theo ngành làm PR-AUC tăng từ 0.100 lên 0.138, bỏ ký hiệu theo ngành tăng lên 0.114. Mục 3.1
   tìm nguyên nhân.
3. **Thứ tự thời gian có đóng góp, nhưng nhỏ** (0.100 so với 0.092).

### 3.1 Khai phá theo ngành hay khai phá gộp? (`iaesp experiments`, ~15 phút)

Sáu thực nghiệm chẩn đoán, dùng đúng tham số đã chọn trên validation. Phép so sánh trung tâm là M3 với
**Pooled ESP-LR** (cùng ký hiệu theo ngành, cùng logistic, chỉ khác là mẫu khai phá trên toàn bộ dữ liệu):
0.100 so với 0.138, Δ = −0.037 [−0.078, +0.002] (sát ngưỡng có ý nghĩa; có ý nghĩa ở hai thiết lập còn lại của E6). Kết quả ở `research/outputs/experiments/`, hình 11–14 ở `research/outputs/figures/`.

| # | Thực nghiệm | Kết quả |
|---|---|---|
| E1 | Δ PR-AUC trong từng ngành, CI bootstrap | 9/10 ngành CI chứa 0. Khoản thua có ý nghĩa duy nhất là Energy & Mining (−0.093 [−0.195, −0.013]; 68/226 dương của test, cú sốc giá dầu 2015–16); Transportation và Telecom thua nhưng CI chứa 0. Spearman(số dương train, Δ) = 0.61, p = 0.06 |
| E2 | Đo lại GR của từng ESP trên test | GR mẫu industry-specific co còn **77%** (trung vị 6.36 → 4.14), chỉ 25% còn có ý nghĩa trên test; mẫu gộp 1.00, universal 1.10: **winner's curse** ở tầng nhỏ |
| E3 | Thay ngành bằng nhóm ngẫu nhiên cùng kích thước (3 seed) | 0.074 / 0.078 / 0.078, ngành thật 0.100, không chia 0.138 → ngành thật tốt hơn chia ngẫu nhiên (+0.024), nhưng **chia nhỏ** tốn nhiều hơn (−0.037 so với gộp) |
| E4 | Learning curve 25/50/75/100% train (3 seed) | Cả hai cùng tăng, khoảng cách gần như không đổi (−0.043 ở 25%, −0.037 ở 100%): không đuổi kịp trong phạm vi dữ liệu |
| E5 | HB-ESP-LR: k_all mẫu gộp + k_ind mẫu riêng cho ngành có ≥ τ dương, chọn trên validation | Chọn τ = 0, k_all = 80, k_ind = 40 (valid 0.141 vs 0.112 chỉ dùng mẫu gộp). Test 0.101: ngang M3 (+0.002), thấp hơn Pooled −0.035 [−0.076, +0.008]. Validation 2011–13 ưa mẫu theo ngành, test 2014–17 thì không |
| E6 | Độ bền: h = 1; chia sớm (train ≤ 2007, valid 2008–10, test 2011–17) | M3 − Pooled: −0.041 [−0.074, −0.013] và −0.026 [−0.046, −0.005], cả hai có ý nghĩa. B2 vẫn đứng đầu ở cả ba thiết lập; vài cặp mô hình sát nhau đổi chỗ |

**Tổng hợp.** Khai phá theo ngành kém khai phá gộp vì (1) chia 725 cửa sổ dương thành 10 tầng làm mẫu nhiễu (E3, E4; ngành vẫn tốt hơn chia ngẫu nhiên, nhưng không bù được cái giá của chia nhỏ), (2) mẫu
riêng ngành bị thổi phồng khi chọn (E2; ngành ít phá sản nhất, Instruments & Medical, lại có nhiều ESP nhất: 6.182),
(3) triệu chứng mạnh nhất là chung: `{LEV_up} → {MVL_lo}` (37% chuỗi phá sản so với 8% chuỗi bình thường, GR 4.8)
đạt chuẩn ở 9/10 ngành, Cochran's Q p = 0.12, và (4) xếp hạng trong ngành che mất cú sốc cả ngành (E1: năng lượng
có 29 vụ nộp đơn trong 2015–2016, so với trung bình 4 vụ mỗi năm giai đoạn 2007–2014).

### 3.2 Thuật toán khai phá: tính đúng và hiệu năng (`iaesp e7`, ~22 phút)

Chỉ dùng chuỗi huấn luyện (40.483 chuỗi, 48 item), cùng tham số với lần chạy chính. Kết quả ở
`research/outputs/experiments/e7*.csv`, hình 15.

| # | Thực nghiệm | Kết quả |
|---|---|---|
| E7a | So với brute-force tự viết (300/600/1.200 chuỗi) | Tập mẫu và support ở **mọi tầng** trùng 100%; nhanh hơn ×264–554 |
| E7f | So với **CM-SPAM của thư viện SPMF** (Java, độc lập), trên chuỗi phá sản của 10 ngành và toàn thị trường, max_gap 1 và 2 | Tập mẫu và support **trùng 12/12** lần chạy. Khi chỉ khai phá một tầng, CM-SPAM nhanh hơn khoảng 5 lần (tổng 0,7 s so với 3,2 s) |
| E7b | Một lượt cho 11 tầng so với khai phá riêng từng tầng | Riêng bước khai phá thì từng tầng nhanh hơn (24 s so với 53 s); để có support ở mọi tầng phải đếm lại hợp các mẫu (67 s), tổng 91 s: **một lượt nhanh hơn khoảng 1,7 lần**, kết quả trùng khớp |
| E7c | min_sup 50% → 15% | Số mẫu 740 → 137.116, thời gian 6 s → 119 s: min_sup là tham số chi phối mạnh nhất |
| E7d | 25% → 100% doanh nghiệp | Thời gian 5 s → 54 s cho ×4 dữ liệu; số mẫu không đơn điệu vì ngành nhỏ có support nhiễu |
| E7e | max_items 1 → 5 | Số mẫu 47 → 53.741, thời gian 0,1 s → 121 s |

**Đọc kết quả.** Tính đúng được xác nhận bằng hai cài đặt độc lập, một trong số đó là mã của người khác. CM-SPAM nhanh
hơn ở bài toán một cơ sở dữ liệu; điểm khác của bộ khai phá ở đây là trả về **ma trận support (mẫu × ngành × lớp)**
trong một lượt, thứ mà shrinkage, Fisher theo tầng và Cochran Q cần. Lần chạy chính: 28.624 mẫu phổ biến trong khoảng
45–55 giây (tùy tải máy) → 20.151 cặp (mẫu, tầng) đạt chuẩn ESP. Toàn bộ pipeline chạy khoảng 20 phút.

**Ví dụ minh họa:** doanh nghiệp C_535 (Machinery & Electronics) có điểm rủi ro thấp suốt 2000–2015, bị M3 cảnh báo ở cả
2016 và 2017 và nộp đơn phá sản năm 2019 (cảnh báo trước 3 năm, không có báo động giả trước đó). Đây là ví dụ được
chọn để minh họa, không phải số liệu đánh giá.

---

## 4. Cài đặt và chạy

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev,research]"   # cài package + lệnh `iaesp` (+ Jupyter cho notebook)

iaesp data us             # tải và làm sạch dữ liệu Mỹ -> research/data/us_firms.csv
iaesp run                 # thực nghiệm đầy đủ (~20 phút): chọn tham số, 8 mô hình, bootstrap, ablation
iaesp run --quick --no-ablation   # bản nhanh
iaesp experiments         # 6 thực nghiệm chẩn đoán E1–E6 (~15 phút, cần chạy `iaesp run` trước)
iaesp e7                  # E7a–e: tính đúng + hiệu năng bộ khai phá (~22 phút)
iaesp e7 --parts f --spmf spmf.jar   # E7f: đối chiếu với SPMF CM-SPAM (cần Java 25+ và spmf.jar)
iaesp serve               # web app: http://127.0.0.1:8000   ·   API docs: http://127.0.0.1:8000/docs
jupyter lab research/notebooks/   # 5 notebook của phần nghiên cứu
pytest                    # 16 test (~1 phút)
ruff check app research   # lint
```

Có `Makefile` (`make install | data | run | quick | smoke | serve | test | lint | docker`) và Docker:

```bash
docker build -t iaesp . && docker run -p 8000:8000 iaesp   # build tải dữ liệu và chạy thực nghiệm, run phục vụ web app
```

Kết quả nằm trong `research/outputs/`: `REPORT.md` (báo cáo tự sinh), `figures/*.png`, các bảng CSV (`metrics_test`,
`bootstrap_ci`, `paired_tests`, `lead_time`, `ablation`, `selection_w_rho`, `esp_industry_aware`, ...), và
`predictions.csv.gz`, `panel.csv.gz`, `model_bundle.pkl` mà web app sử dụng.

### Web app: phần ứng dụng "Risk Radar" và phần nghiên cứu "Data Mining Lab"

Thanh bên chia hai nhóm tách biệt. Nhóm **Ứng dụng** là công cụ dự đoán nên chỉ chạy **một mô hình**: B2 (GBDT trên
tỷ số và độ trễ), mô hình có PR-AUC test cao nhất (0.181; trên validation ngang M4, 0.182 so với 0.184). Các chuỗi ESP
khai phá được hiển thị cạnh điểm số để giải thích **vì sao** doanh nghiệp bị cảnh báo.

| Trang | Dùng để |
|---|---|
| **Tổng quan** | Chọn năm quan sát → số DN bị cảnh báo, số ca phá sản bắt được, cảnh báo qua các năm, phân bố điểm rủi ro, theo ngành, top rủi ro |
| **Danh sách cảnh báo** | Lọc năm, ngành → DN xếp theo rủi ro, ngưỡng, số tín hiệu khớp, kết cục thực tế |
| **Hồ sơ doanh nghiệp** | Đồng hồ rủi ro, đường rủi ro so với ngưỡng, **chuỗi tín hiệu khớp kèm tần suất ở DN phá sản / bình thường**, sparkline tỷ số, dòng sự kiện |
| **Chấm điểm DN mới** | Nhập tỷ số 2–4 năm → xác suất, cảnh báo, sự kiện so với ngành, tín hiệu khớp |
| **Thư viện tín hiệu** | Tra cứu ESP theo ngành / toàn thị trường, phạm vi (riêng ngành / nhiều ngành / mọi ngành), growth rate, đọc thành lời |
| **Mô hình** | Hiệu năng ngoài mẫu của mô hình triển khai: PR-AUC, ROC-AUC kèm CI, phát hiện sớm 1–3 năm, báo động giả, giao thức |

Giao diện tối/sáng, tìm doanh nghiệp bằng phím `/`, đánh dấu rõ năm thuộc giai đoạn huấn luyện (điểm trong mẫu) hay test (ngoài mẫu).

Nhóm **Nghiên cứu · Data Mining Lab** trình bày nghiên cứu phía sau mô hình, mỗi chương ứng với một notebook trong `research/notebooks/`:

| Chương | Nội dung |
|---|---|
| 1. Dữ liệu & ký hiệu hóa | Phá sản theo năm, chia tập theo thời gian, ngưỡng P20/P80 của từng tỷ số theo ngành, lift của 48 sự kiện, ví dụ từ tỷ số đến chuỗi |
| 2. Thuật toán & hiệu năng | Mã giả bộ khai phá, tham số, các tầng đếm đồng thời, **E7**: so với brute-force và SPMF, một lượt so với từng tầng, min_sup, kích thước dữ liệu, độ dài mẫu |
| 3. Tương phản & ESP | Công thức, ví dụ tính tay, phễu lọc 56.260 → 20.151, phân bố GR, không gian support, shrinkage, chọn W × ρ và top-k |
| 4. Mô hình & ablation | PR-AUC 8 mô hình kèm CI, kiểm định cặp tương tác, phát hiện sớm, ablation, bảng chỉ số đầy đủ |
| 5. Phân tích sâu E1–E6 | Chẩn đoán theo ngành, lặp lại ngoài mẫu, nhóm ngẫu nhiên, đường học, back-off phân cấp, độ vững |

### REST API (OpenAPI đầy đủ tại `/docs`)

| Method | Endpoint | Nội dung |
|---|---|---|
| GET | `/api/summary` | cấu hình, chia tập, thống kê khai phá, ngành, năm có nhãn đầy đủ |
| GET | `/api/metrics`, `/api/lead-time`, `/api/analysis` | metric test/valid + CI, kiểm định cặp, lead time, ablation, chọn tham số |
| GET | `/api/patterns?stratum=&type=&min_gr=&multi_step=&q=&sort=` | tra cứu mẫu ESP |
| GET | `/api/model` | thẻ mô hình triển khai: metric test kèm CI, lead time, ngưỡng |
| GET | `/api/dashboard?year=` | tổng quan danh mục một năm: cảnh báo theo ngành, phân bố rủi ro, xu hướng |
| GET | `/api/watchlist?year=&industry=` | danh sách giám sát |
| GET | `/api/firms/{id}` | hồ sơ doanh nghiệp: tỷ số, sự kiện, rủi ro và mẫu khớp theo năm |
| POST | `/api/score` | chấm điểm doanh nghiệp (`{"industry": ..., "history": [{"year", "ratios"}]}`) |
| GET | `/api/lab/data`, `/api/lab/mining`, `/api/lab/contrast`, `/api/lab/models`, `/api/lab/experiments` | dữ liệu của 5 chương Data Mining Lab |

### Cấu trúc thư mục
```
app/                     PHẦN ỨNG DỤNG
└── riskradar/           api.py (REST API), scoring.py (chấm điểm DN mới), lab.py (API của Data Mining Lab),
                         static/ (web một trang: HTML, CSS, ES module, biểu đồ SVG tự vẽ)
research/                PHẦN NGHIÊN CỨU
├── iaesp/               thư viện data mining: config, datasets/, data_io, symbolize, sequences, miner, contrast,
│                        models, evaluate, pipeline, experiments (E1–E6), scalability (E7), plots, report, cli
├── notebooks/           5 notebook đã chạy sẵn (dữ liệu, khai phá + E7, tương phản, mô hình, E1–E6)
├── tests/               test_miner (brute-force), test_contrast, test_sequences, test_datasets, test_integration;
│                        fixtures/us_sample.csv: 1.200 doanh nghiệp trích từ dữ liệu Mỹ, cho test và CI
├── data/                file gốc (raw/) và us_firms.csv do `iaesp data us` tạo ra
└── outputs/             kết quả: bảng CSV, figures/, experiments/, model_bundle.pkl, REPORT.md, logs/
pyproject.toml, Makefile, Dockerfile, .github/   cài đặt, lệnh tắt, container, CI (lint + test, Python 3.10/3.12)
```

### Dùng dữ liệu khác
```powershell
iaesp run --data duong_dan\panel.csv --custom --train-end 2015 --valid-end 2018
```
CSV mỗi dòng là một (doanh nghiệp, năm), gồm `firm_id, year, industry, distress` (1 ở năm sự kiện, hoặc cột
`distress_year`) cùng các tỷ số trong `Config.ratios`. Tỷ số nào thiếu sẽ tự bỏ qua. Nguồn có nhãn theo năm cần trả phí:
CSMAR (Trung Quốc, trạng thái ST/*ST kèm ngày), Compustat + UCLA-LoPucki BRD (Mỹ), FiinPro (Việt Nam).

---

## 5. Giới hạn
* Một thị trường duy nhất (Mỹ). Chưa tìm được bộ dữ liệu công khai, miễn phí nào ở thị trường khác có đủ báo cáo theo
  năm, mã ngành và nhãn có năm xảy ra.
* Nhãn chỉ gồm nộp đơn Chapter 7/11. Các dạng kiệt quệ khác (hủy niêm yết, vỡ nợ trái phiếu, tái cấu trúc ngoài tòa) không có.
* Bộ dữ liệu chỉ có 18 khoản mục: không có chi phí lãi vay, dòng tiền hoạt động, nên thiếu khả năng trả lãi và OCF/nợ.
* Mã doanh nghiệp đã ẩn danh (C_1, C_2, ...), không đối chiếu được với sự kiện thực tế.
* minsup phải đặt 0.25 để khai phá chạy được, nên có thể bỏ sót mẫu hiếm nhưng mạnh ở ngành nhỏ.

---

## 6. Chuẩn bị bảo vệ: câu hỏi hay gặp

| Câu hỏi | Trả lời ngắn (có bằng chứng trong repo) |
|---|---|
| Đóng góp chính là gì? | (1) Bộ khai phá tuần tự phân tầng cho support mọi (ngành × lớp) trong một lượt, đúng 100% so với brute-force và SPMF. (2) Bằng chứng trên dữ liệu thật rằng mẫu tuần tự dự báo được phá sản và giải thích được cảnh báo. (3) Trả lời có kiểm chứng câu hỏi nên khai phá theo ngành hay gộp, kèm nguyên nhân (E1–E6). (4) Ứng dụng web dùng được. |
| Dữ liệu lấy ở đâu, có tin được không? | Bộ công khai của Lombardo et al. (2022). Chúng tôi phát hiện và sửa hai lỗi (mất dấu thập phân, sai thứ tự cột), kiểm chứng bằng 4 đẳng thức kế toán đúng 100% sau khi sửa (`research/tests/test_datasets.py`). |
| Thuật toán khai phá có đúng không? | Ba lớp kiểm tra: `research/tests/test_miner.py` so với định nghĩa brute-force trên mọi mẫu ≤ 3 item, 3 mức gap; E7a trên dữ liệu thật; E7f so với CM-SPAM của SPMF (mã của người khác): khớp 100% tập mẫu và support. |
| Sao không dùng PrefixSpan/SPMF có sẵn? | Đã chạy để đối chiếu (E7f): CM-SPAM cho đúng cùng mẫu và support, và nhanh hơn khoảng 5 lần khi chỉ khai phá một tầng. Nhưng bước tương phản cần support của **mọi mẫu ở mọi (ngành × lớp)**, cùng ràng buộc gap. Khai phá riêng từng tầng chỉ cho support ở tầng mà mẫu phổ biến, nên phải đếm lại hợp các mẫu. E7b đo trung thực: riêng bước khai phá thì từng tầng nhanh hơn (24 s so với 53 s), nhưng tính cả đếm lại thì một lượt chung nhanh hơn khoảng 1,7 lần (53 s so với 91 s), cho kết quả trùng khớp. Cắt tỉa "∃ tầng" vẫn anti-monotone nên không bỏ sót mẫu. |
| Khai phá theo ngành kém khai phá gộp, có phải do cài đặt sai? | Cùng một code cho kết quả nhất quán ở ba nơi độc lập: kiểm định cặp M3 − M1, ablation ký hiệu, ablation khai phá. Mọi tham số chọn trên validation, test chỉ dùng một lần. |
| Vậy thông tin ngành vô dụng? | Không. E3 cho thấy ngành thật tốt hơn chia nhóm ngẫu nhiên (0.100 so với 0.074–0.078), nhưng mọi cách chia đều thua khai phá gộp (0.138): cái giá của chia nhỏ dữ liệu lớn hơn; E5 cho thấy ở validation 2011–2013 mẫu theo ngành thắng. Trên dữ liệu này, 38–157 dương mỗi ngành là quá ít và giai đoạn test có cú sốc năng lượng. |
| Sao không dùng back-off ngành nhỏ về mẫu chung? | Đã thử (E5, HB-ESP-LR). Validation chọn giữ mẫu riêng cho cả 10 ngành, và trên test kết quả ngang M3, vẫn thua mẫu gộp. |
| Sao không chỉnh tham số để khai phá theo ngành thắng? | Chỉnh theo tập test là rò rỉ. Mọi tham số chọn trên validation; kết quả so sánh có kiểm định là một phát hiện: với vài chục ca phá sản mỗi ngành, khai phá gộp là mức phù hợp. |
| Có rò rỉ dữ liệu tương lai không? | Chia theo thời gian, khai phá/huấn luyện chỉ trên train, ngưỡng đặt trên validation, nhãn `t < F ≤ t+h`, loại quan sát censored. |
| Vì sao metric chính là PR-AUC? | Tỉ lệ dương trên test chỉ 2,1%. ROC-AUC dễ cao giả tạo (B1 vẫn đạt 0.783), còn PR-AUC phản ánh chất lượng danh sách cảnh báo. |
| Nhiều mẫu như vậy, mẫu nào là ngẫu nhiên? | Fisher exact + BH-FDR trên toàn bộ (mẫu × tầng), cộng lọc productive. |
| Mẫu thì để làm gì khi GBDT mạnh hơn? | Mỗi cảnh báo của mô hình dựa trên mẫu kèm **mẫu đã khớp** đọc được (ví dụ "đòn bẩy tăng → vốn hóa/nợ thấp"), còn GBDT thì không. Đánh đổi: M1 thấp hơn B2 khoảng 0.04 PR-AUC (0.143 so với 0.181) và gần bằng ở thiết lập chia sớm (0.119 so với 0.125). Ứng dụng web kết hợp cả hai: B2 cho điểm, mẫu giải thích. |
| Áp dụng thực tế ra sao? | Web app chạy một mô hình (B2, tốt nhất trên test): Tổng quan → Danh sách cảnh báo → Hồ sơ doanh nghiệp xem chuỗi tín hiệu nào khớp. `POST /api/score` chấm một doanh nghiệp mới. |

---

## 7. Tài liệu tham khảo
* Lombardo, G., Pellegrino, M., Adosoglou, G., Cagnoni, S., Pardalos, P. M., & Poggi, A. (2022). *Machine Learning for Bankruptcy Prediction in the American Stock Market: Dataset and Benchmarks.* Future Internet, 14(8), 244.
* Pellegrino, M., Lombardo, G., Adosoglou, G., Cagnoni, S., Pardalos, P. M., & Poggi, A. (2024). *A Multi-Head LSTM Architecture for Bankruptcy Prediction with Time Series Accounting Data.* Future Internet, 16(3), 79.
* Dong, G., & Li, J. (1999). *Efficient mining of emerging patterns: Discovering trends and differences.* KDD.
* Dong, G., Zhang, X., Wong, L., & Li, J. (1999). *CAEP: Classification by aggregating emerging patterns.* Discovery Science.
* Ji, X., Bailey, J., & Dong, G. (2007). *Mining minimal distinguishing subsequence patterns with gap constraints.* Knowledge and Information Systems.
* Zaki, M. J. (2001). *SPADE: An efficient algorithm for mining frequent sequences.* Machine Learning, 42.
* Ayres, J., Flannick, J., Gehrke, J., & Yiu, T. (2002). *Sequential pattern mining using a bitmap representation.* KDD.
* Fournier-Viger, P., Gomariz, A., Campos, M., & Thomas, R. (2014). *Fast vertical mining of sequential patterns using co-occurrence information.* PAKDD.
* Fournier-Viger, P., Lin, J. C.-W., Gomariz, A., Gueniche, T., Soltani, A., Deng, Z., & Lam, H. T. (2016). *The SPMF open-source data mining library version 2.* ECML PKDD.
* Pei, J., Han, J., et al. (2004). *Mining sequential patterns by pattern-growth: The PrefixSpan approach.* IEEE TKDE.
* Webb, G. I. (2007). *Discovering significant patterns.* Machine Learning, 68.
* Benjamini, Y., & Hochberg, Y. (1995). *Controlling the false discovery rate.* JRSS-B.
* Altman, E. I. (1968). *Financial ratios, discriminant analysis and the prediction of corporate bankruptcy.* Journal of Finance.
* Ohlson, J. A. (1980). *Financial ratios and the probabilistic prediction of bankruptcy.* Journal of Accounting Research.
* Shumway, T. (2001). *Forecasting bankruptcy more accurately: A simple hazard model.* Journal of Business.
