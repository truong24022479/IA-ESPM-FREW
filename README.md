# Industry-Aware Emerging Sequential Pattern Mining for Financial Risk Early Warning

> Khai phá **mẫu tuần tự nổi bật** (Emerging Sequential Patterns, ESP) **có nhận biết ngành** để
> **cảnh báo sớm phá sản** của doanh nghiệp niêm yết 1–2 năm trước khi nộp đơn, trên **dữ liệu thật**:
> 8.682 doanh nghiệp NYSE/NASDAQ, 1999–2018, 595 vụ nộp đơn phá sản Chapter 7/11.

![tests](https://img.shields.io/badge/tests-26%20passed-brightgreen) ![python](https://img.shields.io/badge/python-3.10%2B-blue) ![lint](https://img.shields.io/badge/lint-ruff-informational)

**Gồm:** thư viện Python `iaesp` (bộ khai phá tuần tự tự viết, vector hóa) · bộ chuyển đổi dữ liệu công khai
(`iaesp data us`) · thực nghiệm tái lập được bằng một lệnh · 5 notebook nghiên cứu · **REST API (FastAPI, OpenAPI)** ·
**web app đơn trang** gồm phần ứng dụng và khu Hành trình khai phá · 26 test · CI · Docker.

### Chạy nhanh web (không cần chạy lại thí nghiệm)

Kết quả đã tính sẵn trong `research/outputs/`, nên chỉ cần Python để mở web.

1. Cài **Python 3.13** từ <https://www.python.org/downloads/> (Windows: tick *Add python.exe to PATH*).
   Cần Python 3.11 trở lên; bản 3.13 khớp đúng file khóa phiên bản.
2. Giải nén zip, mở thư mục `IA-ESP`:
   - **Windows:** nhấp đúp `CHAY_WEB.bat`.
   - **macOS / Linux:** `bash chay_web.sh`.
3. Lần đầu script tạo môi trường riêng `.venv` và cài thư viện web đúng phiên bản trong `requirements-web.txt`
   (2–5 phút, cần Internet). Các lần sau web mở ngay.
4. Trình duyệt tự mở <http://127.0.0.1:8000>. API ở `/docs`. Đóng cửa sổ dòng lệnh để tắt.

Cổng 8000 đã bận thì chạy `CHAY_WEB.bat 8080` (hoặc `bash chay_web.sh 8080`). Có Docker thì dùng `Dockerfile`
(mục 4). Báo cáo và slide dạng PDF nằm ở `IA-ESP_BaoCao.pdf`, `IA-ESP_Slides.pdf`.

### Hai phần của dự án

| | **Phần ứng dụng: Risk Radar** | **Phần nghiên cứu Data Mining** |
|---|---|---|
| Mục tiêu | Công cụ cảnh báo sớm dùng được: giám sát danh mục, giải thích cảnh báo, chấm điểm DN mới | Thuật toán, thống kê và thực nghiệm có kiểm chứng: vì sao và đến đâu thì khai phá mẫu tuần tự giúp dự báo |
| Thư mục | [`app/`](app/): `riskradar/` (FastAPI + SPA) | [`research/`](research/): `iaesp/` (thư viện), `notebooks/` (01–05), `tests/`, `data/`, `outputs/` |
| Trên web | Nhóm **Ứng dụng**: Tổng quan, Danh sách cảnh báo, Chấm điểm, Thư viện tín hiệu, Mô hình | Nhóm **Hành trình khai phá**: 5 chương, từ dữ liệu đến E1–E7 |
| Chạy | `iaesp serve` | `iaesp run` · `iaesp experiments` · `iaesp e7` · `iaesp e8` · `iaesp e9` · `jupyter lab research/notebooks/` |

**Câu hỏi nghiên cứu.** Một doanh nghiệp thường không sụp đổ trong một năm mà đi qua một **chuỗi triệu chứng có
thứ tự**. Dự án trả lời bốn câu hỏi:

1. **Thuật toán:** làm sao đếm support của mọi mẫu tuần tự ở mọi tầng (ngành × lớp) vừa chính xác vừa đủ nhanh?
2. **Dự báo:** mẫu tuần tự khai phá từ tỷ số tài chính có dự báo được phá sản không, so với logistic và GBDT thì sao?
3. **Mức khai phá:** nên khai phá riêng từng ngành hay gộp toàn thị trường?
4. **Thứ tự thời gian** của các triệu chứng có mang thông tin không?

**Trả lời ngắn (chi tiết ở mục 3):**

1. Bộ khai phá phân tầng tự viết cho kết quả **trùng hoàn toàn** với brute-force và với thư viện chuẩn **SPMF (CM-SPAM)** trên mọi cấu hình đã đối chiếu.
   Một lượt cho cả 11 tầng nhanh hơn khoảng 1,7 lần so với khai phá từng tầng rồi đếm lại (E7, mục 3.2).
2. **Có.** Mô hình chỉ dùng mẫu (M1) đạt PR-AUC 0.143, gần 7 lần tỉ lệ nền, khoảng tin cậy tách hẳn logistic (0.062).
   GBDT trên số liệu thô vẫn mạnh nhất (0.181 ở seed 42, trung bình 10 seed 0.172); đổi lại, mẫu đọc được thành lời.
3. Với lượng dữ liệu này, **khai phá gộp tốt hơn**. Ngành có mang tín hiệu thật (tốt hơn chia nhóm ngẫu nhiên),
   nhưng chia 725 chuỗi phá sản thành 10 tầng làm mẫu nhiễu, thiệt hại lớn hơn phần lợi (E1–E6, E9, mục 3.1).
   Ký hiệu hóa theo ngành cũng không giúp thêm (E9).
4. Có, nhưng đóng góp nhỏ.

Các kết luận trên được kiểm tra lại với giao thức chặt hơn và trên doanh nghiệp chưa từng gặp (E8, mục 3.3).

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
| Khoảng 30% ô bị **mất dấu thập phân** (`511.267` thành `511267`) | Các đẳng thức kế toán chỉ đúng ở 41–96% số dòng | Ô có dấu chấm giữ nguyên, ô không có chia 1000 (đơn vị: triệu USD). Sau khi sửa, 4 đẳng thức đúng ở **≥ 99,996%** số dòng (0, 1, 3 và 3 dòng ngoại lệ trên 78.682) |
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
| 8d | `research/iaesp/protocol.py` | E8: giao thức chặt hơn (winsorize chỉ trên train, purging khi chọn tham số), doanh nghiệp mới, độ dao động theo seed |
| 8e | `research/iaesp/factorial.py` | E9: bảng 2×2 cách ký hiệu hóa × mức khai phá |
| 9 | `research/iaesp/plots.py`, `report.py` | Hình và báo cáo tự sinh (mọi con số đọc từ lần chạy) |
| 10 | `app/riskradar/scoring.py` | Chấm điểm **một doanh nghiệp mới** từ lịch sử tỷ số |
| 11 | `app/riskradar/` | FastAPI (`api.py`, `lab.py`) + SPA thuần ES module, biểu đồ SVG tự vẽ, sáng/tối |
| 12 | `research/notebooks/*.ipynb` | 5 notebook nghiên cứu (code, bảng, hình, nhận xét), đã chạy sẵn |
| ✓ | `research/tests/` | brute-force miner, FDR/Fisher, nhãn & censoring, purging, winsorize chỉ trên train, peer rank, giải mã dữ liệu, pipeline → scoring → API, chấm điểm trên web cho đúng sự kiện như lúc huấn luyện |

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
GR vượt GR của mọi mẫu con trực tiếp đã khai phá được ít nhất 10% (Webb, 2007).

*Giới hạn của (iii):* đơn vị đếm là cửa sổ (725 cửa sổ phá sản của train đến từ 383 doanh nghiệp, các cửa sổ của cùng
doanh nghiệp chồng lên nhau), và mẫu được chọn trên chính dữ liệu kiểm định. Vì vậy Fisher + BH ở đây là **bộ lọc khám
phá**, không phải bảo đảm FDR 5% cho toàn quy trình. Bằng chứng về giá trị của mẫu đến từ tập test (mục 3) và việc đo
lại GR trên test (E2).

### 2.4 Ba thành phần "industry-aware"
1. **Ký hiệu theo nhóm cùng ngành.** Loại bỏ khác biệt mức nền giữa các ngành.
2. **Khai phá phân tầng trong một lượt.** `state[s,p]` lưu *mọi* vị trí kết thúc nên i-extension (`state & X_j`) và
   s-extension (`reach & X_j`) đều chính xác. Support của tất cả (ngành × lớp) tính bằng **một phép nhân ma trận**.
   Mẫu chỉ được mở rộng ở cuối (i-extension hoặc s-extension), nên chuỗi nào chứa mẫu mở rộng cũng chứa tiền tố của
   nó, kể cả khi có `max_gap`. Vì vậy cắt tỉa "∃ tầng g: support ≥ ngưỡng" **không bỏ sót mẫu**. (Với `max_gap`, xóa
   một phần tử ở giữa mẫu thì không còn tính chất này, nên phép chứng minh chỉ dựa vào mở rộng ở cuối.)
3. **Bayesian shrinkage cho ngành nhỏ:** $\hat s_g = (c_g + m\,\hat s_{ALL})/(n_g + m)$. **Cochran's Q** trên log-odds-ratio
   gán nhãn mẫu là *universal*, *shared* hay *industry-specific*. Đây là **quy tắc gán nhãn kinh nghiệm** (số ngành đạt
   chuẩn + Q): "đạt chuẩn ở ngành A, không đạt ở ngành B" chưa chứng minh hiệu ứng ở A khác B, và ngành ít dữ liệu có
   thể chỉ thiếu lực kiểm định.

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
* Nếu số mẫu vượt ngân sách, bộ khai phá tự nâng minsup lên 1,5 lần và ghi lại `min_sup_used`. Cơ chế này **không kích
  hoạt** ở lần chạy nào trong báo cáo (mọi lần đều dùng 0.25, xem `ablation.csv`).
* Ngưỡng cảnh báo đặt trên validation (tỉ lệ báo động giả 10%) rồi áp nguyên lên test.
* Metric chính là **PR-AUC, tính bằng Average Precision** (`sklearn.metrics.average_precision_score`), vì tỉ lệ dương
  test chỉ 2,1%. Kèm ROC-AUC, KS, Brier, Recall/Precision/Lift@5%.
* **Bootstrap theo doanh nghiệp** (500 lần) cho CI 95% của metric và của chênh lệch giữa hai mô hình. Cột `p_one_sided`
  trong `paired_tests.csv` là tỉ lệ lần bootstrap có chênh lệch ≤ 0, dùng để mô tả, không phải p-value đã hiệu chuẩn.
  Bootstrap này đo bất định của metric trên test với mô hình đã cố định, không đo bất định của cả quy trình huấn luyện.
* **Hai điểm của giao thức được kiểm tra riêng ở E8 (mục 3.3):** ngưỡng winsorize tính trên mọi năm, và nhãn của các
  năm cuối train/validation rơi vào giai đoạn sau.

---

## 3. Kết quả (tập test, năm quan sát 2014–2017)

10.941 cửa sổ, 226 dương (2,1%). CI 95% bootstrap theo doanh nghiệp. Chỉ giữ cửa sổ có đủ 2 năm kết cục trong dữ liệu (t ≤ 2017) cho **cả hai lớp**.
Các mô hình GBDT (B2–B4, M4) dao động theo seed vì early stopping lấy ngẫu nhiên 10% dữ liệu train: qua 10 seed, B2
đạt 0.172 ± 0.012 (0.157–0.193), B4 0.162, B3 0.156, M4 0.154 (E8c). Các mô hình mẫu (M1–M3) là logistic/CAEP nên
không phụ thuộc seed. Chênh lệch giữa các GBDT dưới khoảng 0.02 vì vậy không nên đọc thành thứ hạng. Bảng có cả hai
cột: lần chạy chính (seed 42, dùng cho mọi kiểm định cặp) và trung bình ± độ lệch chuẩn qua 10 seed.

| Mô hình | ROC-AUC | PR-AUC [CI 95%] (seed 42) | PR-AUC 10 seed | Recall@5% | Lift@5% |
|---|---|---|---|---|---|
| B1 Logit-Ratios | 0.783 | 0.062 [0.049, 0.079] | = | 0.195 | 3.9 |
| **B2 GBDT-Raw+Lags** | **0.887** | **0.181** [0.138, 0.237] | **0.172 ± 0.012** | 0.407 | 8.1 |
| B3 GBDT-IndNorm+Lags | 0.871 | 0.160 [0.119, 0.218] | 0.156 ± 0.009 | 0.363 | 7.3 |
| B4 GBDT-Raw+IndNorm | 0.873 | 0.163 [0.120, 0.214] | 0.162 ± 0.008 | 0.403 | 8.1 |
| M1 G-ESP (CAEP, toàn cục) | 0.860 | 0.143 [0.102, 0.197] | = | 0.354 | 7.1 |
| M2 IA-ESP (CAEP) | 0.812 | 0.133 [0.092, 0.191] | = | 0.305 | 6.1 |
| M3 IA-ESP-LR | 0.800 | 0.100 [0.073, 0.143] | = | 0.243 | 4.9 |
| M4 Hybrid (B4 + IA-ESP) | 0.867 | 0.148 [0.112, 0.199] | 0.154 ± 0.007 | 0.367 | 7.3 |

"=": logistic/CAEP, không phụ thuộc seed.

**Kiểm định cặp (Δ PR-AUC):** CI 95% bootstrap ghép cặp theo doanh nghiệp, và p hai phía của kiểm định hoán vị theo
doanh nghiệp (E10a, mục 3.4) trước và sau hiệu chỉnh Holm cho 7 so sánh chính.

| So sánh | Δ | CI 95% | p hoán vị (Holm) | Kết luận |
|---|---|---|---|---|
| M1 − B1 (mẫu gộp so với logistic) | +0.081 | hai CI không chồng lấn | 0.0002 (0.001) | mẫu **tốt hơn**, vững với mọi kiểm định |
| M3 − B1 (mẫu theo ngành so với logistic) | +0.040 | [+0.011, +0.076] | 0.004 (0.022) | **tốt hơn** có ý nghĩa |
| M3 − M1 (theo ngành so với toàn cục) | −0.043 | [−0.084, −0.001] | 0.029 (0.14) | **kém hơn**; sau hiệu chỉnh đa so sánh chưa đủ chắc |
| M3 − B4 | −0.060 | [−0.104, −0.020] | | kém hơn có ý nghĩa |
| M4 − B4 (thêm mẫu vào GBDT) | −0.014 | [−0.040, +0.010] | | không khác biệt |
| M4 − B2 | −0.035 | [−0.070, +0.001] | 0.066 (0.26) | không khác biệt |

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

**Lead time** (ngưỡng đặt trên validation ở tỉ lệ báo động giả 10%, áp lên test). Mỗi cột là tỉ lệ cửa sổ có cảnh báo
ở đúng mốc k năm trước khi nộp đơn, không phải phân phối thời điểm cảnh báo đầu tiên. Mô hình huấn luyện với h = 2, nên
cột "trước 3 năm" là quan sát thêm, không phải bài toán dự báo 3 năm. "Báo động giả" tính trên cửa sổ của doanh nghiệp
không nộp đơn trong dữ liệu; tỉ lệ thực tế trên test lệch khỏi 10% vì ngưỡng lấy từ validation.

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
   hẳn logistic B1 (0.062 [0.049, 0.079]). Mô hình mẫu theo ngành M3 cũng vượt B1 có ý nghĩa ở giao thức chính (+0.038 [+0.011, +0.076]), nhưng không còn ở giao thức chặt (mục 3.3).
   **GBDT trên số liệu thô vẫn mạnh nhất** (0.181; trung bình 10 seed 0.172), và thêm mẫu vào GBDT (M4) không cải thiện.
2. **Nên khai phá gộp.** Khai phá theo ngành kém khai phá gộp: M3 − M1 = −0.043 [−0.084, −0.001] (p hoán vị 0.029,
   sau Holm 0.14; dưới giao thức chặt, M3 − Pooled có ý nghĩa cả sau Holm, mục 3.4). Ablation chỉ cùng
   hướng: bỏ khai phá theo ngành làm PR-AUC tăng từ 0.100 lên 0.138, bỏ ký hiệu theo ngành tăng lên 0.114. Mục 3.1
   tìm nguyên nhân và tách riêng hai yếu tố (E9).
3. **Chưa có bằng chứng thứ tự thời gian giúp M3**: bỏ thứ tự làm PR-AUC giảm từ 0.100 xuống 0.092, nhưng
   Δ = −0.009 [−0.032, +0.013] (E11b, mục 3.5).

### 3.1 Khai phá theo ngành hay khai phá gộp? (`iaesp experiments`, ~30 phút)

Sáu thực nghiệm chẩn đoán, dùng đúng tham số đã chọn trên validation. Phép so sánh trung tâm là M3 với
**Pooled ESP-LR** (cùng ký hiệu theo ngành, cùng logistic, chỉ khác là mẫu khai phá trên toàn bộ dữ liệu):
0.100 so với 0.138, Δ = −0.037 [−0.078, +0.002] (sát ngưỡng có ý nghĩa; có ý nghĩa ở hai thiết lập còn lại của E6). Kết quả ở `research/outputs/experiments/`, hình 11–14 ở `research/outputs/figures/`.

| # | Thực nghiệm | Kết quả |
|---|---|---|
| E1 | Δ PR-AUC trong từng ngành, CI bootstrap | 9/10 ngành CI chứa 0. Khoản thua có ý nghĩa duy nhất là Energy & Mining (−0.093 [−0.195, −0.013]; 68/226 dương của test, cú sốc giá dầu 2015–16); Transportation và Telecom thua nhưng CI chứa 0. Spearman(số dương train, Δ) = 0.61, p = 0.06 |
| E2 | Đo lại GR của từng ESP trên test | GR mẫu industry-specific co còn **77%** (trung vị 6.36 → 4.14), chỉ 25% còn có ý nghĩa trên test; mẫu gộp 1.00, universal 1.10: **winner's curse** ở tầng nhỏ |
| E3 | Thay ngành bằng nhóm ngẫu nhiên cùng kích thước (10 lần; sự kiện vẫn ký hiệu theo ngành thật) | Nhóm ngẫu nhiên 0.079 ± 0.004 (CI 95% của trung bình [0.076, 0.082]; thấp nhất 0.074, cao nhất 0.088), ngành thật 0.100, không chia 0.138. Cả 10 lần nhóm ngẫu nhiên đều thấp hơn ngành thật → ngành mang tín hiệu (+0.021; p một phía theo hạng 1/11 ≈ 0.09), nhưng **chia nhỏ** tốn nhiều hơn (−0.037 so với gộp) |
| E4 | Learning curve 25/50/75/100% doanh nghiệp train (10 lần mỗi mức; nhóm tham chiếu để ký hiệu hóa giữ nguyên) | Cả hai cùng tăng (theo ngành 0.073 → 0.100, gộp 0.110 → 0.138); khoảng cách M3 − gộp −0.037 [−0.048, −0.026] ở 25%, −0.049 [−0.062, −0.036] ở 50%, −0.049 [−0.058, −0.040] ở 75%, −0.037 ở 100%. Theo ngành không thắng lần nào trong 30 lần lấy mẫu: không đuổi kịp trong phạm vi dữ liệu |
| E5 | HB-ESP-LR: k_all mẫu gộp + k_ind mẫu riêng cho ngành có ≥ τ dương, chọn trên validation | Chọn τ = 0, k_all = 80, k_ind = 40 (valid 0.141 vs 0.112 chỉ dùng mẫu gộp). Test 0.101: ngang M3 (+0.002), thấp hơn Pooled −0.035 [−0.076, +0.008]. Validation 2011–13 ưa mẫu theo ngành, test 2014–17 thì không |
| E9 | Bảng 2×2: ký hiệu hóa (toàn thị trường / theo ngành) × khai phá (gộp / theo ngành), cùng ESP-LR có intercept ngành (`iaesp e9`) | Toàn TT + gộp **0.148**, theo ngành + gộp 0.138, toàn TT + theo ngành 0.114, theo ngành + theo ngành (M3) 0.100. Khai phá gộp tốt hơn ở cả hai hàng; ký hiệu theo ngành không tốt hơn ở cột nào (D − C = −0.014 [−0.051, +0.016]). Cho khai phá gộp đúng 440 đặc trưng như M3 thì B − D thu hẹp từ −0.037 còn −0.019 [−0.048, +0.008]: một phần thua thiệt đến từ nhiều đặc trưng thưa |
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

### 3.3 Kiểm tra giao thức đánh giá (`iaesp e8`, ~12 phút)

Bản đánh giá độc lập chỉ ra hai điểm của giao thức chính: ngưỡng winsorize tính trên mọi năm (kể cả test), và với
h = 2 nhãn của các năm cuối train/validation rơi vào giai đoạn sau, nên điểm validation dùng để chọn W, ρ, top_k đã
"thấy" một phần kết cục của 2014–2015. E8 chạy lại cả 9 mô hình, cùng tập test, không sửa lần chạy chính:

| Biến thể | Thay đổi | B2 | M1 | M3 | Pooled ESP-LR | M3 − Pooled |
|---|---|---|---|---|---|---|
| Chính | | 0.181 | 0.143 | 0.100 | 0.138 | −0.037 [−0.078, +0.002] |
| winsor-train | ngưỡng winsorize chỉ từ các năm ≤ 2010 | 0.178 | 0.147 | 0.098 | 0.143 | −0.045 [−0.086, −0.010] |
| strict | winsor-train + chọn lại W, ρ, top_k với train và validation đã purging (chỉ giữ cửa sổ có nhãn biết trước cuối năm của tập) | 0.154 | 0.112 | 0.076 | 0.116 | −0.040 [−0.075, −0.009] |
| purged-train (đối chứng) | winsor-train + bỏ cửa sổ train 2009–2010 khi huấn luyện mô hình cuối | 0.152 | 0.142 | 0.082 | 0.115 | −0.032 [−0.061, −0.007] |

**Đọc kết quả.**
1. **Winsorize dùng năm tương lai gần như không ảnh hưởng:** chỉ 0,065% ô sự kiện đổi, mọi PR-AUC đổi dưới 0.005
   (riêng M4 0.148 → 0.166, nằm trong dao động theo seed của GBDT). Kết luận giữ nguyên, và M3 − Pooled trở thành có
   ý nghĩa.
2. **Purging khi chọn tham số làm các mô hình mẫu thấp hơn.** Validation sạch chỉ còn năm 2011 (cửa sổ có nhãn biết
   trước cuối 2013) và chọn W = 5 thay vì 3. Với W = 5, các mô hình mẫu trên test thấp hơn khoảng 0.03 (M1 0.112,
   M3 0.076). Như vậy con số của các mô hình mẫu ở bảng chính có hưởng lợi một phần từ việc chọn W trên validation có
   nhãn chạm 2014–2015. Hướng các kết luận không đổi: khai phá theo ngành kém khai phá gộp (có ý nghĩa ở cả ba biến thể mới), M1 vẫn gần
   gấp đôi logistic (0.112 so với 0.062), GBDT vẫn đứng đầu (ở biến thể này B3 0.160 cao nhất, trong dao động seed).
   Riêng M3 − B1 không còn có ý nghĩa (+0.017 [−0.006, +0.048]).
3. **Mô hình cuối không cần purging:** nhãn train kết thúc năm 2012, trước năm test đầu tiên. Bỏ 2009–2010 (đối chứng)
   chỉ làm mất dữ liệu gần nhất: GBDT giảm khoảng 0.03, M1 giữ nguyên.

**E8b: doanh nghiệp chưa từng gặp.** 2.328/3.382 doanh nghiệp test đã có cửa sổ train (ở các năm trước), điều bình
thường khi giám sát công ty niêm yết. Tách riêng 1.054 doanh nghiệp **mới** (2.781 cửa sổ, 65 ca phá sản, tỉ lệ 2,3%):

| | B2 | M1 | M4 | Pooled ESP-LR | M3 | B1 |
|---|---|---|---|---|---|---|
| DN đã có trong train | 0.207 | 0.174 | 0.180 | 0.170 | 0.122 | 0.075 |
| DN mới | 0.123 [0.068, 0.214] | 0.101 [0.061, 0.170] | 0.082 | 0.073 | 0.057 | 0.050 |

Mọi mô hình đều yếu hơn trên doanh nghiệp mới (lịch sử ngắn hơn, quần thể khác), nhưng B2 vẫn
đứng đầu. Trên doanh nghiệp mới, M1 thuần mẫu đứng thứ hai, trên các GBDT còn lại (0.101 so với B3 0.095). Đây là giới hạn cần nói khi dùng cho công ty mới niêm yết.

**E8c: độ dao động theo seed** (10 seed, giao thức chính): B2 0.172 ± 0.012, B4 0.162 ± 0.008, B3 0.156 ± 0.009,
M4 0.154 ± 0.007. B2 vẫn cao nhất về trung bình; con số 0.181 ở bảng chính là seed 42.

### 3.4 Kiểm định bổ sung: hoán vị, độ ổn định của mẫu, mô hình phân cấp (`iaesp e10`, ~30 phút)

Ba câu hỏi còn mở sau E1–E9. Kết quả ở `research/outputs/experiments/e10*`.

**E10a: kiểm định hoán vị theo doanh nghiệp.** Bootstrap cho khoảng tin cậy; kiểm định hoán vị cho p-value dưới giả
thuyết "hai mô hình như nhau". Với mỗi doanh nghiệp test, tráo điểm (đã đổi thành hạng) của hai mô hình với xác suất
1/2, mọi cửa sổ của doanh nghiệp cùng tráo; 5.000 lần. PR-AUC (AP) chỉ phụ thuộc thứ hạng nên phép tráo hợp lệ.
Holm hiệu chỉnh cho 7 so sánh trong mỗi giao thức.

| So sánh | Chính: Δ | p (Holm) | Chặt (E8): Δ | p (Holm) |
|---|---|---|---|---|
| M3 − Pooled ESP-LR | −0.037 | 0.066 (0.26) | −0.040 | **0.008 (0.048)** |
| M3 − M1 | −0.043 | 0.029 (0.14) | −0.036 | 0.016 (0.079) |
| M3 − B1 | +0.038 | **0.004 (0.022)** | +0.014 | 0.165 (0.66) |
| M1 − B1 | +0.081 | **0.0002 (0.001)** | +0.050 | **0.0002 (0.001)** |
| B2 − M4 | +0.034 | 0.066 (0.26) | +0.008 | 0.64 (1) |
| B2 − B3 | +0.022 | 0.30 (0.52) | −0.006 | 0.70 (1) |
| B2 − B4 | +0.019 | 0.26 (0.52) | +0.002 | 0.84 (1) |

Hoán vị và bootstrap cho cùng bức tranh. Kết luận vững nhất là **mẫu tuần tự gộp vượt logistic** (có ý nghĩa ở cả hai
giao thức, cả sau hiệu chỉnh). Khai phá theo ngành kém khai phá gộp ở mọi so sánh và mọi giao thức; ở giao thức chính
từng so sánh riêng lẻ chưa qua hiệu chỉnh đa so sánh, ở giao thức chặt thì M3 − Pooled qua. Các GBDT không khác nhau
có ý nghĩa.

**E10b: stability selection.** Khai phá lại trên 20 nửa mẫu doanh nghiệp train (mỗi lần 50% doanh nghiệp), đếm tỉ
lệ số lần mỗi ESP đã chọn trên toàn bộ train được chọn lại (cùng tầng):

| Nhóm ESP đã chọn | Số ESP | Tần suất chọn lại (trung vị) | ≥ 60% số lần | ≥ 80% số lần |
|---|---|---|---|---|
| Khai phá gộp (top 40 của Pooled ESP-LR) | 40 | **1.00** | 90% | 78% |
| Theo ngành, mẫu dùng chung nhiều ngành | 366 | 0.75 | 67% | 44% |
| Theo ngành, mẫu đạt chuẩn ở mọi ngành | 23 | 0.75 | 70% | 48% |
| Theo ngành, mẫu riêng một ngành | 11 | 0.20 | 9% | 0% |
| Tầng ALL gắn nhãn phổ quát (M3 dùng cho mọi ngành) | 40 | 0.05 | 13% | 5% |

Mẫu khai phá gộp gần như luôn được chọn lại; mẫu riêng ngành và nhãn "phổ quát" (dựa vào số ngành đạt chuẩn) rất nhạy
với dữ liệu. Theo ngành, trung vị thấp nhất là Energy & Mining (0.55). Dùng tần suất làm bộ lọc (ngưỡng π chọn trên
validation): **Stable pooled ESP-LR** giữ 31/40 ESP (π = 0.8) và đạt 0.148 trên test so với 0.138 của Pooled ESP-LR
(+0.010 [−0.002, +0.023], chưa có ý nghĩa); bản theo ngành (π = 0.5, 324 đặc trưng) đạt 0.102, ngang M3 và vẫn thấp
hơn Pooled (−0.036 [−0.076, −0.001]).

**E10c: mô hình phân cấp (partial pooling).** Mỗi mẫu có hệ số chung cho mọi ngành và một độ lệch riêng cho từng ngành,
co về 0 bằng phạt L2 (đặc trưng độ lệch nhân hệ số s, s đóng vai phương sai tiên nghiệm). Mẫu chung là 40 ESP của khai
phá gộp, cộng k_ind ESP riêng của từng ngành. Với k_ind = 0, s = 0 mô hình trùng Pooled ESP-LR (validation 0.106 ở cả
hai), nên validation có thể chọn quay về mô hình gộp. Lưới 20 cấu hình chọn k_ind = 20, s = 0.5 (validation 0.111);
trên test đạt **0.097** [0.070, 0.138], ngang M3 (−0.003 [−0.023, +0.016]) và thấp hơn Pooled ESP-LR có ý nghĩa
(−0.041 [−0.078, −0.005]). Cũng như back-off E5, validation 2011–2013 ưa mẫu theo ngành còn test 2014–2017 thì không:
cho mỗi ngành lệch khỏi mẫu chung không bù được cái giá của mẫu ngành nhiễu.

### 3.5 Kiểm tra độ chắc của kết luận (`iaesp e11`, ~55 phút)

Bốn kiểm tra để mọi con số trong báo cáo cùng một cách tính và mọi kết luận có khoảng tin cậy. Kết quả ở
`research/outputs/experiments/e11*`.

**E11a: chênh lệch điểm.** Báo cáo dùng một cách báo chênh lệch duy nhất: Δ = PR-AUC(A) − PR-AUC(B) trên toàn tập test,
kèm CI 95% percentile từ 1.000 lần bootstrap theo doanh nghiệp. Trung bình bootstrap (cột `boot_mean`) có thể lệch
Δ điểm 0,001–0,003 nên không dùng để báo cáo. Ví dụ: M3 − B1 = +0.038 [+0.011, +0.076] (trung bình bootstrap 0.040),
M3 − Pooled = −0.037 [−0.078, +0.002].

**E11b: CI cho ablation.** Bootstrap theo doanh nghiệp cho từng biến thể bỏ một thành phần của M3:

| Bỏ thành phần | PR-AUC | Δ so với M3 | CI 95% |
|---|---|---|---|
| ký hiệu tương đối theo ngành | 0.114 | +0.014 | [−0.016, +0.051] |
| khai phá theo ngành (= Pooled ESP-LR) | 0.138 | +0.037 | [−0.002, +0.078] |
| co Bayes | 0.096 | −0.005 | [−0.021, +0.010] |
| kiểm soát FDR | 0.100 | −0.001 | [−0.002, +0.000] |
| lọc theo productivity | 0.113 | +0.012 | [−0.006, +0.029] |
| thứ tự thời gian (itemset thay chuỗi) | 0.092 | −0.009 | [−0.032, +0.013] |

Không khoảng nào loại trừ 0: trên dữ liệu này chưa thành phần nào của M3 thay đổi PR-AUC có ý nghĩa, kể cả thứ tự
thời gian.

**E11c: E3 với 100 lần chia ngẫu nhiên.** {{README_E11C}}

**E11d: lưới tham số mở rộng.** W = 3, ρ = 1.5 nằm ở biên lưới cũ nên thêm W = 2 và ρ = 1.2 (chọn trên validation như
cũ). Cấu hình cũ vẫn tốt nhất (validation 0.1376); W = 2, ρ = 3 gần như bằng (0.1375). Cấu hình chính không đổi, kết
quả test không cần chạy lại.

**Manifest.** `iaesp manifest` ghi `research/outputs/manifest.json`: phiên bản Python và thư viện, cấu hình của lần
chạy, SHA-256 của file dữ liệu và của mọi file kết quả, để đối chiếu một thư mục kết quả với mã và dữ liệu.

**Ví dụ minh họa:** doanh nghiệp C_535 (Machinery & Electronics) có điểm rủi ro thấp suốt 2000–2015, bị M3 cảnh báo ở cả
2016 và 2017 và nộp đơn phá sản năm 2019. Theo định nghĩa nhãn (h = 2), cửa sổ 2016 là âm nên cảnh báo năm đó vẫn bị
tính là báo động giả trong các thước đo. Đây là ví dụ được
chọn để minh họa, không phải số liệu đánh giá.

---

## 4. Cài đặt và chạy

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev,research]"   # cài package + lệnh `iaesp` (+ Jupyter cho notebook)

iaesp data us             # tải và làm sạch dữ liệu Mỹ -> research/data/us_firms.csv
iaesp run                 # thực nghiệm đầy đủ (~20 phút): chọn tham số, 8 mô hình, bootstrap, ablation
iaesp run --quick --no-ablation   # bản nhanh
iaesp experiments         # 6 thực nghiệm chẩn đoán E1–E6 (~30 phút, cần chạy `iaesp run` trước)
iaesp e7                  # E7a–e: tính đúng + hiệu năng bộ khai phá (~22 phút)
iaesp e7 --parts f --spmf spmf.jar   # E7f: đối chiếu với SPMF CM-SPAM (cần Java 25+ và spmf.jar)
iaesp e8                  # E8: giao thức chặt hơn, doanh nghiệp mới, dao động theo seed (~12 phút)
iaesp e9                  # E9: bảng 2×2 ký hiệu hóa × mức khai phá (~3 phút)
iaesp e10                 # E10: hoán vị theo DN, stability selection, mô hình phân cấp (~30 phút; --parts p|s|h)
iaesp e11                 # E11: chênh lệch điểm, CI cho ablation, 100 lần chia ngẫu nhiên, lưới mở rộng (~55 phút; --parts dagr)
iaesp figures             # vẽ lại mọi hình (nhãn tiếng Việt) từ kết quả đã lưu (~2 phút)
iaesp manifest            # ghi research/outputs/manifest.json (phiên bản, cấu hình, SHA-256 dữ liệu và kết quả)
iaesp serve               # web app: http://127.0.0.1:8000   ·   API docs: http://127.0.0.1:8000/docs
jupyter lab research/notebooks/   # 5 notebook của phần nghiên cứu
pytest                    # 26 test (~3 phút)
ruff check app research   # lint
```

`requirements-lock.txt` ghi đúng phiên bản thư viện (Python 3.13) đã tạo ra `research/outputs/`. File
`model_bundle.pkl` là pickle của scikit-learn/pandas nên chỉ nạp được với các phiên bản tương thích (cần cả `pyarrow`);
với môi trường khác, chạy lại `iaesp run` để tạo bundle mới.

Có `Makefile` (`make install | data | run | quick | smoke | serve | test | lint | docker`) và Docker:

```bash
docker build -t iaesp . && docker run -p 8000:8000 iaesp   # build tải dữ liệu và chạy thực nghiệm, run phục vụ web app
```

Kết quả nằm trong `research/outputs/`: `REPORT.md` (báo cáo tự sinh), `figures/*.png`, các bảng CSV (`metrics_test`,
`bootstrap_ci`, `paired_tests`, `lead_time`, `ablation`, `selection_w_rho`, `esp_industry_aware`, ...), và
`predictions.csv.gz`, `panel.csv.gz`, `model_bundle.pkl` mà web app sử dụng.

### Web app: phần ứng dụng "Risk Radar" và phần nghiên cứu "Hành trình khai phá"

Thanh bên chia hai nhóm tách biệt. Nhóm **Ứng dụng** là công cụ dự đoán nên chỉ chạy **một mô hình**: B2 (GBDT trên
tỷ số và độ trễ). Trên validation B2 và M4 gần như bằng nhau (0.182 so với 0.184); chọn B2 vì đơn giản hơn, không cần
khai phá mẫu khi chấm điểm. Lựa chọn này được chốt khi đã xem kết quả test (B2 0.181, cao nhất), nên con số test của B2
không phải đánh giá độc lập cho riêng quyết định triển khai. Các chuỗi ESP mà doanh nghiệp khớp được hiển thị cạnh điểm
số như **tín hiệu liên quan** để người dùng đối chiếu; B2 không dùng chúng làm đầu vào.

| Trang | Dùng để |
|---|---|
| **Tổng quan** | Chọn năm quan sát → số DN bị cảnh báo, số ca phá sản bắt được, cảnh báo qua các năm, phân bố điểm rủi ro, theo ngành, top rủi ro |
| **Danh sách cảnh báo** | Lọc năm, ngành → DN xếp theo rủi ro, ngưỡng, số tín hiệu khớp, kết cục thực tế |
| **Hồ sơ doanh nghiệp** | Đồng hồ rủi ro, đường rủi ro so với ngưỡng, **chuỗi tín hiệu khớp kèm tần suất ở DN phá sản / bình thường**, sparkline tỷ số, dòng sự kiện |
| **Chấm điểm DN mới** | Nhập tỷ số 2–4 năm → xác suất, cảnh báo, sự kiện so với ngành, tín hiệu khớp |
| **Thư viện tín hiệu** | Tra cứu ESP theo ngành / toàn thị trường, phạm vi (riêng ngành / nhiều ngành / mọi ngành), growth rate, đọc thành lời |
| **Mô hình** | Hiệu năng ngoài mẫu của mô hình triển khai: PR-AUC, ROC-AUC kèm CI, phát hiện sớm 1–3 năm, báo động giả, giao thức |

Giao diện sáng (mặc định, sidebar navy, điểm nhấn cam) và tối, dùng được trên điện thoại, tìm doanh nghiệp bằng phím `/`, đánh dấu rõ năm thuộc giai đoạn huấn luyện (điểm trong mẫu) hay test (ngoài mẫu).

Nhóm **Nghiên cứu · Hành trình khai phá** trình bày nghiên cứu phía sau mô hình, mỗi chương ứng với một notebook trong `research/notebooks/`:

| Chương | Nội dung |
|---|---|
| 1. Dữ liệu & ký hiệu hóa | Phá sản theo năm, chia tập theo thời gian, ngưỡng P20/P80 của từng tỷ số theo ngành, lift của 48 sự kiện, ví dụ từ tỷ số đến chuỗi |
| 2. Thuật toán & hiệu năng | Mã giả bộ khai phá, tham số, các tầng đếm đồng thời, **E7**: so với brute-force và SPMF, một lượt so với từng tầng, min_sup, kích thước dữ liệu, độ dài mẫu |
| 3. Tương phản & ESP | Công thức, ví dụ tính tay, phễu lọc 56.260 → 20.151, phân bố GR, không gian support, shrinkage, chọn W × ρ và top-k |
| 4. Mô hình & ablation | PR-AUC 8 mô hình kèm CI, kiểm định cặp tương tác, phát hiện sớm, ablation, bảng chỉ số đầy đủ, **E8**: giao thức chặt hơn, doanh nghiệp mới, dao động theo seed |
| 5. Phân tích sâu E1–E6, E9 | Chẩn đoán theo ngành, lặp lại ngoài mẫu, nhóm ngẫu nhiên, đường học, back-off phân cấp, độ vững, bảng 2×2 |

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
| GET | `/api/lab/data`, `/api/lab/mining`, `/api/lab/contrast`, `/api/lab/models`, `/api/lab/experiments` | dữ liệu của 5 chương Hành trình khai phá |

### Cấu trúc thư mục
```
app/                     PHẦN ỨNG DỤNG
└── riskradar/           api.py (REST API), scoring.py (chấm điểm DN mới), lab.py (API của Hành trình khai phá),
                         static/ (web một trang: HTML, CSS, ES module, biểu đồ SVG tự vẽ)
research/                PHẦN NGHIÊN CỨU
├── iaesp/               thư viện data mining: config, datasets/, data_io, symbolize, sequences, miner, contrast,
│                        models, evaluate, pipeline, experiments (E1–E6), scalability (E7), protocol (E8),
│                        factorial (E9), plots, report, cli
├── notebooks/           5 notebook đã chạy sẵn (dữ liệu, khai phá + E7, tương phản, mô hình, E1–E6)
├── tests/               test_miner (brute-force), test_contrast, test_sequences (nhãn, purging, winsorize),
│                        test_datasets, test_integration (pipeline → chấm điểm → API, đối chiếu web với huấn luyện);
│                        fixtures/us_sample.csv: 1.200 doanh nghiệp trích từ dữ liệu Mỹ, cho test và CI
├── data/                file gốc (raw/) và us_firms.csv do `iaesp data us` tạo ra
└── outputs/             kết quả: bảng CSV, figures/, experiments/, model_bundle.pkl, REPORT.md, logs/
pyproject.toml, requirements-lock.txt, Makefile, Dockerfile, .github/   cài đặt, phiên bản đã dùng, lệnh tắt, container, CI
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
* Dữ liệu chỉ có năm tài chính, không có ngày công bố báo cáo, nên giao thức giả định báo cáo năm t dùng được ở cuối
  năm t. Xếp hạng trong (ngành, năm) dùng báo cáo của cả nhóm trong năm đó.
* Kiểm định mẫu đếm theo cửa sổ, chưa hiệu chỉnh cho phụ thuộc giữa các cửa sổ của cùng doanh nghiệp (mục 2.3).
* Ca minh họa (C_535) được chọn sau khi xem kết quả; phần phân tích lỗi (bỏ sót, báo động giả) mới dừng ở số liệu tổng.

**Đã bổ sung (E10):** kiểm định hoán vị theo doanh nghiệp cho các so sánh mô hình, stability selection cho ESP, mô
hình phân cấp mẫu × ngành, manifest cho thư mục kết quả.

**Hướng phát triển.** Kiểm định ở mức *mẫu* theo doanh nghiệp (significant pattern mining, hoán vị nhãn theo cụm)
thay cho Fisher theo cửa sổ; tách tập khám phá và tập xác nhận mẫu; chọn mẫu ít dư thừa; đánh giá cuốn chiếu nhiều
mốc thời gian; theo dõi độ trôi của mẫu theo thời gian.

---

## 6. Chuẩn bị bảo vệ: câu hỏi hay gặp

| Câu hỏi | Trả lời ngắn (có bằng chứng trong repo) |
|---|---|
| Đóng góp chính là gì? | (1) Bộ khai phá tuần tự phân tầng cho support mọi (ngành × lớp) trong một lượt, trùng khớp với brute-force và SPMF trên mọi cấu hình đã đối chiếu. (2) Bằng chứng trên dữ liệu thật rằng mẫu tuần tự dự báo được phá sản và giải thích được cảnh báo. (3) Trả lời có kiểm chứng câu hỏi nên khai phá theo ngành hay gộp, kèm nguyên nhân (E1–E6). (4) Ứng dụng web dùng được. |
| Dữ liệu lấy ở đâu, có tin được không? | Bộ công khai của Lombardo et al. (2022). Chúng tôi phát hiện và sửa hai lỗi (mất dấu thập phân, sai thứ tự cột), kiểm chứng bằng 4 đẳng thức kế toán: sau khi sửa đúng ở ≥ 99,996% số dòng, nhiều nhất 3 dòng ngoại lệ trên 78.682 (`check_identities` trong `research/iaesp/datasets/us.py`). |
| Thuật toán khai phá có đúng không? | Ba lớp kiểm tra: `research/tests/test_miner.py` so với định nghĩa brute-force trên mọi mẫu ≤ 3 item, 3 mức gap; E7a trên dữ liệu thật; E7f so với CM-SPAM của SPMF (mã của người khác): khớp toàn bộ tập mẫu và support ở 12/12 lần chạy (10 ngành + toàn thị trường, max_gap 1 và 2). |
| Sao không dùng PrefixSpan/SPMF có sẵn? | Đã chạy để đối chiếu (E7f): CM-SPAM cho đúng cùng mẫu và support, và nhanh hơn khoảng 5 lần khi chỉ khai phá một tầng. Nhưng bước tương phản cần support của **mọi mẫu ở mọi (ngành × lớp)**, cùng ràng buộc gap. Khai phá riêng từng tầng chỉ cho support ở tầng mà mẫu phổ biến, nên phải đếm lại hợp các mẫu. E7b đo trung thực: riêng bước khai phá thì từng tầng nhanh hơn (24 s so với 53 s), nhưng tính cả đếm lại thì một lượt chung nhanh hơn khoảng 1,7 lần (53 s so với 91 s), cho kết quả trùng khớp. Mẫu chỉ mở rộng ở cuối nên cắt tỉa "∃ tầng" không bỏ sót mẫu. |
| Khai phá theo ngành kém khai phá gộp, có phải do cài đặt sai? | Cùng một code cho kết quả nhất quán ở ba nơi độc lập: kiểm định cặp M3 − M1, ablation ký hiệu, ablation khai phá. Mọi tham số chọn trên validation, test chỉ dùng một lần. |
| Vậy thông tin ngành vô dụng? | Không hẳn. E3 cho thấy ngành thật tốt hơn chia nhóm ngẫu nhiên (0.100 so với trung bình 0.079 của 10 lần, lần cao nhất 0.088), nhưng mọi cách chia đều thua khai phá gộp (0.138); E9 cho thấy ký hiệu hóa theo ngành cũng không giúp. Trên dữ liệu này, 38–157 dương mỗi ngành là quá ít và giai đoạn test có cú sốc năng lượng; ngành vẫn có mặt trong mô hình dưới dạng intercept. |
| Sao không dùng back-off ngành nhỏ về mẫu chung? | Đã thử (E5, HB-ESP-LR). Validation chọn giữ mẫu riêng cho cả 10 ngành, và trên test kết quả ngang M3, vẫn thua mẫu gộp. |
| Sao không chỉnh tham số để khai phá theo ngành thắng? | Chỉnh theo tập test là rò rỉ. Mọi tham số chọn trên validation; kết quả so sánh có kiểm định là một phát hiện: với vài chục ca phá sản mỗi ngành, khai phá gộp là mức phù hợp. |
| Có rò rỉ dữ liệu tương lai không? | Chia theo thời gian, khai phá/huấn luyện chỉ trên train (nhãn đến 2012, trước năm test đầu tiên), ngưỡng đặt trên validation, nhãn `t < F ≤ t+h`, loại quan sát censored. Hai điểm nhỏ đã kiểm tra ở E8: winsorize trên mọi năm (ảnh hưởng không đáng kể) và nhãn validation chạm 2014–2015 khi chọn W (purging làm mô hình mẫu thấp hơn ~0.03, hướng kết luận giữ nguyên). |
| Mô hình có dùng được cho doanh nghiệp mới? | Có nhưng yếu hơn: trên 1.054 doanh nghiệp chưa từng gặp, B2 đạt 0.123 so với 0.207 ở doanh nghiệp đã có lịch sử; M1 vẫn đứng thứ hai (E8b). |
| p-value thì sao, có hiệu chỉnh đa so sánh không? | Có (E10a): kiểm định hoán vị theo doanh nghiệp, Holm cho 7 so sánh. M1 − B1 và M3 − B1 vững sau hiệu chỉnh; M3 − M1 có p = 0.029 nhưng sau Holm là 0.14, nên chỉ nói "kém hơn ở mọi so sánh và mọi giao thức", không nói từng so sánh đều chắc chắn. Dưới giao thức chặt, M3 − Pooled qua cả Holm (0.048). |
| Mẫu có ổn định không? | E10b: 40 ESP gộp được chọn lại ở trung vị 100% số nửa mẫu; mẫu riêng một ngành chỉ 20%. Mô hình chỉ dùng ESP ổn định đạt 0.148, không kém bản đầy đủ. |
| Sao không dùng mô hình phân cấp? | Đã thử (E10c): hệ số chung + độ lệch theo ngành co về 0, chọn trên validation. Test 0.097, ngang M3, thấp hơn mô hình gộp có ý nghĩa. |
| Kết quả GBDT có ổn định không? | Dao động theo seed (early stopping): B2 0.172 ± 0.012 qua 10 seed. Vì vậy chênh lệch dưới ~0.02 giữa các GBDT không phải thứ hạng chắc chắn (E8c). |
| Vì sao metric chính là PR-AUC? | Tỉ lệ dương trên test chỉ 2,1%. ROC-AUC dễ cao giả tạo (B1 vẫn đạt 0.783), còn PR-AUC phản ánh chất lượng danh sách cảnh báo. |
| Nhiều mẫu như vậy, mẫu nào là ngẫu nhiên? | Fisher exact + BH-FDR trên toàn bộ (mẫu × tầng), cộng lọc productive, dùng như bộ lọc khám phá (đơn vị là cửa sổ, chưa hiệu chỉnh phụ thuộc trong doanh nghiệp). Bằng chứng chính là kiểm tra ngoài mẫu: E2 đo lại GR trên test, và mô hình dùng mẫu vượt logistic trên test. |
| Mẫu thì để làm gì khi GBDT mạnh hơn? | Mỗi cảnh báo của mô hình dựa trên mẫu kèm **mẫu đã khớp** đọc được (ví dụ "đòn bẩy tăng → vốn hóa/nợ thấp"), còn GBDT thì không. Đánh đổi: M1 thấp hơn B2 khoảng 0.04 PR-AUC (0.143 so với 0.181) và gần bằng ở thiết lập chia sớm (0.119 so với 0.125). Ứng dụng web kết hợp cả hai: B2 cho điểm, các mẫu khớp được hiển thị như tín hiệu liên quan (không phải lời giải thích trung thành của B2). |
| Áp dụng thực tế ra sao? | Web app chạy một mô hình (B2: ngang M4 trên validation, đơn giản hơn): Tổng quan → Danh sách cảnh báo → Hồ sơ doanh nghiệp xem chuỗi tín hiệu nào khớp. `POST /api/score` chấm một doanh nghiệp mới. |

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
