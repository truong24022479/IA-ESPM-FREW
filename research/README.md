# Phần nghiên cứu Data Mining

Thư mục này là phần **nghiên cứu** của dự án: thư viện data mining, notebook, kiểm thử, dữ liệu và kết quả.

```
research/
├── iaesp/         thư viện: dữ liệu, ký hiệu hóa, cửa sổ chuỗi, bộ khai phá, thống kê tương phản,
│                  mô hình, đánh giá, thực nghiệm E1–E11, manifest, hình và báo cáo tự sinh
├── notebooks/     5 notebook đã chạy sẵn, mỗi notebook một chương
├── tests/         26 test (brute-force miner, Fisher/FDR, nhãn, kiểm duyệt, purging, hoán vị, mô hình phân cấp, manifest, đầu-cuối, đối chiếu web) + mẫu 1.200 DN
├── data/          dữ liệu thật: file gốc (raw/) và us_firms.csv do `iaesp data us` tạo ra
└── outputs/       kết quả của `iaesp run`, `iaesp experiments`, `iaesp e7`, `e8`, `e9`, `e10`, `e11` (bảng, hình, mô hình, REPORT.md)
```

## Notebook

Mỗi notebook có code chạy được, bảng, hình và nhận xét. Notebook gọi trực tiếp thư viện `iaesp` và đọc kết quả trong `outputs/`; chúng không tự sinh số liệu riêng nào.

| Notebook | Nội dung | Mã nguồn chính (`iaesp/`) |
|---|---|---|
| [01_du_lieu_va_ky_hieu_hoa.ipynb](notebooks/01_du_lieu_va_ky_hieu_hoa.ipynb) | Dữ liệu, thiếu dữ liệu và phân phối theo lớp (EDA), ký hiệu hóa theo ngành, sự kiện trước phá sản, cắt cửa sổ và chia tập theo thời gian | `data_io.py`, `symbolize.py`, `sequences.py` |
| [02_khai_pha_chuoi.ipynb](notebooks/02_khai_pha_chuoi.ipynb) | Thuật toán khai phá mẫu tuần tự phân tầng; **E7**: tính đúng so với brute-force và thư viện SPMF, một lần duyệt so với từng tầng, khả năng mở rộng | `miner.py`, `scalability.py` |
| [03_thong_ke_tuong_phan.ipynb](notebooks/03_thong_ke_tuong_phan.ipynb) | Growth rate, shrinkage Bayes, Fisher + BH-FDR, productive, Cochran Q; phễu lọc ESP; chọn W, ρ, top-k | `contrast.py`, `models.py` |
| [04_mo_hinh_va_ablation.ipynb](notebooks/04_mo_hinh_va_ablation.ipynb) | 8 mô hình, khoảng tin cậy bootstrap, so sánh cặp, phát hiện sớm, ablation; **E8**: kiểm tra giao thức (winsorize chỉ trên train, purging) và doanh nghiệp mới, dao động theo seed; **E10a**: kiểm định hoán vị theo doanh nghiệp + Holm | `models.py`, `evaluate.py`, `pipeline.py`, `protocol.py`, `extended.py` |
| [05_thuc_nghiem_E1_E6.ipynb](notebooks/05_thuc_nghiem_E1_E6.ipynb) | Khai phá theo ngành hay khai phá gộp: E1–E6 tìm câu trả lời và nguyên nhân; **E9**: bảng 2×2 ký hiệu hóa × mức khai phá; **E10b–c**: stability selection, mô hình phân cấp | `experiments.py`, `factorial.py`, `extended.py` |

Các chương này cũng có trên web, ở khu **Hành trình khai phá** (`iaesp serve`, nhóm "Nghiên cứu" ở thanh bên).

## Chạy lại

Chạy từ thư mục gốc của repo:

```bash
pip install -e ".[dev,research]"
iaesp data us            # tải dữ liệu thật -> research/data/us_firms.csv
iaesp run                # pipeline chính -> research/outputs/            (~20 phút)
iaesp experiments        # E1–E6        -> research/outputs/experiments/  (~20 phút)
iaesp e7                 # E7a–e        -> research/outputs/experiments/  (~22 phút)
iaesp e7 --parts f --spmf spmf.jar   # E7f: đối chiếu SPMF (cần Java 25+)
iaesp e8                 # E8: giao thức chặt hơn + doanh nghiệp mới       (~5 phút; --fresh chọn lại tham số, ~25 phút)
iaesp e9                 # E9: bảng 2×2 ký hiệu hóa × mức khai phá         (~3 phút)
iaesp e10                # E10: hoán vị, stability selection, phân cấp     (~30 phút; --parts p|s|h)
iaesp e11                # E11: chênh lệch điểm, CI ablation, 100 lần chia, lưới mở rộng (~55 phút)
iaesp figures            # vẽ lại mọi hình từ kết quả đã lưu
iaesp manifest           # outputs/manifest.json: phiên bản, cấu hình, SHA-256
pytest                   # 26 test
jupyter lab research/notebooks/
```

Notebook 01–03 tải lại dữ liệu và chạy một phần thuật toán ngay trong notebook (ký hiệu hóa, ví dụ khai phá, kiểm tra brute-force trên 300 chuỗi). Notebook 04–05 đọc kết quả đã lưu, vì huấn luyện đủ 8 mô hình và 500 lần bootstrap mất nhiều thời gian. Notebook tự tìm thư mục gốc của repo, nên mở từ đâu cũng chạy được mà không cần sửa đường dẫn.
