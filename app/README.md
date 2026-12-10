# Phần ứng dụng: Risk Radar

Ứng dụng web cảnh báo sớm phá sản, xây trên thư viện data mining `iaesp` ([`research/iaesp/`](../research/iaesp/)).

```
app/riskradar/
├── api.py        FastAPI: giám sát, hồ sơ doanh nghiệp, chấm điểm, mô hình
├── scoring.py    chấm điểm một doanh nghiệp mới từ 2–4 năm tỷ số
├── lab.py        API của khu Hành trình khai phá (phần nghiên cứu trên web)
└── static/       giao diện một trang (ES module thuần, biểu đồ SVG tự vẽ, sáng/tối)
```

Chạy: `iaesp serve` rồi mở http://127.0.0.1:8000 (đọc kết quả trong `research/outputs/` do `iaesp run` tạo ra). Tài liệu API tự sinh ở `/docs`.

**Mô hình.** Ứng dụng chạy **một** mô hình: GBDT trên tỷ số tài chính 3 năm và mức thay đổi (B2), mô hình có PR-AUC test cao nhất trong 8 mô hình đã đánh giá. Ngưỡng cảnh báo được đặt trên giai đoạn kiểm định để báo động giả khoảng 10%. Mỗi cảnh báo kèm các chuỗi tín hiệu (ESP) mà doanh nghiệp khớp, để giải thích vì sao doanh nghiệp bị gắn cờ.

| Trang | Dành cho |
|---|---|
| Tổng quan | danh mục theo năm: số cảnh báo, số ca bắt được, phân bố rủi ro, theo ngành |
| Danh sách cảnh báo | lọc theo năm, ngành; xếp theo rủi ro |
| Hồ sơ doanh nghiệp | đường rủi ro, tín hiệu giải thích, tỷ số, dòng sự kiện |
| Chấm điểm DN mới | nhập tỷ số của một doanh nghiệp ngoài dữ liệu |
| Thư viện tín hiệu | tra cứu 20.151 ESP theo ngành, loại, độ mạnh |
| Mô hình | hiệu năng ngoài mẫu và giao thức đánh giá |

Phần nghiên cứu (thuật toán, thực nghiệm E1–E7) nằm ở [`research/`](../research/) và ở khu **Hành trình khai phá** của cùng ứng dụng web.
