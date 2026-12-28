# P560 · Khi hai ảnh gần bằng điểm DD

[Hậu kiểm P559](../P559/README.md) trên mẫu P350. Với mỗi ảnh đúng thuộc top 200 DD, ghép hai ảnh sai gần nhất kẹp trên và dưới điểm DD của nó trong cùng truy vấn. Hai phía đều phải cách không quá hệ số 1,01. Nội suy tuyến tính theo log điểm. Giữ tất cả ảnh trùng. Lấy trung bình theo sketch rồi theo tập sketch ghép được. R = ∑ᵢ (qᵢpᵢ / qᵀp)² đo mức tập trung vào một từ. Chênh R dương khi ảnh đúng có bằng chứng tập trung hơn. Khoảng tin cậy 95% bootstrap 10.000 lượt theo cụm lớp, seed 42.

| Tập | Sketch ghép được | Số ảnh đúng tính theo từng truy vấn | Chênh R, điểm phần trăm |
|---|---:|---:|---:|
| Ext‑1 | 203/1.000 | 3.560 | +4,17 [−2,88, 10,77] |
| Ext‑2 | 402/840 | 7.717 | +1,32 [−3,41, 6,12] |

Chưa xác nhận chênh lệch khi kiểm soát điểm trong vùng có thể ghép. Khi xét mọi hạng, 994 / 833 truy vấn ghép được, chênh −1,61 / −0,23, cả hai khoảng đều chứa 0. Không suy rộng ra các truy vấn còn lại. P559 dùng hai cực đại theo lớp đúng và sai, P560 dùng cặp kẹp điểm nên cả đại lượng và mẫu phân tích đều thay đổi. Chưa tách được riêng hiệu ứng điểm và chọn mẫu. Chưa đủ bằng chứng để thưởng hoặc phạt mức tập trung nói chung.

Xem [kết quả](sensitivity.csv). Tái lập sau P558 bằng run.py launch, run.py check và report.py. Nhãn chỉ dùng cho hậu kiểm. Không có điểm phương pháp mới ở đây.
