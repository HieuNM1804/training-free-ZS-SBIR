# P764–766 · Vì sao khôi phục metric cosine tuyến tính làm mất khả năng phân biệt?

[Giả thuyết](plan.md) · [Điểm](results.csv) · [Phân tích phổ](p765.md) · [Năng lượng](results765.json) · [Kiểm tra bỏ hướng](p766.md) · [Đối chứng từng hướng](results766.csv)

## Zero-data, mẫu phát triển

Loại đối ngẫu P764. Với 1.000 và 840 sketch, một RGB/lần, gallery giữ đủ 17.100 và 12.552 photo, điểm KD là

| Phương án | Ext‑1 @all | Ext‑2 @200 |
|---|---:|---:|
| DD | 76,423 | 74,508 |
| P376 | 76,238 | 74,810 |
| Đối ngẫu ở sketch | 5,471 | 5,175 |
| Đối chứng đổi dấu tọa độ | 4,599 | 6,660 |
| Đối ngẫu ở photo | 4,943 | 6,551 |
| Làm trắng hai phía | 12,483 | 12,660 |

Tính trực tiếp nghịch đảo hiệp phương sai trong `p764.py` thất bại ở kiểm tra đồng nhất trước khi chấm. Cùng giả thuyết dùng SVD của bảng từ trừ tâm trong `p764s.py` đạt sai số 1,1e−11. Độ lệch chuẩn logit giữ trong 5e−7 phía sketch. Top 1 đổi ở toàn bộ sketch cả hai tập khi áp dụng đối ngẫu một phía. Chênh mAP so với P376 là −70,77 [−75,16, −66,03] và −69,63 [−78,24, −60,12]. Tái lập bằng `report.py` từ thư mục này.

## Chẩn đoán riêng trên 83 lớp tham chiếu

Trị riêng nhỏ nhất 1,68e−12. Sau đối ngẫu, riêng trục này chiếm trung bình 92,03% năng lượng logit của sketch, 91,04% của photo. Bỏ trục này trên P376 không đổi top 1 của 2.656 sketch và AP gần như không đổi. Sau nghịch đảo, số sketch cùng chọn từ phổ biến nhất giảm từ 2.637 xuống 2.347, không qua điều kiện giảm một nửa. Bỏ pháp tuyến của LayerNorm cuối phía text làm con số này xuống 799 nhưng AP vẫn chỉ 2,93. Không quy lỗi cho LayerNorm hay coi đây là nguyên nhân giới hạn P376. Kiểm tra bằng `report766.py`.
