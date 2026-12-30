# P1070 · Khi nào có cơ hội sửa và khi nào bộ chọn thực sự sửa được?

Phân tích AP lưu ở P539 trên 1.000 / 840 sketch. Ở mỗi split trung vị có 7 trong 32 đề xuất thắng DD, 2 đề xuất thắng hơn 1 điểm. Có 633 / 484 sketch mà không đề xuất nào tăng hơn 5 điểm. Với hai sketch cùng lớp, đo AUC của âm xác suất cực đại của DD để dự báo hai biến cố.

| Biến cố | Ext‑1 | Ext‑2 |
|---|---:|---:|
| Tồn tại đề xuất tăng hơn 5 AP | 75,88 | 66,47 |
| P538 chọn được đề xuất thắng DD | 45,64 | 56,09 |

Hai biến cố có ngưỡng khác nhau. Không dùng nhãn để suy luận. Nếu chỉ được giữ DD hoặc lấy kỳ vọng AP khi chọn đều, dù biết AP vẫn chỉ đạt 77,13 / 77,00 trên mẫu. Xem [bảng](summary.csv) với CI95 bootstrap lớp, seed 42. Chạy `python audit.py` từ đây. Đây là chẩn đoán, không phải mAP của phương pháp mới.
