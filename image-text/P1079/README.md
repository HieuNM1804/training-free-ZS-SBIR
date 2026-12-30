# P1079 · Các từ còn lại có nhận ra từ hữu ích?

**Loại.** Trên 1.840 sketch từ P1066, ghép 240 cặp từ liền hạng từ 33 đến 512 của DD. Chỉ đánh giá cặp mà cùng một từ thắng ít nhất 5 AP trên cả hai nửa gallery P302. Lấy trung bình từng sketch rồi lấy trung bình trên nhóm. Mọi sketch đều có cặp hợp lệ. Từ ứng viên không nằm trong trung bình của các từ dùng để dự đoán nó. So sánh sau khi chiếu bỏ hướng từ dẫn đầu với đối chứng dịch kênh hướng này.

| Độ chính xác | Ext‑1 | Ext‑2 |
|---|---:|---:|
| Nhóm trượt cả 35 cấu hình | 49,84 | 50,61 |
| Đối chứng dịch kênh trên nhóm đó | 49,95 | 49,21 |
| Toàn mẫu | 47,36 | 50,12 |

Tín hiệu không đạt tiêu chí đã khóa. Đây là chẩn đoán có nhãn. Các cột AP trong bảng chỉ đánh giá một từ trên hai nửa. Tín hiệu hỗ trợ lưu FP16, đồng điểm tính nửa lượt. [Kết quả](summary.csv). Chạy `python audit.py --v114 <thư_mục_V114/full1>` như P1078.
