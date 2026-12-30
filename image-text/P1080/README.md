# P1080 · Các vector ảnh có nhận ra từ hữu ích ở hạng 33–512?

**Loại theo tiêu chí đã khóa.** So sánh hai từ liền hạng trong DD, giữ cặp có cùng từ thắng từ 5 AP trở lên ở cả hai nửa P302. Lấy trung bình trên từng sketch rồi trên nhóm. Không dùng nhãn trong tính logit. Chỉ phân tích sau đánh giá trên P1066 qua research.ipynb.

| Tỷ lệ chọn đúng, % | Ext‑1 | Ext‑2 |
|---|---:|---:|
| FP trên toàn mẫu 1.000 / 840 | 60,40 | 55,66 |
| FP ở nhóm trượt cả 35 cấu hình, 136 / 92 | 56,75 | 51,93 |
| Bỏ cặp có tên lớp ở nhóm này | 56,68 | 51,89 |
| Chỉ cặp mà P1079 chọn sai trong nhóm | 58,51 | 52,05 |

CI95 ở nhóm chính là [52,41, 60,39] / [49,11, 54,17]. Chênh với dịch kênh là +5,42 / +1,94, cận dưới −1,71 trên Ext‑2. Các phần trăm trên đo khả năng chọn từ, không phải mAP. Chạy `python audit.py --v114 <thư_mục_V114/full1>` như P1079. Xem [kết quả](summary.csv).
