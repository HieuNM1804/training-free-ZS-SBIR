# P131 · Tách tín hiệu chọn patch khỏi nội dung đọc

**Loại giả thuyết.** Trên 14.179 sketch và 17.100 photo của Sketchy Ext‑1, can thiệp hai phía đạt 68,119 mAP@all. So với Psham, chênh lệch là −2,233 điểm, CI 95% [−3,286, −1,169]. Chỉ 5 trong 25 lớp tăng. So với FP, chênh lệch là −1,040 [−1,729, −0,379].

Giữ nguyên trọng số chọn patch ở block 12. Ở từng head, trừ phần biến thiên của value dọc hướng đầu vào quyết định logit, giữ nguyên giá trị trung bình trên 49 patch. Cấu hình chính `Both` áp dụng cùng can thiệp trên cả hai miền. Không dùng text, ảnh seen, thống kê gallery hay augmentation. Xem [kế hoạch](plan.md).

| Cấu hình | mAP@all |
|---|---:|
| CLIP | 30,161 |
| FP | 69,159 |
| P01 | 70,326 |
| Psham | 70,353 |
| Both | 68,119 |
| Sketch | 67,580 |
| Photo | 69,512 |

Khoảng tin cậy dùng bootstrap ghép cặp theo 25 lớp, 10.000 lượt, seed 42. Kết quả không ủng hộ việc coi toàn bộ thành phần này là nhiễu miền. Can thiệp làm hỏng nhiều thứ tự cặp hơn số cặp sửa được so với FP. Cả năm điều kiện giữ lại đều thất bại. Dừng tại Ext‑1.

[Bảng đầy đủ](metrics.csv) · [So sánh ghép cặp](paired.json) · [Quyết định](decision.json) · [Kiểm tra hai phần dữ liệu](validation.json)
