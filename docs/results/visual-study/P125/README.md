# P125 · Đổi nguồn trong lớp

**Bác giả thuyết suy giảm phân biệt ảnh nguồn.** Khi thay riêng query ở sketch từ NP sang Qfix, biên cosine đổi đúng nguồn so với ghép chéo trong lớp thay đổi −0,000009 [−0,000676, +0,000700]. Chênh tần suất đúng nguồn trong top 200 giảm 0,186 điểm phần trăm [−0,658, +0,265]. Hai nửa xen kẽ có dấu thay đổi cosine ngược nhau. Không suy ra tương đương. Trong khi đó, biên lớp đúng so với sai tăng 0,01905 [0,01578, 0,02239] ở cả 25 lớp và mAP@all tăng 3,131 điểm. Phải đo riêng hai loại phân biệt.

Cùng 14.179 sketch từ 2.500 nguồn và 17.100 photo. Mỗi ảnh trùng giữ ID riêng. Các cặp được chọn theo nguồn trước khi xem điểm. Phân tích sau chấm Ext‑1, bootstrap 25 lớp ghép 10.000 lần, seed 42. Hậu kiểm không phải mAP truy hồi instance. Nhánh `research/visual-source-switch`, chạy `test.py` và `extra.py` trong `experiments/visual_source_switch` từ thư mục gốc. Công thức được đối chiếu với 27 bảng đếm tường minh. Không dựa vào chú thích số mục của bài Sain trong kế hoạch để kết luận, chưa truy cập lại được bản CVF.

[Khóa](plan.md) · [Kết quả](decision.json) · Hậu kiểm (tệp cục bộ) · [Nguồn](../P123/README.md)
