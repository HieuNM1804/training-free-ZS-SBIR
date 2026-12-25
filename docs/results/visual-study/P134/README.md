# P134 · Xếp đúng riêng từng chiều và phân biệt hai lớp

**Bác ưu thế được dự đoán cho Qfix.** Giữ 49 patch, thay query ở sketch (Qfix) tăng 3,131 mAP so với NP. Thay ở photo (Pfix) tăng 2,922. Nhưng hiệu thay dấu tổng biên Qfix trừ Pfix trên nhóm đều là −0,095 [−0,143, −0,042]. Đối chứng j sai lớp cho hiệu chênh khác. Chưa loại khả năng bão hòa. Kiểm tra tiếp bằng P135.

Đã dùng bảng hạng cùng khóa KD của P128 sau chấm, CLIP 30,161, NP 63,739, Qfix 66,870, Pfix 66,661, FP 69,159 mAP@all trên 14.179 sketch. Lấy mẫu giữ tổng trọng số bằng 1−AP CLIP tới sai số 2,3×10⁻¹⁵, 9.471.263 cơ hội lấy mẫu mỗi nhóm. Điểm dưới là 100 lần khối lượng chênh trên lỗi cũ, không phải ΔmAP. Seed 42, 10.000 bootstrap lớp truy vấn, cố định j.

|NP sang|Sửa / hỏng phía i|Đổi dấu biên tổng thuần|Thay đổi cùng đúng|
|---|---:|---:|---:|
|Qfix|2,423 / 0,783|−0,006 [−0,035, 0,021]|1,431 [0,863, 2,098]|
|Pfix|2,975 / 1,173|0,088 [0,040, 0,134]|1,625 [0,974, 2,335]|
|FP|4,074 / 1,247|0,064 [0,008, 0,121]|2,451 [1,553, 3,481]|

Nhóm sát cạnh, Qfix trừ Pfix là −0,00017 [−0,00030, −0,00005] trên dấu tổng. Ngoại lệ này loại dự đoán chính ngay cả khi chênh trừ placebo dương. Hòa, mảng, điều kiện và thống kê đầy đủ ở decision.json. Tái lập bằng transfer.py --start trên Kaggle sau P128 rồi check.py trên tệp tổng hợp.
