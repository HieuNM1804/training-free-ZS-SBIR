# Hai phần của MLP cuối phụ thuộc cách đọc và điểm gốc

18/12/2026 · `research/cls-recipient-contrast` · `4922e206` · T4 · Ext‑1 phát triển. [Kế hoạch](role_reciprocalread-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_reciprocalread.py) · [CPU](../../../experiments/ext1_pair_replay/role_reciprocalread_report.py) · [Dữ liệu](role_reciprocalread.npz) · [Bảng](role_reciprocalread.txt) · [Phần 1](role_recipient.md).

B là đầu ra MLP trung bình trên 49 patch, S là phần còn lại trong lần ghi vào CLS. Đọc cả hai miền tại cùng một trạng thái. CI95 ghép 25 lớp, 5.000 lượt seed 42. Các số là điểm mAP. Giữ toàn bộ ảnh trùng.

| Cách đọc | Trước MLP | Chỉ B | Chỉ S | B và S | Tương tác |
|---|---:|---:|---:|---:|---:|
| Cosine |36,396|34,947|27,904|30,161|+3,706|
| z |73,711|70,481|49,798|78,014|+31,446|

**Bác bỏ giả thuyết chính.** Tác dụng S trung bình qua hai trạng thái của B trên z là −8,190 [−11,681, −5,061]. Chênh với cosine −1,551 [−5,702, 2,589]. Thêm S khi B có mặt tăng 7,533 [4,981, 10,177] trên z nhưng khi B vắng mặt giảm 23,913 [18,381, 30,021]. Tương tác dương ở 24 lớp và có CI [25,479, 37,757]. Đây là hiệu của hai hiệu, không phải mức tăng so với z. Tác dụng cả MLP lên tỷ lệ thắng ảnh nguồn trước 99 nguồn cùng lớp là −0,034 [−0,671, 0,620] điểm phần trăm.

Dùng B từ một ảnh khác trong cùng miền, chọn ngẫu nhiên, giữ độ dài và tính lại S cho tổng không đổi, làm thay đổi đóng góp B chỉ 0,220 điểm theo trị tuyệt đối, CI của gốc trừ hoán đổi [−0,717, 0,289]. Chưa phải thử thay B trực tiếp khi S cố định. Có thể tương tác lớn là hệ quả cách chia hằng số. Mốc trước MLP tính ngược bằng phép trừ float32 khác mốc trực tiếp tối đa 0,000045 mAP và 0,0171 điểm tỷ lệ thắng nguồn theo lớp. Tái tính bằng mốc trực tiếp không thay đổi kết luận. Mốc cuối khớp hoàn toàn.

