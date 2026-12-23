# Khớp thời điểm hình thành bằng chứng trong block 12

22/12/2026 · `research/terminal-evidence-birth` trên `4922e206` · [Kế hoạch và công thức](role_birth-plan.md) · [GPU 0 B1](../../../experiments/ext1_pair_replay/role_bbirth.py) · [GPU 1 Z](../../../experiments/ext1_pair_replay/role_nbirth.py) · [Đối chứng B1](../../../experiments/ext1_pair_replay/role_bclock.py) · [Đối chứng Z](../../../experiments/ext1_pair_replay/role_nclock.py) · [Kiểm chứng](../../../experiments/ext1_pair_replay/role_birth_report.py) · [Số liệu](role_birth.txt).

**Loại trên cả hai baseline.** Trên Ext‑1, 14.179 sketch và 17.100 photo gồm cả ảnh trùng. Mỗi tọa độ được tách thành ba phần bảo toàn chuẩn theo lượng xác suất còn giữ sau ba lần đọc CLS của block cuối. Khi khớp tên, mức tương thích thời điểm là tích vô hướng hai căn phân bố. Dùng đủ ba phần cho từng ảnh, không dùng lại nhãn hay thống kê gallery. Tăng gấp ba chiều lưu trữ. Mỗi baseline giữ một từ điển.

| Hệ | mAP gốc | mAP mới | Δ mAP và CI95 | Lớp tăng | Δ @200 | Δ P@100 |
|---|---:|---:|---:|---:|---:|---:|
| B1 |68,803|69,611|+0,808 [−0,465, 2,085]|14/25|−0,203|−0,287|
| Z thuần CLIP |75,101|74,556|−0,545 [−0,982, −0,182]|9/25|−0,410|−0,362|

Tái lập AP gốc có sai số tuyệt đối trung bình nhỏ hơn 2×10⁻⁷. Bootstrap ghép lớp 5.000 lượt, seed 42. So với bản xoay ba thời điểm ở photo, khớp đúng tốt hơn 12,613 và 4,343 điểm. Đối chứng này phá cả phân bố chung giữa các tầng, làm lợi ích có vẻ lớn. Khi đổi thông tin thời điểm của hai tên liền hạng trong cùng photo, hiệu đúng trừ đổi của B1 là +5,905 [2,837, 9,312], Z là −0,246 [−0,663, 0,111]. Đổi bên sketch thì cả hai CI đều chứa 0. B1 có hệ số photo âm, đổi theo hạng softmax chưa đảm bảo hai hệ số gần nhau. Không đủ căn cứ quy độ nhạy này cho đồng bộ ngữ nghĩa. Bản Z đối chứng chạy lại sau khi bỏ các tầng không dùng khỏi bộ nhớ, kết quả chính lặp đúng theo lớp. Z cũ 78,014 dùng từ điển trộn và chỉ là tham chiếu lịch sử.
