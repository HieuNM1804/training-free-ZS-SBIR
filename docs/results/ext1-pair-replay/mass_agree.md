# Kiểm tra toàn bộ cặp nguồn

[Kế hoạch](mass_agree-plan.md) · [Mã](../../../experiments/ext1_pair_replay/mass_agree.py) · [T4](mass_agree.npz) · [Tái lập](../../../experiments/ext1_pair_replay/mass_agree_report.py) · [Kết quả](mass_agree.txt)

17/12/2026, `research/conditional-patch-moment`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`, Sketchy Ext‑1 phát triển, 123.750 cặp nguồn. Tính mọi hạng trước khi phân tích nhãn. Đối chiếu từng AP và tỷ lệ đồng ý của hai nguồn với [bảng chuyển đổi](mass_winner.md). Xét thay đổi xác suất chọn cùng một ảnh giữa hai ứng viên khi chuyển từ B sang C. Đơn vị điểm phần trăm, khoảng bootstrap ghép 25 lớp đích, seed 42, 5.000 lần, cố định nhóm đối chứng.

| Người chọn | Cùng lớp đích | Khác lớp đích | Chênh |
|---|---:|---:|---:|
| Hai sketch ngoài cặp | +1,602 | +1,773 | −0,171 [−0,724, 0,417] |
| Một nguồn đích với một sketch ngoài cặp | +1,545 | +0,635 | +0,910 [0,389, 1,453] |

**Bác bỏ giải thích thuần theo lớp.** Độ đồng ý tăng ở cả hai quần thể. Ở hàng đầu, khác biệt có khoảng chứa 0. Hàng thứ hai cho thấy liên hệ giữa lựa chọn nguồn và người ngoài tăng rõ hơn ở cùng lớp. 98 nguồn còn lại được tính đều trong lớp, nhóm ngoài lớp lấy hai lớp riêng trong 24 lớp còn lại. Hai nhóm có cấu trúc khác nhau. Đây là phân tích trên dữ liệu phát triển, không xác định cơ chế nhân quả của đặc điểm pixel. Xem thêm [phân rã hạng một](mass_schur.md).
