# Khác biệt bản vẽ cùng nguồn và hai MLP trước đầu đọc

18/12/2026, Ext‑1 phát triển. `research/radial-patch-moment` trên `e04f01ef`. CPU đọc lại dữ liệu T4. [Kế hoạch](radial_pair-plan.md) · [Mã](../../../experiments/ext1_pair_replay/radial_pair_report.py) · [Kết quả](radial_pair.txt) · [Đầu đọc](redraw_peak.md) · [Lỗi](radial_loss.md)

Trên toàn bộ 35.852 cặp không thứ tự thuộc 2.499 nguồn, mỗi nguồn có trọng số bằng nhau. Chênh AP tuyệt đối trung bình của R là 21,51 [18,82, 24,21] điểm. Nếu hai bản vẽ có cùng số ô phẳng, 2.225 cặp trên 1.389 nguồn cho 22,22 [19,31, 25,34]. R và B1 đồng thuận 82,53% [81,25, 83,71] và 84,02% [82,09, 85,90] theo hai phép đo, tính hòa là nửa. Xét cả hai chiều cho hệ số tương quan giữa các hiệu AP tương ứng 0,833 và 0,839.

Đo biên lớp đúng so đối thủ mạnh nhất trên các ô có nét với đầu đọc chẩn đoán đã lưu, loại ảnh nguồn khi tính tâm đúng lớp, giữ đủ gallery trong AP. Hiệp phương sai giữa hiệu AP và hiệu biên cuối bằng tổng phần đầu, hai bước attention và hai bước MLP. Hai MLP đóng góp 72,50% cho R và 71,50% cho B1. Cố định đối thủ từ đầu cho 73,52% và 72,93%. Không thể diễn giải đây là tỷ lệ lỗi do MLP gây ra. Số liệu thăm dò, 5.000 bootstrap 25 lớp, seed 42.

[Tách hướng và độ lớn](radial_direction.md).
