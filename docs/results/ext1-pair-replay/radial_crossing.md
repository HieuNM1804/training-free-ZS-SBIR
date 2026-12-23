# Ảnh sai nào giải thích mức tăng 3,367 mAP?

[Đổi vai trò của cùng photo](radial_roles.md) và [kiểm tra precision khi ảnh đúng](radial_positive.md) cho thấy cả hai nhóm đều tăng.

Sketchy Ext‑1 phát triển, `research/radial-patch-moment` tại `e04f01ef`, Kaggle Tesla T4. [Kế hoạch](radial_crossing-plan.md) · [GPU](../../../experiments/ext1_pair_replay/radial_crossing.py) · [Dữ liệu](radial_crossing.npz) · [CPU](../../../experiments/ext1_pair_replay/radial_crossing_report.py) · [Kết quả](radial_crossing.txt)

Với M ảnh đúng, ảnh đúng thứ j ở hạng fⱼ và rⱼ của F và R. Điểm AP chênh j(fⱼ−rⱼ)/(M fⱼ rⱼ). Mỗi ảnh âm rơi từ trước j xuống sau j đóng góp +j/(M fⱼ rⱼ), chiều ngược lại đóng góp âm. Không yêu cầu ảnh đúng thứ j ở hai hệ là cùng ảnh. Kiểm tổng theo từng truy vấn và từng lớp. Phép đo chỉ dùng thứ tự, tránh [lỗi đổi dấu khi thay thang](radial_quantile.md).

Với mỗi cặp lớp truy vấn và lớp ảnh sai, chia photo sai thành hai nửa theo tần suất đứng trước ảnh đúng trên 23 lớp khác, lấy trung bình F và R. Không dùng thống kê này khi trích xuất hay xếp hạng. Giữ đủ 17.100 ảnh, 14.179 sketch. Bootstrap 5.000 lần, ghép 25 lớp seed 42, giữ nhóm và gallery cố định.

| Nửa ảnh sai | Đóng góp ròng mAP | Khoảng 95% |
|---|---:|---:|
| Thường gây nhầm | +2,931 | 2,167–3,710 |
| Ít gây nhầm | +0,436 | 0,151–0,712 |
| Chênh lệch | +2,495 | 1,933–3,097 |

Chênh dương ở cả 25 lớp, còn +2,442 và +2,505 khi chia 23 lớp ngoài thành hai phần rời. Tổng các đóng góp dương +5,214, âm −1,847. Theo bốn phần liên tiếp của số ảnh đúng, mức tăng lần lượt +0,334, +0,581, +0,852 và +1,601. Phần cuối tương ứng 47,5% mức tăng.

## Kiểm tra bổ sung

Ở từng cặp trong 600 cặp lớp, cân hai nhóm bằng trọng số chung uv/(u+v) với u,v là số đảo hạng baseline đã chia số ảnh đúng mỗi truy vấn. Tỷ lệ giảm ròng so số lỗi ban đầu là 16,87% và 12,31%, chênh +4,57 điểm phần trăm [2,68, 6,53], dương 22/25 lớp. Hai nửa lớp ngoài cho +4,11 và +4,82 điểm. Đây là thay đổi ròng số đảo hạng. Không suy ra xác suất sửa chính một cặp hoặc nguyên nhân từ nền. Chưa phân biệt được việc đẩy ảnh âm xuống với nâng ảnh đúng lên.

[Kiểm tra trên cùng photo sau ghép theo mức gây nhầm](radial_recurrence.md).
