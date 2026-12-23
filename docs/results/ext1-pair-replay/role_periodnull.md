# Khi nào bỏ tên đầu làm giảm AP?

22/12/2026 · Sketchy Ext‑1 phát triển · `research/causal-name-state` · [Kế hoạch](role_periodnull-plan.md) · [B1](../../../experiments/ext1_pair_replay/role_bperiod.py) · [Z](../../../experiments/ext1_pair_replay/role_nperiod.py) · [Tái lập](../../../experiments/ext1_pair_replay/role_periodnull_report.py) · [Bảng](role_periodnull.txt).

## Tách mức thay đổi sau khi chấm toàn tập

Từ [phép loại tên đầu](role_axisbound.md), dùng phần chênh của cột 8 và cột 0 trong data (đếm từ 0). Từng truy vấn giữ đủ 17.100 ảnh. Chia nhóm sau khi tính AP. Không chọn nhóm bằng nhãn khi dự đoán. Các cột trung bình nhóm tính bằng điểm AP, cột cuối là điểm mAP.

| Hệ | Số tăng | Trung bình tăng | Số giảm | Trung bình giảm | Toàn tập |
|---|---:|---:|---:|---:|---:|
| B1 | 4671 | +5.773 | 9508 | -14.046 | -7.517 |
| Z | 6175 | +0.967 | 8004 | -7.414 | -3.764 |

## Đối chứng riêng cho phép chỉ giữ tên đầu

AP chỉ giữ tên đầu giống nhau trong từng cặp ghép theo lớp và tên. Khi chỉ xét phần tăng dương so với gốc, tín hiệu dấu kết câu phân tách hai thành viên −0,007 điểm ở B1 và +0,206 ở Z. Thay dấu kết câu bằng trạng thái dấu của tên khác đạt −0,083 và +0,235. Hiệu thật trừ hoán vị trên Z −0,028 [−0,236, 0,158], B1 +0,076 [−0,273, 0,465]. Cả hai không vượt kiểm tra đặc hiệu. Không dùng tín hiệu này để tạo method.
