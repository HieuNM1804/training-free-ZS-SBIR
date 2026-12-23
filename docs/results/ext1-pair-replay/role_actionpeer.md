# Quyết định sửa tên có lặp lại khi đổi bản vẽ?

22/12/2026 · [Đăng ký](role_actionpeer-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_actionpeer_report.py) · [Kết quả](role_actionpeer.txt). Chỉ hậu kiểm trên Ext‑1. Mỗi bản vẽ tham chiếu được sử dụng đáp án để chọn một trong ba trạng thái ở @all rồi chuyển lựa chọn sang bản đích. Không dùng vào hệ thống truy hồi.

| Nguồn quyết định | B1 Δ@all | Z Δ@all |
|---|---:|---:|
| Cùng tên, gần xác suất, khác nguồn | +0,150 [−0,831, 1,232] | +0,572 [−0,048, 1,310] |
| Thêm điều kiện cùng lớp | +1,872 | +1,058 |
| Cùng tên, cùng ảnh nguồn | +1,843 | +1,053 |
| Khác nguồn và cùng lớp, ghép độ lệch xác suất với hàng trên | +1,587 | +0,962 |

9.263 sketch B1, 6.913 sketch Z đủ đối chứng, cùng có 25 lớp. Cùng nguồn vượt hàng cuối +0,255 [0,108, 0,431] ở B1, +0,091 [−0,059, 0,247] ở Z. Chỉ B1 qua điều kiện theo nguồn. Mức tăng này nhỏ. Trên toàn tập, chọn tối ưu có nhãn theo ID tên đạt nhiều nhất +1,694 và +1,060. Dừng chọn rời rạc chỉ dựa vào tên. CI95 ghép 25 lớp, seed 42, 5.000 lần giữ cặp đã ghép cố định, không bao gồm bất định do ghép lại hay do đổi gallery.
