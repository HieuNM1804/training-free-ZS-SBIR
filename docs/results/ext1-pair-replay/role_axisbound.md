# Cận tăng AP khi chỉ thay trọng số tên dẫn đầu

22/12/2026 · `research/first-name-dominance` · [Đăng ký](role_axisbound-plan.md) · [GPU 0](../../../experiments/ext1_pair_replay/role_baxis.py) · [GPU 1](../../../experiments/ext1_pair_replay/role_naxis.py) · [Kiểm chứng](../../../experiments/ext1_pair_replay/role_axisbound_report.py) · [Bảng](role_axisbound.txt).

14.179 sketch và đủ 17.100 photo Ext‑1. Tên đầu do sketch chọn. H chỉ giữ tên này, R bỏ tên này rồi tính lại chuẩn hóa, B giữ nguyên. Tất cả các tên khác giữ nguyên tỷ lệ. Dùng nhãn sau chấm điểm. Báo mAP toàn bảng, CI95 theo cụm 25 lớp, 5.000 lần seed 42.

| Hệ | B | H | R | Gain chọn tốt nhất có nhãn | Cận tăng liên tục phía giảm | Cận phía tăng |
|---|---:|---:|---:|---:|---:|---:|
| B1 | 68,803 | 58,398 | 61,286 | 3,683 [2,825, 4,669] | 2,961 [2,238, 3,863] | 4,975 [3,888, 6,201] |
| Z | 75,101 | 58,192 | 71,337 | 1,931 [1,402, 2,578] | 0,630 [0,505, 0,774] | 5,462 [4,365, 6,831] |

Đếm số ảnh sai luôn ở trên mỗi ảnh đúng khi đi từ B đến một đầu đoạn. Công thức trong kế hoạch. Cận cả hai hướng là +6,970 với B1 và +5,706 với Z. Các cận tính cho đoạn điểm tuyến tính giữa hai đầu FP32, có bù chuẩn hai vector B1. Do phép làm tròn, AP chính thức có thể vượt cận này, lớn nhất 0,00647 điểm ở Z, trung bình phần vượt 0,0000052 điểm. Không dùng cận để bảo đảm cho mọi cách tính số. Sai lệch AP baseline từng mẫu tối đa 0,00051 điểm.

Không tiếp tục các giải pháp chỉ giảm trọng số tên đầu ở Z. Tăng trọng số vô điều kiện cũng làm mất 16,91 điểm trên Z và 10,40 trên B1 khi đi hết đoạn. Cần nhận ra truy vấn được lợi trước khi can thiệp. Chưa có bằng chứng một predictor đạt được cận.
