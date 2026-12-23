# Độ lớn và hướng trong 25 đáp ứng lớp

18/12/2026. `research/radial-patch-moment` tại `e04f01ef`. Ext‑1 phát triển, CPU đọc dữ liệu T4. [Kế hoạch](radial_direction-plan.md) · [Mã](../../../experiments/ext1_pair_replay/radial_direction_report.py) · [Kết quả](radial_direction.txt) · [Phân tích cặp](radial_pair.md)

Phân rã biên M = AD. A là chuẩn của 25 đáp ứng sau khi trừ trung bình, D là biên lớp đúng so đối thủ mạnh nhất chia A. Mỗi thay đổi thỏa ΔM = ΔA × trung bình D + ΔD × trung bình A. Qua hai MLP, tỷ lệ phần hướng trong thay đổi hiệp phương sai với hiệu AP giữa các bản vẽ cùng nguồn đạt 61,04% [55,82, 65,03] ở R và 57,83% [52,45, 62,19] ở B1. Giữ số ô phẳng bằng nhau cho 61,47% và 58,53%. Tỷ lệ đầu đọc chẩn đoán chọn đúng lớp tăng từ 56,92% lên 77,83% qua hai block. Hướng trong phép đo này là hướng đáp ứng lớp, không phải hướng của vector ảnh. Không suy ra nên xóa MLP. 5.000 mẫu bootstrap ghép 25 lớp, seed 42.

## Phân tích bổ sung về lỗi đã tồn tại trước hai MLP

| Nhận đúng ở đầu và cuối | Số sketch | Điểm mất R | Điểm mất B1 |
|---|---:|---:|---:|
| Sai → sai | 2.550 | 13,326 | 14,056 |
| Sai → đúng | 3.558 | 5,035 | 6,462 |
| Đúng → sai | 594 | 2,875 | 2,910 |
| Đúng → đúng | 7.477 | 6,239 | 7,770 |

Có 2.032 sketch sai suốt cả 5 trạng thái, mất 11,064 [8,341, 13,824] điểm mAP R. Chỉ 707 trường hợp có cùng đối thủ xuyên suốt. Trong 11,064 điểm, ảnh thuộc lớp đối thủ cuối chỉ đóng góp trực tiếp 2,913 điểm. Không thể quy toàn bộ 11,064 điểm cho một đối thủ hoặc cho hành vi của MLP. Bản thân phép dự đoán lớp ở đây là chẩn đoán bên ngoài, không sửa ranking.

[Đổi miền trên bốn nguồn khớp nhau](radial_quad.md).
