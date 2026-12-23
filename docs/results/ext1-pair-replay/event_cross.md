# Vì sao thắng nhiều so sánh cục bộ nhưng mất mAP?

18/12/2026 · Ext‑1 phát triển · research/distinct-latent-events trên e04f01ef · T4. [Kế hoạch](event_cross-plan.md) · [GPU](../../../experiments/ext1_pair_replay/event_cross.py) · [Dữ liệu](event_cross.npz) · [CPU](../../../experiments/ext1_pair_replay/event_cross_report.py) · [Bảng](event_cross.txt)

Với mỗi photo đúng, giữ nguyên danh tính và tính thay đổi precision tại vị trí của nó. Chia cho số photo đúng trong truy vấn rồi lấy trung bình đủ 14.179 truy vấn. Tổng bằng chênh mAP. Chia nhóm theo thứ tự của phương pháp một tên và [độ đa dạng tương đối D](event_pair.md). Với một ảnh đúng có ảnh sai kẹp ở cả hai phía, gọi D dương tương đối nếu nó lớn hơn giá trị nội suy từ hai ảnh sai gần nhất.

| Nhóm photo đúng | Tỷ trọng theo truy vấn | Thay đổi mAP | CI95 | Giảm số cặp đảo | Tăng số cặp đảo |
|---|---:|---:|---:|---:|---:|
| Trước mọi ảnh sai |40,44%|−0,276|[−0,423, −0,156]|0%|19,42%|
| Có đối chứng kẹp, D dương tương đối |33,56%|+0,617|[0,387, 0,861]|72,72%|16,11%|
| Có đối chứng kẹp, D không dương tương đối |26,00%|−1,233|[−1,693, −0,808]|14,81%|77,89%|
| Sau mọi ảnh sai |0,00015%|≈0| | | |
| Tổng |100%|−0,892|[−1,626, −0,197]| | |

**Tổn thất tập trung trong nhóm 26,00%.** Mức mất ở đây vượt nửa tổng mất 0,787 [0,642, 0,946] điểm, dương ở 25/25 lớp. Ngay trên các trường hợp có đối chứng kẹp, số photo đúng có ít đảo hạng hơn chiếm 47,44%, cao hơn tỷ lệ có thêm đảo hạng 43,08%, nhưng tổng AP vẫn giảm 0,615 [0,011, 1,257]. Đếm số lần thắng và hệ quả trên precision có độ lớn khác nhau. Trong nhóm đứng trước mọi ảnh sai, có thêm ảnh sai vượt không nhất thiết làm giảm nhiều AP vì các ảnh này có thể còn ở phần đầu của dãy đúng.

D đã tham gia đại số tạo ra thứ hạng hai tên. Phân nhóm là hạch toán hậu nghiệm, không phải bộ phát hiện tự động ảnh cần sửa. Không dùng dấu D hoặc vị trí ảnh đúng trong thuật toán. Sắp trực tiếp ở double cho sai số mAP so với evaluator gốc lần lượt +0,000053 và +0,000040 điểm. Sai số tuyệt đối theo từng truy vấn lớn nhất lần lượt 0,06996 và 0,04723 điểm. Khớp toàn bộ số cặp được nội suy và số dấu D dương của [phép đo trước](event_pair.txt). Bootstrap theo 25 lớp, 5.000 lần seed 42 trên gallery cố định.
