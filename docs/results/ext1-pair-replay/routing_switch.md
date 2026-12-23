# Đổi hạng làm thay đổi kết luận từ biên cosine

[Kế hoạch](routing_switch-plan.md) · [Mã](../../../experiments/ext1_pair_replay/routing_switch.py) · [T4](routing_switch.npz) · [Kiểm tra](../../../experiments/ext1_pair_replay/routing_switch_report.py) · [Kết quả](routing_switch.txt)

17/12/2026, Ext‑1, `research/routing-value-projection` trên `e04f01ef40504c31c564b8cfdf6853175ac83488`. Nửa chênh AP giữa [phép trừ và đối chứng cùng góc](routing_mirror.md). Phân bổ Shapley theo hai thứ tự cho phần chung với 23 lớp ngoài cặp và phần riêng. Phần đổi thứ tự giữa các ảnh đúng tách theo đồng nhất thức trong kế hoạch. Mọi cặp đảo hạng đều được tính, kể cả cặp đúng bị phá. Sáu đối chiếu đếm trực tiếp trên ba truy vấn ở lô đầu cho mỗi miền. Khớp AP hai đầu ở mọi truy vấn với sai số tối đa 3,34 × 10⁻¹⁶. Cảnh báo của searchsorted liên quan chi phí sao chép tensor. Bootstrap ghép trên 25 lớp, 5.000 mẫu, seed 42. Giữ cố định các nhóm đối chứng và gallery.

| Bên can thiệp | Tổng | Chung | Riêng | Đổi thứ tự ảnh đúng |
|---|---:|---:|---:|---:|
| Sketch | −1,437 | −1,045 | −0,432 | +0,039 |
| Photo | +0,645 | +0,569 | +0,121 | −0,045 |
| Chênh | +2,082 | +1,613 | +0,553 | −0,084 |

**Giả thuyết về chênh hai miền không qua kiểm tra.** Phần chung lớn hơn riêng 1,061 [0,002, 2,154], nhưng riêng vẫn dương 0,553 [0,257, 0,850] và cả hai thứ tự phân bổ đều có cận dưới dương. So sánh với [biên cosine trên các lỗi sẵn có](routing_common.md) cho thấy tỷ số hai trung bình 96% không suy ra tỷ lệ AP. Riêng photo, đóng góp chung +0,569 [0,158, 0,983] lớn hơn riêng +0,121 [−0,119, 0,354]. Sketch mất cả phần chung lẫn phần riêng. Không coi các số này là điểm của một method. Chưa có bằng chứng rằng lệch chung trong F tự nó có hại.
