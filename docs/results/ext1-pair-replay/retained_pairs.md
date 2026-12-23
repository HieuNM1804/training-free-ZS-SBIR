# Lợi ích đến từ đâu khi tối đa AP thay cho số lỗi cũ sửa được?

[Kế hoạch](retained_pairs-plan.md) · [Mã T4](../../../experiments/ext1_pair_replay/retained_pairs.py) · [Dữ liệu](retained_pairs.npz) · [Kiểm tra](../../../experiments/ext1_pair_replay/retained_pairs_report.py) · [Bootstrap](retained_pairs.txt)

Ext‑1 phát triển trên T4, `research/ordinal-sketch-projection`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Trên 14.179 sketch, dùng lại lựa chọn có nhãn từ [49 hướng chung](single_ray.md). Với mỗi thứ hạng mới, ΔAP = chi phí đã sửa − chi phí lỗi mới + ảnh hưởng do đổi hạng ở các cặp vẫn sai. So với F, mỗi chi phí tính theo hạng của ảnh đúng tại thời điểm cặp bị đảo. Giữ mọi ảnh. Tái lập từng AP và phần chi phí sửa cũ với sai số dưới 4 × 10⁻¹⁴ điểm.

| Họ | Mục tiêu có nhãn | Đã sửa | Lỗi mới | Ảnh hưởng cặp vẫn sai | AP |
|---|---|---:|---:|---:|---:|
| Tiền tố | Chi phí sửa |16,701|9,336|−4,031|72,493|
| Tiền tố | AP |15,663|2,693|−5,306|76,822|
| Patch đơn | Chi phí sửa |25,365|33,548|−3,059|57,918|
| Patch đơn | AP |23,732|4,956|−4,449|83,486|

Tối ưu AP giảm chi phí lỗi mới 6,643 [4,831, 8,695] với tiền tố và 28,592 [21,202, 36,294] với patch. Cả hai dương 25/25 lớp, kiểm định đã định trước đều đạt. Hệ quả một phần đến từ cách chọn hai cực trị. Phần chưa hiển nhiên là lỗi mới chi phối ngay cả khi chi phí ở cặp vẫn sai cùng thay đổi. Chưa có bộ chọn không nhãn. Cảnh báo API CuPy ExternalStream ở bước tính GPU.
