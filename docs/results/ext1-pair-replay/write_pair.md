# Cùng hướng giữa hai MLP không xác định đúng ô

[Kế hoạch](write_pair-plan.md) · [Mã GPU](../../../experiments/ext1_pair_replay/write_pair.py) · [Số liệu](write_pair.npz) · [Phân tích](../../../experiments/ext1_pair_replay/write_pair_report.py) · [Bootstrap](write_pair.txt)

Ext‑1 phát triển, T4, `research/patch-write-agreement`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Khớp số phiếu từng sketch, sai lệch đầu đọc F bằng 0. AUC là xác suất trong cùng sketch xếp một ô thắng cao hơn ô thua, chia đôi nếu đồng hạng. Chỉ xét ô có nét. Đáp án dùng phiếu có nhân attention riêng từng head, do đó đối chứng attention không hoàn toàn độc lập với nhãn phiếu.

| Nhóm | Hai MLP cùng vị trí | Đổi một đầu sang vị trí khác | Attention trung bình |
|---|---:|---:|---:|
| 1.345 sketch khó |0,474 [0,444, 0,507]|0,441|0,651 [0,611, 0,691]|
| 13.095 sketch có hai loại phiếu |0,511 [0,471, 0,552]|0,574|0,715 [0,691, 0,736]|

Kết quả qua 5.000 mẫu ghép 25 lớp, seed 42. Chênh giữa cùng vị trí và đổi vị trí đảo dấu giữa hai nhóm. Bác bỏ, không thử đảo dấu hay thay hệ số. Cần đối chiếu phiếu từ value chưa nhân attention.
