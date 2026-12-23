# Độ khuếch đại kênh chưa giải thích được phần lớn thay đổi ở cả hai miền

[Kế hoạch](gain-plan.md) · [Mã GPU](../../../experiments/ext1_pair_replay/gain.py) · [Mã CPU](../../../experiments/ext1_pair_replay/gain_report.py) · [Số liệu](gain.npz) · [Bootstrap](gain.txt)

Sketchy Ext‑1 phát triển, Tesla T4, `research/sketch-principal-transport` trên `e04f01ef40504c31c564b8cfdf6853175ac83488`. Các hệ số giải tích dưới đây đo biến thiên bậc nhất của biên trên các cặp đảo hạng có trọng số theo chi phí AP. Không truyền gradient qua CLIP. Sai số tái tạo AP dưới 1,87 × 10⁻⁷, sai số kiểm tra tiếp tuyến dưới 4,16 × 10⁻¹². Bootstrap 5.000 lần theo 25 lớp, seed 42.

| Miền | Theo chuẩn cột đầu đọc B | Theo độ lớn kênh từng ảnh H | Tỷ số B/H [95%] |
|---|---:|---:|---:|
| Sketch |0,002636|0,004686|56,25% [40,32%, 86,13%]|
| Photo |0,003272|0,007710|42,43% [34,21%, 51,85%]|

Hướng giảm ảnh hưởng của các cột lớn cho biên biến thiên dương ở cả hai miền và vượt cả hai đối chứng đổi hệ trục. Tuy nhiên khoảng của 2B−H chứa 0 ở cả hai miền. Phần dư H−B dương ở cả hai miền. Dừng giả thuyết chuẩn cột giải thích đa số hiệu ứng ở cả hai miền. Tỷ số này đo độ nhạy cục bộ trên các cặp đã sai, không đo phần mAP phục hồi và chưa xét cặp mới bị đảo. Không tạo thêm MVP.
