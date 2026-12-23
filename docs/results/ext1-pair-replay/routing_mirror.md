# Phản chiếu cùng góc quanh vector gốc

[Kế hoạch](routing_mirror-plan.md) · [Mã T4](../../../experiments/ext1_pair_replay/routing_mirror.py) · [Dữ liệu](routing_mirror.npz) · [Kiểm tra CPU](../../../experiments/ext1_pair_replay/routing_mirror_report.py) · [Kết quả](routing_mirror.txt)

Sketchy Ext‑1 phát triển, T4, `research/routing-value-projection`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Giữ F ở miền kia. Phản chiếu vector đã [trừ thành phần chọn patch](routing_value.md) quanh trục F. Chênh cosine với F giữa hai phía dưới 2,4 × 10⁻⁷. Phản chiếu chỉ để chẩn đoán.

| Miền | Chiều | Sửa cũ | Lỗi mới | Tác động cặp vẫn sai | mAP | Phí nhóm gây nhầm |
|---|---|---:|---:|---:|---:|---:|
| Sketch | Trừ |3,648|7,660|+1,821|66,968|7,967|
| Sketch | Phản chiếu |5,502|4,698|−0,121|69,843|5,413|
| Photo | Trừ |3,234|2,574|−0,271|69,548|6,198|
| Photo | Phản chiếu |3,070|4,754|+0,783|68,258|6,839|

Nửa chênh AP trừ so với phản chiếu ở sketch là −1,437 [−2,376, −0,508], ở photo +0,645 [0,083, 1,186]. Phần phụ thuộc chiều của phí nhóm gây nhầm tăng 1,277 ở sketch và giảm 0,320 ở photo, lớn hơn phần chung hai chiều. 5.000 bootstrap ghép theo 25 lớp, seed 42. Không đồng nhất các tác động với biến đổi nền hay texture.

## Ca trung vị trong nhóm đảo hạng

- Hươu `n02432983_4368-1` và ngựa `ext_341`. Trừ ở sketch làm hạng nguồn và đối thủ đổi 204/281 → 216/212. Cosine ảnh hươu giảm 0,01665, ngựa giảm 0,00363. AP giảm 1,376 điểm. Phản chiếu cho 198/349.
- Ngựa `n02374451_2372-3` và hươu `ext_177`. Trừ ở photo cho 37/31 → 21/29. AP tăng 0,320. Phản chiếu cũng sửa cặp, nên riêng ví dụ này không chứng minh tác động theo chiều.

Trong 1.385 ca, đối thủ được chọn trong dữ liệu cũ thuộc MVP khác. Dùng đúng chỉ mục đối thủ F khớp đủ 14.179 hạng với [kiểm tra độc lập](pair_barrier.md). Cảnh báo CuPy ExternalStream.
