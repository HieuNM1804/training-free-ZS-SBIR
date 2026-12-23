# Loại MVP chiếu photo lên nón các hướng đọc sketch

[Kế hoạch](ordinal_projection-plan.md) · [Mã T4](../../../experiments/ext1_pair_replay/ordinal_projection.py) · [Dữ liệu](ordinal_projection.npz) · [Bootstrap](ordinal_projection.txt) · [Kiểm tra](../../../experiments/ext1_pair_replay/ordinal_projection_report.py)

Ext‑1 phát triển, 14.179 sketch, 17.100 photo, Tesla T4, `research/ordinal-sketch-projection`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Zero-data, không text, không gradient, không tham số. Mỗi ảnh trích xuất độc lập. 33 lần giải lại bằng CPU do giới hạn bộ giải GPU. Trên các mẫu kiểm tra theo lô, sai số so với SciPy dưới 9 × 10⁻¹⁶. Sai số dựng F tối đa 2,14 × 10⁻⁷. Chạy có cảnh báo CuPy về API ExternalStream.

| Cách đọc | mAP | P@100 |
|---|---:|---:|
| Chiếu lên nón của m/b |68,6835|76,7398|
| Đối chứng giữ nguyên m |69,9490|77,0773|
| Chọn tia gần nhất của m/b |68,5573|76,7898|

MVP so F zero-data −0,475 [−1,293, 0,300], so F lịch sử −0,706 [−3,783, 2,380], so đối chứng giữ m −1,265 [−2,202, −0,468]. Dừng theo ngưỡng 71,39. Khi nới nón, cosine ảnh đúng so F tăng 0,0415, ảnh sai tăng 0,0501. Biên đúng trừ sai giảm 0,00856 [0,00451, 0,01222]. Cận dưới của mất AP giảm 5,04 điểm giữa hai nón nhưng chọn hướng tốt nhất riêng cho mỗi photo làm giảm phân biệt. Chưa chứng minh điều này cho mọi cách so tập vector.

## Hai bản vẽ cùng nguồn

[Kế hoạch sau khi thấy điểm](projection_pairs-plan.md) · [Mã](../../../experiments/ext1_pair_replay/projection_pairs_report.py) · [Số liệu](projection_pairs.txt)

Khi thay m bằng m/b trong phép chiếu, trên 35.852 cặp từ 2.499 nguồn, bản tập trung attention hơn thay đổi AP kém hơn 0,288 [0,109, 0,503] điểm. Ngược lại, bản giảm cận mất AP nhiều hơn có mức thay đổi tốt hơn 0,991 [0,649, 1,293] nhưng AP ban đầu kém 15,713 điểm. Cận này có dùng nhãn. Không diễn giải thành nguyên nhân hay quy tắc chọn truy vấn. Khoảng 95% ghép theo 25 lớp, 5.000 mẫu seed 42, gallery cố định. Không dùng TU để ra quyết định.
