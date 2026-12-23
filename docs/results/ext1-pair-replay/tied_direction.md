# Một hướng đọc chuyển được đến đâu giữa các photo?

[Kế hoạch](tied_direction-plan.md) · [T4, lô 64](../../../experiments/ext1_pair_replay/tied_exact.py) · [Số liệu](tied_exact.npz) · [Phân tích](../../../experiments/ext1_pair_replay/tied_direction_report.py) · [Bootstrap](tied_direction.txt)

Ext‑1 phát triển, Tesla T4, `research/ordinal-sketch-projection`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. So sánh có nhãn sau [MVP](ordinal_projection.md), không tham gia truy hồi. Trên từng cặp đảo, dùng chung một hướng cho cả hai photo. Chi phí của cặp là 1/(P r), với P là số ảnh đúng và r là hạng của ảnh đúng trong MVP. Giữ gallery đủ 17.100 photo, kể cả các ảnh trùng. Các cột sửa có thể chồng nhau.

| Cặp bị đảo theo MVP | Chi phí AP | Dùng hướng của chính ảnh đúng | Ảnh khác cùng lớp | Ảnh khác lớp |
|---|---:|---:|---:|---:|
| Mới, F xếp đúng |7,047|6,309|5,475|2,844|
| F cũng xếp sai |24,269|9,197|6,419|3,051|
| Tất cả |31,317|15,506|11,894|5,895|

Trên lỗi mới, ảnh cùng lớp sửa được 77,69% chi phí, ảnh khác lớp 40,36%. Hai bên cùng sửa 2,279 điểm. Chỉ cùng lớp sửa 3,196, chỉ khác lớp sửa 0,565. Chênh ròng 2,631 [1,958, 3,416], dương ở 25 lớp. Chính ảnh đúng hơn ảnh cùng lớp 0,834 [0,579, 1,135]. Bootstrap 5.000 lần, seed 42, giữ phép ghép. Khi F cũng xếp sai, tỷ lệ sửa bởi ảnh cùng lớp chỉ còn 26,45%. Không cộng trực tiếp các chi phí này vào mAP. Mỗi phép thay có thể làm đảo các cặp khác, nhãn tham gia chọn ảnh và các ảnh khác chỉ mục vẫn có thể trùng nội dung.

Lô 32 lệch tối đa 0,00176 điểm AP so với lượt MVP. Lô 64 khớp tuyệt đối từng AP của cả F và MVP trên 14.179 sketch. Tái lập AP từ tổng chi phí lệch tối đa 0,0000192 điểm.
