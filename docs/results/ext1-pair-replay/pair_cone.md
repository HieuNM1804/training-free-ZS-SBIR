# Chi phí AP bắt buộc do ràng buộc thứ tự

[Kế hoạch và chứng minh](pair_cone-plan.md) · [GPU](../../../experiments/ext1_pair_replay/pair_cone.py) · [Số liệu](pair_cone.npz) · [Kiểm tra](../../../experiments/ext1_pair_replay/pair_cone_report.py) · [Bootstrap](pair_cone.txt)

Ext‑1 phát triển, Tesla T4, `research/ordered-patch-cone`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Xét 159.295.349.829 cặp photo đúng và sai trên 14.179 truy vấn. Không bỏ ảnh trùng hoặc ảnh nguồn. Giữ bảng đóng góp patch sau attention riêng từng head và gallery F. Chỉ thay hệ số vô hướng không âm nhân thêm trên sketch. Mỗi số dưới đây là cận dưới của mất AP tính theo điểm trên 100.

| Hệ số | Toàn bộ | 1.345 sketch khó |
|---|---:|---:|
| Tự do, 49 ô |1,372|1,392|
| Tự do, chỉ ô có nét |4,430|4,698|
| Không tăng theo thứ tự attention, 49 ô |22,257|49,166|
| Không tăng, chỉ ô có nét |22,730|50,131|
| Mất AP quan sát của F |30,841|70,616|

5.910.209.965 cặp bị đảo trên mọi tia của nón có thứ tự 49 ô. Suy ra mAP tối đa 77,743. Chênh hai cận 20,885 [16,960, 24,978] không phải gain khả thi. Cận 1,372 có thể rất lỏng vì các cặp riêng lẻ không nhất thiết sửa đồng thời. Cận AP được kiểm bằng 512 đồ thị × 720 thứ tự. GPU kiểm chéo 7 truy vấn với cách đếm trực tiếp. Kiểm mọi AP gốc F và quan hệ lồng nhau. Chưa thể kết luận CLIP ưu tiên sai vì thứ tự bất kỳ cũng thu hẹp nón.
