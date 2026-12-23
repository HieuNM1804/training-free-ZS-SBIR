# Biết đúng số ô vẫn thiếu thông tin về vị trí

[Kế hoạch](count_only-plan.md) · [Mã T4](../../../experiments/ext1_pair_replay/count_only.py) · [Số liệu](count_only.npz) · [Phân tích](../../../experiments/ext1_pair_replay/count_only_report.py) · [Bootstrap](count_only.txt)

Ext‑1 phát triển, Tesla T4, `research/patch-write-agreement` nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Thí nghiệm dùng nhãn để lấy chính xác số phiếu đúng n, sau đó chỉ đọc n ô có nét có attention trung bình cao nhất. Mọi AP dùng nguyên 17.100 ảnh. Dòng dưới đây là can thiệp có nhãn nên không được báo như điểm hệ thống hợp lệ.

| Nhóm | Tỷ lệ ô đúng được giữ | Δ quy toàn tập so F | Thiếu so với biết cả vị trí [95%] |
|---|---:|---:|---:|
| 1.345 sketch khó |34,16%|+0,51 [0,30, 0,74]|3,17 [2,34, 4,06]|
| 13.402 sketch có phiếu đúng |64,93%|+1,20 [0,37, 2,07]|9,95 [7,99, 12,09]|

Dù [AUC theo cặp](raw_vote.md) tốt hơn ngẫu nhiên, việc ưu tiên ô theo attention chỉ lấy lại 0,51 trong 3,68 điểm ở nhóm khó. Bỏ ý tưởng chỉ tìm số lượng tốt rồi cắt đầu danh sách. Phép thử này chưa chứng minh mọi cách giữ thứ tự đều thất bại. Khoảng bootstrap ghép 25 lớp, 5.000 lần seed 42, gallery cố định.
