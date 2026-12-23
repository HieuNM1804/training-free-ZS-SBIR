# Khi làm tròn điểm che khuất lỗi ở sâu trong danh sách

22/12/2026 · Sketchy Ext‑1 phát triển · `research/sketch-set-containment` trên `4922e206` · [Thiết kế](role_zcover-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_zcover.py) · [NPZ](role_zcover.npz) · [Kiểm tra](../../../experiments/ext1_pair_replay/role_zcover_report.py) · [Bảng](role_zcover.txt)

Giữ mọi hạng và precision theo evaluator. Để tìm đối thủ sau chấm, dùng tích FP32 trước khi cộng 1 chia 2. Khi tích nhỏ, hai giá trị khác nhau có thể trùng sau phép biến đổi này. Mất một đối thủ không hòa có thể loại khỏi phân tích cả vị trí vốn bị hàng nghìn ảnh sai khác vượt. Điều này không có nghĩa 75,90% lỗi là do làm tròn.

| Nhóm ảnh đúng theo z | Số vị trí | Phần mất AP được quan sát | Thay đổi của MVP, điểm mAP |
|---|---:|---:|---:|
| Kẹp được từ trước |3.661.125|24,077%|−3,811|
| Kẹp thêm nhờ dùng tích ban đầu |2.134.105|75,895%|−1,035|
| Điểm thô trên mọi ảnh sai |3.914.130|0,00008%|−1,624|
| Dưới mọi ảnh sai hoặc hòa thô |685|0,027%|−0,00015|

Có 9.710.045 vị trí đúng. Hai hàng đầu chứa 99,973% mất AP. Trong cùng nhóm cũ, thay đổi bên trong các nhóm ảnh sai hòa làm số vị trí cùng từ đổi từ 967.500 thành 967.387. Tổng số vị trí và chi phí khớp, đối thủ gần nhất có thể thay đổi. Mức chênh về chi phí nhóm khác từ cùng prior là −0,00219 điểm. AP từng truy vấn khớp trong 1,85 × 10⁻⁷.

Sau khi mở rộng, ở nhóm khác từ cùng prior, logit sketch thắng 40,35% [34,52, 46,36], giảm mức chênh so với 27,88% ban đầu. Log p photo thắng 59,64% [50,92, 68,23]. Trong nhóm bổ sung riêng, CI của bên photo chứa 50%. So sánh này vẫn điều kiện trên điểm gần bằng nhau.

AP@all của [MVP](role_zset.md) giảm 6,470, gồm −1,028 [−2,791, 0,373] từ 200 hạng đầu và −5,442 [−7,244, −3,862] ở phần sau. Hai phần cùng mẫu số là tổng ảnh đúng. Không lấy AP@all trừ AP@200. [Phân tích phía ảnh sai](role_zflow.md) kiểm tra vì sao tỉ lệ thắng ở biên có thể dương trong khi AP giảm. CI95 bootstrap 5.000 lần theo lớp truy vấn, seed 42, giữ nguyên gallery.

