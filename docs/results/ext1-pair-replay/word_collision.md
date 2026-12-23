# W0 và Gram cùng nhầm đến mức nào?

[Kế hoạch](word_collision-plan.md) · [GPU](../../../experiments/ext1_pair_replay/word_collision.py) · [CPU](../../../experiments/ext1_pair_replay/word_collision_report.py) · [Kết quả](word_collision.txt) · [Dữ liệu](word_collision.npz)

Sketchy Ext‑1 phát triển, T4, 14.179 sketch, 17.100 photo, 25 lớp. Nhánh `research/sketch-gate-divergence`, nền e04f01ef40504c31c564b8cfdf6853175ac83488. W0 đạt 74,58738. Sai lệch AP tuyệt đối so với bản gốc trung bình 9,57 × 10⁻⁷, tối đa 0,000239. Từ đứng đầu là argmax trên 601 từ Open Images, không phải nhãn benchmark. Mỗi cặp đảo hạng nhận chi phí 1/(Pr) với P là số ảnh đúng, r là hạng của ảnh đúng.

| Từ của ảnh sai so với sketch | Từ của ảnh đúng so với sketch | Tỷ lệ cặp trước xếp hạng | mAP mất |
|---|---|---:|---:|
| Khác | Khác | 65,417% | 23,772 |
| Khác | Trùng | 34,461% | 0,179 |
| Trùng | Khác | 0,103% | 1,373 |
| Trùng | Trùng | 0,020% | 0,089 |

93,54% [90,16, 95,76] chi phí nằm ở hàng đầu. Không thể suy ra rằng các từ hạng thấp gây từng lỗi. Điểm của hai ảnh vẫn có thể do từ đứng đầu sketch quyết định. Trùng từ ở ảnh sai chiếm 0,123% số ảnh sai khi lấy đều nhưng 5,75% chi phí. Các nhóm trên không thể dùng như điểm dự đoán nếu loại ảnh.

Với mỗi sketch, chuẩn hóa chi phí của 24 lớp sai thành phân phối. Xác suất trùng lớp sai theo chi phí giữa W0 và Gram là 20,82% trên cùng bản vẽ và 16,37% khi đổi sang bản khác cùng nguồn. Chênh 4,45 [3,49, 5,49] điểm phần trăm, dương 25/25 lớp. Sau khi trừ trung bình theo nguồn, cosine giữa hai hồ sơ lỗi là 0,383 [0,335, 0,430].

Phân tích bổ sung trên 13.021 cặp trùng từ đầu vẫn cho chênh 2,28 [1,67, 2,96] điểm phần trăm. Cố định thêm số ô phẳng còn 798 cặp, chênh 2,30 [1,46, 3,33]. Trùng từ chưa cố định được xác suất của từ đó. Chỉ dùng nhiều sketch và nhãn sau khi truy hồi. Bootstrap 5.000 lần theo lớp, seed 42, giữ gallery cố định.
