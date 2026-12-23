# Khi đổi lớp của sketch đối chứng trên chính các cặp gây mất AP

19/12/2026 · Ext‑1 phát triển · `research/positional-null-quotient` trên `4922e206` · [Thiết kế](role_apmatch-plan.md) · [T4](../../../experiments/ext1_pair_replay/role_apmatch.py) · [CPU](../../../experiments/ext1_pair_replay/role_apmatch_report.py) · [Bảng](role_apmatch.txt) · [Ưu tiên theo photo](role_classmean.md) · [Hai nguồn](role_pairrecover.md).

Ảnh đúng p ở hạng r, có j ảnh đúng tính đến r, trong tổng M ảnh đúng. Nó đóng góp (r−j)/(Mr) vào 1−AP. Chọn p tỷ lệ với đóng góp đó rồi chọn đều một ảnh sai n đứng trước. Dùng hạng thật của evaluator kể cả hòa. Đo xác suất hiệu s(q,p)−s(q,n) lớn hơn hiệu tương ứng của sketch t. Hòa nửa. Mỗi sketch 512 cặp mỗi seed 42 và 43. Không xếp hạng lại. Chọn nguồn đều rồi chọn bản vẽ đều trong nguồn. Loại nguồn trùng ảnh p hoặc n khi chọn t trong lớp tương ứng và loại nguồn q ở lớp p. Không loại photo nào khỏi gallery.

| Điểm xét hiệu | t thuộc lớp n (%) | 23 lớp ngoài (%) | Lớp p (%) | Chênh n trừ ngoài, CI95 |
|---|---:|---:|---:|---:|
| R |86,33|27,86|12,12|58,47 [54,75, 62,30]|
| z |82,60|14,15|9,29|68,45 [66,18, 70,32]|
| log z |89,07|31,05|10,63|58,02 [53,53, 61,69]|

Với r ≤ 200, chênh lần lượt là 52,23, 53,31 và 39,43 điểm phần trăm. Đây là phần lỗi trong AP toàn bộ, khác AP@200. Bootstrap 5.000 lần trên 25 lớp truy vấn, giữ cố định gallery và đối chứng. R và z dùng tập lỗi riêng. z và log z dùng đúng các cặp giống nhau, z nhỏ nhất 7,52 × 10⁻¹⁰. Phép log giữ nguyên thứ tự từng truy vấn nhưng làm thay đổi phép ghép.

Nếu biết lớp ảnh gây nhầm, chọn thêm sketch lớp đó thường đủ để đảo dấu hiệu. Đây là chẩn đoán có dùng nhãn sau suy luận. Sketch thứ hai có thể tự giải được bài toán, kể cả khi q không có thông tin. Không quy kết con số này cho tín hiệu ẩn trong q hay điểm mAP có thể thu hồi. Cần đo riêng tác dụng của q và khả năng làm việc khi thiếu t.
