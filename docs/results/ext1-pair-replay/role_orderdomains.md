# Thay đổi thứ tự từ của sketch và photo qua MLP cuối

18/12/2026 · `research/photo-inclusion-probability` trên `4922e206` · Tesla T4 · Ext‑1 phát triển · đủ 14.179 sketch và 17.100 photo. Dùng CLIP B/32 và z đóng băng. Giữ dãy xác suất cuối trong cả hai nhóm. Chỉ thay thứ tự gán các mức xác suất cho từ trước hoặc sau MLP. Hai đầu mút khớp với [đối chứng 011 và 111](role_spectrum.md) theo từng lớp.

| Miền dùng thứ tự sau MLP | mAP | mAP@200 phụ |
|---|---:|---:|
| Không miền nào |74,202|77,235|
| Photo |75,025|78,271|
| Sketch |77,527|80,793|
| Cả hai |78,014|81,106|

Trung bình thay lần lượt từng miền theo cả hai thứ tự, phía sketch đóng góp 3,157 [1,287, 5,143] so với 0,655 [0,047, 1,261] ở photo. Hiệu 2,502 [0,697, 4,396] vẫn dương ở @200 với 2,522 [0,265, 4,914]. Tương tác −0,337 [−0,701, 0,057] chưa ủng hộ giả thuyết hai phía cần cùng thay đổi. Bootstrap ghép 25 lớp 5.000 lượt, seed 42. Mức tăng của sketch dương ở 19/25 lớp tại mAP và 15 lớp ở cả hai độ sâu. Tính trung bình đều trên mọi nhóm 20 lớp, mức thấp nhất là 1,158 và 1,006. Đây là phân rã 3,812 điểm giữa hai cách đọc cùng z. Không cộng vào điểm hệ thống. Chưa biết tác động ở tập khác.

[Kế hoạch](role_orderdomains-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_orderdomains.py) · [CPU](../../../experiments/ext1_pair_replay/role_orderdomains_report.py) · [Dữ liệu](role_orderdomains.npz) · [Bảng](role_orderdomains.txt)

[Phân biệt tâm chung và chênh lệch tâm](role_common.md) · [Đối chứng thứ tự](role_orderbank.md) · Chạy `role_orderpartial_report` và `role_orderbalance_report` trên số liệu đã lưu.
