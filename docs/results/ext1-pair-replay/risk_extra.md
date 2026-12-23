# Chi phí lỗi mới có thông tin riêng ngoài AP?

[Kế hoạch](risk_extra-plan.md) · [Báo cáo CPU](../../../experiments/ext1_pair_replay/risk_extra_report.py) · [Dữ liệu T4](risk_split.npz) · [Kết quả](risk_extra.txt)

Ext‑1 phát triển, `research/held-out-patch-order`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Ghép patch trong cùng bản vẽ, chênh tối đa 0,1 điểm AP ở nửa chọn. Tính chênh AP giữa hai patch trên nửa kia rồi lấy trung bình qua hai chiều. Kiểm tra 5.000 bootstrap theo lớp, seed 42. Dùng nhãn để kiểm tra giả thuyết.

| Cặp ở nửa chọn | Số sketch | Ưu tiên ít lỗi mới | Ưu tiên AP cao | Chênh hai tiêu chí [95%] |
|---|---:|---:|---:|---:|
| Tất cả cặp khớp |14169|+0,201|+0,073|+0,128 [−0,047, 0,330]|
| Cả hai ô có nét |6855|+0,530|+0,110|+0,420 [0,235, 0,619]|
| Cả hai không kém F |2195|+0,241|+0,128|+0,113 [−0,032, 0,280]|

Nhóm chung tiết kiệm 0,856 điểm ở các cặp mới sai nhưng mất 1,269 điểm sửa lỗi cũ. Các cặp vẫn sai đóng góp phần còn lại. [Hiệu ứng +10,54](risk_split.md) không đủ để bảo vệ tính mới. Dừng cách dự báo chỉ từ chi phí lỗi mới vì không qua ngưỡng. Không suy ra phần còn lại của lỗi có nguyên nhân duy nhất.
