# Các hệ cùng xếp sai cặp ảnh nào?

[Đảo chiều bản vẽ cùng nguồn](paired_symmetry.md) · [Ghép AP](paired_matched.md) · [Trùng lỗi](paired_inversions.md)

Ext‑1 phát triển, `research/weight-moment-null` tại `e04f01ef`, Kaggle Tesla T4. [Kế hoạch](paired_inversions-plan.md) · [GPU](../../../experiments/ext1_pair_replay/paired_inversions.py) · [CPU](../../../experiments/ext1_pair_replay/paired_inversions_report.py) · [Dữ liệu](paired_inversions.npz) · [Số liệu](paired_inversions.txt)

Chọn cặp ảnh sai đứng trước ảnh đúng ở R theo phần 1−AP mỗi cặp gây ra, hai lượt 2.048 cặp mỗi sketch. Tra thứ hạng của B1 và W0 trên cùng cặp rồi lần lượt thay đối tượng ở hai hệ này. Không thay xếp hạng R. Một sketch thiếu bản vẽ lại chỉ vắng trong so sánh cần ảnh cùng nguồn. mAP của R, B1 và W0 lần lượt 72,526, 68,803 và 74,587. Sai số AP từng truy vấn lớn nhất so bản lưu tương ứng 0,00000021, 0,000039 và 0,000239.

| Cả B1 và W0 cùng sai | Tất cả, % tổn thất R | 2.032 sketch khó, % tổn thất R |
|---|---:|---:|
| Giữ nguyên | 28,92 | 36,62 |
| Đổi sketch cùng nguồn | 13,72 | 12,41 |
| Đổi sketch khác nguồn cùng lớp | 9,64 | 6,94 |
| Đổi photo đúng cùng lớp | 27,29 | 36,63 |
| Đổi photo sai cùng lớp âm | 22,97 | 31,53 |
| Đổi cả hai photo | 21,85 | 31,61 |

Đổi bản vẽ cùng nguồn làm giảm tỷ lệ trùng lỗi nhiều hơn đổi photo sai 9,25 [7,40, 11,29] điểm phần trăm và hơn đổi photo đúng 13,57 [11,23, 16,11]. Hai chênh dương 25/25 lớp. Giữ điều kiện sai nghiêm ngặt cho cùng kết luận. 5.000 bootstrap lớp seed 42. Tổng 7,945 điểm mất ở R trùng cả hai đối chứng không phải mức có thể khôi phục. Việc chọn cặp theo lỗi của R có thể chọn cả bản vẽ khó. Phép thay không định danh tác nhân thị giác.
