# Đổi bản vẽ khi AP của ba hệ gần nhau

Sketchy Ext‑1 phát triển, `research/weight-moment-null` tại `e04f01ef`, Tesla T4. [Kế hoạch](paired_matched-plan.md) · [Mã](../../../experiments/ext1_pair_replay/paired_matched.py) · [Dữ liệu](paired_matched.npz) · [CPU](../../../experiments/ext1_pair_replay/paired_matched_report.py) · [Số liệu](paired_matched.txt)

Xét cả hai chiều trên từng cặp cùng nguồn. Lấy cặp photo sai thứ tự theo chi phí AP của R, đo tỷ lệ B1 và W0 cùng sai, rồi đổi bản vẽ ở B1 và W0. Mỗi nguồn có trọng số như nhau. Mỗi số dưới đây là mức giảm trùng lỗi, điểm phần trăm. Bootstrap 25 lớp seed 42, 5.000 lần.

| Giới hạn chênh AP từng hệ | Số cặp | Tổn thất R được bao phủ | Giữ hai ảnh | Thay hai ảnh trong đúng lớp tương ứng |
|---|---:|---:|---:|---:|
| Toàn bộ | 35.852 | 99,98% | 4,359 [2,504, 6,692] | 2,574 [1,633, 3,782] |
| 5 điểm | 11.438 | 21,60% | 1,612 [0,988, 2,551] | 0,872 [0,464, 1,500] |
| 2,5 điểm | 8.749 | 11,64% | 0,849 [0,541, 1,258] | 0,315 [0,189, 0,501] |

Mọi AP khớp lượt [so cặp gốc](paired_inversions.md). Đổi bản vẽ vẫn có hiệu ứng sau khi đổi cả hai photo. Chưa chứng minh được quá nửa hiệu ứng lặp ở cấp cặp lớp. Ghép theo AP chọn nhóm dễ hơn. Không so trực tiếp với 15,19 điểm đã cân theo phần AP mất. [Kiểm tra trọng số](paired_symmetry.md).
