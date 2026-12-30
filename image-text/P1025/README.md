# P1025 · Cùng nguồn và hạng tên ngoài 32

Dùng P1014 toàn tập sau khi chấm. Cả hai bản vẽ phải có hạng tên thật trên 32 ở N49. Phân biệt cặp gần (tỷ số hạng ≤2) và xa (≥8). Mỗi truy vấn có trọng số bằng nhau, lấy trung bình các bạn đủ điều kiện. Hàng cuối mỗi nhóm so chênh lệch AP tuyệt đối xa trừ gần với cùng sketch đích. Nguồn và nhãn chỉ dùng hậu kiểm.

|Ext|Nhóm|n|Nguồn|Lớp|Điểm AP [CI 95%]|
|---|---|---:|---:|---:|---:|
| 1 | all | 3332 | 994 | 23 | 26.462 [23.971, 29.107] |
| 1 | close | 1721 | 604 | 23 | 14.727 [13.183, 16.165] |
| 1 | far | 2171 | 608 | 23 | 37.659 [32.982, 42.867] |
| 1 | same_anchor_far_minus_close | 1000 | 354 | 23 | 21.504 [16.531, 26.994] |
| 2 | all | 4102 | 1045 | 18 | 31.186 [27.674, 34.977] |
| 2 | close | 2437 | 739 | 18 | 21.402 [17.257, 24.967] |
| 2 | far | 2776 | 672 | 18 | 42.894 [37.576, 48.960] |
| 2 | same_anchor_far_minus_close | 1508 | 461 | 17 | 19.169 [14.388, 26.520] |

Chênh lệch cùng đích dương trên cả hai tập. Chưa phân biệt quan hệ hạng tên với độ khó chung hoặc ảnh hưởng riêng của ảnh nguồn. Không coi là hiệu quả phương pháp. [Kế hoạch](plan.md) · [Bảng](results.csv). Chạy report1025.py sau P1014. Bootstrap cụm lớp 10.000 seed 42. Không suy luận thêm.
