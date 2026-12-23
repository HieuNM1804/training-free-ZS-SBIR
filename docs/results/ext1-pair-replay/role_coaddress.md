# Đồng thời tại một vị trí có ích, nhưng vẫn giữ thiên lệch photo

18/12/2026 · research/patch-head-dependence · e04f01ef · Kaggle T4 · Ext‑1 phát triển · [Kế hoạch](role_coaddress-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_coaddress.py) · [CPU](../../../experiments/ext1_pair_replay/role_coaddress_report.py) · [Bảng](role_coaddress.txt) · [Dữ liệu](role_coaddress.npz)

Tách moment của R thành C là các tích chéo giữa head tại cùng vị trí sau khi trừ trung bình vị trí, và N là phần còn lại. Giữ nguyên mẫu số từ tổng thông điệp tại mỗi patch, nên N vẫn có thông tin từ nhiều head. Chỉ thực hiện phép tính giải tích. Giữ CLIP, RGB, mọi ảnh trùng, cách chuẩn hóa và evaluator.

| Đầu đọc | mAP | P@100 | Thắng nguồn (%) |
|---|---:|---:|---:|
| R |72,526|78,078|62,376|
| N |68,621|75,239|61,280|
| C |72,616|78,599|62,306|

C hơn N 3,995 [1,955, 6,360] mAP và 1,026 [0,442, 1,599] điểm phân biệt nguồn. C so với R chỉ +0,090 [−0,668, 0,940] và so với CR +0,008 [−0,683, 0,790]. Loại C và N. CI95 ghép 25 lớp, 5.000 lượt seed 42.

Sau khi chấm, tương quan trong lớp photo giữa ưu tiên trung bình của R với C là 0,926, với N là 0,887. Chênh N trừ C −0,039 [−0,056, −0,024], ngược giả thuyết. Đối chứng [trừ trung bình dùng nhãn](role_classmean.md) còn tăng 2,072 mAP ở C. Kết luận chỉ về phép phân rã này, chưa xác định thuộc tính hình dạng hay nền ảnh cụ thể.
