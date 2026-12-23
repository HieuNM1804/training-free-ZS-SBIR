# Phép chiếu cuối thay đổi hai kiểu phân biệt

22/12/2026 · `research/visual-projection-mismatch` từ `4922e206` · hai Tesla T4 · Ext‑1 phát triển. [Đăng ký](role_project-plan.md) · [GPU 0](../../../experiments/ext1_pair_replay/role_bproject.py) · [GPU 1](../../../experiments/ext1_pair_replay/role_nproject.py) · [CPU](../../../experiments/ext1_pair_replay/role_project_report.py) · [Bảng](role_project.txt) · [B1, W₀](role_bproject.npz) · [Z](role_nproject.npz)

Cùng 14.179 sketch, 17.100 photo gồm bản trùng. CLS gốc, cosine không qua text. AUC nguồn đo xác suất thắng một photo khác cùng lớp. Cột ngoài M chỉ chẩn đoán thứ tự con khi hai tên đầu theo Z khác nhau. Không so trực tiếp với AP toàn gallery. Khoảng cách là bình phương khoảng cách Euclid giữa hai tâm cùng lớp trong hai miền, trung bình đều các lớp.

| Điểm đọc | mAP | AUC nguồn | AP ngoài M | Khoảng cách |
|---|---:|---:|---:|---:|
| Trước LN |40,807|58,295|35,158|0,535|
| Sau LN |31,998|60,631|26,932|0,581|
| Cột P |34,383|61,910|28,911|0,562|
| Nhân Pᵀ |13,793|51,113|11,497|0,666|
| Ngẫu nhiên 512 |30,759|62,072|25,816|0,597|
| Ngẫu nhiên 256 |30,037|56,881|25,252|0,548|
| Sau P |30,161|57,257|24,924|0,355|

QR đầy đủ, một cơ sở ngẫu nhiên seed 42. So với sau P, cột P trước co giãn tăng 4,223 mAP [2,545, 5,967] và 4,653 AUC [3,169, 6,093]. Khoảng cách tâm cùng lớp tăng nhưng chênh giữa khoảng cách khác lớp và cùng lớp cũng tăng từ 0,169 lên 0,243. Trước LN tăng AP và giảm AUC so với sau LN. Thước đo khoảng cách miền đơn lẻ không dự đoán được cả hai. Chiều bị loại kém đối chứng ngẫu nhiên 16,244 điểm. Dừng hướng khai thác nhân. [Thử nghiệm qua text](role_polar.md) kiểm tra tính chuyển giao.
