# Một MLP, hai tác dụng trái dấu dưới hai cách đọc

18/12/2026 · `research/patch-mlp-secant` · e04f01ef · T4 · Ext‑1 phát triển · [Kế hoạch](role_bridge-plan.md) · [Mã GPU](../../../experiments/ext1_pair_replay/role_bridge.py) · [CPU](../../../experiments/ext1_pair_replay/role_bridge_report.py) · [Bảng](role_bridge.txt) · [NPZ](role_bridge.npz)

N là CLS gốc. H dùng CLS đầu block cuối cộng bias và 49 thông điệp fixed prefix sau projection attention. D lấy hiệu với trạng thái không nhận 49 thông điệp. So sánh trước và sau MLP đồng thời ở hai miền. Trọng số đóng băng. Không sửa ảnh RGB, không lấy thống kê gallery, giữ ảnh trùng. CI95 ghép 25 lớp 5.000 lượt seed 42.

| Cách đọc | mAP trước | Sau | Chênh và CI95 |
|---|---:|---:|---:|
| N, cosine |36,396|30,161|−6,235 [−8,646, −3,994]|
| N, z |73,711|78,014|+4,303 [1,666, 7,298]|
| H, cosine |61,963|59,186|−2,776 [−4,905, −0,653]|
| H, z |78,301|78,498|+0,197 [−0,932, 1,417]|
| D, cosine |69,159|66,483|−2,676 [−4,095, −1,280]|
| D, z |77,122|70,545|−6,577 [−9,180, −4,013]|

Ở N, cosine giảm 5,398 khi chỉ thêm MLP photo, giữ sketch cuối. Giảm 24/25 lớp. Hiệu hai tác dụng z trừ cosine +10,538 [7,582, 13,664]. Ở z, hiệu H trừ D +6,775 [4,713, 9,164] nhưng H không tăng rõ. Giả thuyết chính không đạt đủ ba điều kiện. Hai phía khác nhau không dùng làm ứng viên, kể cả H sau MLP sketch và trước MLP photo có mAP 78,812. Bảng 24 phép đo là chẩn đoán. [Phân rã tiếp](role_link.txt).

[Kiểm tra hậu nghiệm 24 cấu hình](role_family.txt) theo [kế hoạch](role_family-plan.md) và [mã CPU](../../../experiments/ext1_pair_replay/role_family_report.py). Hz10 (78,812) hơn Nz11 (78,014) 0,798 mAP. Chỉ 13/25 lớp tăng. CI95 ghép [−1,630, 3,126], khoảng đồng thời [−2,675, 4,271] theo 23 tương phản trong bảng. Không nhân rộng Hz10 như một phương pháp. Không điều chỉnh cho toàn bộ quá trình khám phá.
