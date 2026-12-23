# Đánh đổi giữa nhận diện lớp và phân biệt ảnh nguồn xuất hiện ở đâu?

18/12/2026 · `research/patch-mlp-secant` · e04f01ef · T4 · Ext‑1 phát triển · [Kế hoạch](role_jensen-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_jensen.py) · [CPU](../../../experiments/ext1_pair_replay/role_jensen_report.py) · [Bảng](role_jensen.txt) · [NPZ](role_jensen.npz)

Với p là phân bố từ của sketch, a là logits photo trừ trung bình theo μ, viết log điểm z trừ hằng số là M+J−C. M là trung bình a theo p. C là log trung bình exp(a) theo μ và J là log trung bình exp(a) theo p trừ M. Phân bố từ chung t tỉ lệ với p·exp(a). Khi ấy J=KL(p∥t). Mô tả ảnh dùng CLIP đóng băng, RGB chuẩn cho cả hai miền, giữ đủ ảnh trùng. Chỉ thay đổi sau trích xuất để chẩn đoán.

| Trạng thái | mAP | P@100 | Thắng trong lớp, cân nguồn (%) |
|---|---:|---:|---:|
| M |68,686|72,933|57,070|
| M+J |67,468|73,346|52,934|
| M−C |61,210|67,352|57,309|
| M+J−C |78,014|80,177|54,921|

Hiệu ứng tương tác lên AP là +18,022 [14,808, 21,815] điểm, dương 25/25 lớp. Tính trung bình qua hai thứ tự, phần J cho +7,793 [3,831, 12,254] mAP và −3,262 [−4,031, −2,466] điểm phân biệt nguồn. Phần −C cho +1,535 [−2,131, 5,192] mAP và +1,113 [0,612, 1,647] điểm phân biệt nguồn. Bác bỏ giả thuyết C gây giảm phân biệt nguồn. Không thể quy mức tăng AP cho riêng một phần do đảo dấu khi thay thứ tự. Chênh lệch AP với thang điểm gốc dưới 0,0003, phân biệt nguồn dưới 0,009 điểm. CI95 ghép 25 lớp 5.000 lượt seed 42.

Các số đo này phụ thuộc cách chọn gốc của a. Thay a bằng a+b(g) giữ J và toàn bộ điểm cuối nhưng thay M và C cùng lượng b(g). Khi đo đóng góp riêng, cần thử gốc khác hoặc kiểm tra bằng đại lượng bất biến. Không dùng các trạng thái trung gian làm phương pháp.
