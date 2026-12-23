# Mức lỗi và thứ tự các lớp gây nhầm có cấu trúc khác nhau

22/12/2026 · Chẩn đoán trên Sketchy Ext‑1 · CLIP ViT‑B/32 khóa · T4 · `research/matched-rival-shift` trên `4922e206`. [Kế hoạch](role_rivalorder-plan.md) · [Mã GPU](../../../experiments/ext1_pair_replay/role_rivalorder.py) · [Kiểm tra](../../../experiments/ext1_pair_replay/check_role_rivalorder.py) · [CPU](../../../experiments/ext1_pair_replay/role_rivalorder_report.py) · [Bảng](role_rivalorder.txt).

**Lượng lỗi thay đổi mạnh theo bản vẽ. Thứ tự các đối thủ có thêm cấu trúc ổn định theo lớp và vật thể.** Với R, 56,92% biến thiên lặp lại của [phân bổ tổn thất A](role_rivalshift.md) đến từ khác biệt giữa các bản vẽ cùng nguồn. Chỉ xét đảo thứ tự nghiêm của hai lớp âm thì tỷ lệ tương ứng là 41,70% [37,70, 46,78]. Diễn giải rằng phần riêng của từng bản vẽ chi phối mọi dạng sai lệch là quá rộng.

[Biểu đồ tương tác](role_rivalplot.html) hiển thị thay đổi **mức** tổn thất cho từng lớp đối thủ ở từng nửa. Có thể đổi lớp truy vấn, cách đọc và lần chia. Số tổng trong hình là trung bình qua hai nửa có 50 nguồn mỗi lớp, khác với khi dùng gộp đủ 100 nguồn vì precision là một tỷ số phi tuyến.

## So sánh trên hai nửa danh tính

Với mỗi sketch, xét đủ 276 cặp của 24 lớp âm, đo riêng ở mỗi nửa danh tính. Đảo có dấu +1 nếu lớp j gây mất A ít hơn k khi so với bản vẽ nhưng gây mất nhiều hơn khi so với photo. Chiều ngược lại là −1. Còn lại bằng 0, kể cả hòa một phía. Chênh không quá 10⁻¹² được tính là hòa để hạn chế sai số khi cộng trọng số. Tích chéo K bằng tỷ lệ cùng đảo một chiều ở hai nửa trừ tỷ lệ đảo ngược chiều, trên mọi cặp. Ví dụ R có 7,877% cùng chiều và 0,313% ngược chiều, K × 100 bằng 7,564. K cao cho biết **thứ tự thay đổi có thể tái hiện**, không xác định thứ tự nào tốt hơn.

| Cách đọc | Tỷ lệ đảo, trung bình hai nửa | K × 100 | Chung theo lớp | Nguồn trong lớp | Bản vẽ trong nguồn | K × 100 khi chỉ xét âm |
|---|---:|---:|---:|---:|---:|---:|
| [CLS cosine](role_rivalorder_cls.npz) |33,71%|24,338|67,90%|9,98%|22,12%|25,324|
| [Fixed-prefix](role_rivalorder_fixed.npz) |16,45%|8,555|41,02%|17,30%|41,68%|15,087|
| [R](role_rivalorder.npz) |16,33%|7,564|40,69%|17,60%|41,70%|16,665|
| [z](role_rivalorder_z.npz) |12,87%|5,349|36,96%|17,77%|45,27%|18,856|

Kết quả chính dùng seed 42. T ở đây là tích chéo sau khi tính trung bình trong nguồn. Với R, (K−T) × 100 bằng 3,154 [2,355, 3,992], dương ở 25/25 lớp, nhưng (K−2T) × 100 bằng −1,255 [−2,171, −0,403]. Seed 43 cho tỷ lệ phần riêng bản vẽ 42,20%. Chuẩn hóa độ dài từng vector L trước lấy hiệu cho 34,45% ở seed 42. Đếm đảo nghiêm chịu ảnh hưởng của điểm hòa, chuẩn hóa chịu ảnh hưởng của những vector có độ dài rất nhỏ.

Ở cột cuối, chỉ xét các mục âm sau chấm. Độ ưu tiên của từng lớp âm là xác suất một phần tử của lớp đó đứng trước một phần tử âm ngẫu nhiên, cân đều theo nguồn, hòa tính nửa. Không ảnh đúng nào tham gia thống kê này. Chỉ có 2.500 nguồn có cặp cho phép so S và P. Trong phân tích mức mất A, số truy vấn đạt A=1 ở hai nửa photo của seed 42 là 0 và 0 với CLS, 542 và 512 với fixed-prefix, 598 và 1.081 với R, 2.593 và 1.914 với z. Không có đảo nghiêm của mức mất A nếu một phía không có lỗi. Vì vậy không thể quy toàn bộ chênh K của z cho việc giữ tương quan ngữ nghĩa. Riêng R so với fixed-prefix, chiều chênh của K đổi khi chỉ nhìn mục âm.

## Sai lệch chung có dự đoán được trên lớp truy vấn khác?

[Thiết kế](role_rivalbias-plan.md) · [Mã và đối chứng](../../../experiments/ext1_pair_replay/role_rivalbias_report.py) · [Bảng](role_rivalbias.txt).

Bước này dùng **độ lớn** L đã lưu. Trong mỗi nửa, lấy D là chênh L từ S sang P, trung bình trong từng lớp truy vấn và trừ trung bình trên 24 lớp âm. Đường chéo đặt bằng 0. Với n=25, phần sinh từ xu hướng chung của lớp gây nhầm bằng Gᵢⱼ = bⱼ + bᵢ/(n−1) khi i khác j, với bⱼ là tổng cột Dⱼ nhân (n−1)/(n(n−2)). Phần dư có tổng hàng và cột bằng 0. Tách tiếp thành phần đối xứng S và phản đối xứng B. Kiểm tra tổng ba tích chéo bằng tích chéo gốc.

Bỏ hàng của lớp truy vấn i và dự đoán hiệu hai đối thủ j,k ở nửa kia bằng trung bình của các lớp còn lại ngoài i,j,k. Đổi hai nửa, báo mức giảm sai số bình phương so với dự đoán 0. Nhãn chỉ có mặt khi phân tích. Đây là đối chứng có sử dụng các lớp khác trong cùng bộ phát triển, hoàn toàn tách khỏi trích xuất và cách tính điểm.

| Cách đọc | G (%) | S (%) | B (%) | Giảm sai số dự đoán, % [CI95] | Lớp giảm |
|---|---:|---:|---:|---:|---:|
| CLS cosine |53,63|17,39|28,98|37,08 [26,66, 45,64]|22|
| Fixed-prefix |23,05|45,59|31,36|13,66 [4,85, 22,01]|14|
| R |18,62|48,99|32,38|9,69 [1,92, 17,15]|14|
| z |11,29|63,42|25,29|2,60 [−4,23, 8,61]|12|

Seed 43 cho mức giảm lần lượt 43,94%, 14,24%, 10,12% và 2,86%. Kết quả cho thấy xu hướng chung có giá trị dự đoán lớn nhất ở CLS gốc. Ở z, dữ liệu không ủng hộ dùng một hiệu chỉnh chung cho tất cả lớp truy vấn. S lớn chưa chứng minh nguyên nhân là tương đồng hình học hay ngữ nghĩa giữa các lớp.

CI95 dùng 5.000 bootstrap ghép theo 25 lớp truy vấn, seed 42, cố định gallery và dự đoán đã tính. Không hiệu chỉnh toàn bộ quá trình thăm dò. Không biến tỷ lệ giảm lỗi hay tỷ trọng thành mAP. [Quy trình tái lập](role_address_replay.md).
