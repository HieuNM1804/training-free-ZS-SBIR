# So sánh thứ tự hai tên và khả năng phân biệt hai ảnh

22/12/2026 · `research/b1-paired-utility` · Nền `4922e206` · Ext‑1 phát triển · [Đăng ký](role_b1auc-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_b1auc.py) · [Kiểm thử](../../../experiments/ext1_pair_replay/check_role_auc.py) · [Phân tích](../../../experiments/ext1_pair_replay/role_b1auc_report.py) · [Bảng](role_b1auc.txt) · [Dữ liệu](role_b1auc.npz).

**Thiên lệch logit chung cho mọi ảnh không thể giải thích toàn bộ thay đổi qua MLP 11.** Khả năng phân biệt hai ảnh vẫn cao ngay khi [“poster” đứng đầu ở 87,93% sketch](role_b1penult.md) dưới đầu đọc W₀. Phép thử có hai phương án được xác định bằng nhãn sau trích xuất. Không đồng nhất nó với độ chính xác 601 tên hay mAP.

Chia đôi theo danh tính vật thể, 50 nguồn mỗi lớp ở mỗi nửa, dùng cả hai chiều. Lấy photo từ nửa thứ nhất để xác định hai tên có AP một tên tốt nhất cho hai lớp i,j. Trên nửa nguồn còn lại, với mỗi ảnh tính chênh logit m giữa hai tên này. Tỷ lệ chọn đúng đo m dương trên lớp i và m âm trên lớp j. AUC đo xác suất m trên ảnh lớp i cao hơn trên ảnh lớp j. Tính nửa phiếu cho hòa và cân đều nguồn. AUC không đổi nếu cùng cộng một vector vào mọi logit. Nó vẫn có thể đổi nếu chuẩn hóa theo từng ảnh.

| Điểm trên sketch | B1 sau attention 11 | B1 sau MLP 11 | W₀ sau attention 11 | W₀ sau MLP 11 |
|---|---:|---:|---:|---:|
| Chọn đúng giữa hai tên |75,27|69,97|78,85|73,23|
| AUC × 100 |98,63|98,06|98,97|98,64|

B1 giảm 5,299 [3,331, 7,470] điểm tỷ lệ chọn đúng và 0,568 [0,184, 1,164] điểm AUC. W₀ giảm 5,628 [4,222, 7,185] và 0,331 [0,121, 0,623]. Bác bỏ dự báo AUC không giảm. Không thể lấy hiệu hai mức giảm để quy phần trăm lỗi do độ lệch chung vì hai thước đo có hai biến cố khác nhau và AUC gần trần.

Sau MLP 12, B1 đạt 92,20 và 99,27 ở hai thước đo trên sketch, W₀ đạt 94,36 và 99,35. Chênh photo trừ sketch theo AUC lần lượt là +0,706 [0,246, 1,513] và +0,636 [0,215, 1,352]. Dấu hiệu giữ qua lần chia lại bằng seed 43. Báo CI95 trên lần chia 42, lấy mẫu lại 25 lớp 5.000 lần seed 42, nhân số lần xuất hiện hai lớp và bỏ đường chéo. Giữ cố định chỉ số các tên ở nửa đối chiếu. Kiểm thử duyệt trực tiếp trên tensor giả có tên trùng, nhiều nguồn và trường hợp hòa.

Hai giới hạn cần giữ là chênh lệch logit dùng cặp tên biết trước lớp thật và bình quân đều các đối thủ. [Kiểm tra theo tổn thất mAP](role_b1risk-plan.md) đo lại ảnh hưởng của các cặp khó.
