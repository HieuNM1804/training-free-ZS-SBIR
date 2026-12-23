# Đổi cách chọn patch có đơn thuần làm giảm ưu tiên chung cho vài photo?

18/12/2026 · research/spatial-vote-mediation trên e04f01ef40504c31c564b8cfdf6853175ac83488 · T4 · Ext‑1 phát triển. [Kế hoạch và nguồn](route_offset-plan.md) · [GPU](../../../experiments/ext1_pair_replay/route_offset.py) · [Số liệu](route_offset.npz) · [CPU](../../../experiments/ext1_pair_replay/route_offset_report.py) · [Bảng đầy đủ](route_offset.txt)

**Chỉ một phần của thay đổi cosine CLS có thể quy cho mức ưu tiên chung của từng photo.** Với từng trạng thái i trong [thử nghiệm tách đường](route_mediated_ap.md) gọi $X_i(q,g)$ là điểm trước làm tròn. Tách $X_i=B_i+C_i$, B là trung bình điểm mà photo g nhận từ các sketch khác nguồn q. Chia đều 25 lớp, trong mỗi lớp chia đều nguồn còn lại, trong từng nguồn chia đều bản vẽ. Không bỏ photo khỏi gallery. B có thể chứa tín hiệu về ngữ nghĩa, nên gọi nó là thiên lệch gây lỗi cần thêm bằng chứng.

Bảng dưới đổi cách chọn vị trí từ N sang F trong cả hai miền, giữ nguyên đáp ứng MLP của từng ảnh. Chấm cả hai bảng ghép chéo $B_1+C_0$ và $B_0+C_1$, quy chênh bằng trung bình hai thứ tự thay. Chỉ dùng các bảng ghép chéo làm chẩn đoán, có sử dụng nhãn sau khi trích đặc trưng. Không báo retrieval dựa trên tập truy vấn khác.

| Thang đo | Δ mAP của FN so với NN | Do B và CI95 | Phần còn lại và CI95 |
|---|---:|---:|---:|
| Cosine CLS |+15,506|+3,637 [2,954, 4,371]|+11,868 [9,242, 14,559]|
| Log tích z |+0,770|−0,136 [−1,395, 1,116]|+0,906 [−0,731, 2,452]|
| Tích z |+0,770|−8,796 [−11,030, −6,688]|+9,566 [7,491, 11,832]|

Trong cosine CLS, hiệu phần B trừ phần còn lại là −8,231 [−10,903, −5,622]. Phép thử N → F với MLP được cập nhật bình thường cũng cho +3,572 do B và +12,049 do phần còn lại. Cả hai bác bỏ giả thuyết B chiếm đa số trên thang cosine này. Phần còn lại chưa trực tiếp chứng minh CLIP đọc hình dạng tốt hơn.

**Cùng thứ tự hai đầu vẫn cho hai giải thích khác nhau.** Điểm gốc và log của z có cùng thứ tự ở cả hai đầu, nhưng khi đổi đơn vị thì thay riêng B làm mAP còn 58,264 với tích và 76,195 với log tích. Hoán đổi từng phần không giao hoán với phép lấy log. Mức −8,796 trên thang gốc không thể coi là hiệu quả của phương pháp khử thiên lệch. [Kiểm tra theo dấu lỗi](route_xor.md) không cần chọn thang điểm.

Giữ nguyên đủ 14.179 sketch, 17.100 photo và mọi ảnh trùng. Đầu ra hai đầu nằm trong cận đồng hạng. Tính lại trung bình khi loại từng nguồn độc lập ở ba vị trí trên tập thật và [64 đối chứng nhân tạo](../../../experiments/ext1_pair_replay/check_route_factor.py). Mẫu bootstrap cụm 25 lớp seed 42, 5.000 lần, cố định tham chiếu. Lượt đầu hết bộ nhớ ở bước chuyển toàn ma trận sang log double. Mã cũ SHA‑256 109d4125d7f20948f7a214d3cb48b91339fe7ef82f4b8a36abec16740333f377. Chuyển sang tính log double theo lô và chấm lại toàn bộ. Không thay điểm hoặc giảm số ứng viên.
