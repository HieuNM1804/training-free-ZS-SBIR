# Lượng attention CLS nhận lại và thông tin thực sự truyền qua patch

22/12/2026 · Sketchy Ext‑1 · `research/cls-immediate-return` nền `4922e206` · Kaggle T4 · CLIP ViT‑B/32 · [Thiết kế](role_return-plan.md) · [Mã GPU](../../../experiments/ext1_pair_replay/role_return.py) · [Kiểm thử](../../../experiments/ext1_pair_replay/check_role_return.py) · [Phân tích](../../../experiments/ext1_pair_replay/role_return_report.py) · [Bảng](role_return.txt) · [NPZ](role_return.npz).

**Bác bỏ giả thuyết CLS tập trung đọc lại ngay những vị trí vừa nhận thông tin từ nó.** Dừng đề xuất chặn luồng quay lại. Sự trùng vị trí đo qua attention thấp hơn trung bình hoán vị ở cả hai miền khi tính trung bình qua các cặp từ 2→3 tới 11→12. Kết quả còn cho thấy một nghịch lý về độ nhạy. Với hai bản vẽ cùng nguồn, bản có biểu diễn biến đổi nhiều hơn lại thường có AP trung bình cao hơn.

## Phép đo và can thiệp

Gọi bᵢ là attention trung bình các head mà patch i dành cho CLS ở block l và rᵢ là attention trung bình mà CLS dành cho patch i ở block kế tiếp. H bằng tổng bᵢrᵢ. H₀ là kỳ vọng của H khi hoán vị thứ tự ghép hai dãy, bằng tổng rᵢ nhân trung bình bᵢ. Chỉ thực hiện phép tính trên thống kê. Cặp block đầu được tách riêng vì CLS đi vào block đầu là hằng số. Không có cơ sở giả định head cùng chỉ số ở hai block có cùng chức năng.

Với từng cặp block, ở block đầu tiên của cặp, thay riêng trạng thái patch bằng kết quả nếu chúng chỉ đọc các patch, giữ CLS. Ở block tiếp theo tính lại CLS đến sau MLP, dùng ln_post, projection gốc và L2 để so. Phép đo ở block trung gian là phép dò với projection cuối. Mỗi cặp bắt đầu từ trạng thái gốc. Đây là can thiệp trên tensor, không tạo thêm ảnh hoặc kết hợp nhiều dự đoán. [Ma và cộng sự](https://arxiv.org/html/2611.40443v1) phân tích đường truyền ra từ CLS và thử chặn trên nhiều tầng. [Park và cộng sự](https://openreview.net/forum?id=64HdQKnyTc) xem xét đường quay tức thời trong mạng đồ thị. Phép thử ở đây hẹp hơn, không loại những tác động muộn hơn qua nhiều block.

| Thống kê trung bình | Sketch | Photo nguồn | Photo trừ sketch [CI95] |
|---|---:|---:|---:|
| H |0,153715|0,137778| |
| H₀ |0,155144|0,138974| |
| H−H₀ |−0,001429|−0,001195|+0,000234 [−0,000585, 0,001037]|
| Dịch chuyển CLS chuẩn hóa |0,074998|0,088122|+0,013124 [0,011120, 0,015134]|
| Dịch chuyển CLS ở cặp 11→12 |0,191084|0,294704|+0,103620 [0,085479, 0,122568]|

CI95 của H−H₀ là [−0,002070, −0,000781] ở sketch và [−0,001847, −0,000596] ở photo nguồn. Riêng cặp 11→12 vẫn âm. Cặp 1→2 của sketch có H−H₀ dương +0,008309 dù CLS đầu vào chưa chứa thông tin ảnh. Việc trùng vị trí tự nó không đủ để suy ra có vòng tự củng cố nội dung. Dịch chuyển CLS ở cặp cuối lớn hơn về phía photo ở 25/25 lớp, cả trước và sau phép chiếu.

## Độ nhạy và độ khó

Dùng độ dịch chuyển để định hướng cặp sketch cùng nguồn và cùng số patch lặp. Lấy AP gốc của bản có dịch chuyển lớn trừ AP gốc của bản có dịch chuyển nhỏ. AP mỗi truy vấn được lấy từ lần chấm riêng trên đủ gallery photo có giữ trùng. 2.193 cặp, 1.390 nguồn. Không dùng bản vẽ thứ hai để thay đổi truy hồi.

| AP cao trừ thấp theo dịch chuyển | Trung bình 10 cặp block | Cặp 11→12 |
|---|---:|---:|
| z |+5,118 [2,504, 8,076]|+6,009 [3,688, 8,459]|
| R |+6,440 [3,728, 9,545]|+6,640 [4,334, 9,131]|

Cả bốn khoảng trái với dự báo AP thấp đi khi độ nhạy lớn. Độ nhạy cũng có thể đi cùng ảnh dễ, có nhiều tín hiệu hoặc có bố cục khác. [Thử nghiệm phân rã hai tác dụng](role_contrast-plan.md) kiểm tra biểu diễn bị thay đổi có thực sự làm mất AP khi can thiệp hay không. Không dùng các kết quả theo tầng để chọn mức cắt.

CLIP gốc khớp từng hàng trên 31.279 ảnh. Sai số đối chiếu cách đọc CLS rút gọn với block đầy đủ dưới 3,4 × 10⁻⁷ sau projection trên các kiểm tra, dưới 6,7 × 10⁻⁶ ở residual. Khoảng 95% bootstrap 25 cụm lớp, 5.000 lượt seed 42. Không suy rộng sang bộ khác.
