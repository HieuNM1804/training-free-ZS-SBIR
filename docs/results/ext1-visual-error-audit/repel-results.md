# Ô nhận phản chiếu thông điệp từ CLS có lợi không?

**Loại ứng viên 19.** Trên Sketchy Ext‑1, phản chiếu value của CLS qua value của patch nhận làm mAP giảm từ **69,159** còn **28,682**. Chênh lệch −40,477 [−44,894, −35,813] điểm. Phép đo tương quan âm giữa các lớp đã không dự báo được lợi ích của đổi dấu tương tác trong attention.

[Giao thức trước chấm](repel-protocol.md) · [Mã ứng viên](../../../experiments/ext1_visual_error_audit/mvp/repel.py) · [Tái lập và xác minh](reproduce-repel.md) · [Sổ 19 ứng viên](candidates-19.csv)

## Vì sao thử

Trong [phép đo năm trạng thái](sign.md), CLS khớp dương với CLS và patch khớp dương với patch ở các nguồn cùng lớp giữa hai miền. Khớp chéo loại token có dấu âm. [ACMP, ICLR 2023](https://arxiv.org/abs/2206.05437) có cơ chế hút hoặc đẩy theo chênh lệch giữa hai nút, phương trình (4). Ở đây dùng một bước truyền với khối lượng do attention đóng băng quyết định và dấu âm riêng từ CLS đến patch. Chỉ dùng phần tương tác tương đối của công trình gốc. Phương pháp không có hệ số tối ưu, không học, không text, không ảnh seen hay thống kê tập ảnh.

Gọi $p=a_{i0}$ là xác suất đọc CLS của patch i trong một head, $z=\sum_{j>0}a_{ij}v_j$ là tổng từ các patch. Các hàng dưới đây chỉ thay thông điệp trước khi nối head và chiếu trong block 11. Kết quả thay đổi đi qua cả residual và MLP. Mỗi ảnh đi qua ViT một lần và cho một vector 512 chiều.

| Điều kiện | Thông điệp | mAP | P@100 | Nguồn trong top 10 (%) |
|---|---|---:|---:|---:|
| Gốc | $z+p v_0$ | 69,159 | 76,854 | 3,759 |
| Đặt value CLS bằng 0 | $z$ | 69,355 | 77,309 | 3,710 |
| Bỏ cạnh và chia lại | $z/(1-p)$ | 65,914 | 76,477 | 3,209 |
| Đảo dấu quanh gốc | $z-pv_0$ | 68,682 | 77,413 | 3,759 |
| Ngắt tương tác trong phép truyền tương đối | $z+p v_i$ | 56,754 | 69,897 | 2,694 |
| **Phản chiếu cả hai miền** | $z+p(2v_i-v_0)$ | **28,682** | **40,402** | **0,839** |
| Phản chiếu riêng sketch | Photo như gốc | 33,749 | 40,744 | 0,917 |
| Phản chiếu riêng photo | Sketch như gốc | 34,566 | 60,315 | 1,171 |

[Đầy đủ điểm và mốc](repel.csv) · [Chênh lệch ứng viên](repel-vs.csv). Điểm thấp hơn mốc lịch sử có ảnh seen 40,707 [34,777, 46,240] và thấp hơn B1 40,121 [33,753, 46,301]. Khoảng trên các so sánh ứng viên lấy 5.000 bootstrap ghép theo lớp. Dùng cùng 14.179 sketch và 17.100 photo, kể cả các hàng trùng.

## Thành phần nào gây giảm mạnh?

[Phân tích phụ](repel-component-protocol.md) được đặt sau khi biết các điểm trung bình. Không dùng các đối chứng này để chọn phương pháp. Bốn hiệu dùng 50.000 bootstrap theo lớp, seed 42, Bonferroni đồng thời 95%.

| Chuyển từ thông điệp thứ nhất sang thứ hai | Hiệu mAP và khoảng đồng thời |
|---|---:|
| Từ gốc sang đặt 0 | +0,196 [−0,309, +0,717] |
| Từ đặt 0 sang đổi dấu quanh gốc | −0,673 [−1,168, −0,240] |
| Từ đặt 0 sang cộng $p v_i$ | −12,602 [−16,556, −8,795] |
| Từ đảo dấu quanh gốc sang cộng $2p v_i$ | −40,001 [−45,330, −33,980] |

[Hiệu thành phần](repel-components.csv). Trả lại value của chính patch nhận gây hại ở cả hai đối chiếu ghép. Không thể coi hai cặp là một đường đáp ứng theo hệ số vì phần CLS cũng khác nhau. Đặt 0 giữ lại xác suất p trong mẫu số softmax, còn bỏ cạnh chuyển khối lượng đó cho các patch. Mức chênh điểm giữa hai cách chưa cho biết thông tin riêng của p hay việc giảm cường độ nói chung là yếu tố quan trọng.

[Độ lớn biến đổi](repel-features.csv) giải thích vì sao đây là can thiệp mạnh. Tỷ số chuẩn thông điệp mới so với gốc, tính trước phép chiếu ra rồi lấy trung bình theo ảnh, bằng 3,288 ở sketch và 2,882 ở photo. Cosine giữa vector truy hồi mới và cũ còn 0,377 và 0,375. Kết quả chưa tách riêng tác động của thay đổi chuẩn và thay đổi hướng.

[Hiệu theo miền](repel-effects.csv) cho thấy tác động trung bình của phản chiếu âm ở cả sketch và photo. Tương tác +29,526 [17,707, 40,498] có nghĩa khi một phía đã mất nhiều điểm thì can thiệp phía thứ hai làm giảm ít thêm. Điểm khi thay cả hai vẫn thấp nhất. Không đổi tầng, không giảm hệ số để sửa kết quả và không nâng đối chứng thành ứng viên.
