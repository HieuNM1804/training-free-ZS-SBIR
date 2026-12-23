# Một photo có độ tin cậy cao có giúp xếp hạng tốt hơn?

22/12/2026 · `research/b1-name-channel` · Nền `4922e206` · Sketchy Ext‑1 phát triển · [Kế hoạch](role_b1shape-plan.md) · [GPU 1](../../../experiments/ext1_pair_replay/role_b1shape.py) · [GPU 2](../../../experiments/ext1_pair_replay/role_b1shape_w.py) · [Bảng](role_b1shape.txt) · [Thống kê](../../../experiments/ext1_pair_replay/role_b1shape_report.py) · [Dữ liệu 1](role_b1shape.npz) · [Dữ liệu 2](role_b1shape_w.npz).

Giữ nguyên phân bố p của B1 ở sketch. Với vector r của một photo trên 601 tên, đặt m là trung bình, ρ là chuẩn của r−m và u là phần đã trừ trung bình chia cho ρ. Điểm trước mẫu số chỉ phụ thuộc truy vấn là m+ρ(p−1/601)ᵀu. Với softmax photo, ρ² bằng tổng bình phương các xác suất trừ 1/601. Độ dài lớn ở đây chỉ có nghĩa xác suất tập trung, chưa nói về độ chính xác. [Bảng 16 ô](role_b1spectrum.md) cho thấy cần phân biệt độ dài với cả thứ tự tên lẫn hình dạng của dãy đã sắp.

| Trạng thái photo ở cùng một p | mAP@all | P@100 | mAP@200 | Trượt toàn bộ 200 hạng đầu |
|---|---:|---:|---:|---:|
| B1 |68,803|73,711|74,321|866|
| B1 bỏ trung bình |68,798|73,648|74,268|850|
| u theo B1 |69,642|74,366|74,972|819|
| u theo W₀ |71,050|72,310|73,468|716|
| Photo W₀ nguyên bản |71,810|74,026|76,196|1.314|

Trừ trung bình làm mAP@all thay đổi −0,005 [−0,143, 0,135]. Khi đổi u, lấy trung bình qua hai thứ tự thay hình dạng và thứ tự tên. Đóng góp của hình dạng là +1,190 [−1,255, 3,583] mAP@all và −0,762 [−1,663, 0,061] điểm phần trăm rỗng. Không đạt dự báo hình dạng làm tăng cả hai. Tương tác giữa hình dạng với thứ tự photo là +2,449 [1,073, 4,379] ở @all và +0,662 [−0,481, 1,852] ở @200. Phân bổ có điều kiện theo đường đi đã đăng ký.

**Trả lại độ dài của photo W₀ khiến tỷ lệ trượt toàn bộ top 200 tăng 4,218 điểm phần trăm [2,566, 6,063], tăng ở 23/25 lớp.** Tăng mAP@all +0,760 [−3,174, 3,988] và @200 +2,728 [−1,806, 6,491] chưa vững. Giữ độ dài rồi chỉ dịch về m=1/601 không đổi trạng thái rỗng của truy vấn nào. Như vậy có thể tách một tác dụng xấu của việc để độ tin cậy của photo chi phối thứ hạng mà không cần đổi tên đứng đầu của photo.

| Nhóm khi trả lại độ dài | Số truy vấn | Trung vị số ảnh đúng @200 trước → sau | Đóng góp Δ mAP@all | Đóng góp Δ mAP@200 |
|---|---:|---:|---:|---:|
| Mất hết |675|4 → 0|−0,032|−0,773|
| Khôi phục |77|0 → 3|+0,040|+0,069|
| Giữ được ít nhất một |12.788|198 → 200|+0,677|+3,433|
| Cả hai đều trượt |639|0 → 0|+0,075|0,000|

Các nhóm được chia sau khi biết kết quả. Với B1 gốc đến dòng cuối, có 681 truy vấn mất hết và 233 khôi phục. Chênh ròng 448 không cho biết hai lượng này. Chỉ số @200 của KD‑SBIR phụ thuộc số ảnh đúng trong 200 vị trí đầu. Phép kiểm tra này không cho lý do bỏ độ dài trên mọi photo. 14.179 sketch và 17.100 photo giữ đủ bản trùng, không dùng thông tin gallery khi trích xuất. Bootstrap ghép 25 lớp 5.000 lần seed 42, gallery cố định. Hai đầu mút khớp từng AP, sai khác evaluator tối đa 1,79 × 10⁻⁷ trên hàng đối chiếu.
