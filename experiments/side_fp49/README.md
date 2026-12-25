# Fixed-prefix 49 patch trên Sketchy Ext-1

Ngày 25/12/2026. Kaggle offline, hai tiến trình kết thúc mã 0. Cùng 14.179 truy vấn, mỗi lần một sketch, 17.100 ảnh, 25 lớp, giữ bản trùng. Kho lưu `runtime.tgz` chứa toàn bộ mã đã chạy. `paired.tgz` chứa điểm từng truy vấn và nhật ký, `report.json` chứa tổng hợp. Nhánh riêng `research/side-fp49-b1-z`, thư mục `experiments/side_fp49`.

| Cách đọc | mAP@all | mAP@200 | Chênh lệch @all | Chênh lệch @200 |
|---|---:|---:|---:|---:|
| B1 |68,803|74,321| | |
| B1 + FP giữ CLS |70,017|75,673|+1,214|+1,351|
| B1 + vector FP |69,435|73,732|+0,632|−0,589|
| Z một từ điển |75,101|81,007| | |
| Z + FP giữ CLS |76,721|81,366|+1,620|+0,359|
| Z + vector FP |76,406|78,292|+1,305|−2,715|

Cả hai phía dùng cùng phép thay ở tầng cuối CLIP ViT-B/32. `route` đưa thông điệp fixed-prefix qua nhánh dư và MLP của CLS. `vector` đọc riêng thông điệp. Giữ nguyên B1 với 601 từ và Z theo role_zsingle với 32.875 từ CLIP, hai phân bố softmax(100 cosine). P08 gọi cấu hình trộn hai nguồn là z viết thường. Ở đây chỉ dùng bản một từ điển. Không huấn luyện, chỉnh trọng số, tăng cường dữ liệu hoặc xếp hạng lại.

Bootstrap ghép 10.000 lượt theo lớp, seed 42, tính trung bình theo số sketch. Khoảng 95% cho mức tăng @all khi giữ CLS là [−0,817, +3,108] với B1 và [−0,493, +3,611] với Z. Tăng ở 16 và 18 trong 25 lớp. Chưa thể kết luận cải thiện chắc chắn khi đổi lớp.
