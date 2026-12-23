# MLP cuối tăng mAP dù độ tách biệt trung bình theo log từ giảm nhẹ

18/12/2026 · `research/redraw-angular-innovation` · e04f01ef · T4 · Ext‑1 phát triển · [Kế hoạch](role_angular-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_angular.py) · [CPU](../../../experiments/ext1_pair_replay/role_angular_report.py) · [Số liệu](role_angular.txt) · [Dữ liệu](role_angular.npz)

Một lượt CLIP trên ảnh RGB chuẩn. Chỉ thay nơi đọc CLS của sketch, qua cùng ln_post và ma trận chiếu cuối, giữ gallery z nguyên vẹn. Chênh lệch giữa các điểm đọc cho biết khả năng sử dụng đầu đọc cuối ở vị trí đó. Không suy ra lượng thông tin tuyệt đối ở từng layer. Kết quả q khớp SHA256 toàn bộ AP và P@100 của z. Lượt đầu dừng vì thiếu tệp tham chiếu trên Kaggle, lượt sau đối chiếu mã băm của tệp local.

| Vị trí CLS block 12 | mAP | P@100 | Δ mAP so với đầu ra cuối |
|---|---:|---:|---:|
| Trước attention |14,273|15,195|−63,741|
| Sau attention |75,522|78,350|−2,492 [−4,593, −0,624]|
| Sau MLP |78,014|80,176|0|

Bỏ MLP có ích cho 35,15% truy vấn. Lợi ích gộp +1,359, thiệt hại −3,851. Ngay cả chọn tốt nhất giữa hai trạng thái theo AP từng sketch chỉ tăng 1,359 điểm trên tập này. Khoảng bootstrap [0,861, 1,923] chưa loại khả năng vượt 1,5 ở quần thể khác. Bỏ hướng chọn theo ảnh.

Ở độ lớn cố định sau MLP, hiệu ứng hướng đối với log xác suất từ của bản vẽ khác cùng nguồn là +0,253 [0,180, 0,339], của photo cùng lớp trừ nguồn là +0,184 [0,053, 0,317]. Bác bỏ giả thuyết MLP làm hỏng hướng. Độ phân biệt photo cùng trừ khác lớp tăng +1,011 theo hướng và giảm −1,131 theo độ lớn. Hiệu tổng −0,120 [−0,310, 0,078]. Thứ tự phân rã là độ lớn rồi hướng. Phải kiểm tra lại trực tiếp trên AP trước khi quy cơ chế. Chỉ dùng quan hệ cùng nguồn ở bước đo sau khi trích xuất. CI95 bootstrap ghép lớp 5.000 lượt seed 42.
