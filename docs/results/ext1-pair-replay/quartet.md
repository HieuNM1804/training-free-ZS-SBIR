# Miền và vai trò truy vấn trên cùng bốn nguồn

[Thiết kế trước](quartet-plan.md) · [GPU](../../../experiments/ext1_pair_replay/quartet.py) · [CPU](../../../experiments/ext1_pair_replay/quartet_report.py) · [Dữ liệu](quartet.npz) · [Khoảng tin cậy](quartet.txt)

Sketchy Ext‑1 phát triển, ViT‑B/32, Tesla T4, nhánh `research/sketch-principal-transport` trên `e04f01ef40504c31c564b8cfdf6853175ac83488`. Lấy 4.915.200 bộ có hoàn lại, 2.500 nguồn, hai lần lấy mẫu cùng dữ liệu. Các cột là xác suất đúng tính bằng %, không phải mAP. X là moment căn có dấu, G là tích ngoài của vector đã chuẩn hóa sau căn có dấu. Chữ đầu cho sketch, chữ sau cho photo. Cả hai hướng dùng cùng điểm. Ghép đúng cả hai khi tổng đường chéo thắng tổng chéo ngược. Trong một bộ, cộng hằng theo hàng hoặc cột không làm đổi quyết định ghép. Kiểm tra trực tiếp GG với cosine bình phương sai khác dưới 1,20 × 10⁻⁶.

| Biểu diễn | Sketch truy vấn | Photo truy vấn | Ghép hai cặp |
|---|---:|---:|---:|
| GG |94,891|95,367|99,147|
| XG |94,937|95,297|99,101|
| GX |94,609|95,005|99,099|
| XX |94,661|95,181|99,043|

**Bác bỏ dự đoán đổi dấu theo vai trò.** XG trừ GX theo hàng +0,328 [−0,021, 0,687], theo cột +0,292 [−0,079, 0,627]. Tương phản vai trò +0,018 [−0,136, 0,199]. Khi ghép hai cặp, chênh lệch +0,002 [−0,076, 0,086] đổi dấu giữa seed. XG trừ GG khi ghép −0,046 [−0,113, 0,012]. Chưa có bằng chứng ổn định về ưu thế phân biệt lớp của XG. Không kết luận tương đương. CI 95% dùng cả hai đầu lớp, chỉ bootstrap lớp neo cho khoảng hẹp hơn và dẫn đến kết luận khác ở một số phép thử. Cỡ mẫu lớn không khắc phục số lớp ít. Phép đo gần bão hòa, lấy cặp đều và chỉ trên ảnh nguồn. Không suy sang các lỗi nặng theo AP hoặc mọi photo ngoài nguồn. Không chuyển thành MVP.
