# MLP cuối có bỏ đi thông tin phân biệt ảnh nguồn không?

19/12/2026 · Ext‑1 phát triển · `research/ffn-output-null` trên `4922e206` · T4, ViT‑B/32 khóa. [Kế hoạch](role_ffnnull-plan.md) · [Trích xuất](../../../experiments/ext1_pair_replay/role_ffnnull.py) · [Kiểm tra](../../../experiments/ext1_pair_replay/role_ffnnull_report.py) · [Bảng](role_ffnnull.txt) · [Can thiệp tiếp theo](role_parity.md).

Trong mỗi lớp lấy hai ảnh nguồn khác nhau và một sketch của mỗi ảnh. So tổng hai điểm đúng với tổng hai điểm ghép chéo, hòa tính một nửa. Cân đều nguồn. Với mỗi điểm dùng một sketch và vector đơn vị. Đây là xác suất ghép đúng một cặp, khác mAP theo lớp và khác tỷ lệ thắng 99 ảnh cùng lớp. Nhãn chỉ dùng để đo. CI95 ghép 25 cụm lớp, 5.000 lần, seed 42.

| Vị trí đọc | Tỷ lệ ghép đúng (%) |
|---|---:|
| Trước QuickGELU |71,183|
| Sau QuickGELU |61,973|
| Thành phần trong nhân của phép chiếu đầu ra MLP, 2.304 chiều |62,076|
| Phần bù trực giao, 768 chiều |60,810|
| Ba không gian ngẫu nhiên 2.304 chiều |61,915 / 61,909 / 61,865|
| CLS sau block cuối và phép chiếu CLIP |71,319|

**Loại phương án đọc từ không gian bị phép chiếu bỏ đi.** So với ba đối chứng cùng chiều, chênh +0,161, +0,167 và +0,211 điểm phần trăm đều có CI95 chứa 0. Không chạy MVP truy hồi cho cách đọc này.

Sau kích hoạt, tỷ lệ ghép giảm 9,210 điểm phần trăm [7,808, 10,659]. Tuy nhiên chênh trước kích hoạt trừ CLS cuối là −0,136 [−0,654, 0,374]. Độ dễ đọc bằng tích vô hướng tại một tầng không cho biết mạng đã đánh mất thông tin đó ở đầu ra. Cũng chưa thể quy thay đổi này cho khoảng cách giữa hai miền.
