# Chênh lệch hình học và xác suất chọn đúng cặp đi ngược chiều

Ext‑1 phát triển. `research/radial-patch-moment` tại `e04f01ef`, Tesla T4. [Kế hoạch](radial_quad-plan.md) · [Mã](../../../experiments/ext1_pair_replay/radial_quad.py) · [Dữ liệu](radial_quad.npz) · [Kiểm tra](../../../experiments/ext1_pair_replay/radial_quad_report.py) · [Kết quả](radial_quad.txt)

Mỗi lượt có hai lớp, bốn nguồn riêng biệt. S là sketch và P là photo. Tính hiệu kép (qᵢ−qⱼ)ᵀ(gₖ−gₗ) trên đúng bộ tứ, khử hai độ dịch chung trên vector đã chuẩn hóa. Mức chênh là (SS+PP−SP−PS)/2, đo riêng trên hiệu kép và trên tỷ lệ hiệu kép dương. Hai lần lấy 2.048 mẫu cho từng sketch. Đây là đối chứng theo nguồn, không phải điểm mAP. Mọi photo vẫn có trong đánh giá truy hồi.

| Mức chênh trên 14.179 sketch | F | R | R trừ F, khoảng 95% |
|---|---:|---:|---:|
| Biên hiệu kép | 0,18570 | 0,20277 | +0,01706 [0,01116, 0,02291] |
| Tỷ lệ ghép đúng, điểm phần trăm | 0,13967 | 0,07546 | −0,06421 [−0,09843, −0,03380] |

Khoảng cho mức 0,07546 là [−0,00005, 0,15921], chưa qua ngưỡng dương đã định. Biên tuyệt đối phụ thuộc thang đo của hai không gian đặc trưng. Không kết luận R làm giảm khoảng cách hình học nói chung. Phép thử ghép đúng gần bão hòa, cần kiểm tra ở xếp hạng gallery đầy đủ.

Trên 2.032 sketch sai xuyên suốt, R cho tỷ lệ chọn đúng đơn SS 84,34%, SP 78,94%, PS 94,42%, PP 98,33%. SS trừ SP là +5,40 [2,29, 8,61] nhưng giảm còn −0,29 [−0,61, 0,03] khi ghép hai truy vấn. Phép ghép cũng thêm bằng chứng từ truy vấn thứ hai. Không thể quy toàn bộ thay đổi cho việc khử lệch chung. Nhóm khó đã được chọn bằng đầu đọc photo, dễ làm lợi cho SS. Bootstrap ghép 25 lớp, seed 42, 5.000 lượt.

[Phân rã trên gallery đầy đủ](radial_location.md).
