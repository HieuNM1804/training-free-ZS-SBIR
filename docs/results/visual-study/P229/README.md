# P229 · Sửa thứ tự token và khoảng cách giữa chúng tác động khác nhau lên AP

Hậu kiểm [P205](../P205/README.md) trên 14.179 sketch, 17.100 photo có trùng của Ext-1. Hai phía đọc 49 patch FP. Photo giữ β cuối bằng 0. R lấy căn xác suất của 32.875 token. U dùng xác suất chuẩn hóa L2 ở sketch, giữ nguyên photo. Xem [khóa](plan.md) và [số liệu](decision.json). Các cận đếm theo thứ tự KD, gồm cả phá hòa. Chưa áp dụng cho Route photo.

| Can thiệp phía sketch | mAP | mAP@200 | Phần AP của ảnh sau hạng 1.000 trong CLIP gốc |
|---|---:|---:|---:|
| RL giữ β |70,367|73,408|35,811|
| RShape lấy thứ tự khi tắt β, giữ dãy logit đã sắp khi bật |71,362|74,512|36,927|
| RSpace khôi phục thêm chuẩn của logit đã trừ trung bình |66,518|70,139|33,562|
| RScale khôi phục thêm khoảng cách tương đối, giữ chuẩn cũ |75,118|76,890|40,127|
| RFP tắt β |75,318|77,222|40,208|

RSpace và RScale đều xuất phát từ RShape. Các tên kế thừa mô tả thành phần còn giữ từ RL. RShape đã sửa được 52,02–59,62% trong 3.351.319.959 lượt sửa RL→RFP, song cũng làm hỏng 1.134.532.117 cặp so với RL. ΔmAP +0,996 [−0,716 đến 2,738]. RShape→RFP tăng 3,955 [2,544 đến 5,611] ở 23 lớp, 3,281 điểm đến từ ảnh đúng sau hạng 1.000 của CLIP gốc. Có 472.287 lượt vào và 382.952 lượt ra top 200. Hiệu mAP giữa các trạng thái bao gồm cả sửa lẫn hỏng. Không gán phần tăng cho riêng nhóm cặp đếm được.

## Ba giả thuyết đã khóa

H1 trượt. Sau khi chỉ sửa thứ tự, tỷ lệ cặp còn sai trong số cặp được sửa ở cuối nằm trong 40,38–47,98% trên mẫu này. Đây là cận suy từ các bảng hai trạng thái, không phải khoảng tin cậy. CI95 của đầu trên là 40,82–56,89%. Không suy rộng tỷ lệ quá nửa sang lớp mới. Tỷ lệ ảnh đúng vào top 200 ở cuối nhưng chưa vào ở bước giữa là 44,12–59,73%.

H2 đạt khi so RShape với RFP. Chỉ đổi chuẩn logit đã trừ trung bình thì 97,76–99,89% các cặp được sửa ở cuối vẫn sai, cận dưới vượt một nửa ở cả 25 lớp. Nếu chỉ sửa khoảng cách tương đối thì tỷ lệ còn sai là 2,85–6,64%. Thay đổi thứ hai cũng tái tạo nhiều lỗi mới. Khi dùng U, bước từ UShape sang UFP giảm 1,382 điểm [−1,790 đến −0,979]. Không thể coi tắt β là quy tắc luôn tốt.

H3 trượt. Cận dưới của chênh tỷ lệ giữa R và U là +11,22 điểm phần trăm [4,44 đến 17,38], dương ở 16 lớp so với 17 yêu cầu.

Chạy check.py từ thư mục chứa ket-qua. Bootstrap 25 lớp ghép cặp, 10.000 lượt seed 42. Đối chiếu số đếm trên 6.561 bảng giả lập và 384 đầu mút bằng quy hoạch tuyến tính. Chỉ phân tích lại thứ tự đã lưu, không đổi mô hình và chưa kiểm tra chuyển giao.
