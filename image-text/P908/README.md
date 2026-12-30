# P908–912 · Hai phần của sketch có cần ghép với hai phần riêng của photo?

**Loại theo [tiêu chí](plan.md).** Mẫu phát triển gồm 1.000 / 840 sketch, đủ gallery 17.100 / 12.552 photo. Sketch N49 và photo F49. Tách attention mỗi head ở trung vị chung về thứ tự patch như P902. Từ bốn tích vô hướng X của phân bố từ, D² là trung bình hai tích ghép một đối một. R² là tích hai trung bình hàng, cho phép chọn lặp. Ghép lớp 10.000 lần seed 42. [Bảng](effects.csv) · [Hậu kiểm](attribution.csv) · [Ghép điểm](matched.csv).

|Cách đọc|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|DD|76,423|74,508|
|P376|76,238|74,810|
|R|76,140|74,985|
|D|75,431|74,927|

D trừ R trên @all là −0,708 / −0,772. P911 phân rã phần mất khi hai trạng thái sketch cùng ưu tiên một trạng thái photo. Nhóm này chiếm 89,23% / 87,78% ở dương. Điều kiện phân nhóm gắn với D < R, chưa chứng minh cơ chế tạo lỗi. P912 ghép điểm gần bằng theo P376 hoặc R. Ở R, chênh 1−(D/R)² trên Ext-2 là +0,0225 [−0,0109, +0,0522]. Không qua tiêu chí. Đếm vào/ra bằng topk(200) cả hai tập. Xếp hạng toàn bộ rồi cắt 200 có thể thay đổi ảnh đồng điểm. Không đổi cách chấm KD.
