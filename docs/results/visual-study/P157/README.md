# P157 · Giữ lại hướng cập nhật có báo trước lỗi?

**Bác dự đoán.** Khi so sánh hai sketch cùng nguồn, giữ nhiều hơn hướng do attention 11 ghi đi cùng AP cao hơn ở FP. Chưa có cơ sở để xóa hướng đó. Đây là liên hệ quan sát được trên sketch, chưa tách can thiệp riêng trên photo, chưa chứng minh giữ hướng đó làm tăng AP.

|Biến|Tương quan với chênh S sau khi kiểm soát độ lớn bước đầu [CI95]|
|---|---|
|AP của FP trừ B10|+0,118 [+0,013, +0,225]|
|AP của FP|+0,235 [+0,133, +0,328]|
|AUC ảnh nguồn của FP|+0,122 [+0,019, +0,222]|
|AP của CLIP|+0,239 [+0,127, +0,350]|
|AP của Psham|+0,215 [+0,117, +0,307]|

S trung bình 0,665. Trong 49.000 patch được đo không có patch nào có tích vô hướng với hướng tiếp tuyến ban đầu không dương. S đo thành phần theo một hướng, không phải tỷ lệ thông tin còn lại. Lấy 500 cặp, 25 lớp ngoài các nguồn của P154 trên Ext‑1, mỗi sketch qua CPU Kaggle offline riêng. Bootstrap 25 lớp ghép cặp 10.000 lượt. Để tái lập, chạy audit.py với sampling.py trên nền P151, lưu các hàng JSON theo thứ tự làm một mảng observed.json rồi chạy check.py tại thư mục có ket-qua và bằng chứng P147, P154. [Kế hoạch](plan.md) · [Khóa](lock.json) · [Kết quả](decision.json).
