# P463 · Đáp ứng chung của các từ khi ngắt cập nhật

**Loại theo ngưỡng đã khóa.** Không có tên đúng nào từ sau hạng 512 quay về top 32. Tín hiệu dùng chung trong 22 lần ngắt chưa cho thấy lợi ích so với chỉ điều chỉnh độ tập trung hoặc tráo ngẫu nhiên đáp ứng. Không chọn lại đối chứng.

|Mẫu P350 với đủ gallery|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|Số sketch|1.000|840|
|DD|76,423|74,508|
|Phân bố biên k-DPP theo đáp ứng|76,444|74,656|
|Δ mAP và CI 95%|+0,021 [−0,154, 0,199]|+0,148 [−0,397, 0,565]|
|Tên vào / ra top 32|5 / 2|13 / 4|
|Trực giao|76,397|74,523|
|Tráo ánh xạ|76,368|74,535|
|Chỉ dựa trên hình học text|76,384|74,514|

Bootstrap ghép theo lớp 10.000 lượt seed 42. DD trùng từng AP với P350. Sáu sketch đầu mỗi split dùng phép tính tổng trực tiếp FP64 kiểm tra công thức biên trên 16 vị trí, sai lệch dưới 2 × 10⁻¹⁶. Đây là thích nghi k-DPP để kiểm định cơ chế. Chưa có căn cứ nhận đóng góp thuật toán mới.

Chạy launch.py, fetch.py qua cầu nối của training-free.ipynb sau P308, P350, P351 rồi report.py. Chỉ nhánh sketch, không thay photo hoặc dot. [Kế hoạch](plan.md) · [Bảng](scores.csv) · [So sánh](vs.csv) · [Khóa](locked.json).
