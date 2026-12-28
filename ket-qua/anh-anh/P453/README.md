# P453 · Thay đầu ra CLS gửi lại patch

Loại theo [kế hoạch](plan.md). Mỗi truy vấn một ảnh RGB, 32.875 từ, β=90, photo DD giữ nguyên, dot. Mẫu 40 sketch mỗi lớp, toàn bộ gallery, CI 95% bootstrap lớp 10.000 lượt seed 42.

|Can thiệp trên đường CLS tới patch, block 1–11|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|DD|76,423|74,508|
|Value hằng theo tầng|74,771|73,161|
|Chênh so DD|−1,652 [−3,190, −0,184]|−1,347 [−3,775, 1,002]|
|Key hằng theo tầng|75,373|72,285|
|Cả hai hằng theo tầng|73,917|71,590|
|Cắt cạnh rồi chuẩn hóa|27,129|30,420|

Hằng được tính bằng CLS chạy một mình qua các block trước, không dùng dữ liệu. Thay riêng value đưa 32 / 18 tên vào 32 nhưng đánh mất 58 / 50. Số ca từ sau hạng 512 vào 32 là 0 / 1. DD tải lại khớp P350 từng AP. Sai lệch đặc trưng tái lập dưới 7,2e-7, tại head block đầu thay trạng thái làm đầu ra lệch tối đa 2,27e-6. Trung vị khối lượng patch dành cho CLS khi lấy trung bình trên head, patch và block là 38,54% / 38,82%.

Chênh giữa thay cả hai và cắt cạnh không chứng minh CLS chỉ có chức năng điều tiết. Cắt đồng thời phân phối lại khối lượng và mất thông điệp CLS. Cần đối chứng tách hai tác động. Chạy start453.py relay453a rồi measure.py với cache P350 và P351. [Điểm](scores.csv) · [Đối chứng](vs.csv).
