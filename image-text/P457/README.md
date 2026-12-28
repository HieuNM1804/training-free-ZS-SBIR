# P457 · Khi một patch ít đọc CLS, đâu là vai trò của các patch cạnh tranh?

**Loại phương pháp.** Xếp các mức đọc CLS chỉ theo độ phù hợp với CLS giảm cả mAP lẫn số sketch có tên đúng trong top 32, dù tất cả mức đọc được giữ nguyên trong mỗi head. Việc cạnh tranh giữa các patch trong mẫu số softmax giúp gán các mức đọc cho đúng chỗ. P455 cho thấy mạng nhạy với việc tráo nơi nhận. P457 chưa tìm được lỗi có thể sửa bằng cách loại ảnh hưởng này.

|Thử trên cùng mẫu|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|DD|76,423|74,508|
|Xếp theo A|73,586|69,968|
|Δ và CI 95%|−2,837 [−4,800, −0,916]|−4,540 [−6,647, −2,553]|
|Tên vào / ra top 32|27 / 64|29 / 57|
|Xếp theo −D|64,539|62,180|
|Thay D bằng trung bình|70,601|65,638|
|Xếp theo A−D|76,423|74,508|

Mỗi split lấy 40 sketch mỗi lớp, cùng photo DD. Bootstrap theo lớp ghép 10.000 lần seed 42. Sai số bảo toàn dãy hệ số bằng 0, sai số khôi phục hệ số bằng A−D tối đa 1,50 × 10⁻⁷. DD khớp từng AP với P455, kiểm tra 40 trường hợp số học. Xếp theo A vẫn hơn thay D bằng trung bình 2,99 / 4,33 điểm. Chưa suy ra cơ chế này riêng cho sketch vì chưa đo cùng can thiệp trên photo. Không chọn lại đối chứng hoặc chỉnh tham số.

Dùng môi trường P455, chạy test_partition.py, start457.py relay457a rồi measure.py. [Giả thuyết và công thức](plan.md) · [Kết quả](scores.csv) · [Đối chứng](vs.csv) · [Cấu hình](locked.json).
