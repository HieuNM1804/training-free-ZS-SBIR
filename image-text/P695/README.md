# P695–696 · Đổi được từ gần hòa có đủ thay đổi thứ hạng ảnh?

## P695 · Tích phân theo hướng chi tiết còn thiếu

Từ [P694](../P692/results694.csv), bỏ hai trục toàn ảnh DD và FP khỏi đóng góp của 49 patch, lấy cơ sở trực chuẩn U cho 48 hướng còn lại. Với q là DD đơn vị, xét z đơn vị trong span(q,U). Cho mỗi từ t, lấy tích phân của exp(90 z·(q+t)) trên mặt cầu này, sau đó chuẩn hóa qua 32.875 từ. Xếp photo DD bằng một tích vô hướng. Tính giá trị bằng hàm 0F1 trong [thiết kế](plan.md). Sai số log so với tích phân Gauss–Jacobi dưới 1e−12 ở các điểm đối chiếu, sai số nội suy tại trung điểm dưới 1,3e−7. Kế thừa ý tưởng [tái tạo bằng đặc trưng vùng](https://arxiv.org/abs/2012.01506) và [biểu diễn xác suất](https://arxiv.org/abs/2101.05068). Không nhận phép chiếu, tích phân cầu hoặc mô hình bất định là đóng góp mới.

Trên tham chiếu độc lập với hai split phát triển, 2.656 sketch, 1.328 photo. [Chọn giữa 59.840 cặp từ](ties695.csv) chênh tối đa 0,1 logit tăng 0,419 điểm AP đơn từ so với DD, nhưng [truy hồi](results695.csv) giảm 0,419 [−0,988, +0,152] xuống 54,715 mAP. Hơn tráo trục 1,047 điểm nhưng chưa vượt đối chứng đẳng hướng rõ ràng. Mất ròng 251 hit ở top 16 dù thêm 272 ở top 200. Loại, không dò nhiệt độ. Mượn patch cùng lớp chỉ là hậu kiểm. Không chạy P695 trên split phát triển.

## P696 · Cận theo ảnh cho việc đổi từng cặp liền kề

Giữ toàn bộ điểm DD ban đầu. Trong top 32 chỉ đổi đồng thời các cặp liền kề có chênh logit tối đa 0,1. Mỗi từ được đổi nhiều nhất một lần. Quy hoạch động cho điểm nhỏ nhất và lớn nhất riêng từng photo. Nới lỏng bằng cách cho từng photo chọn phương án khác nhau và cho đồng điểm có lợi. Do vậy không thể lấy cận làm phương pháp. [Kế hoạch](p696.md) nêu cách tính cả khi số hit @200 thay đổi.

| Tập | Số sketch | DD | Cận trên lạc quan | Dư địa tối đa | Cận khi chỉ cho hòa điểm |
|---|---:|---:|---:|---:|---:|
| Tham chiếu @all | 2.656 | 55,134 | 55,347 | +0,213 | +0,000 |
| Mẫu Ext‑1 @all | 1.000 | 76,423 | 76,547 | +0,124 | +0,009 |
| Mẫu Ext‑2 @200 | 840 | 74,508 | 74,855 | +0,347 | +0,004 |

[Tất cả các cận](results696.csv) chỉ dùng để loại một họ phép sửa rất hẹp trên đúng các mẫu này. Không phải điểm toàn tập, không giới hạn phương pháp được đổi mạnh xác suất hoặc đưa từ khác vào. Điều kiện số học là cộng độ thay đổi vào điểm DD đã lưu, cho phép làm tròn sau đó theo KD. Ở ngưỡng 0, hai từ có cùng trọng số đổi vị trí không tác động điểm. Cột cuối phản ánh nới lỏng đồng hạng và sai số.

Mã p695.py dùng cache abd614a, p696.py dùng abd630. Chạy report695.py và report696.py với P690 và P683. Kiểm tra 66.150 tổ hợp nhỏ từ 90 ví dụ có đồng hạng, duyệt các cách đổi rời nhau, 5 cách gán nhãn, 7 cutoff. Sai số AP so với P683 dưới 5e−16. CI theo lớp truy vấn, 10.000 lượt, seed 42. Bác bỏ theo ngưỡng đã khóa, không tinh chỉnh.

## P697 · Đưa một từ bất kỳ trong top 32 lên đầu

Thay vì chỉ đổi hai từ gần hòa, cho hoán vị trọng số hạng 1 và j của sketch với j từ 1 đến 32. Giữ tất cả tọa độ khác, photo DD và cách chấm KD. Chạy `report697.py` với hai NPZ của `p697.py` trên cache abd630 và P683. [Kế hoạch](p697.md) · [Bảng](results697.csv) · [Đóng góp theo nhóm](parts697.csv).

| Cách chọn | Mẫu Ext‑1 @all | Mẫu Ext‑2 @200 |
|---|---:|---:|
| Không đổi | 76,423 | 74,508 |
| Query tự nhiên 49 patch | 76,433 | 74,538 |
| CLS gốc | 76,421 | 74,253 |
| Chỉ thông điệp patch FP | 77,002 | 73,022 |
| Tốt nhất theo AP từng sketch, cần nhãn | 79,168 | 81,044 |

Dư địa theo nhãn +2,745 [2,025, 3,583] và +6,536 [4,462, 8,828]. Trong đó 2,611 và 6,134 điểm đến từ các truy vấn có lựa chọn tốt nhất cách từ đầu hơn 1 logit. Khác biệt này không khẳng định từ được chọn là tên lớp đúng. Chọn phương án tốt nhất theo AP có thiên lệch chọn cực đại. Không xem đây là điểm của một hệ thống. Chỉ xét một lần đổi trên cùng tập trọng số. Các cách đổi nhiều trọng số hoặc biểu diễn mới nằm ngoài kết luận. Loại phép đổi đơn theo ngưỡng đã định. Đối chiếu chênh điểm với tích vô hướng trực tiếp FP64 ở truy vấn đầu và cuối mỗi tập, sai số dưới 5e−15. Tái lập DD lệch dưới 5e−16 AP từng truy vấn.
