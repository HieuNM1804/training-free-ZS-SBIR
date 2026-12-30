# P902–905 · Hai phần của photo và độ sâu truy hồi

**Loại.** Mẫu P871, 1.000 / 840 sketch và đủ 17.100 / 12.552 photo, CLIP B/32 đóng băng, một lượt RGB. Nhánh B. Chia đôi khối lượng attention của mỗi head theo thứ tự patch trên thành phần chính đầu tiên của từng photo. Tính kỳ vọng phân bố từ trên hai trạng thái trước khi nhận sketch. Đối chứng đảo hai trạng thái ở sáu head giữ độ dịch của từng head. [Thiết kế](plan.md) · [Điểm và thay đổi cặp](effects.csv) · [Chấm chéo cutoff](crossed.csv).

|Cấu hình|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|CLIP|30,605|34,949|
|DD|76,423|74,508|
|P376|76,238|74,810|
|P902|76,832|74,505|
|Đảo head|76,157|74,850|

Chênh so P376 +0,594 [0,229, 1,034] / −0,305 [−1,060, 0,423]. Từng AP gốc khớp P897. P905 hậu kiểm cùng điểm, chênh @all trừ chênh @200 là +0,657 [0,222, 1,126] / +0,886 [0,531, 1,244]. Phần hạng sau 200 theo mẫu số toàn tập đóng góp +0,620 / +0,552. CI ghép lớp 10.000 seed 42. Trong crossed.csv, mã 1, 2, 3, 4 là DD, P376, P902, đảo head. Chưa chứng minh nguyên nhân là chi tiết bị lược. Không chọn cấu hình theo cutoff phụ.
