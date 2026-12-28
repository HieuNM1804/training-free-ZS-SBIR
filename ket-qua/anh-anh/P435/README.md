# P435 · Vai trò danh từ trong câu có hai vật

Loại. Chấm trên 16 cặp liền hạng mỗi sketch của mẫu P350. Mỗi cặp có trọng số bằng độ chênh AP từ đơn, lấy trung bình hai nửa gallery theo P302. Chuẩn hóa trọng số trong mỗi sketch. Đây là độ chính xác chọn từ có AP cao hơn, không phải mAP retrieval. Khoảng tin cậy 95% ghép theo lớp 10.000 lần, seed 42.

|Tỷ lệ chọn đúng, %|Ext-1, 1.000|Ext-2, 840|
|---|---:|---:|
|Trật tự DD|51,299|52,101|
|shaped like|48,376|48,244|
|next to|45,211|48,048|
|that resembles|46,751|47,727|
|shaped like trừ DD|−2,923 [−5,451, −0,492]|−3,858 [−6,428, −1,331]|
|Chênh trên 223 / 248 ca trượt tên|−1,671 [−4,589, 1,742]|+0,117 [−4,500, 4,638]|

Hậu kiểm khi ghép tên thật với từ đầu sai. Ở hạng 33–512, shaped like chọn đúng 24,265% / 24,138%, that resembles chọn đúng 11,029% / 8,966%. Việc chọn cặp đã điều kiện hóa vào lỗi của DD. Không dùng nhãn trong suy luận. Chưa đủ bằng chứng gán lỗi trực tiếp cho text encoder. Đổi câu có thể thay độ nhạy với thứ tự hoặc thay cả ý nghĩa.

Đủ 32 từ khớp P301 ở mọi sketch. Ba sketch Ext-2 hoán đổi thứ tự một cặp liền hạng. Hậu kiểm trên các hàng khớp hoàn toàn còn −3,806 [−6,392, −1,258] so với DD. Kết quả chính giữ đủ truy vấn. Tái lập trong môi trường P428 với launch.py, fetch.py, report.py và sensitivity.py. Xem [bảng đo](roles.csv), [độ nhạy](sensitivity.csv) và [kế hoạch](plan.md).
