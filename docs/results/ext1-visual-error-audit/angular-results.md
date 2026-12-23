# Lấy trung bình hướng của các lần đọc patch

**Loại ứng viên thứ 12.** mAP trên Sketchy Ext‑1 là **69,105**. So với 69,159 của fixed-prefix zero-data, chênh lệch là −0,054 điểm với khoảng 95% [−0,127, +0,018]. Ngưỡng đã khóa là 71,39 với các cận dưới dương. Không thử tiếp số điểm, cách áp dụng riêng một miền hay ghép thêm thước đo.

## Giả thuyết và phép thử

[Độ dài vector trước chuẩn hóa](burden.md) liên quan đến cả bỏ sót ảnh đúng lẫn đưa ảnh sai lên cao. Câu hỏi là các thông điệp có độ dài lớn có làm lệch hướng biểu diễn hay không. Mỗi head chọn một trong 49 patch theo xác suất attention sẵn có. Cộng các thông điệp đã chiếu của 12 head thành Z. Đầu đọc gốc lấy hướng của trung bình Z, vì vậy một lần đọc dài gấp đôi đóng góp gấp đôi vào tổng. Ứng viên đưa mỗi Z về độ dài một trước khi lấy trung bình, rồi chuẩn hóa kết quả. Đây là thay đổi duy nhất.

Công thức và quan hệ với [Show, Attend and Tell](https://arxiv.org/abs/1502.03044) và [PCME](https://arxiv.org/abs/2101.05068) có trong [kế hoạch trước khi chạy](angular-protocol.md). Kế thừa ý tưởng chọn vùng theo xác suất và xét bất định, không tái lập mô hình huấn luyện của hai bài đó. Phần kiểm chứng là đổi thứ tự tính kỳ vọng và chuẩn hóa của CLIP đóng băng cho SBIR. Hai phía dùng cùng quy tắc. Mỗi ảnh được mã hóa độc lập một lượt, vẫn lưu một vector 512 chiều và truy hồi cosine trực tiếp. Tích phân 4.096 điểm Sobol làm đầu đọc tốn thêm 4.096 phép chiếu 768 → 512 mỗi ảnh trong bản triển khai này. Không tạo biến thể ảnh hay chạy lại ViT cho từng điểm.

| Cách đọc | mAP | P@100 | Ảnh nguồn trong top 10 (%) |
|---|---:|---:|---:|
| Fixed-prefix chính xác | 69,158983 | 76,854221 | 3,759080 |
| Trung bình vector qua 4.096 điểm | 69,158909 | 76,852458 | 3,759080 |
| Trung bình hướng qua 2.048 điểm | 69,105124 | 76,822696 | 3,787291 |
| **Trung bình hướng qua 4.096 điểm** | **69,105296** | **76,821638** | **3,780238** |
| Chỉ đổi sketch | 69,073252 | 76,818394 | 3,794344 |
| Chỉ đổi photo | 69,191236 | 76,859370 | 3,794344 |

Dùng đủ 14.179 sketch và 17.100 photo, giữ các bản trùng. Bootstrap ghép cặp theo 25 lớp, 5.000 lần, seed 42. Đối chiếu lịch sử với mốc 69,389 đã dùng 4.096 ảnh seen cho chênh lệch −0,284 điểm [−3,423, +2,984]. Với B1 được đánh giá lại ở 68,803, chênh lệch +0,303 [−3,898, +5,256]. Hai mốc này chỉ dùng sau truy hồi. Ext‑1 là tập phát triển.

## Vì sao không có bước nhảy?

- Kiểm tra với trung bình vector tuyến tính lệch −0,000074 mAP so với kỳ vọng chính xác. Đổi từ 2.048 sang 4.096 điểm cho trung bình hướng lệch +0,000171 [−0,000448, +0,000809]. Cả hai đều đạt điều kiện hội tụ đã đặt.
- Chuẩn trung bình các vector đơn vị chỉ là 0,711 ở sketch và 0,676 ở photo. Như vậy các lần đọc có phân tán. Tuy nhiên cosine trung bình giữa đầu ra cũ và mới lần lượt là **0,999893** và **0,999908**. Phân tán lớn vẫn có thể đi cùng hai hướng trung bình gần như trùng nhau.
- Chỉ đổi phía sketch làm giảm 0,086 điểm. Chỉ đổi phía photo tăng 0,032 điểm, quá nhỏ để giữ. Dữ liệu bác bỏ việc dùng phép chuẩn hóa này làm cơ chế chính. Thí nghiệm chưa trả lời liệu có những vùng trong cùng một photo mang nội dung mâu thuẫn hay liệu các head chọn vùng phụ thuộc nhau.

[Bảng kết quả](angular.csv) · [Chênh lệch và khoảng 95%](angular-contrasts.csv) · [Mã đặc trưng](../../../experiments/ext1_visual_error_audit/mvp/angular.py) · [Đánh giá](../../../experiments/ext1_visual_error_audit/mvp/angular_eval.py) · [Tái lập](reproduce-angular.md) · [12 ứng viên](candidates-12.csv)
