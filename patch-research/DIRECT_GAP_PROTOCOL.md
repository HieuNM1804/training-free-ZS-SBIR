# FP tìm được điều gì khi P376 không có ảnh đúng?

[Giao thức trực tiếp](GOAL.md) · Phân tích đầu tiên sau khi dừng hướng gallery diffusion, 02/01/2027.

## Hai khả năng cần phân biệt

FP ít khi không có ảnh đúng trong 200 vị trí. Điều này có thể do FP nhận ra chi tiết hình học bị mất khi đi qua từ, hoặc đơn giản do nhiều lớp khác nhau cùng xuất hiện trong danh sách của FP. Khi P376 có 0 ảnh đúng và FP có ít nhất 1 ảnh đúng, đo phân bố số ảnh đúng FP, hạng ảnh đúng đầu tiên, số lớp khác nhau, precision, AP và mức vượt kỳ vọng của một danh sách ngẫu nhiên cùng độ dài. Làm đối xứng ở chiều ngược lại. So với phân bố siêu bội theo đúng số ảnh mỗi lớp, báo tỷ lệ vượt phân vị 95% ngẫu nhiên. Mốc này để đo độ lớn hiệu ứng. Nhóm đã được chọn theo kết quả nên không dùng mốc đó làm kiểm định ý nghĩa. Không coi một ảnh đúng ngẫu nhiên là bằng chứng nhận dạng.

## Tách ảnh hưởng của thay đổi bộ đọc và phép so khớp

Giữ checkpoint, từ điển cố định 32.875 token, đầu vào và evaluator KD-SBIR. Mỗi cặp chấm trực tiếp. Đo đủ 8 tổ hợp của ba can thiệp. Mỗi phía thay riêng vector FP bằng Q cho sketch hoặc B cho photo của P376. Phép so là tích vô hướng vector chuẩn hóa hoặc tích vô hướng hai phân bố softmax trên token với hệ số 90. Phân bổ chênh FP → P376 cho từng yếu tố bằng trung bình trên cả 6 thứ tự thay đổi. Đo trên toàn bộ sketch cho AP, tỷ lệ không có ảnh đúng trong top 200 và số ảnh đúng, đồng thời mô tả riêng hai nhóm mất kết quả. So sánh với cú chuyển đơn lẻ để tránh quy hết cho một thành phần. Nếu thay phép so là yếu tố lớn, xét tiếp cách thông tin bị mất trong phép so. Nếu thay bộ đọc chi phối thì truy nguyên phần biến đổi hình ảnh tương ứng.

Phá hòa bằng hoán vị 42 trước khi sắp ổn định, một cấu hình chung. Báo P@100 Ext-1, P@200 Ext-2, hạng ảnh đúng đầu tiên, mAP@all và mAP@200 đúng split. Dùng bootstrap ghép theo lớp 10.000 lần seed 42 cho chênh lệch. Truy vấn và ứng viên độc lập, kiểm tra điểm khi thêm, bỏ, đảo, lặp ảnh và thay sketch khác trên mẫu. Chỉ dùng nhãn để đánh giá. Hai split dùng phát triển. Đây là chẩn đoán, không chấm TU-Berlin.
