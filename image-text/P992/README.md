# P992 · Vì sao làm trắng trước softmax mất điểm?

Trên 1.000 / 840 sketch, giữ nguyên β và tích vô hướng. Tách hướng và độ dài từng hàng của khung từ đã trừ tâm. P376 đạt 76,238 / 74,810. Chỉ thay độ dài theo P991 còn 44,836 / 42,841. Chỉ đổi hướng còn 69,589 / 62,673. Đổi cả hai còn 12,423 / 11,760. Trung bình hai thứ tự thay, độ dài đóng góp 69,39% [63,25, 75,44] / 65,73% [55,60, 75,00] vào phần mất. Tỷ lệ hai sketch khác nhau có cùng từ đứng đầu từ 0,685% / 0,773% lên 50,331% / 60,885%. Chưa có bằng chứng rằng P376 gốc mắc cùng lỗi. Mức tập trung đo trên mẫu, không dùng khi truy hồi.

Bản đầu trượt kiểm tra AP do dạng phép nhân. P992b tái lập từng AP P991 với sai lệch 0 ở hai đầu. T4 60,68 / 37,68 giây. Bootstrap theo lớp ghép 10.000 lượt seed 42. Chạy p992b sau p991 rồi report992.py. [Thiết kế](plan.md) · [Sửa](plan992b.md) · [Điểm](effects992.csv) · [Tần suất](counts992.csv).
