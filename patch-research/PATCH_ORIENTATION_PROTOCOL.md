# Phép ghép có phụ thuộc hướng ngữ nghĩa?

Giữ nguyên [bốn patch](PATCH_QUARTETS_PROTOCOL.md), FP, vector trung bình, từng góc với FP và mọi cosine nội bộ. Xoay trực giao thành phần ngoài mặt phẳng FP và trung bình bằng QR seed 42. Đối chứng thứ hai đảo dấu phần đó. Một phép chung cho bốn patch, không thay pixel.

Dùng lại cách ghép và photo FP. Hậu kiểm trên sketch không hòa AP thứ hai và ba ở cả ba điều kiện. So xác suất gom đúng hai patch tốt, xác suất chọn phía tốt, lợi ích khi biết phía tốt thay vì ghép ngẫu nhiên. Bootstrap 10.000 lần theo lớp. Chỉ quy phần hơn cả hai đối chứng cho hướng thật nếu cận dưới 95% dương trên cả hai split.
