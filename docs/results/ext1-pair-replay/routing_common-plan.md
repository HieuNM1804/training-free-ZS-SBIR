# Tách thay đổi chung của từng photo khỏi tương tác theo truy vấn

17/12/2026, Ext‑1, T4, `research/routing-value-projection` nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Cùng [can thiệp theo head](routing_value-plan.md) và [cặp đảo cố định](routing_class.md), không tạo chỉ mục, không thay điểm xếp hạng. Câu hỏi là thay đổi biên ở cặp sai có xuất hiện cả với sketch các lớp khác không.

Với cặp đúng i thuộc lớp k và sai j thuộc lớp l đang vượt i ở F, gọi d(q,g) là nửa chênh cosine giữa can thiệp và phản chiếu. Tách thay đổi biên d(q,i)−d(q,j) thành phần chung trung bình trên sketch thuộc 23 lớp ngoài k,l (trọng số lớp đều) và phần tương tác còn lại. Dùng đúng 1/(P r_i) trên mọi cặp đảo, cộng cả bản trùng. Áp dụng độc lập cho photo và sketch. Với nguồn và ảnh đúng khác cùng lớp, tính cùng phép tách bằng 24 lớp còn lại. Với mỗi cặp, đối chứng không nhận sketch thuộc lớp của bất cứ ứng viên nào. Đây là phân tích hậu nghiệm dùng nhãn trên tập phát triển. Không dùng trung bình này trong bất kỳ phương pháp nào.

Nếu phần tương tác photo ở các cặp đảo không có cận dưới dương, không quy lợi ích của photo cho thông tin riêng sketch. Đối chiếu kết luận với biên nguồn so cùng lớp. Kiểm tra cả bước riêng và tiếp tuyến đơn vị, chính là bước riêng. Bootstrap ghép 5.000 lần theo lớp truy vấn, seed 42, giữ cố định tập đối chứng. Cận 95% diễn giải có điều kiện trên đối chứng này.
