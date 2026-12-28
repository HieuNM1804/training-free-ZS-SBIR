# P542 · Đổi riêng xác suất của từ đề xuất

Với mỗi lần đọc, tách xác suất của từ đề xuất và phân bố có điều kiện của 32.874 từ còn lại. Đổi riêng hai phần với DD, dùng đủ bốn tổ hợp để tính Shapley trên AP. Tất cả 33 cột giao với P540 khớp từng giá trị. 1.000 / 840 sketch, bootstrap ghép theo lớp seed 42, 10.000 lượt. Xem effects.csv. Chạy run.py launch, run.py check và report.py sau P540.

Trên toàn gallery, P538 mất 2,331 / 3,152 điểm. Từ đề xuất đóng góp −0,335 / −1,387, phần còn lại −1,997 / −1,764. Khi cho phép dùng AP chọn ở nửa gallery khác và loại đề xuất trùng tên thật, đóng góp phần còn lại là +7,878 / +12,134. Đây là hậu kiểm có nhãn, phụ thuộc tiêu chí chọn.