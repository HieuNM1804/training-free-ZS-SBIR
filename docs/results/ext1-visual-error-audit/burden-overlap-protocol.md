# Ảnh hay gây nhầm có bị bỏ sót khi truy vấn đúng lớp của nó không?

Phép kiểm tra phụ này dùng lại [bảng chi phí](burden-protocol.md) trên thứ hạng gốc. Tách biệt hai nửa nguồn A và B, đổi chiều và lấy trung bình. Không mã hóa hoặc xếp lại ảnh. Không coi chi phí ước tính như một biến số hợp lệ cho truy hồi zero-data.

1. Đối với ảnh sai cho lớp truy vấn c, xét ảnh thuộc nhóm 10% khó tìm nhất **khi truy vấn đúng lớp của photo** trên nửa A. Đo tỷ phần chi phí sai ở B. Đảo lại, xếp theo chi phí sai của photo ở A (trung bình đều 24 lớp ngoài lớp của nó) và đo tỷ phần khó tìm ở B.
2. Kiểm tra tác động của trọng số chi phí so với đếm số cặp đảo. Cố định **cùng một nhóm ảnh** đã xác định từ A, rồi đo cả số cặp và chi phí ở B. Phân theo số lượng cặp và theo AP ở A thành hai thí nghiệm song song. Tỷ lệ giữa hai tỷ phần tại B so sánh chi phí AP trên một đơn vị tỷ lệ cặp đảo ở nhóm với toàn bộ. Mỗi truy vấn có thể có số lượng cặp khác nhau.
3. Với độ dài và độ đồng thuận, kiểm tra xu hướng trong cả mười nhóm thập phân vị của lớp photo. Mức tập trung ở nhóm thấp nhất đã được kiểm tra trước. Các nhóm khác dùng mô tả. Không chọn ngưỡng, không hạ điểm photo hay đổi trọng số.

Bootstrap ghép cặp theo 25 lớp truy vấn, 5.000 lượt, seed 42. Những đối chiếu bổ sung chỉ mô tả Ext‑1. Kiểm tra lại các giá trị trước đây ở các ô chéo tương ứng.
