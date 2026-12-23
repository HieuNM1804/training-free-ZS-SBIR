# Lệch hướng có dự báo được lớp ảnh sai không?

[Đối chứng tách nguồn](disjoint-protocol.md) cho thấy hướng lệch sketch–photo lặp lại. Hai tình huống vẫn phù hợp với phát hiện đó. Một phép xoay giống nhau giữa hai miền có thể để nguyên quan hệ trong miền. Hoặc các quan hệ giữa lớp cũng bị biến dạng. Vì vậy cần thêm phép đo, chỉ dùng các tích vô hướng và tổn thất đã lưu. Mục tiêu chính là fixed-prefix tại MLP 11.

## 1. Kiểm tra điều kiện cần cho một phép xoay chính xác

Định tâm các trung bình lớp theo miền và theo nửa nguồn rồi chuẩn hóa từng vector. Ở mỗi nửa nguồn, lấy ma trận cosine giữa mọi lớp của sketch trừ ma trận tương ứng của photo. Một phép trực giao ghép đúng mọi hướng sẽ bảo toàn các cosine trong miền. Đo trung bình tích độ lệch giữa hai nửa nguồn cho 600 cặp có hướng khác lớp. Đại lượng dương cho thấy sai khác lặp lại. Kiểm tra thêm bằng từng lượt bỏ hẳn một lớp rồi tính lại tâm của cả hai miền. Không suy ra mọi phép xoay đều vô ích nếu khác 0.

## 2. Đối chiếu với sai thứ hạng thực tế

Tách nửa nguồn như trước. Dùng các trung bình của nửa A để lý giải lỗi trong nửa B, rồi đổi vai. Tính trên từng lớp truy vấn với 24 lớp sai. Đích là mức AP mất do từng lớp sai, trung bình đều theo nguồn trong nửa đang xét. Dùng ảnh photo E cố định làm tập tham chiếu chỉ để tính hướng trung bình lớp. Chi phí AP luôn tính trên toàn gallery gốc.

- Đo cosine giữa hướng photo lớp truy vấn ở A và hướng photo của từng lớp sai trong E.
- Đo thay đổi của cosine này khi chuyển từ hướng photo sang hướng sketch ở A. So sánh trực tiếp với điểm mất do từng lớp sai của nửa B.
- Đối chứng liên hệ riêng phần bằng cách trừ hình chiếu lên đại lượng đầu trong không gian 24 thứ hạng đã trừ trung bình của từng hàng, cho cả đích và thay đổi. Đây là hệ số tương quan hạng riêng phần phục vụ phân tích. Không sinh vector ảnh mới, không đổi điểm truy hồi, không fit mô hình dự báo.
- Đo thêm quan hệ với độ giống giữa các lớp sketch ở A và quan hệ chéo sketch A với photo E. Tính trung bình hai chiều tách, sau đó trung bình đều 25 lớp. Bootstrap theo hàng lớp truy vấn, seed 42, 5.000 lần. Khoảng này điều kiện trên toàn bộ đối tượng tham chiếu và một phép chia nguồn cố định. Các lớp sai dùng chung khiến 600 cặp không độc lập.

Nếu tương quan riêng phần của thay đổi hướng có cận dưới lớn hơn 0 thì cần giải thích được **lớp sai cụ thể** khi thiết kế cơ chế. Nếu chưa đạt, không dùng việc thay đổi hướng giữa các lớp để giải thích nhầm lẫn có cấu trúc. Không chọn lớp cho phương pháp.
