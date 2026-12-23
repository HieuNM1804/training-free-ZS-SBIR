# Hệ số độ dài của vector đang làm gì?

Ext‑1 phát triển · research/lexical-refinement-invariance trên e04f01ef · Kaggle T4. Chẩn đoán hậu nghiệm sau khi thấy đối chứng cùng hướng đạt 74,59. Không đổi phương pháp hay điểm chính thức. Dùng nhãn sau khi cả hai bộ vector đã cố định. Không có nhánh mới.

Đặt h là z chuẩn hóa L1 theo từng ảnh và a là tổng tọa độ z. Đối chứng h giữ nguyên hướng. Với r = √(32520/601) và H là tổng 601 tọa độ đầu của h, đại số cho a = 1/(1 + (r − 1)H). Khi cố định query, nhân thêm a của sketch không thể thay đổi thứ tự trong số thực. Toàn bộ chênh thứ hạng so với h đến từ cùng một hệ số a của mỗi photo. Kiểm tra đẳng thức trên tất cả các ảnh.

Để phân biệt thiên lệch theo lớp với biến thiên giữa ảnh cùng lớp, dùng phép chẩn đoán [đã áp dụng cho đầu đọc khác](partition_ap.md) trên log a của photo. Tách log a thành trung bình theo lớp M và phần dư từng ảnh D. Đo AP khi chỉ có M và chỉ có D. Chia đều phần tương tác theo cả hai thứ tự thay. Đánh giá nội bộ bằng số thực double trên tích của vector float32 đã khóa. Đo độ lệch hai đầu với evaluator chính. Giữ toàn bộ ảnh, không ghi điểm dùng truy hồi. Cân truy vấn và ghép 25 lớp, 5.000 bootstrap seed 42. 

Nếu M chiếm quá nửa chênh lệch và khoảng tin cậy của M − D dương, kết luận thành phần trung bình lớp chi phối phép so sánh này. Kiểm tra điều kiện ngược lại cho D. Nếu cả hai thất bại, không quy cho một phía. D khác 0 không tự động đồng nghĩa với tăng khả năng phân biệt ảnh nguồn. Kiểm tra trực tiếp ảnh nguồn vẫn là phép đo riêng.
