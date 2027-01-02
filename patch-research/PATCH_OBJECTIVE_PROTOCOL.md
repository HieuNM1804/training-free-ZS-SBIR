# Chọn patch cần biết gì về lớp đúng?

Theo [đối thủ](SHARED_RIVAL_LIMIT_RESULTS.md) và [đối chứng góc](RIVAL_ANGLE_RESULTS.md), giữ đúng 50 lựa chọn và hai nửa. Trên A chọn bằng cosine trung bình với ảnh đúng, âm cosine trung bình với ảnh sai, chênh hai trung bình, AUC trước mọi ảnh sai hoặc AP. Đo trên B rồi đảo vai. Thêm đối chứng chỉ cần một ảnh đúng chọn ngẫu nhiên, loại ảnh nguồn. Hòa ưu tiên FP rồi ID nhỏ.

Dùng hướng tên lớp đúng trừ tâm từ điển để kiểm tra text có thay chênh hai tâm được không. Vắng tên giữ FP. Hậu kiểm có nhãn. Giữ hướng đơn khi tăng ≥5 so FP và kém chọn bằng AP ≤3 cả hai split. Nếu trượt, đo phần mất do chọn theo nhiều lớp sai.
