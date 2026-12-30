# S001 · Kiểm tra vai trò của nhóm nét khi truy hồi ảnh

Kế hoạch thăm dò trước khi đo. Không dùng nhãn, ảnh nguồn, text hay quan hệ giữa các ảnh gallery để tính điểm. Giữ nguyên CLIP ViT-B/32 và FP. Mọi ảnh gallery được mã hóa độc lập bằng FP.

Giả thuyết là xóa một nhóm nét liền nhau làm giảm điểm của ảnh phù hợp nhiều hơn xóa lượng mực tương đương ở các vị trí phân tán. Nếu hiệu ứng cũng xuất hiện trên ảnh sai, nó ít có giá trị để xếp hạng.

## Thử nghiệm đầu

- Dùng 12 sketch mỗi lớp ở mỗi split Sketchy, lấy ngẫu nhiên seed 42 theo danh sách đã sắp xếp. Chấm toàn bộ gallery. Lấy mẫu và gán nhãn ở evaluator. Không mở TU.
- Ảnh gốc và 8 cặp can thiệp mỗi sketch. Mỗi lần xóa 1/8 tổng độ tối của ảnh xám. Một phía ưu tiên điểm mực kề nhau từ một neo trên nét, phía kia lấy điểm mực phân tán. Đối chứng bổ sung bằng vùng xóa cục bộ có cùng lượng mực để kiểm tra nhiễu do đứt nét. Nét suy từ ảnh raster có thể khác nét bút thật.
- Với từng ảnh, tính chênh điểm cosine giữa xóa phân tán và xóa liền. Kiểm tra chênh lệch giữa ảnh cùng lớp khác nguồn và ảnh khác lớp có điểm FP ban đầu gần nhau. So sánh thêm với việc hoán đổi vai trò của hai can thiệp trong từng cặp. Đây là chẩn đoán, không phải kết quả mAP của phương pháp mới.
- Đánh giá khả năng sửa các cặp FP xếp sai, đồng thời đếm các cặp vốn đúng bị đảo sai. Kiểm tra riêng những lỗi chung nếu khớp được ID với V114. Tách chi phí mã hóa và xếp hạng.
- So với FP gốc, trung bình các điểm trên cùng 17 lượt mã hóa và đối chứng xóa ngẫu nhiên cùng ngân sách. Báo mAP@all Ext-1, mAP@200 Ext-2 và khoảng 95% bootstrap ghép theo lớp 10.000 lượt. Nếu không có bằng chứng nhất quán, chuyển sang kiểm tra mức trừu tượng. Mục tiêu +5 điểm áp dụng cho phương pháp hoàn chỉnh trên toàn tập, không áp cho phép chẩn đoán.
