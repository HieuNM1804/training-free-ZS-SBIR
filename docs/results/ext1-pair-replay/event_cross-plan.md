# Tại sao D dương ở đối chứng kẹp nhưng AP lớp lại giảm?

18/12/2026 · Ext‑1 phát triển · research/distinct-latent-events trên e04f01ef · T4. Chẩn đoán sau khi [MVP hai tên](distinct_pair.txt) đã bị loại. Không thay đổi điểm hoặc thêm tham số.

Với mỗi vị trí ảnh đúng ở thứ tự một tên, phân nhóm (i) điểm cao hơn mọi ảnh sai, (ii) nằm trong miền có đối chứng kẹp và (iii) thấp hơn mọi ảnh sai. Với nhóm (ii), tách theo dấu D trừ giá trị nội suy mà [phép kiểm](event_pair.txt) đã dùng. Chênh AP chính xác của ảnh đúng là hiệu precision ở vị trí của chính photo đó chia cho số ảnh đúng. Tổng theo nhóm cho đúng chênh AP. Đo thêm thay đổi số cặp đảo liên quan chính ảnh đó, theo tỷ lệ trên mọi cặp đúng sai. Nếu giảm AP chủ yếu do nhóm (i) vốn không có đối chứng kẹp thì mức mất ở đó phải vượt nửa chênh toàn tập qua CI95. Kiểm tra tương tự với (ii) và dấu âm của D. Tính cả tỷ trọng vị trí đúng mà hình thức hai tên làm tăng hoặc giảm số đảo hạng trong nhóm D dương.

Dùng thứ tự trực tiếp trên tích double giống phép đo điều kiện. So cả hai đầu với AP evaluator float32 đã lưu, không báo điểm double như hệ thống mới. Bootstrap 25 lớp 5.000 lần seed 42. Giữ đủ gallery. Đây là hậu kiểm, không dùng để cứu MVP.
