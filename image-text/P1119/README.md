# P1119 | Khi chọn lỗi độc lập với quyết định FP

Chọn lỗi chỉ bằng N49. So với CLIP gốc, FP giảm tỷ lệ ảnh sai thắng ảnh đúng ở các lớp còn lại 14,95 / 12,78 điểm phần trăm. Với lớp N49 gọi nhầm, thay đổi +5,78 / +3,96 có khoảng tin cậy chứa 0.

Hậu kiểm 150 / 143 sketch gọi sai tên trong các lớp ánh xạ được, P1111. Điểm thắng là 100 trừ AUC theo P1095, mỗi lớp đối thủ có trọng số như nhau, lấy trung bình hai nửa mẫu, bỏ chính nguồn trong phép so chẩn đoán. Bootstrap cụm lớp ghép cặp 10.000 lượt, seed 42. CI 95% cho thay đổi ở lớp nhầm [−3,02, 13,73] / [−5,04, 13,43]. Các lớp còn lại [−21,65, −7,92] / [−19,42, −7,22]. Chênh lệch giữa hai hiệu ứng +20,72 [14,85, 26,49] / +16,74 [11,14, 22,97]. Không đạt điều kiện kết luận FP làm tệ đi ở lớp bị nhầm. Cả hai nhánh có chung encoder. Không xác định quan hệ nhân quả, không đo mAP mới. Nhóm FP_right và source_right dùng riêng để hậu kiểm. Chạy audit.py từ P1095 và P1111.
