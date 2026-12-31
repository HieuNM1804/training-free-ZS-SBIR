# P1124 | Phân biệt ảnh nguồn trên Sketchy

FP đưa đúng ID ảnh nguồn lên hạng đầu 67/14.179 và 67/12.694 lượt. Chênh R@1 giữa FP và NP có khoảng tin cậy chứa 0 ở cả hai tập.

Hậu kiểm thứ hạng đã lưu trong [V067](https://github.com/HieuNM1804/training-free-ZS-SBIR-visual2-evidence/tree/main/ket-qua/visual-2/V067/full2). Chạy python audit.py với đường dẫn thư mục full2. Dùng ID nguồn chỉ sau khi xếp hạng, giữ toàn bộ ảnh trùng và thứ tự hòa gốc. R@K tính trên từng sketch bằng phần trăm nguồn nằm trong K ảnh đầu. Đây là chẩn đoán trên hai gallery Sketchy phát triển, không thay giao thức mAP và chưa đo FS-COCO. Hiệu ghép theo lớp bootstrap 10.000 lượt seed 42. Thay đổi R@K có thể đến từ đẩy ảnh khác lớp xuống. Không xác định tác dụng riêng trên ảnh cùng lớp.
