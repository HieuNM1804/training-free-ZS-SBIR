# P1120 | Ghép độ khó trong cùng sketch

Khi ghép đối thủ có tỷ lệ lỗi CLIP gốc gần bằng nhau, FP giảm lỗi ở lớp đối chứng 19,23 / 22,30 điểm phần trăm. Lớp N49 chọn sai có mức thay đổi cao hơn đối chứng 26,20 / 30,07 điểm.

Trong 150 / 143 ca sai tên N49, ghép được 110 / 98 ca. Chọn lớp sai khác có tên ánh xạ được và tỷ lệ thắng ảnh đúng theo CLIP gốc cách tối đa 5 điểm. Trên lớp N49 chọn nhầm, thay đổi +6,98 [−3,15, 16,50] / +7,77 [−3,01, 17,23]. Chênh lệch so đối chứng có CI [18,80, 33,83] / [23,91, 36,53]. Chọn đối chứng bằng nửa ảnh, đo nửa kia, đổi vai và gộp theo sketch còn +25,69 / +25,83. Khi tách nửa, lỗi gốc lệch 1,92 / 5,65 điểm trên phần đo. Chưa thể kết luận FP gây hại tuyệt đối.

Đơn vị là điểm phần trăm lỗi cặp trên ảnh nguồn khác. Không suy ra mAP. Bootstrap cụm lớp 10.000 lần seed 42. Chạy audit.py từ P1095, P1111, P1119. Dùng nhãn và nguồn chỉ để hậu kiểm.
