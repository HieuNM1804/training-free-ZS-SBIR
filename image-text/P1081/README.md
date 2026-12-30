# P1081 | Hai từ gần hòa theo DD có được FP phân biệt đúng?

Hậu kiểm có nhãn, không dùng sketch khác để suy luận. 1.000 / 840 sketch của P1066, mỗi lớp 40 nguồn riêng. Trên mỗi sketch xét 240 cặp liền kề ở hạng 33–512 DD. Giữ khi cùng một từ hơn ít nhất 5 điểm AP trên cả hai nửa gallery của P302. Tính % đúng trong từng sketch rồi lấy trung bình. Bootstrap cụm lớp 10.000 lượt seed 42. Đây là tỷ lệ chọn từ hữu ích, không phải mAP.

Trên nhóm khó P1063 (136 / 92), FP của sketch chọn đúng 56,75 / 51,93%, sketch khác cùng lớp đạt 73,76 / 65,30%, khác lớp 49,95 / 49,15%. Sau khi loại thành phần song song DD ở từng sketch, lợi thế so với khác lớp chỉ còn 3,39 / 1,70 điểm, không vượt ngưỡng 3 ở cả hai. Không chuyển thành phương pháp.

Kiểm tra bổ sung sau khi xem kết quả. Khớp theo AP P376 trong ±2 điểm, nhóm khó còn 82 / 72. Chênh lệch chính sketch trừ cùng lớp là −1,98 [−5,04, 1,46] / −3,72 [−6,43, −1,29]. Xem matches.csv cho cả ±5 và ±10. Sketch gốc bị chọn trên điều kiện hai từ gần hòa, sketch tham chiếu không có điều kiện đó. Chưa thể kết luận lỗi do mất thông tin ở sketch.

Chạy audit.py, matched_report.py với dữ liệu các P lân cận và --v114 trỏ tới visual-2/V114/full1. collect.py, get_match.py dùng cache Kaggle P1066 và P1078 ở research.ipynb.
