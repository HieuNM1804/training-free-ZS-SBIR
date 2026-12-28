# P559 · Tại sao điều kiện khớp hai từ làm mất ảnh đúng?

Hậu kiểm [P558](../P558/README.md) trên 1.000 / 840 sketch. Với một cặp DD, đặt uᵢ = qᵢpᵢ / (qᵀp). R = ∑ uᵢ² đo mức độ một từ chi phối bằng chứng chung. Giữ sketch, P558 thay đổi log điểm DD bằng ½ log(1−R) trừ ½ log(1−‖p‖²) và một hằng số theo sketch.

So hai ảnh DD cao nhất trong từng nhóm đúng và sai, R của ảnh đúng lớn hơn 15,06 / 11,31 điểm phần trăm. Đây là so sánh chưa kiểm soát điểm DD. Hiệu của tỷ lệ cặp từ gần nhau sau trừ cặp tráo là +7,28 [−0,44, 15,95] / +2,78 [−3,46, 10,38]. Không đủ bằng chứng để quy lỗi cho đồng nghĩa. Ghép từ ở P437 chỉ xấp xỉ lân cận ngôn ngữ.

Kiểm tra lại 96 lượt đổi đúng sai ở hạng 1 bằng chính ảnh thắng trước và sau. Phép kiểm ban đầu dùng hai cực đại DD nên nhận sai dấu ở 4 / 2 lượt. Đã sửa trong replay.py. Trong 67 ca đúng thành sai, chỉ riêng hệ số √(1−R) đủ đảo thứ tự 63 cặp. Chấm lại toàn gallery với hệ số này, 62/67 ca vẫn mất ảnh đúng và 27/29 ca sửa đúng vẫn được sửa. Chỉ số này xét ảnh đầu và chỉ các lượt đổi trạng thái trên mẫu, không giải thích toàn bộ mAP.

Tái lập sau P558 bằng run.py launch/check, repeat.py launch/check, report.py và flips.py. Xem [bảng](diagnosis.csv) và [đổi hạng](flips.csv).