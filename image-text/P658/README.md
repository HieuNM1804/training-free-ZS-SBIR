# P658–660 · Kiểm tra tác dụng của cặp sketch tham chiếu

D dùng 83 lớp tách biệt, đánh giá luân phiên 41/42 lớp với các lớp còn lại làm tham chiếu. Mỗi lớp có 16 ảnh và 32 sketch. DD dùng cùng từ điển 32.875 từ. Gallery gồm tất cả 16 ảnh mỗi lớp đang chấm. Chỉ bỏ cặp cùng nguồn khỏi chẩn đoán ghép sát, giữ chúng trong AP. Khoảng 95% bootstrap theo lớp 10.000 lượt, seed 42.

[P658](results658.csv) xét cosine giữa hai vector đáp ứng với hiệu hai bản vẽ cùng nguồn. Khi ghép hai ảnh âm kẹp quanh mỗi ảnh đúng theo log DD với sai số 5%, chênh đạt +0,02445. Tráo nguồn trong lớp đạt +0,03006. Dùng từng bản riêng đạt +0,05776. Không có lợi thế của cặp đúng nguồn.

[P659](results659.csv) tách AᵀA với A là ma trận phân bố từ của các bản riêng. Phần ngoài đường chéo đóng góp 0,05479 trên 0,05776. [P660](results660.csv) dùng kỳ vọng của AᵀA khi tráo mỗi cột độc lập. Với chuẩn riêng của mỗi ma trận, lợi thế chỉ còn 0,00617 [−0,00534, 0,01861]. Ở ngưỡng 1% còn 0,00966 [−0,00315, 0,02321]. Chưa đủ để quy tín hiệu cho đồng xuất hiện. Đối chứng dùng kỳ vọng trước khi chuẩn hóa.

[mAP tham chiếu](map660.csv) đạt 48,995 so DD 63,058. Chênh −14,063 [−17,295, −10,892]. Loại. Không chấm Ext bằng phương pháp này. Tái lập với report658.py, report659.py, report660.py.
