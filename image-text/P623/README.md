# P623–625 · Hai bản vẽ cùng ảnh còn lặp lại lỗi khi khớp biên photo hay không?

Chẩn đoán hậu kiểm FP trên 83 lớp tham chiếu tách khỏi hai split. Chấm toàn bộ 1.328 photo cho từng bản vẽ. Liên kết nguồn chỉ dùng để phân tích sau chấm. Mỗi đảo nghiêm ngặt với ảnh đúng khác nguồn có trọng số 1/(16r), r là hạng ảnh đúng.

[P623](results623.csv) giữ cùng cặp đảo, so bản thứ hai với trung bình các bản vẽ từ từng nguồn khác cùng lớp, loại nguồn ảnh đích trong đối chứng. Khi cả hai photo nguồn đều xếp đúng với biên lệch ≤0,0025, tỷ lệ sửa là 64,29% và 69,91%. Chênh −5,62 điểm phần trăm [−6,99, −4,31] trên 16,48% trọng số ban đầu. Đây là tập con chọn lọc. Ngưỡng 0,01 giữ 46,55% trọng số, chênh −5,97. Cách lấy một bản cùng vị trí tái lập P608 trong 4e−16. Dùng `test623v.py` thay `report623.py` vì báo cáo đầu tiên kỳ vọng sai rằng lấy trung bình hai bản sẽ cho đúng kết quả một bản.

[P624](results624.csv) và [P625](results625.csv) chiếu bỏ hai trục photo rồi đo tích chéo giữa hai bản vẽ trên không gian patch của photo nguồn và đối chứng cùng lớp. Chênh sau chuẩn hóa gộp +0,00472 [0,00033, 0,00904]. Khi lấy trung bình từng lớp, +0,00446 [−0,000004, 0,00887]. Không qua tiêu chí. Chưa tách được tác động của tư thế và nét vẽ. Chạy `report624.py` và `report625.py` trên hai tệp NPZ. Mọi CI ở đây theo cụm lớp 10.000 lần, seed 42.
