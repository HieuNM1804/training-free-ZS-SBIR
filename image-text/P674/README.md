# P674–676 · Hướng nào mang thông tin ở các vùng ảnh?

Chỉ chẩn đoán trên 83 lớp tham chiếu. 2.656 sketch, 1.328 photo. Giữ nguyên gallery, dùng nhãn và ảnh nguồn sau tính điểm. Hậu kiểm chính xét photo khác nguồn cùng lớp. Độ lệch AP tuyệt đối trung bình so với P600 dưới 0,000044 cho DD và 0,00000024 cho FP ở từng nửa. Khác số học và thứ tự hòa điểm, không khẳng định trùng bit. DD ở đây là 55,134 mAP trên đủ 83 lớp, P660 chấm từng nửa với gallery nhỏ hơn.

Với C là 49 đóng góp FP, g là vector đơn vị của tổng, lấy R = C(I − ggᵀ) rồi chuẩn hóa Frobenius. Đo độ tập trung có dấu của Rz bằng tổng lập phương sau chuẩn hóa L2. Không phải moment của ảnh đầu vào. Bootstrap cụm lớp, seed 42, 10.000 lần.

[P674](results674.csv) dùng hướng z từ trung bình vector từ phía photo đến phía sketch theo trọng số DD, đo dấu âm. Ghép 14.688 cặp với hai ảnh sai kẹp theo điểm DD trong 5%. Năng lượng chênh +0,00129 [−0,00003, 0,00271]. Độ tập trung âm giảm 0,06973 [0,03586, 0,10309], trái dự đoán. Loại [giả thuyết ban đầu](plan.md).

[P675](results675.csv) dùng trực tiếp z là FP sketch, đổi sang dấu dương. Nội suy tam giác ảnh sai theo log DD và cosine FP, 11.235/39.840 cặp. Tăng 0,05749 [0,02699, 0,08736], chỉ 55/83 lớp, chênh với đảo vai +0,02516 [−0,01771, 0,06722]. Không đạt [tiêu chí](p675.md). Cả năng lượng dương và âm bậc ba đều tăng.

[P676](results676.csv) dùng cùng tam giác. Khi hai sketch từ hai nguồn khác nhau cùng lớp, chênh lệch độ đồng thuận giữa các patch của photo đúng và ảnh sai sau trừ đối chứng đẳng hướng là −0,00746 [−0,03404, 0,01841]. Loại [giả thuyết](p676.md). Không suy ra hai người vẽ thực sự chọn vùng nào. Tệp p674–676.py dùng cache abd614a và abd630. Chạy report674.py, report675.py và report676.py sau khi nhận các tệp NPZ.

[P677](results677.csv) so sánh diện tích bình phương của hai hướng đáp ứng đã chuẩn hóa. Chênh sau trừ đối chứng đẳng hướng âm −0,04590 [−0,06906, −0,02476] trên 11.235 cặp, ngược dự đoán. Diện tích thô tăng ở 80/83 lớp, không chứng minh có nhiều hướng độc lập hơn vì độ lớn cũng tăng.

[P678](results678.csv) giữ nguyên photo và sketch đầu, thay sketch thứ hai bằng các bản vẽ từ 8 lớp khác. Lợi thế cosine bình phương giảm từ 0,03500 về 0,01925 [0,00097, 0,03782]. Chỉ 52/83 lớp đúng chiều. Ở nửa dung sai, CI chứa 0. Loại theo [tiêu chí](p678.md). Chỉ riêng nhánh cosine âm có CI dương cho hiệu ứng bình phương ở dung sai chính, đây là phân tích thăm dò. Không dùng để chọn điểm số.
