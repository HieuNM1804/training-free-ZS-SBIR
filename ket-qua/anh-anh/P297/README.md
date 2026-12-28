## P297 · sketch-head-confirmation

Loại chọn patch chéo giữa head. Mẫu 40 sketch mỗi lớp, toàn gallery. DD 76,42 / 74,51. Chọn chéo 67,75 / 61,03. Tự chọn tăng ròng 41 / 47 lượt vào top 32 nhưng giảm 0,75 / 4,48 mAP. Xem scores.csv và tail.csv.

# P297 · Bằng chứng giữa các head cho từng từ

Mỗi sketch độc lập. Với e_hiw là độ thay đổi đóng góp của head h tại patch i cho từ w so với thông điệp trung bình DD, giữ cập nhật MLP, mẫu số LN và chuẩn của phép chiếu tại DD. Phân bố vị trí của h là softmax_i của logit DD gốc cộng 90 lần tổng e_giw trên 11 head khác. Cộng kỳ vọng của các thay đổi này vào logit DD trước softmax duy nhất. Không thêm ngưỡng hay k vào suy luận. Photo DD bất biến. Tính đồng thời mọi từ, không ghép điểm ảnh.

Khóa thử nghiệm trước chấm. So tự chọn, 12 head, lệch một vị trí ở selector và đảo dấu. H1 phải tăng >=1,5 mAP với CI cụm lớp dương ở cả hai split, khôi phục nhiều hơn làm mất top 32 và có ca phục hồi từ ngoài 512, vượt tự chọn và đối chứng lệch vị trí. Mẫu 40 sketch/lớp seed 42 với toàn gallery. Dùng thứ hạng tên chuẩn sau chấm. Đối chiếu P250, P267, P295. Chưa khẳng định novelty.

