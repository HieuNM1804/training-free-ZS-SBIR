# P314 · Từ có bằng chứng thị giác riêng có đáng bảo vệ?

Với 32 từ DD, chiếu mỗi vector t_i lên bao affine của 31 từ kia. Gọi phần dư r_i. Bằng chứng riêng là 90 x·r_i/||r_i||, x là sketch DD. Có thể tính từ đúng một posterior DD bằng P = H(HᵀTTᵀH)⁻¹Hᵀ với H là cơ sở trực chuẩn trực giao vector toàn 1. Điểm bằng (P log q)_i / sqrt(P_ii). Là phép hình học đơn ảnh, không học tham số, không thêm từ. So với dự đoán ngữ cảnh P240 và P283 ở đây chỉ kiểm tra phần dư riêng của từ trong 32 ứng viên. Không nhận tính mới của phép chiếu.

Trước khi đo. Trên hai split đầy đủ, ghép các từ trong cùng khối 8 hạng và cùng sketch. Đánh giá tỉ lệ từ dẫn về lớp đúng thắng từ khác theo nhãn AP từng nửa P302. Đối chứng log q DD và chỉ trừ trung bình các từ khác. Phải vượt DD có cận dưới dương, cả nhóm ngoài 32, và hơn 50% ở nhóm >512 với CI dương cả hai split. Nếu trượt thì loại trước khi can thiệp truy hồi. Bootstrap theo lớp 10.000 lượt seed 42. Không sửa mAP hoặc dùng nhãn khi tính tín hiệu.
