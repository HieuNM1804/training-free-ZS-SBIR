# Phép thử giới hạn khi giữ nguyên thứ tự từ ở sketch

Giữ nguyên vector photo đã chuẩn hóa. Xếp từ theo thứ tự sketch và gộp các vị trí bằng điểm thành khối chỉ để tính tổng. Với hai photo p đúng và n sai, gọi Cⱼ là tổng pᵢ−nᵢ ở j khối đầu. Mọi trọng số sketch w₁ ≥ … ≥ wₖ ≥ 0 không đồng thời bằng 0 có thể chia cho w₁ mà không đổi dấu biên. Với w₁=1, wₖ₊₁=0, biên là tổng của (wⱼ−wⱼ₊₁) Cⱼ. Đây là tổ hợp lồi. Giá trị lớn nhất bằng max Cⱼ và đạt được bằng một trọng số bậc thang. Chuẩn L2 không làm đổi dấu. Nếu max Cⱼ < 0 thì photo sai đứng trước với mọi lựa chọn như vậy. Không coi hòa là lỗi bắt buộc. Trường hợp dương chỉ chứng tỏ một cặp có thể sửa riêng.

Đặt dᵢ là số photo sai phân biệt chắc chắn đứng trước photo đúng i, kể cả mỗi bản trùng có ID riêng. Sắp d tăng dần. Ở vị trí của photo đúng thứ j, số photo sai đứng trước phải ít nhất bằng giá trị lớn nhất của d trong j photo đúng đã gặp, nên không nhỏ hơn d₍ⱼ₎. Do đó AP@all không vượt trung bình j/(j+d₍ⱼ₎). Nếu chỉ tính một số cặp, chỉ dùng số đếm chứng nhận được. Không nhân trọng số lấy mẫu để tuyên bố cận chắc chắn. Áp dụng cho cosine toán học. KD có làm tròn và phá hòa, phải báo riêng.

Đã kiểm tra bằng quy hoạch tuyến tính trên 1.000 bộ vector tổng hợp và liệt kê 19.530 dãy số đếm. Chưa đo trên ảnh thật. Không dùng w tối ưu khi truy hồi.
