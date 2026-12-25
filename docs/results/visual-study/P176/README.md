# P176 · Tích trước softmax chỉ giải thích một phần bất đối xứng ở photo

Trên 14.179 sketch và 17.100 photo Ext‑1, thay đổi hướng và độ dài logit cùng nhau ở phía photo tạo tương tác mạnh hơn ở sketch 2,002 điểm [1,449, 2,597]. Đây là hiệu giữa hai tương tác mAP, không phải mức tăng so với FP. Với thứ tự đối chứng đã chốt, chỉ 0,595 [0,297, 0,918] đến từ việc đưa lại tích ở logit, 0,111 [−0,063, 0,289] từ phi tuyến softmax, còn 1,296 [0,896, 1,743] sau phép cộng vector. Phần cuối gồm chuẩn hóa và phi tuyến của xếp hạng. H1, H4 đạt. Bác H2, H3 chưa đạt. Chênh số ảnh đúng trong top 200 là 0,553 [−0,188, 1,457] mỗi truy vấn. CI95 ghép 25 lớp, 10.000 lần seed 42.

|Phía|mAP khi giữ tích|Bỏ tích|Cộng trước chuẩn hóa|Cặp sửa / hỏng khi đưa lại tích|Ảnh đúng vào / ra 200|
|---|---:|---:|---:|---:|---:|
|Sketch|66,870|66,682|66,589|397222058 / 276060697|64861 / 64911|
|Photo|66,661|65,878|65,674|918965511 / 546293233|164694 / 156908|

Trong số ảnh rời top 200, 4 ở sketch và 18 ở photo tụt sau 1.000. CLIP 30,161, NP 63,739, FP 69,159. Không chọn phương pháp từ các hàng này. Thử trên Kaggle T4 x2. Xác minh 142 đoạn và chín cấu hình khớp P175 từng ID. 28 trên 234 kiểm tra khác bit, sáu lượt có đổi vị trí trong top 512 khi đảo gallery. Top 100 và 200 giữ nguyên. Sai số AP theo dải hạng tối đa 2,22e−16. Kiểm tra tuyệt đối chưa đạt. Sửa ghi kiểu Boolean sau chấm và chạy lại finish.py, check.py. Giữ toàn bộ bản trùng và thứ tự KD. Chưa đo chuyển giao.

[Khóa](plan.md) · [Nguồn](sources.md) · [Số liệu](decision.json) · [Từng đối chứng](paired.json) · [Kiểm chứng](validation.json)
