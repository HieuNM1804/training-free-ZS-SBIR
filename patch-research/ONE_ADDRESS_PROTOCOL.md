# Một sketch có thể gửi đúng một địa chỉ để truy hồi không?

[Chọn tập từ cố định](WORD_WITNESS_RESULTS.md) đã không vượt đối chứng phổ biến. [Bỏ từ](OMITTED_WORDS_RESULTS.md) cho thấy từ chưa từng đứng đầu có thể quan trọng khi chính sketch cần. Thử giới hạn kiểu khác. Lập 256 bảng thứ hạng, mỗi bảng cho đúng một từ. Mỗi sketch chỉ được trả về một ID 8 bit. Danh sách 256 từ là các từ có trung bình QG cao nhất, đối chứng mạnh đã có. Không cần xếp lại photo sau khi chọn, không dùng thêm sketch. Thiết lập này kiểm tra tính dư thừa của thứ hạng. Một ID không giới hạn chi phí mã hóa, dung lượng bảng dùng chung hoặc số ảnh trả về.

## Quy tắc

Đặt M là bảng QG cắt còn 256 từ mà không chuẩn hóa lại, q là điểm sketch trên các từ này. s=Mq. Ta muốn chọn một cột m có thể bảo toàn các chênh lệch s_i−s_j với một hệ số dương chung. Tối thiểu hóa tổng bình phương sai lệch trên mọi cặp tương đương tối đa hóa tương quan giữa s và m. Đặt H là phép trừ trung bình trên photo, C=MᵀHM. Chọn

$$a=\arg\max_j \frac{(Cq)_j}{\sqrt{C_{jj}}}.$$

Nếu s có phương sai dương, tồn tại cột có tử số dương vì q không âm và qᵀCq>0. Bỏ cột bất biến. Không dùng nhãn hay giả định xác suất lớp. Không cần tạo s lúc suy luận. Đối chứng loại các số hạng tương quan chéo, bỏ trừ trung bình, lấy từ mạnh nhất của sketch hoặc từ đóng góp nhiều nhất cho tổng điểm gallery. So với QG đầy đủ và 256 chiều, P376 và FP. Một chẩn đoán cho phép sketch đầy đủ 32.875 từ dự đoán ID qua C chéo, tốn thêm bộ nhớ. Đánh giá trần một địa chỉ với nhãn sau khi đã khóa mọi dự đoán. Kiểm tra cả hai thứ tự phá hòa. So sánh công bằng từng phương pháp trong cùng giới hạn một địa chỉ.

Phép chiếu là công cụ thông dụng. [Nhánh chọn thứ hạng theo AP kỳ vọng](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/32ef00d6/docs/LATENT_INTENT_RANKING.md) dùng giả thuyết về nhóm liên quan, cho phép thêm cả thứ hạng đã có. Ở đây mục tiêu giữ hiệu điểm với một địa chỉ cố định, cùng 256 bảng xếp hạng cho mọi sketch, chưa có bằng chứng về tính mới. Dùng cùng split, đối chiếu bootstrap lớp và quy ước xếp như [trước](LEXICAL_TRANSFER_RESULTS.md). Chỉ phát triển nếu tách được lợi ích so với đường chéo, từ mạnh nhất và đóng góp tổng, và đạt +5 so với FP. Không dùng TU-Berlin.
