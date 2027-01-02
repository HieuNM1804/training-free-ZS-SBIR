# Nên buộc trùng từ khi lật hay khi tô?

[AP của từng từ](WORD_LOTTERY_RESULTS.md) không giải thích được lợi thế của điểm tổng. [Bỏ đúng tên](NAME_REMOVAL_RESULTS.md) còn giữ gần 90% mức tăng. [P690](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/research/image-text/image-text/P690/README.md) từng dùng hệ số Bhattacharyya cho hai sketch thật trên 83 lớp tham chiếu. Tại đây chỉ có một sketch, hai can thiệp với tính chất khác nhau. [Shanmugam và cộng sự](https://arxiv.org/abs/2011.11156) đã nghiên cứu cách gộp nhiều bản của cùng đầu vào khi suy luận. Không nhận công thức lấy trung bình hoặc hệ số trùng làm đóng góp.

## Một giả thuyết

Ký hiệu a, b, c, d là xác suất P376 lần lượt trên gốc, lật, tô, tô và lật. Từ vựng và hệ số 90 giữ nguyên. Đặt W(x,y)=Σᵢ pᵢ√(xᵢ yᵢ), V(x,y)=√((p·x)(p·y)). W/V là độ trùng Bhattacharyya giữa hai phân bố các từ đóng góp vào cùng một điểm cặp, luôn trong [0,1]. Nếu một ảnh nhận được cùng mức hỗ trợ nhưng nhờ hai tập từ khác nhau, V có thể cao còn W thấp.

Đề xuất duy nhất dùng √(W(a,b)W(c,d)). Lật ngang là phép giữ nguyên đối tượng nên buộc dùng cùng một từ cho từng cặp lật. Tô có thể làm CLIP gọi vật thể bằng từ khác, chỉ yêu cầu cùng ủng hộ một photo. Điểm không nhìn ảnh khác, không nhân hệ số từ kết quả cũ, không cần chọn tên. Toàn bộ lời giải thích dựa trên hướng tác động này cần kiểm định.

## Đối chứng và quyết định

Cùng bốn lượt, so với đảo vai (a,c)(b,d), ghép chéo (a,d)(b,c), trung bình nhân bốn điểm V₄, dùng chung từ cho cả bốn W₄, trung bình cộng bốn bản, cùng FP, P376 và gốc cộng tô. Bình phương điểm dương hoặc chuyển log là tương đương trong số học chính xác, không tối ưu thêm. Kiểm định trên mọi truy vấn, tách đóng góp do trùng từ và do đòi hỏi photo có chứng cứ ở mọi bản bằng chênh đề xuất so V₄ và V₄ so trung bình cộng. Đo riêng thay đổi hạng J, tổn thất do các cặp sai có bằng chứng dương ở hai tên và thông tin bị bỏ qua khi buộc trùng. Không dùng nhãn để tạo điểm. Không mở TU-Berlin.

Dừng nếu không vượt trung bình cộng và đảo vai trên cả hai split, không rõ tác dụng so V₄, hoặc chỉ tạo mức thay đổi vài phần mười. Ngay cả khi thất bại, dùng đối chứng W₄ và V₄ để ước lượng phần ảnh hưởng của việc cho dùng từ khác nhau. Không coi chênh nhỏ là tương đương lý thuyết. Chạy A100 qua training-free.ipynb. Giữ toàn bộ ảnh, đối chiếu KD-SBIR đầy đủ, đo mAP, P@K, trắng, hạng đầu, kiểm tra từ pixel khi thêm bỏ, đảo, lặp các photo, đổi sketch khác, sai số dưới 2×10⁻⁴. Seed 42 cho phá hòa và bootstrap lớp 10.000 lượt.
