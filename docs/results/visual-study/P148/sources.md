# P148 · Đối chiếu cơ chế

[Chew và cộng sự, §5.2](https://arxiv.org/html/2604.05971v1#S5.SS2) bỏ xác suất tự chú ý CLS và chia lại trên patch. AR dùng xác suất của 50 token theo từng head ở lớp 12, tương đương toán học với AR49 chỉ softmax trên patch. Tỷ lệ của hai patch trong từng head giữ nguyên. Đổi tương quan giữa các head và đường residual vẫn có thể đổi vị trí chi phối. Phép tách 2×2 cho biết tác động trên đầu ra thực, không định vị được vật thể. Không dùng visual prompting. Đây là áp dụng tiền lệ, độ mới thuật toán thấp.

[Lan và cộng sự, §3.3](https://arxiv.org/html/2407.12442v1#S3.SS3) và [mã nguồn, custom_attn](https://github.com/mc-lan/ClearCLIP/blob/ad68a404d55d48d27330b93554eb64a234ff717f/open_clip/transformer.py#L589) thay QK bằng QQ, bỏ residual và MLP khối cuối. Giữ toàn bộ 50 cột khi tính softmax cho từng query patch. Bước giảm thành một vector ảnh bằng trung bình 49 vector đơn vị sau LN và projection là thích nghi cho SBIR. Không nhận kết quả này là số của tác giả. Identity trả thẳng các value patch qua cùng phép chiếu. QK chỉ đổi routing. Không dùng chữ, cửa sổ trượt hoặc nhiều tỷ lệ.

Trong cả hai trường hợp, đầu đọc phụ chỉ phục vụ đối chứng. Không cộng điểm hay chọn đường theo truy vấn. Đối chứng lịch sử Psham dùng phép tráo cố định. Tất cả dùng cùng CLIP ViT-B/32 và ảnh nguyên bản. Số đo trên Ext‑1 đã dùng trong phát triển.

## Giới hạn nhận dạng, ghi trước chấm lúc 2026-12-25T13:19:06.411675

Tại mỗi head, viết gốc (1−a)M+aS và AR là M. Với một vector hằng c, thay tất cả value bằng V+c và bias sau chiếu bằng bₒ−Wₒc. Đây là cùng một encoder cho mọi đầu vào. Hai đường chuẩn hóa và toàn bộ tỷ lệ giữa các patch giữ nguyên. Drop thay đổi thêm −aWₒc, Boost thêm +aWₒc, kể cả khi phép attention cũ không đổi. Hai đóng góp Shapley cộng đúng nhưng việc chia riêng giữa chúng phụ thuộc quy ước gốc của value. H1 chỉ kiểm định với bias đúng checkpoint. Ngay cả khi qua H1, không được kết luận khuếch đại patch là cơ chế vật lý duy nhất. Tương tác giữa hai miền ở AR, so sánh AR với Average và Cycle cùng các phép QQ so QK vẫn không phụ thuộc phép đổi này. Xem gauge.py và gauge.json.
