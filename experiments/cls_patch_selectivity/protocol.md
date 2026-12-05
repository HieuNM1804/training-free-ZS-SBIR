# Thí nghiệm về attention từ CLS tới patch ở block 12

Baseline 2 mã hóa một ảnh RGB 224 × 224 bằng nhánh ảnh của OpenAI CLIP ViT-B/32. Điểm truy hồi là cosine giữa hai vector đơn vị 512 chiều. Các cấu hình dưới đây giữ cùng ảnh đầu vào, checkpoint và evaluator. Seed là 42.

## Giả thuyết và phép can thiệp

Một sketch và một photo có thể cùng thể hiện một vật trong khi nền, tỷ lệ vật và độ phủ nét khác nhau. Giả thuyết chính là phần CLS nhận được nhờ ưu tiên vị trí patch ở lần đọc cuối mang tín hiệu phân biệt lớp xuyên miền. Đây là dự đoán về điểm truy hồi. Mô hình có thể đã mang thông tin về vật trong CLS và cả các patch trước lần đọc này.

Với mỗi head, gọi a₀ là attention từ CLS về chính nó, aᵢ là trọng số cho patch i và vᵢ là value hiện có ở block 12. Tính u bằng đường truyền gốc. Để tính b, giữ a₀v₀ và tổng attention m = Σᵢaᵢ, rồi phân phối m đều cho 49 patch. Chạy tiếp output projection, residual, MLP, LayerNorm và visual projection gốc cho cả hai phép đọc. Trước output projection của attention, chênh lệch chính xác là Σᵢ(aᵢ − m/49)vᵢ. Ở đầu ra 512 chiều, chuẩn hóa u và b. Ứng viên chính là phần của u vuông góc với b, được chuẩn hóa lần nữa. Khi thành phần đó nhỏ hơn độ chính xác FP16, dùng u. Cả hai miền áp dụng cùng công thức. Can thiệp chỉ tốn thêm các phép đọc CLS ở block cuối.

## Đối chứng và quyết định trước khi xem điểm

- **Native** dùng cosine gốc. **Selective** dùng ứng viên chính cho cả hai miền. **Uniform** chỉ dùng b. **Patch delivery** thay tổng các patch value bằng 0 khi tạo b, giữ nguyên a₀v₀, rồi chiếu bỏ hướng b như ở Selective. So sánh này tách ảnh hưởng của việc ưu tiên vị trí khỏi ảnh hưởng của toàn bộ thông tin patch truyền vào CLS lần cuối.
- **Matched permutation** giữ gần như nguyên phân bố attention bằng cách hoán vị cố định 49 trọng số patch trong mỗi head, giữ nguyên trọng số CLS. Đối chứng đổi hướng u trên đường tròn lớn về phía loại bỏ thành phần theo phép đọc hoán vị. Góc đổi bằng góc của Selective trên chính ảnh đó. Cùng một hoán vị không điểm cố định áp dụng cho mọi ảnh.
- Can thiệp riêng phía sketch và riêng phía photo để đo hai đóng góp. Đo cosine tới hướng tham chiếu, lượng attention vào patch, entropy trên 49 patch sau khi chuẩn hóa và biên cosine cùng lớp trên gallery. Giữ lại cặp photo đúng và sai có điểm Native cao nhất của từng sketch để đo số cặp bị đảo đúng hoặc đảo sai.
- Dùng đúng tập phát triển Sketchy gồm 32 lớp seen đã lưu ở giao thức strict-seen-development-v2. Lấy 64 sketch và 128 photo mỗi lớp theo thứ tự SHA-256 của tên tệp. Các lớp này tách khỏi danh sách unseen của ba benchmark trong giao thức cũ. Nhãn chỉ vào khâu lập split và khâu chấm điểm. Ảnh được mã hóa độc lập trước khi ghép cặp.
- Chọn một trong bốn cách đọc có diễn giải xác định trước là Native, Selective, Uniform và Patch delivery theo mAP@all trên tập seen cân bằng. Khi hòa giữ Native nếu có, tiếp theo ưu tiên Selective. Khóa lựa chọn và hash mã trước khi đo bất kỳ metric unseen nào. Các phép so sánh còn lại là đối chứng. Nếu ứng viên chính thua đối chứng Patch delivery, bằng chứng sẽ nghiêng về thông tin được truyền từ patch nói chung.
- Hai split Sketchy dùng toàn bộ tập theo KD-SBIR, Ext-1 dùng mAP@all và P@100, Ext-2 dùng mAP@200 và P@200. TU-Berlin dùng đủ 30 lớp với mAP@all và P@100. Tính khoảng bootstrap ghép cặp 95% theo lớp với 5.000 lần lấy mẫu, giữ trọng số mỗi sketch theo evaluator. Hai split Sketchy có ảnh dùng chung. Các benchmark đã từng được khảo sát trong dự án. Tính độc lập của phép kiểm tra này áp dụng đối với lựa chọn trên seen cho thí nghiệm hiện tại.
