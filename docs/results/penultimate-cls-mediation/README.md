# Phản chiếu CLS ở block 11 truyền sang block cuối bằng đường nào?

Thay CLS trước MLP ở block 11 bằng cùng [phép phản chiếu giữ hai đầu ra](../layernorm-fiber/README.md). Dùng đầu đọc cuối của CLIP như phép đo giả định ở block 11. Tại đây CLS vẫn phải đi qua block 12, nên điều kiện giữ nguyên phép đo ở block 11 không đảm bảo đầu ra CLIP giữ nguyên. Khi đổi riêng CLS sau attention ở block 11, các patch của block này không đổi. Trong block 12, tách đường CLS và phần tự attention khỏi phần đóng góp của 49 patch. Đo từng đường bằng cách thay một phần trước MLP cuối, giữ phần kia ở giá trị gốc.

| Cùng phép đo cho cả sketch và photo | Ext-1 pilot | Ext-2 pilot |
|---|---:|---:|
| Chưa can thiệp | 75,792 | 75,365 |
| Phản chiếu ở block 12 | 76,252 | 76,053 |
| Phản chiếu ở block 11 | 76,158 | 75,270 |
| Block 11, cập nhật thêm vector patch ảnh–ảnh ở block 12 | 76,067 | 75,305 |
| Block 11, giữ MLP cũ và chỉ truyền dịch chuyển trực tiếp | 76,076 | 75,416 |
| Block 11, chỉ truyền thay đổi MLP | 75,915 | 74,920 |
| Tới block 12 chỉ thay CLS gồm tự attention | 76,272 | 75,172 |
| Tới block 12 chỉ thay thông điệp từ các patch | 75,686 | 75,217 |
| Block 11, xoay cùng góc sang hướng bị tráo | 75,879 | 74,832 |

Ở sketch, độ lệch chuẩn thay đổi logit 601 từ trung bình là 0,341 / 0,334 khi thay CLS ở block cuối, so với 0,121 / 0,117 khi thay phần patch. Ở photo, các số tương ứng là 0,492 / 0,494 và 0,209 / 0,204. Cosine giữa thông điệp patch của block 12 trước và sau can thiệp là 0,996 / 0,996 cho sketch và 0,987 / 0,988 cho photo. Đường CLS làm logit thay đổi nhiều hơn. Điều đó chưa đảm bảo thứ hạng tốt hơn. Không chọn block 11 để chấm TU.

Pilot lấy 32 sketch mỗi lớp, 800 / 672 truy vấn với đủ 17.100 / 12.552 dòng photo. Giữ nguyên cả các bản trùng. Hai Tesla T4, CLIP ViT-B/32 đóng băng, cùng B1, cùng mốc và seed 42. Chỉ dùng các phép can thiệp ghép đường truyền để chẩn đoán. Bản đo chính của mỗi phép phản chiếu sử dụng một block. [Hàm can thiệp](../../../tf_sbir/penultimate_cls_mediation.py) · [Mã chấm](../../../experiments/penultimate_cls_mediation/study.py) · [Ext-1](results/mediation-sketchy_1.json) · [Ext-2](results/mediation-sketchy_2.json)
