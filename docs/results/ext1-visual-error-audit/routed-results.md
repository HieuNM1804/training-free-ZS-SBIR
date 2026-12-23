# Tính thêm attention của từng ảnh có cải thiện chuẩn hóa trọng số?

**Loại ứng viên thứ 14.** Biến thể theo ảnh đạt **70,193 mAP** trên Ext‑1. So với phép chuẩn hóa tĩnh 70,241, thay đổi riêng cho ảnh làm giảm 0,048 điểm [−0,087, −0,010]. Cả hai đều dưới ngưỡng 71,39. Không điều chỉnh số mũ hay ghép với kết quả của thử nghiệm 13.

## Câu hỏi và phần kế thừa

[Phân tích theo trục](coordinates.md) chỉ ra rằng những chiều có chuẩn cột đầu đọc lớn mang tỷ trọng cao hơn ở cặp sai khi tính theo chi phí AP. [Weight Normalization](https://arxiv.org/abs/1602.07868) tách hướng và độ dài vector trọng số khi huấn luyện. Trong phép thử này, giữ trọng số CLIP cố định. Đối chứng tĩnh dùng đúng hướng các cột của đầu đọc tuyến tính sau value với độ dài bằng 1. Không tái lập quá trình huấn luyện gốc. [SITH](https://arxiv.org/abs/2603.24653) là tiền lệ phân tích ma trận của head. Câu hỏi riêng ở đây là có cần xét độ tập trung theo patch của từng head trong độ dài đường truyền đến 512 chiều hay không.

[Phép thử đã khóa](routed-norm-protocol.md) chỉ thay hệ số độ dài bằng chuẩn của cột trên toàn bộ 12 × 49 × 64 tọa độ value trong một ảnh. Bản tĩnh và bản theo ảnh chỉ khác ở phép tính này. Nếu mọi head có cùng độ tập trung thì hai biểu diễn trùng nhau sau chuẩn hóa. Suy luận xử lý từng ảnh độc lập và giữ một vector 512 chiều cho mỗi ảnh. Không cần thêm một lượt ViT, ảnh khác, tên lớp hoặc học tham số.

## Kiểm tra trên 14.179 truy vấn và toàn bộ 17.100 photo

| Cấu hình | mAP | P@100 | Tìm đúng nguồn trong top 10 (%) | Δ mAP so với fixed [95%] |
|---|---:|---:|---:|---:|
| Fixed-prefix zero-data | 69,159 | 76,854 | 3,759 | 0 |
| Chuẩn cột tĩnh | 70,241 | 77,426 | 3,653 | +1,082 [+0,759, +1,411] |
| **Chuẩn theo attention ở cả hai miền** | **70,193** | **77,400** | **3,646** | **+1,034 [+0,733, +1,348]** |
| Chỉ đổi sketch | 69,857 | 77,251 | 3,562 | +0,698 [+0,473, +0,926] |
| Chỉ đổi photo | 69,850 | 77,163 | 3,837 | +0,691 [+0,507, +0,886] |

So với mốc lịch sử 69,389 có dùng ảnh seen, ứng viên tăng +0,804 [−2,188, +3,993]. So với B1 đã sửa 68,803, ứng viên tăng +1,390 [−2,850, +6,428]. Các chênh lệch là điểm tuyệt đối, bootstrap ghép theo 25 lớp với 5.000 lần lấy mẫu, seed 42. Khoảng mô tả trên tập phát triển, không điều chỉnh cho toàn bộ số phương pháp từng thử. Giữ nguyên tất cả photo trùng.

## Vì sao thay đổi theo ảnh đem lại ít khác biệt?

Nếu chuẩn động trên chuẩn tĩnh là cùng một hằng số với mọi chiều trong ảnh, phép chuẩn hóa cuối loại hằng số đó. Đo hệ số biến thiên của tỷ lệ này trong từng ảnh rồi lấy trung bình, kết quả chỉ **1,49% ở sketch** và **1,82% ở photo**. Cosine trung bình giữa hai biểu diễn là **0,999865** và **0,999717**. Vì vậy phần riêng do attention trong phép đo độ dài này thay đổi hướng rất ít. Đối chứng tĩnh đã tạo ra toàn bộ lợi ích quan sát được.

Đã kiểm tra chuẩn cột theo triển khai trực tiếp, trường hợp chia sẻ attention giữa các head, bất biến khi nhân các cột với các số dương, và xử lý một ảnh riêng so với trong lô. Hai tiến trình trên hai T4 thu được mảng chỉ số đặc trưng trùng hoàn toàn. Cấu hình fixed khớp từng truy vấn về AP, P@100, số ảnh đứng trước hoặc đồng hạng với ảnh nguồn.

Điều có thể giữ lại là bằng chứng về các trục ở phép chiếu sau value. Chưa chứng minh được cơ chế riêng cho khác biệt sketch–photo bằng chuẩn hóa động này. Không dùng một cấu hình khác thay cho ứng viên đã loại.

[Điểm](routed.csv) · [Đối chiếu](routed-contrasts.csv) · [Độ lệch đặc trưng](routed-features.csv) · [Mã GPU](../../../experiments/ext1_visual_error_audit/mvp/routed.py) · [Tái lập](reproduce-direction.md)
