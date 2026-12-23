# Chỉ giữ phần tương ứng giữa attention và value có đủ không?

**Loại ứng viên thứ 15.** Điểm 66,510 mAP, giảm 2,649 điểm [−4,126, −1,030] so với fixed-prefix zero-data. Tương quan chuẩn hóa thông thường và đối chứng bỏ tương quan giữa các head đều có điểm cao hơn ứng viên đôi chút. Hai chênh lệch nhỏ này chưa rõ qua bootstrap theo lớp. Không dùng biến thể khác để thay vai trò sau khi chấm.

## Câu hỏi kiểm chứng

[Độ dễ gây nhầm phụ thuộc lớp truy vấn](photo-response.md). Vì vậy một quy tắc áp dụng chung cho độ tin cậy của cả photo có giới hạn. Phép thử này mã hóa bằng chứng về từng tọa độ khớp. Nếu các vị trí patch có thể thay thế lẫn nhau, việc head chọn vùng sẽ mang ít thông tin. Câu hỏi là mức đồng biến tại đúng vị trí vượt mức ghép ngẫu nhiên có đủ giữ thông tin nhận dạng không.

Cách đọc theo kênh liên hệ với [XCiT, NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/hash/a655fbe4b8d7439994aa37ddad80de56-Abstract.html) và [MCNCC](https://arxiv.org/abs/1804.02367). Phần điều chỉnh là so attention với value đã chiếu trong cùng một ảnh và dùng phương sai chính xác khi giữ tương quan theo vị trí giữa các head. Không tái lập quá trình huấn luyện XCiT hay nhận phép tương quan làm đóng góp mới. [Kế hoạch và phép suy ra công thức](correspondence-protocol.md) xác định ứng viên và bốn đối chứng trước khi chạy.

Trong một ảnh, lấy attention và thông điệp của mỗi head trừ trung bình theo vị trí. Từng chiều của vector mới là tổng tích giữa hai bảng này chia cho độ lệch chuẩn tính theo giả thuyết ghép vị trí ngẫu nhiên. Cả 12 head cùng dùng một hoán vị lý thuyết. Công thức đóng không thay đổi thứ tự đầu vào khi chạy CLIP. Mỗi ảnh chỉ lưu một vector đơn vị 512 chiều, so với ảnh khác bằng cosine.

## Kết quả trên toàn bộ Sketchy Ext‑1

| Biểu diễn | mAP | P@100 | Nguồn top 10 (%) | Δ mAP so với fixed [95%] |
|---|---:|---:|---:|---:|
| Fixed-prefix zero-data | 69,159 | 76,854 | 3,759 | 0 |
| Chỉ trừ trung bình | 65,559 | 75,990 | 1,897 | −3,600 [−4,984, −2,183] |
| Tương quan chuẩn hóa trên toàn bảng | 66,622 | 76,682 | 1,904 | −2,537 [−4,048, −0,919] |
| Độc lập theo head | 66,709 | 76,735 | 1,904 | −2,450 [−3,973, −0,854] |
| **Chung vị trí giữa các head** | **66,510** | **76,642** | **1,904** | **−2,649 [−4,126, −1,030]** |

Đủ 14.179 truy vấn và 17.100 photo kể cả các hàng trùng. Dùng 5.000 bootstrap ghép theo 25 lớp, seed 42. So sau chấm với mốc lịch sử có 4.096 photo seen, chênh lệch −2,879 [−5,650, +0,148]. So với B1 68,803, chênh lệch −2,293 [−6,670, +3,093]. Giữ riêng hai chế độ. Không có kết quả hệ kết hợp.

## Giải thích kết quả âm

- So với chỉ trừ trung bình, chia cho độ lệch chuẩn lấy lại +0,951 [0,449, 1,445] điểm. Tác hại ban đầu là −3,600 điểm và tỷ lệ tìm lại đúng ảnh nguồn gần như giảm một nửa. Thông tin cần cho nhận dạng còn nằm ở thành phần không thay đổi khi ghép lại vị trí.
- Chênh lệch so với tương quan chuẩn hóa là −0,112 [−0,418, +0,206], so với độc lập theo head là −0,199 [−0,547, +0,155]. Phần mới không đem lại hiệu quả riêng đủ thuyết phục. Thí nghiệm không xác định nguyên nhân đơn lẻ của phần giảm ở mỗi miền.
- Ứng viên chung có cosine với fixed trung bình 0,768 trên sketch và 0,745 trên photo. So với đối chứng độc lập theo head, cosine là 0,983 và 0,987. Không chiều nào có phương sai bằng 0. Công thức khớp duyệt đủ 120 hoán vị trên ví dụ số 5 vị trí, đồng thời có kiểm tra đại số độc lập bằng NumPy.
- Trên hai T4, bước đọc từ cache value mất 11,58 giây cho sketch và 13,82 giây cho photo. Bao gồm tạo các đối chứng cùng lượt và ghi đặc trưng tạm, chưa gồm ViT và đánh giá. Công thức thêm phép tính theo 12 head, 49 vị trí và 512 chiều. Không cần lưu bảng điểm toàn gallery ở máy local.

Các phép kiểm chứng chỉ trên Ext‑1, không có đánh giá độc lập. Câu hỏi còn mở là làm sao giữ thông tin toàn ảnh và đồng thời phân biệt nội dung khớp giữa một sketch với một photo mà không dùng hạng phụ thuộc gallery.

[Đặc trưng](correspondence-features.csv) · [Điểm](correspondence.csv) · [Chênh lệch](correspondence-contrasts.csv) · [Mã đặc trưng](../../../experiments/ext1_visual_error_audit/mvp/correspondence.py) · [15 ứng viên](candidates-15.csv) · [Tái lập](reproduce-correspondence.md)
