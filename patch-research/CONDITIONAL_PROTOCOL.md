# Khi nào CLS giúp truy hồi đúng ảnh?

Mục tiêu chung là tăng ít nhất 5 điểm mAP so với FP trên mỗi split Sketchy bằng một đóng góp có căn cứ. OpenAI CLIP ViT-B/32 cố định, một sketch độc lập, chỉ dùng hình ảnh, gallery photo không nhãn. Tính lại FP, CLIP và 49 patch từ RGB trên A100 Colab qua training-free.ipynb, mã từ 8bf4f067. Chấm Ext-1 mAP@all, P@100 và Ext-2 mAP@200, P@200. Cả hai là tập phát triển. Seed 42, bootstrap ghép theo lớp 10.000 lượt. Báo lại bộ chấm KD-SBIR khi có ứng viên. TU-Berlin chỉ để đánh giá chuyển tập sau khi cố định phương pháp.

## Chẩn đoán đầu tiên

[Kiểm tra trước](INPUT_PATHS_RESULTS.md) đo tác dụng CLS trên ô có nét là +5,94 và +5,09 điểm AP khi 48 vị trí khác cấp thông tin từ sketch gốc. FP đã sử dụng tín hiệu này. Cần tách lợi ích của nội dung và trọng số trong attention trước khi thiết kế phương pháp.

Vận dụng [path patching, Wang và cộng sự](https://arxiv.org/abs/2211.00593) trên cạnh CLS gửi về từng ô, giữ dòng nhận tự cập nhật qua 11 block. [Revisiting CLS and Patch Token Interaction](https://arxiv.org/abs/2602.08626) nghiên cứu tương tác giữa hai loại token. [TraceCLIP](https://arxiv.org/abs/2607.26107) phân tích chiều patch gửi vào CLS. Thử nghiệm ở đây đo đóng góp cho thứ hạng photo ở chiều ngược lại.

Trong mỗi block, 48 patch khác từ lượt chạy nguyên vẹn, giữ đường tự chú ý của ô nhận. Dùng bốn tổ hợp key, value của CLS từ ảnh gốc hoặc trắng, theo thứ tự 00, 10, 01, 11. Kiểm tra 11 so với vector gốc và bốn tổ hợp với attention vật lý trên một vị trí. Phân tích hiệu 11 trừ 01 (bỏ key) và 11 trừ 10 (bỏ value), hiệu tương tác và hai hiệu khi nguồn còn lại trắng. Đo AP và biên cosine trên mọi vị trí có nét, trắng, và vị trí do bộ chọn 12/200/400 cũ xác định. Lấy trung bình trong từng sketch trước. Thay key có thể thay tổng trọng số trên các patch khác. Điều kiện chỉ thay trực tiếp đầu vào CLS ở vị trí nhận, các ảnh hưởng gián tiếp qua patch khác vẫn có mặt.

Kiểm tra khả năng chọn trong cùng sketch. Xếp theo cosine với FP, lấy 12 patch gần nhất theo bộ chọn cũ. Trong cùng loại ô, so các cặp kề nhau trong danh sách này. Mức phụ thuộc không nhãn là 1 trừ cosine giữa 11 và đầu ra khi chỉ thay key hoặc chỉ thay value, lấy riêng từng nhánh. Patch có mức phụ thuộc lớn hơn có AP cao hơn bao nhiêu phần trăm? Chấm nửa điểm khi hòa. Cân hai chiều gần và xa FP bằng cách lấy trung bình hai tỷ lệ thắng tùy theo patch được tín hiệu ưu tiên gần FP hơn hay xa hơn. Báo thêm trường hợp khoảng cách cosine không quá 0,01. Chỉ dùng tín hiệu cho hướng chọn khi cùng chiều và tách được khỏi 50% ở hai split. Không suy ra hiệu quả retrieval từ kiểm định này.

Hướng kế tiếp phụ thuộc kết quả trên và phân tích các bảng xếp hạng trên cùng checkpoint. Mỗi hướng giữ riêng giao thức, đối chứng, tiêu chí và ghi cả kết quả âm. Điều kiện điểm chỉ tính bằng suy luận không nhãn. Đối chiếu cơ chế với phương pháp có sẵn, các phép bỏ thành phần, đối chứng cùng tài nguyên, và khả năng chuyển trên dữ liệu chưa dùng để chọn khi có thể.
