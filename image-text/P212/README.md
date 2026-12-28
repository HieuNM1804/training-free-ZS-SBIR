# P212 · Một ưu tiên chung cho photo có giải thích được biên cosine?

Khi đọc qua text, một mức ưu tiên cố định cho từng photo không thể giải thích đồng thời hai biên trên ít nhất 1.432/14.179 sketch. Đạt H2. Với riêng khoảng cách token sketch, cận chỉ 521. Trượt H1. Cần kiểm tra trực tiếp thứ hạng, vì hai thang điểm có thể khác mà không đổi thứ tự ảnh. Chỉ dùng Sketchy Ext-1 trong nghiên cứu này.

## Lập luận và phạm vi

Với A và B là hai bảng cosine, giả sử B(q,p) = a(q) A(q,p) + b(q) h(p) + c(q) với a,b dương. Chọn hai hàm tuyến tính của mỗi hàng. Thứ nhất là trung bình ảnh cùng lớp trừ trung bình ảnh khác lớp. Thứ hai là điểm ảnh nguồn trừ trung bình các ảnh còn lại cùng lớp. Ký hiệu cặp kết quả là u từ A, v từ B. Các sketch cùng nguồn có cùng hai hàm tuyến tính. c bị triệt tiêu nên hướng H của hai biên lấy trên h phải nằm trong góc sinh bởi v và −u với mọi sketch cùng nguồn. Trường hợp H = 0 đòi hỏi v và u tỉ lệ dương, được để tự do trong phép kiểm tra.

Cho phép sai số 10⁻⁵ ở từng thành phần bằng cách bao mỗi đầu mút bởi đĩa bán kính √2 × 10⁻⁵. Nếu đĩa chứa gốc hay hai miền hướng phủ góc ít nhất π, miễn ràng buộc cho sketch đó. Còn lại dùng góc đóng bao cả hai đĩa. Tìm hướng phủ nhiều trọng số nhất tại các đầu mút. Tính riêng trọng số 1 và phần dương của AP mới trừ cũ. Hướng tối ưu của hai phép đếm có thể khác. Nới lỏng độc lập từng nguồn chỉ cho cận dưới số vi phạm.

|Chuyển đổi|Số vi phạm tối thiểu|% sketch [CI95]|Lớp trên 5%|% tổng phần tăng AP dương|
|---|---:|---|---:|---:|
|NativeQOff → CLIP|0|0.000 [0.000, 0.000]|0|0.000|
|SketchOn → Best202|723|5.099 [4.201, 6.031]|12|1.796|
|PProfile → Best202|521|3.674 [3.149, 4.217]|5|2.420|
|VisualCross → Best202|1432|10.099 [8.747, 11.461]|23|6.150|
|QProfile → Best202|928|6.545 [5.591, 7.489]|17|3.470|

## Đối chứng và giới hạn

Thêm β cuối ở sketch trước L2 trong CLIP gốc là cộng một vector cố định, nên có dạng giả thuyết sau khi chia chuẩn. Khớp 0 vi phạm. Nếu buộc cùng dấu cho biên lớp của h trong một lớp thì cận VisualCross tăng lên 1.599. Nếu cho phép b âm tùy sketch, chỉ còn 48. Tỉ lệ khối lượng tăng AP là phần bắt buộc nằm trên những hàng có vi phạm. Nó không đo lượng AP do vi phạm gây ra. Mọi hàng được chấm trước khi phân tích. Bootstrap 10.000 lần ghép theo lớp, seed 42.

Theo Bogolin và cộng sự, CVPR 2022, mục 3.4, lấy log của Inverted Softmax cho điểm gốc nhân hệ số cộng một số chỉ phụ thuộc photo. CSLS có thêm số hạng chỉ phụ thuộc query. Đối chứng ở đây mở rộng cách giải thích đó ở mức điểm. Một biến đổi tăng phi tuyến có thể giữ nguyên thứ tự nhưng thay đổi cả hai biên. Cần kiểm tra các lần đảo thứ tự bắt buộc theo hai chiều trên cùng cặp ảnh. Đối chiếu [QB-Norm](https://openaccess.thecvf.com/content/CVPR2022/html/Bogolin_Cross_Modal_Retrieval_With_Querybank_Normalisation_CVPR_2022_paper.html) và P136, P166. Không dùng querybank ở suy luận.

## Tái lập

Trong workspace có các đoạn kết quả P206 và P207, chạy cones.py, check.py, verify.py từ gốc bằng Python với NumPy. Kiểm lại SHA từng đoạn trong validation.json. Hai phép dựng góc dùng lượng giác và tích chéo khớp ở cả 12.500 tổ hợp ảnh nguồn và can thiệp. Chạy lại mã không tạo điểm retrieval. [Khóa trước](plan.md) · [Kết quả](decision.json).
