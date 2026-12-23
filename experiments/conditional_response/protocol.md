# Phần thông tin thị giác còn lại sau truy vấn B1

**Giả thuyết.** Hai sketch thuộc hai lớp khác nhau đôi khi nhận cùng từ đứng đầu trong B1. Khi k = 1, hai truy vấn đó tạo đúng cùng vector text và cùng thứ hạng photo. Khi k lớn hơn, các từ còn lại có thể phân biệt chúng. Thí nghiệm đo phần thông tin thị giác còn lại sau B1 và kiểm tra liệu loại thành phần đã trùng với B1 có giúp truy hồi.

## Cùng một hình học trước can thiệp

Dùng đủ 4.096 photo seen đã duyệt. Với mỗi ảnh đầu vào, lấy tổng đóng góp của 49 patch ở block cuối CLIP ViT-B/32, trừ trung bình của các mốc rồi chuẩn hóa các hướng bằng hiệp phương sai có regularization. Vector đơn vị thu được là v. Gọi A là ma trận patch của mốc sau khi trừ trung bình. Tạo F = A(AᵀA)⁻¹ᐟ². Khi A đủ hạng cột, FᵀF = I, vì vậy hai vector Fv có đúng cosine của hai vector v ban đầu. Mã kiểm tra đẳng thức trên các cặp thực tế. Mọi dòng mốc lặp đều đóng góp vào A.

Với sketch q, phần tử thứ i của dãy điểm text là điểm B1 giữa q và photo mốc i. Với photo g, phần tử thứ i là điểm giữa truy vấn B1 tạo từ chính photo mốc i và g. Việc đưa một photo mốc qua đầu vào B1 là giả định về khả năng chuyển giao từ photo sang sketch. Hai phía dùng cùng mã dòng mốc. Trừ trung bình rồi chuẩn hóa dãy điểm text để có hướng b phụ thuộc riêng từng ảnh.

Đặt a = Fv và r = a − ⟨a,b⟩b. Vector r chứa phần biến thiên của điểm thị giác trên mốc còn lại sau khi loại hướng b. Kết quả được kiểm tra bằng ⟨r,b⟩. Điểm chính để thử là 0,75 lần điểm B1 cộng 0,25 lần cosine giữa hai vector r. Các đối chứng gồm chiếu riêng phía sketch, riêng phía photo, và giữ lại độ dài của phần dư.

## Giả thuyết nào có thể bị bác bỏ

- **Phép đổi tọa độ tự nó làm tăng điểm.** Trước khi chiếu, điểm ảnh–ảnh phải bằng cosine ban đầu tới sai số số học. Một cải thiện sau chiếu mới có thể quy cho can thiệp.
- **Chỉ cần quay cùng một góc.** Ở mỗi ảnh, dịch vòng chỉ mục mốc để tạo hướng đối chứng, rồi buộc góc giữa vector đầu vào và đầu ra đối chứng bằng góc thật. So trực tiếp hướng dựa trên B1 với đối chứng này.
- **Hai sketch cùng từ đầu cần thêm bằng chứng ảnh.** Sau khi tính điểm, ghép các cặp sketch khác lớp có cùng từ đứng đầu, ưu tiên cặp có cosine B1 cao. Một sketch chỉ dùng một lần. Với mỗi cặp, đối chiếu hai cách gán sketch cho hai lớp và lấy trung bình trên toàn bộ photo gốc của mỗi lớp. Báo số cặp, tỷ lệ đúng, tỷ lệ hòa và biên điểm. Nhãn chỉ tham gia phép chẩn đoán sau truy hồi.
- **Lợi ích xuất phát từ tuning B1.** Chạy thí nghiệm ở k = 8, β = 30 và ở cặp được pilot chọn cho B1 ghép với ảnh đã chuẩn hóa. Giữ cố định cặp (k, β) khi so B1, B1 + ảnh và B1 + ảnh sau chiếu. Chọn trên hai split Sketchy, khóa trước TU-Berlin.

## Đánh giá novelty

Moschella và cộng sự đã biểu diễn một mẫu bằng độ giống với các mốc chung. Lyou và cộng sự đã tách thành phần modality trong ZS-SBIR bằng một vector được học. Do đó, cả cách đọc theo mốc lẫn ý tưởng loại một hướng đã có tiền lệ. Phần cần chứng minh ở đây là có thể làm B1 và nhánh ảnh cùng trả lời trên các photo tham chiếu, bảo toàn chính xác cosine ban đầu, rồi đo được khi nào phần hình ảnh trực giao còn mang thông tin phân biệt lớp. [Relative representations, ICLR 2023](https://arxiv.org/abs/2209.15430) · [Modality-Aware Representation Learning, WACV 2024](https://openaccess.thecvf.com/content/WACV2024/papers/Lyou_Modality-Aware_Representation_Learning_for_Zero-Shot_Sketch-Based_Image_Retrieval_WACV_2024_paper.pdf)

Một kết quả theo hướng hội nghị A* cần cho thấy can thiệp thắng đối chứng cùng góc và B1 đã tuning, giải thích được trên các cặp sketch dễ nhầm lẫn và chuyển được sang TU-Berlin với cấu hình đã khóa. Các độ chính xác gán cặp là chẩn đoán. Mục tiêu 75 được xét bằng mAP truy hồi đầy đủ trên từng split.
