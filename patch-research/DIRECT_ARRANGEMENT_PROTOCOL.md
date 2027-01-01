# Từ nào cần cả nét cục bộ và cách bố trí của các nét?

[Phân tích độ tập trung](DIRECT_WORD_MATCHES_RESULTS.md) không tìm được dấu hiệu đáng tin khi chỉ quan sát một phân bố từ. [P395](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/a9051386/image-text/P395/README.md) thay tương tác nội dung và vị trí tại LayerNorm đầu. [Nhánh xáo nét](INK_ORDER_RESULTS.md) chọn patch theo độ nhạy riêng lẻ. Kiểm tra một hiệu ứng khác, tương tác trên đầu ra toàn cục giữa hai thang thông tin của một nét.

## Hai can thiệp trong ViT

Cho một sketch duy nhất, giữ nguyên ảnh đầu vào 224, một lượt conv1. Chuyển các ô 32 × 32 sang mã conv1 gốc hoặc kỳ vọng của mã conv1 khi hoán vị pixel đồng bộ RGB trong từng ô. Vì conv1 là tuyến tính, kỳ vọng bằng cách chiếu giá trị RGB trung bình từng ô qua tổng trọng số không gian của bộ lọc. Giữ lượng mực từng ô. Độc lập với can thiệp này, dùng vị trí gốc hoặc thay toàn bộ vị trí patch bằng trung bình 49 vector vị trí, giữ CLS. Sau thay thế thứ hai, CLS bất biến với mọi hoán vị ô. Đây là can thiệp trước các block, không lấy kỳ vọng của đầu ra mạng. Cả hai trạng thái suy giảm có thể nằm ngoài phân bố.

Ký hiệu $Q_{ij}$ là đầu ra sketch P376, i=1 có chi tiết trong ô, j=1 có bố trí. Đặt $I=Q_{11}-Q_{10}-Q_{01}+Q_{00}$. Đo xác suất từ dựa vào các vector gốc, chỉ I, phần cộng tính $Q_{11}-I$ và đối chứng xóa từng yếu tố riêng. Với $I$ và phần cộng tính đo thêm bản chuẩn hóa L2 để tách quy mô logit. Một đối chứng nữa là thay I bằng hướng có cùng chuẩn và cùng góc với Q11 nhưng phản chiếu phần vuông góc. Chấm trực tiếp trên mọi photo B giữ nguyên bằng score P376. Không dùng hàng xóm hay thông tin ảnh khác. Kiểm tra công thức conv1 và bất biến hoán vị trên một mẫu. Giữ nguyên FP, P376 và [điều kiện chấm](DIRECT_GAP_PROTOCOL.md).

## Dự đoán có thể bác bỏ

Nếu tương tác cục bộ và bố trí có ích thì bỏ nó phải tệ hơn hướng thay cùng góc. Kiểm tra thêm tín hiệu nhỏ hơn, trên cùng các cặp biên P376 của [đợt trước](DIRECT_WORD_MATCHES_PROTOCOL.md), với điểm log lệch ≤ 0,01 và cùng từ dẫn đầu, đo độ chính xác cân bằng của **thay đổi log điểm do I** và hai đối chứng. Nếu không ổn định trên cả hai split, không đề xuất nhân hoặc cộng hệ số tùy chọn vào I. Việc đổi xác suất khi làm yếu tín hiệu có liên quan đến [Visual Contrastive Decoding](https://openaccess.thecvf.com/content/CVPR2024/papers/Leng_Mitigating_Object_Hallucinations_in_Large_Vision-Language_Models_through_Visual_Contrastive_CVPR_2024_paper.pdf). Đây là chẩn đoán, không dùng sinh văn bản, không dùng thêm mô hình và không chấm TU-Berlin.
