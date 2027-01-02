# Vị trí tô ở vùng hở còn quan trọng khi đã giữ khoảng cách tới nét?

Đặt trước khi chạy. [Thử hai bản](SKETCH_CLOSURE_RESULTS.md) thấy tô liên tục hơn tô kín 0,40 / 0,71 điểm, riêng nhóm có đa số lượng xám ở vùng hở là 0,93 / 1,68. Hai phiên bản khác cả tổng xám và phân bố khoảng cách đến mực. Lượt này chỉ thay phần tô bổ sung ở vùng hở, khóa vùng kín tuyệt đối và nét.

## Giả thuyết có thể bác bỏ

Ở cùng khoảng cách d đến nét, tương quan giữa mức xám và đường thoát ra mép qua khe hở giúp nhận ra bề mặt bên trong hình. Nếu đúng, trung bình hai điểm P376 khi tô theo 1−b/d phải hơn khi phá quan hệ này. Đại lượng chính là chênh mAP trên nhóm đa số xám ở vùng hở đã định nghĩa trước, kèm toàn tập. Xem xét cả độ tăng so phép tô kín để phát hiện trường hợp đối chứng chỉ làm giảm điểm. Không coi lợi thế trước nhiễu ngẫu nhiên là đủ. Nếu san phẳng theo d hay đảo theo d cho hiệu quả tương đương thì loại giải thích đòi hỏi thông tin bao quanh ngoài khoảng cách.

## Cùng một bản gốc, cùng vùng kín

- Dùng g và c như lượt trước. Trên mọi pixel trắng tuyệt đối có b>0, gồm cả pixel có g=0, phân nhóm đúng từng giá trị d² nguyên trong cùng sketch. Đối chứng chính đảo thứ tự theo dòng trong mỗi nhóm. Đối chứng ngẫu nhiên giữ cả đa tập mức xám và d² với hoán vị cố định seed 42. San đều trong cùng nhóm d² giữ tổng lượng xám nhưng giảm nhiễu. Đối chứng san đều toàn vùng hở chỉ giữ tổng xám. Thêm đối chứng giữ cả d² lẫn ID patch khi đảo. Đo tỷ lệ xám vùng hở đã chuyển vị trí.
- So với cách tô bằng tâm đĩa bán kính cố định lấy 4 pixel, 1/8 patch, không quét tham số. Khi d≥4 và b<4 thì đĩa đặt được ở đó nhưng không thể ra mép. Giữ nguyên c, áp 0,5 cho các tâm đủ điều kiện ở vùng hở. Đây là đối chứng hình thái học lấy cảm hứng từ [trapped ball](https://cg.cs.tsinghua.edu.cn/papers/TVCG_2009_cartoon.pdf), không phải tái hiện thuật toán phân vùng. Thêm đối chứng làm đậm nét bằng giãn mực một pixel, lấy lân cận 3 × 3. Hai phép cuối không giữ tổng xám.
- Không thay Q, B, từ vựng, hệ số 90 hay cách lấy trung bình hai điểm. FP cosine và P376 là mốc. Xác minh lệch với [lượt trước](SKETCH_CLOSURE_RESULTS.md), lập lại kiểm tra từ pixel, đối chiếu KD-SBIR và đo mAP, P@K, tỷ lệ trắng, hạng đầu, AUC. Bootstrap lớp ghép cặp 10.000 lần seed 42. Dùng tất cả ảnh, không dùng TU-Berlin. Nhãn chỉ xuất hiện lúc chấm.

Nếu vị trí vượt các đối chứng nhưng mức tăng so cách đơn giản vẫn thấp, chỉ giữ kết luận chẩn đoán. Không cộng thêm thủ thuật vào phương pháp này.
