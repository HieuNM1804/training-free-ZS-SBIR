# Kết luận thực nghiệm và một đề xuất để kiểm chứng

## Kết quả full unseen

Cả 14.179 sketch với 17.100 ảnh trên Ext-1 và 12.694 sketch với 12.552 ảnh trên Ext-2 được chấm bằng hàm KD-SBIR gốc. Hai metric của từng sketch ở baseline được tái hiện đúng, sai số tối đa bằng 0 trong lượt chấm đối chứng biết lớp. Dữ liệu và mô hình được xử lý trên Kaggle L4, seed 42.

| Cấu hình | Dùng nhãn khi tạo điểm | Ext-1 mAP@all | Ext-1 P@100 | Ext-2 mAP@200 | Ext-2 P@200 |
|---|---|---:|---:|---:|---:|
| Cross-Domain Semantic Retrieval (Semantic Dot) | Không | 75,34 | 77,10 | 72,67 | 71,10 |
| Đối chứng 64-NN đã có | Không | 80,15 | 79,94 | 75,73 | 73,62 |
| Dịch điểm bằng trung bình sketch và ảnh của các lớp ngoài | Có, để loại lớp truy vấn | 73,72 | 75,91 | 71,63 | 70,08 |
| Cộng trung bình ảnh đúng lớp, trừ trung bình sketch lớp ngoài | Có | 92,30 | 97,17 | 96,06 | 95,16 |
| Cộng trung bình ảnh lớp ngoài, trừ trung bình sketch đúng lớp | Có | 19,00 | 18,36 | 20,01 | 16,06 |
| Dịch bằng trung bình ảnh và sketch đúng lớp | Có | 86,38 | 89,84 | 92,64 | 91,47 |
| Chỉ dùng trung bình ảnh đúng lớp, bỏ luôn sketch truy vấn | Có | 92,41 | 95,61 | 97,81 | 96,59 |

Mỗi lớp có 100 ảnh nguồn. Ở các phép đo biết lớp, ước lượng trung bình bằng các ảnh nguồn trong nửa dữ liệu đối diện, tách cả ảnh và mọi bản vẽ của cùng vật thể khỏi nửa tính trung bình. Dùng logit trước softmax. Mỗi sketch vẫn chấm trên gallery gốc. Khi đã cung cấp trung bình ảnh đúng lớp, việc thêm thông tin về bản vẽ cùng lớp vào phép dịch làm mAP giảm 5,93 [−8,48 · −3,74] và 3,43 [−5,04 · −1,70] điểm. Kết quả xác định thông tin có giá trị nằm ở **việc nhận ra đúng nhóm ảnh đích**; chưa có cơ sở dùng phép trừ trung bình sketch làm thuật toán. [Giao thức](class_shift_oracle_protocol.md) · [Mã](class_shift_oracle.py) · [Hai metric từng sketch và checksum](class-shift-oracle-full-kd.zip)

## Khi nào tên lớp, danh tính vật thể và ảnh đối thủ có ích?

Với các cặp kề hạng của Semantic Dot, khi mượn độ dịch từ một cặp ảnh–sketch khác cùng lớp, tỷ lệ chọn đúng là 67,92% và 65,26%. Nếu giữ danh tính lớp mà ghép lại hai vật thể khác nhau, kết quả là 67,44% và 64,94%. Đổi sang một lớp ngoài cả hai ứng viên cho 54,01% và 54,72%. Mức tăng nhờ biết lớp là 13,92 [10,52 · 17,36] và 10,54 [7,13 · 14,10] điểm phần trăm. Giữ nguyên vật thể trong cặp tham chiếu chỉ đóng góp 0,48 và 0,32 điểm. Đây là đối chứng biết nhãn, trên 5.290 và 7.800 sketch đủ bản vẽ đối chiếu. [Mã](crossed_source_diagnosis.py) · [Dữ liệu theo query](crossed-sources-checks.zip)

Trên 5.291 và 7.800 cặp cố định, đếm tất cả mâu thuẫn giữa các so sánh từ ổn định đạt 68,92% và 65,16% chọn đúng. Thử mô hình một sai sót có thể làm nhiều so sánh chứa cùng từ bị đảo. Số từ ít nhất cần bỏ để giải thích các mâu thuẫn đạt 66,14% và 62,95%, thấp hơn đếm trực tiếp 2,77 [−4,58 · −0,86] và 2,21 [−4,56 · 0,20] điểm phần trăm. Các con số này là tỷ lệ lựa chọn có hòa, cân bằng lớp, nguồn và thứ tự đúng/sai ban đầu; chúng không đo mAP. [Giao thức](lexical_error_units_protocol.md) · [Kết quả](lexical-units-fixed-pairs.zip)

Một phép thử riêng dùng chung 1.024 câu hỏi trong mỗi fold cho tất cả ứng viên, mỗi fold có donor tách khỏi ảnh nguồn và hai đối thủ. So sánh chỉ dùng những từ mà hai nhóm ảnh đều đọc ổn định đạt 63,26% và 55,02%. Xấp xỉ bình phương nhỏ nhất bằng điểm từng ảnh, tính chính xác trên toàn bộ gallery hợp lệ, đạt 63,69% và 56,86%. Trên tám đối thủ ngẫu nhiên cho mỗi phép đo, tỷ lệ bộ ba có vòng sở thích nghiêm ngặt chỉ khoảng 0,11% mỗi split. Kết quả ưu tiên đo lại bằng chứng thị giác của sketch thay vì dựng một giải đấu từ các điểm từ cũ. [Giao thức và công thức chiếu](opponent_information_protocol.md) · [Kết quả từng fold](opponent-checks.zip) · [Phân rã thứ hạng từng cặp](https://www.math.ucdavis.edu/~saito/data/tensor/jiang-lim-yao-ye-hodgerank.pdf)

## Đề xuất duy nhất cho pilot mới

Một câu hỏi phân biệt được hai quần thể ảnh với tỷ lệ 91,84% và 89,10% trên ảnh giữ lại. Bản vẽ chỉ đạt 54,88% và 48,98% trên cùng các quyết định. Phép đọc mới cần xác định sketch mang bằng chứng cho **nhóm nào**, dưới cùng điều kiện thị giác cho hai phía. [Bảng chẩn đoán và đối chứng](SEMANTIC_DECISIONS.md)

Với hai nhóm ảnh gallery không nhãn A và B, đóng băng một phép đọc CLIP phân biệt A và B. Hai ảnh đại diện a và b được chọn từ gallery, tách khỏi ảnh dùng để kiểm định. Khi trộn chúng theo tỷ lệ λ, tìm mức λ₀ tại đó bộ đọc phân vân. Thêm cùng một lượng sketch x vào dãy ảnh trộn và đo tỷ lệ λₓ cần để lấy lại điểm cân bằng. Nếu thêm sketch làm CLIP nghiêng về A, phải thêm phần ảnh B để bù. Hướng và độ lớn dịch chuyển được đo bằng lượng ảnh, dùng chung đơn vị cho mọi query trả lời cùng phép thử. Mỗi sketch chỉ dùng ảnh của chính nó.

Điểm mới dùng để xét contribution là chuẩn thị giác được **hiệu chuẩn trước cho hai nhóm đang cạnh tranh** và đại lượng cần đo là lượng bằng chứng phải bù sau khi đưa query vào. Nội suy dữ liệu lúc suy luận và đo dịch chuyển điểm cân bằng đều có tiền lệ. [Mixup Inference, ICLR 2020](https://ml.cs.tsinghua.edu.cn/~jun/pub/mixup.pdf) · [Đo dịch điểm cân bằng trên chuỗi ảnh trong nghiên cứu thị giác](https://pmc.ncbi.nlm.nih.gov/articles/PMC4051862/)

Có một đối chứng có dự đoán chính xác. Gọi u và −v là hai biên CLIP ở hai ảnh mốc, z là biên của query gốc, và α là phần query được thêm vào. Nếu bộ đọc là hàm affine của hỗn hợp pixel thì với cả hai nghiệm nằm trong khoảng (0, 1), ta có λ₀ = u/(u+v) và λₓ−λ₀ = αz/[(1−α)(u+v)]. Khi ấy chiều dịch chỉ đọc lại biên CLIP gốc. Phép so phải tái hiện cả lượng tử hóa và giới hạn khoảng của phép đo thực. Cũng cần kiểm tra cùng lượng tính toán với mixup thông thường, các ảnh mốc độc lập và một phiên bản tráo patch của query giữ nguyên màu. Hiệu ứng phải lặp giữa các cặp mốc, ưu tiên đúng lớp hơn các đối chứng và duy trì chiều trên các lớp riêng mỗi split trước khi mở rộng sang xếp hạng. Các đường không có điểm cắt hoặc cắt nhiều lần phải được ghi rõ cùng tỷ lệ bao phủ. Chi phí đo một câu hỏi cần nhiều lượt CLIP; pilot phải báo số lượt đọc và thời gian trước khi cân nhắc full gallery. Chưa có mAP cho đề xuất này hoặc đánh giá chuyển giao sang TU-Berlin.

## Một lần đọc đủ cho quyết định A/B khi có một điểm đổi phía

Gọi rₓ(λ) là biên của CLIP sau khi đã thêm sketch. Nếu biên dương ở phía A, âm ở phía B, và đường rₓ chỉ đổi dấu một lần tại λₓ, thì sign(λₓ−λ₀) = sign(rₓ(λ₀)). Thật vậy, λ₀ nằm bên trái điểm cắt khi và chỉ khi rₓ(λ₀) còn dương. Điều này đúng cả khi đáp ứng của CLIP là phi tuyến. Với đường phản hồi không đổi phía trong đoạn [0,1], dấu cũng được xác định bằng một lần đọc nếu xác nhận được hướng bão hòa. Đường có nhiều điểm cắt hoặc khoảng bằng 0 cần ghi riêng. Các sai khác do làm tròn λ₀ phải được tách khỏi hiệu ứng nội dung.

Hệ quả cho pilot là lưu lại ảnh trộn tại λ₀ một lần cho mỗi cặp nhóm. Khi sketch đến, thêm nó vào mốc này và đọc CLIP đúng một lượt cho câu hỏi đó. Hai đối chứng trực tiếp là mốc trộn 50/50 từ chính hai ảnh và mốc không liên quan, ở cùng chi phí. Độ chính xác A/B của việc dò lại cả đường không thể vượt phép đọc một lượt trên các cặp có một điểm cắt lý tưởng. Để biện minh cho chi phí đo độ lớn, cần kiểm tra liệu độ lớn có ưu tiên được câu trả lời đáng tin hơn giữa các ảnh mốc khác nhau, sau khi đã biết biên tại mốc trung hòa. Nếu mọi đường có dạng rₓ(λ)=φ(tₓ−g(λ)) với φ và g chung, tăng nghiêm ngặt, thì ngay cả thứ tự query theo độ dịch cũng trùng với thứ tự theo biên của một lượt đọc.

MixDiff dùng phép nhiễu chung trên ảnh kiểm tra và ảnh trong phân bố rồi đối chiếu đầu ra CLIP trong bài toán phát hiện ngoài phân bố. Mixup Inference cũng đã dùng ảnh trộn ở thời điểm suy luận. Phần còn cần xác nhận thực nghiệm là hai quần thể ảnh truy hồi có thể cung cấp một mốc chuyên biệt giúp **đọc đúng nội dung của một sketch** hơn các mốc đối chứng và lặp lại trên ảnh đại diện khác hay không. [MixDiff, ECAI 2024](https://ebooks.iospress.nl/pdf/doi/10.3233/FAIA240724) · [Mixup Inference, ICLR 2020](https://ml.cs.tsinghua.edu.cn/~jun/pub/mixup.pdf)
