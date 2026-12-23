# Semantic độc lập với gallery và giới hạn của việc sửa hai tên đứng đầu

Mọi kết quả dùng OpenAI CLIP ViT-B/32 đóng băng, seed 42 trên Kaggle L4. Ext-1 có 14.179 sketch và 17.100 ảnh. Ext-2 có 12.694 sketch và 12.552 ảnh. Hai split có bốn lớp chung và đều dùng để thăm dò. Mỗi ảnh gallery có chỉ mục riêng. 64-NN không tham gia tạo điểm trong các phép thử dưới đây.

## Khi nào việc rút gọn từ điển làm mất điểm?

| Phép chấm bằng 601 tên công khai | Ext-1 mAP@all | Ext-1 P@100 | Ext-2 mAP@200 | Ext-2 P@200 |
|---|---:|---:|---:|---:|
| Semantic Dot đủ từ | 75,34 | 77,10 | 72,67 | 71,10 |
| Chỉ cộng 32 từ sketch đề cử, ảnh giữ nguyên toàn bộ phân bố | 75,17 | 77,09 | 72,68 | 71,04 |
| Chỉ dùng tổng xác suất của 32 từ ở phía ảnh | 55,80 | 57,11 | 54,69 | 52,65 |
| Buộc ảnh chọn trong 32 từ đó rồi khớp phân bố | 59,72 | 63,19 | 58,83 | 57,06 |

Hai thừa số của Dot top 32 là lượng bằng chứng ảnh dành cho cả tập 32 tên, và mức phù hợp bên trong tập đó. Ép ảnh luôn trả lời trong danh sách làm mất 15,45 [12,07 · 19,14] và 13,85 [11,03 · 17,05] điểm mAP so với Dot top 32. Các khoảng lấy bootstrap theo lớp. Khi phép chấm có điều kiện chọn sai hạng nhất, trung vị khối xác suất mà chính ảnh sai dành cho cả 32 tên chỉ là 0,231 / 0,403; ở nhóm hạng nhất đúng là 0,978 / 0,993. Đây là điểm thiết kế quan trọng cho một phép đo semantic mới. Một photo cần có cách thể hiện rằng nó ít phù hợp với *cả hai* lời giải thích được sketch đề cử. Kết luận chỉ áp dụng cho phép thu hẹp theo query đang đo. [Mã](choice_support.py) · [Kết quả và từng query](choice-support-full-kd.zip)

## Một câu trả lời nhị phân sửa được bao nhiêu mAP?

Giữ nguyên 599 tọa độ khác và tổng xác suất của hai từ đứng đầu sketch. Ai biết nhãn sau chấm được chọn cách chia tốt nhất cho mỗi query. Các ảnh gallery giữ nguyên embedding và phân bố 601 từ. Đây là oracle hậu nghiệm.

| Quyết định đối với hai từ | Ext-1 mAP@all | Ext-1 P@100 | Ext-2 mAP@200 | Ext-2 P@200 |
|---|---:|---:|---:|---:|
| Dồn vào hạng nhất của sketch | 71,65 | 73,97 | 68,40 | 66,35 |
| Oracle chọn giữa hai đầu mút | 77,27 | 80,09 | 78,01 | 75,31 |
| Oracle được thêm lựa chọn giữ nguyên | 77,42 | 80,14 | 78,22 | 75,31 |
| Oracle chỉ can thiệp khi sketch gốc và ảnh lật bất đồng | 76,10 | 78,21 | 74,51 | 72,37 |

Trên Ext-1, cho phép mọi tỷ lệ liên tục cho từng query cho mAP tốt nhất nằm trong [77,5490 · 77,9225]. Giá trị dưới được thực sự chấm bằng hàm KD và đạt P@100 bằng 80,2233. Giá trị trên là cận toán học cho AP khi chỉ hai tọa độ ấy có thể đổi. Do đó cơ chế chỉ sửa hai từ này không thể đạt +4 ngay trên split thứ nhất, kể cả có nhãn để chọn tỷ lệ riêng. Mỗi đoạn của tỷ lệ có điểm ảnh là hàm tuyến tính. Để chặn trên, cho mọi ảnh đúng nhận đầu mút tốt nhất của riêng ảnh đó và mọi ảnh sai nhận đầu mút xấu nhất. Chia đôi đoạn để siết cận, kiểm chứng trên 24 bài toán nhỏ bằng cách liệt kê các vị trí đổi thứ tự. [Ba lựa chọn rời rạc](binary-names-full-kd.zip) · [Cận trên liên tục và thứ hạng thực sự đạt được](continuous-two-name-ext1.zip)

Thử một lựa chọn tác động đến toàn bộ từ điển. Mỗi từ được gán cho tên A hoặc B gần hơn theo text embedding. Sketch dùng toàn bộ phân bố của một trong hai phần, còn ảnh vẫn dùng đủ 601 tên. Oracle cho phép lựa chọn A, B hoặc giữ nguyên đạt 78,49 / 79,00 mAP (+3,15 / +6,32). Xáo danh tính từ giữa các phía, giữ số lượng trong từng dải hạng, đạt 78,34 / 79,29. Hiệu thực trừ xáo là +0,15 [−0,07 · +0,40] và −0,30 [−0,50 · −0,07]. Chọn phần có khối lượng CLIP lớn hơn mà không biết nhãn chỉ đạt 67,97 / 64,27. Kết quả không ủng hộ một đóng góp riêng từ cách chia ngữ nghĩa này; nó cũng không đặt trần cho mọi cơ chế khai thác CLIP. [Giao thức](two_interpretations_protocol.md) · [Kết quả](two-interpretations-full-kd.zip)

## Tách thông tin ở phía sketch và khả năng lập chỉ mục photo

Các hàng bên dưới dùng tên thật của 25/21 lớp **như thông tin ưu đãi**. Không đưa chúng vào phương pháp. Hai hàng đầu của bảng sau lần lượt đọc trực tiếp các tên bằng CLIP ở hai phía, hoặc yêu cầu cả hai phía đi qua 601 từ trước khi gán xác suất cho các tên đó. Hai hàng cuối cấp cả đáp án đúng lớp của query.

| Điều kiện oracle | Ext-1 mAP@all | Ext-1 P@100 | Ext-2 mAP@200 | Ext-2 P@200 |
|---|---:|---:|---:|---:|
| CLIP nhìn danh sách lớp ở cả hai miền, tự dự đoán | 85,18 | 83,60 | 75,50 | 75,37 |
| Gán xác suất cho cùng các lớp qua 601 từ ở cả hai miền | 77,30 | 75,71 | 73,90 | 73,60 |
| Cấp đúng tên query, query từ đó tìm trên chỉ mục 601 từ độc lập | 90,22 | 95,82 | 92,54 | 92,25 |
| Cấp đúng tên query, photo đọc danh sách lớp trực tiếp | 98,73 | 100,00 | 99,77 | 99,67 |

Chỉ cần biết đúng khái niệm, chỉ mục photo trực tiếp qua từ điển đã có dư địa lớn. Việc buộc query phải chọn đúng khái niệm mới là giả định đắt của oracle. Trong các lớp tên không trùng nguyên văn với từ điển (7 lớp mỗi split), độ chính xác gọi tên từ sketch trực tiếp so với đi vòng qua 601 từ tương ứng là 81,01% và 56,52% ở Ext-1, 66,96% và 63,63% ở Ext-2. Kiểm tra này có từ vựng lớp được cấp sẵn. CaSED dùng cơ sở dữ liệu caption để đề xuất danh mục, còn CHiLS dùng lớp con khi đã biết các lớp cha. Hai bài đặt ra những điều kiện thông tin khác với protocol ở đây. [Giao thức](class_name_oracle_protocol.md) · [Mã](class_name_oracle.py) · [Số liệu đầy đủ và kiểm tra trùng tên](class-name-oracle-full-kd.zip) · [CaSED, NeurIPS 2023](https://papers.neurips.cc/paper_files/paper/2023/hash/619cbddb92b8c6fecaf2b86463153be9-Abstract-Conference.html) · [CHiLS, ICML 2023](https://proceedings.mlr.press/v202/novack23a.html)

Khi CLIP đọc một góc nhìn đã gọi sai tên lớp trên danh sách được cấp, cùng một danh từ công khai đứng đầu chỉ lặp ở bản vẽ của vật thể khác cùng lớp trong 2,74% / 6,34% lần. Trên các lớp có tên trong từ điển và sketch không chọn đúng từ đó, tỷ lệ lặp là 6,78% / 6,75%. Điều này làm yếu giả thuyết có một phép thay từ A→B đơn giản có thể sửa đại đa số lỗi. Trên panel gồm 566 / 830 **cặp sketch đối sánh** cùng hai tên đề cử theo đúng thứ tự, ảnh lật phân biệt được tên đúng với độ chính xác cân bằng 63,78% / 59,81%. Phần embedding còn lại sau khi loại không gian tương phản tên drawing và đọc bằng template photo có cùng mạo từ đạt 52,31% / 47,70%. Cùng một sketch phải tự có bằng chứng kiểm tra nhiều giả thuyết. Gallery ảnh hoặc sketch khác không được dùng để gán đáp án. [Giao thức](misnamed_query_protocol.md) · [Tất cả quyết định theo cặp](misnamed-query-paired-nominations.zip)

Về tác động của vị trí, sửa hoàn hảo chỉ một cặp kề hạng như các chẩn đoán trước tăng 0,0058 / 0,2422 mAP. Muốn tăng bốn điểm trên Ext-1, một phép sắp xếp bị giới hạn khoảng dịch cho mọi ảnh cần d xấp xỉ 230 vị trí ngay trong điều kiện biết nhãn. Việc nhận ra đúng một ảnh khó và việc cải thiện toàn bộ xếp hạng là hai phép đo riêng. [Chứng minh, d chính xác và số đầy đủ](RANK_MOVEMENT.md)

## Những từ tưởng là nhiều bằng chứng có cùng sai trên một vật thể?

Với 2.500 và 2.100 ảnh nguồn, chọn 50 vật thể mỗi lớp để xác định tên nào phân biệt lớp đó với một lớp đối thủ. Trên nửa vật thể còn lại, hai ảnh có nhãn đối nghịch được so qua từng từ. Khi chọn từ trên ảnh chụp rồi đánh giá trên bản vẽ, loại cả tên của hai lớp đang cạnh tranh, từ phân biệt mạnh nhất vẫn xếp đúng hai bản vẽ ở **91,16% / 85,38%** phép thử. Đây là điều kiện biết cả hai lớp và có ảnh đại diện của chúng để chọn từ. Đối thủ có cùng lớp với ảnh sai hạng cao nhất, còn vật thể cụ thể được chọn độc lập. Con số này đo thứ tự giữa hai bản vẽ, không phải độ chính xác của người dùng đưa một sketch vào hệ thống.

Khi dùng 16 tên, đa số chọn đúng **88,26% / 80,86%**. Để kiểm tra phụ thuộc, trong mỗi lớp và fold, giữ nguyên tập điểm của từng từ rồi tráo vật thể độc lập giữa các từ. Đa số khi ấy đạt **96,99% / 93,68%**. Hiệu lệch thực so với đối chứng là −8,73 [−10,97 · −6,50] và −12,82 [−15,77 · −9,98] điểm phần trăm. Trong thiết kế này, tín hiệu có ở nhiều tên nhưng lỗi của chúng có xu hướng tập trung vào cùng vật thể. Việc tăng số tên theo độ phân biệt riêng lẻ không bảo đảm thêm bằng chứng độc lập. [Giao thức](class_signature_protocol.md) · [Mã](class_signature_test.py) · [Kết quả ghép cặp](class-signatures-fixed-folds.zip)

Một phép thử khác giữ lại cả hai lớp đích và nửa vật thể của chúng. Chọn 150/601 từ có thứ tự lớp ổn định xuyên miền trên những lớp còn lại. Tương quan này dự báo được sự ổn định ở cặp lớp mới: tỷ lệ cùng thứ tự là **70,74% / 75,07%**, so với **68,77% / 71,65%** cho đối chứng được ghép theo mười dải độ lớn biên trên ảnh. Chọn theo khả năng phân biệt trên *chính hai lớp ảnh đã biết* đạt 85,52% / 87,78%, nên danh sách toàn cục bỏ lỡ nhiều thông tin phụ thuộc vào nội dung đang so. Trong cùng một lớp, xác suất hai vật thể giữ thứ tự điểm từ giữa bản vẽ và đúng ảnh nguồn chỉ **53,41% / 53,03%**, và là 49,96% / 49,90% khi đổi ảnh nguồn giữa các vật thể cùng lớp. [Giao thức](word_invariance_protocol.md) · [Dữ liệu theo lớp và từ](word-invariance-paired.zip)

Thử đọc phần tương tác giữa từ và thay đổi kích thước ảnh bằng định thức 2×2 của các đáp ứng CLIP. Đây là phép kiểm tra mô hình nhân tách biệt của hai yếu tố. Trên 1.600 / 1.344 trường hợp hai vật thể thuộc các lớp cạnh tranh, dấu của phần này lặp qua bản vẽ và ảnh ở 47,81% / 50,07%. Điểm CLIP của ảnh nguyên ở cùng phép thử cho 92,75% / 89,29%. Chưa có bằng chứng để phát triển cơ chế truy hồi dựa vào phản ứng kích thước này. Các cặp đồng lớp và trường hợp Semantic Dot ghép sai có bảng riêng. [Giao thức](factorized_response_protocol.md) · [Kết quả Ext-1](scale-witness-sketchy_1.json) · [Kết quả Ext-2](scale-witness-sketchy_2.json)
