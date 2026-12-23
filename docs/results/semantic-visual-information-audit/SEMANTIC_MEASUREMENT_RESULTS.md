# Một ảnh tham chiếu có thể cung cấp bằng chứng ngữ nghĩa cho sketch đến mức nào?

Chúng tôi loại phương án chép chênh lệch điểm từ ảnh hạng nhất, ảnh điển hình cho một từ, hoặc chính vector của từ đó. Kể cả chọn được thứ hạng tốt nhất cho từng sketch trong bốn lựa chọn gồm ba phương án và baseline, mức tăng tối đa chỉ đạt **2,38 mAP trên Ext-1 và 2,71 trên Ext-2**. Đây là trần chính xác đối với việc chọn giữa bốn thứ hạng đã tính. Thay đổi cách tính thứ hạng sẽ tạo ra một bài toán khác.

## Thiết lập

Kaggle 4 × NVIDIA L4, OpenAI CLIP ViT-B/32 đóng băng, seed 42, mỗi sketch được xử lý độc lập. Baseline dùng đúng 601 tên Open Images, một template cho sketch và một cho ảnh. Hai góc nhìn của sketch được gộp như Semantic Dot. Chấm 14.179 sketch trên 17.100 ảnh ở Ext-1 và 12.694 sketch trên 12.552 ảnh ở Ext-2. Hàm tính metric khớp nguyên văn với `D:/distill/src/model.py`. Trong phiên Kaggle mới, cả hai metric của **từng sketch** khớp chính xác với baseline đã lưu.

Một sketch đề cử tám danh từ có xác suất cao nhất. Chẳng hạn với các tên hươu cao cổ, ngựa và ngựa vằn, hai phép đo là chênh lệch điểm hươu cao cổ so với ngựa và so với ngựa vằn. Với tám tên có bảy chênh lệch. Giữ nguyên chỉ mục ảnh. Tìm vector đơn vị gần sketch nhất thỏa các chênh lệch được cung cấp và để CLIP tính lại điểm cho cả 601 từ. Điều này cho phép kiểm tra loại thông tin nào làm thay đổi thứ hạng. [Giao thức và cách giải](semantic_measurement_budget.md) · [Mã](semantic_measurement_budget.py)

## Bao nhiêu thông tin làm thay đổi thứ hạng?

| Nguồn của phép đo | Ext-1 mAP@all | Ext-1 P@100 | Ext-2 mAP@200 | Ext-2 P@200 |
|---|---:|---:|---:|---:|
| Semantic Dot | 75,34 | 77,10 | 72,67 | 71,10 |
| 1 chênh lệch từ ảnh khác vật thể cùng lớp, cần nhãn | 76,49 | 78,37 | 72,92 | 71,62 |
| 3 chênh lệch từ cùng ảnh có nhãn đó | 78,27 | 80,60 | 75,70 | 74,42 |
| 7 chênh lệch từ cùng ảnh có nhãn đó | **80,68** | **83,92** | **78,83** | **77,51** |
| 7 chênh lệch từ ảnh cùng lớp, tráo danh tính các từ | 76,96 | 79,10 | 75,75 | 74,25 |
| 7 chênh lệch từ ảnh khác vật thể thuộc lớp đối thủ, cần nhãn | 51,24 | 45,97 | 44,48 | 44,30 |

Ảnh tham chiếu cùng lớp được gán trước cho mỗi vật thể bằng một hoán vị vòng theo hàm băm, không chọn theo độ giống sketch. Mức tăng 5,33 và 6,16 mAP có khoảng tin cậy bootstrap theo lớp lần lượt là [3,96 · 6,82] và [4,26 · 8,18]. Khi chỉ tính các lớp riêng của từng split, mức tăng là 5,24 và 6,34. Thử nghiệm đã kiểm tra 1, 3 và 7 chênh lệch. Chưa xác định số ít nhất đủ cho mục tiêu. [Dữ liệu theo sketch và hai metric của từng điều kiện](measurement-budget-full-kd.zip)

Để kiểm tra liệu lợi ích có đến từ việc tìm lại chính ảnh tham chiếu, loại **toàn bộ** ảnh nguồn của benchmark khỏi gallery đánh giá. Còn 14.600 ảnh ở Ext-1 và 10.452 ảnh ở Ext-2. Cả hai lượt vẫn dùng mọi sketch. Trên các gallery rút gọn tương ứng, baseline đạt 74,95 / 76,83 và 72,36 / 69,81. Bảy chênh lệch của ảnh khác vật thể cùng lớp đạt 80,22 / 83,50 và 78,25 / 75,89. Lợi ích còn **5,27 và 5,89 mAP** trên những ảnh mà phép đo chưa dùng làm tham chiếu. [Mã kiểm tra](semantic_measurement_checks.py) · [Kết quả từng sketch và danh sách ảnh giữ lại](measurement-source-disjoint-full-kd.zip)

### Dấu hay độ lớn?

| Thành phần lấy từ ảnh khác vật thể cùng lớp, cần nhãn | Ext-1 mAP@all | Ext-1 P@100 | Ext-2 mAP@200 | Ext-2 P@200 |
|---|---:|---:|---:|---:|
| Lấy dấu của bảy chênh lệch, giữ độ lớn của sketch | 76,45 | 78,45 | 74,17 | 72,78 |
| Lấy độ lớn của bảy chênh lệch, giữ dấu của sketch | 67,84 | 70,06 | 64,91 | 62,43 |
| Lấy cả dấu và độ lớn từ cùng một ảnh | 80,68 | 83,92 | 78,83 | 77,51 |

Trong thí nghiệm này, chỉ lấy tên thắng trong từng cặp làm tăng 1,10 và 1,49 mAP. Ghép độ mạnh của ảnh với chiều đánh giá của sketch làm điểm giảm. Tác dụng của độ lớn phụ thuộc vào việc nó đi cùng dấu nào. Đọc lại cả bảy giá trị trên chính sketch dưới template photo đạt 74,37 / 75,65 và 69,48 / 68,17. Các phép đo có đủ dấu và độ lớn đều khả thi về hình học. Riêng đối chứng ghép độ lớn ảnh với dấu sketch có hai lượt nhìn trên mỗi split vượt phạm vi mặt cầu. Các lượt này được đưa về biên khả thi. [Mã ablation](semantic_contrast_sign_strength.py) · [Kết quả Ext-1](measurement-polarity-sketchy_1.json) · [Kết quả Ext-2](measurement-polarity-sketchy_2.json)

## Kết quả khi phải tự tìm nguồn bằng chứng

| Nguồn không dùng nhãn, đủ bảy chênh lệch | Ext-1 mAP@all | Ext-1 P@100 | Ext-2 mAP@200 | Ext-2 P@200 |
|---|---:|---:|---:|---:|
| Chính vector text của tên đứng đầu, qua template photo | 61,92 | 66,50 | 59,61 | 57,48 |
| Ảnh mà CLIP gán xác suất cao nhất cho tên đứng đầu | 68,00 | 68,94 | 63,34 | 62,28 |
| Ảnh Semantic Dot xếp hạng nhất cho sketch | 70,54 | 72,26 | 66,20 | 65,15 |

Khi chấm chính ảnh đứng nhất, dùng ảnh hạng hai làm tham chiếu để ảnh không thể tự cung cấp bằng chứng cho điểm của nó. Ảnh hạng nhất thuộc đúng lớp trong 70,19% và 64,79% truy vấn. Trên những truy vấn chọn sai lớp, mức giảm trung bình là 16,60 và 15,56 điểm AP. Ngay trong những truy vấn chọn đúng lớp, chênh so với Semantic Dot chỉ là +0,21 và −1,54. Chọn đúng ảnh hạng nhất vì chính sketch đã dễ là một yếu tố của phép phân nhóm này. Khi so hai nguồn cùng lớp trên **cùng nhóm sketch**, ảnh hạng nhất thấp hơn ảnh tham chiếu đã gán độc lập 1,37 điểm ở Ext-1 và 0,64 ở Ext-2. Khoảng tin cậy ở Ext-2 bao gồm 0. [Mã](semantic_measurement_unlabeled.py) · [Hai metric từng sketch và chỉ số ảnh đã chọn](measurement-unlabeled-full-kd.zip)

## Quyết định nghiên cứu

Mục tiêu còn mở là đọc từ chính một sketch cả chiều lẫn độ mạnh của bằng chứng mà CLIP sẽ nhận ra trong miền ảnh chụp. Bảy chênh lệch có giá trị khi biết lớp thật. Chưa có cơ chế không nhãn trong lượt này đạt +4–5 mAP. Vì vậy chưa chọn cấu hình nào để chấm TU-Berlin hay commit.

Hướng được giữ ở mức đề xuất là đo **bao nhiêu bằng chứng thị giác của một khái niệm cần thêm để CLIP đổi lựa chọn giữa hai khái niệm**. Trên một cặp đại diện có hai khái niệm cạnh tranh, tìm trước điểm hai khái niệm ngang nhau. Sau khi đưa sketch vào, đo độ dịch và kiểm tra xem nó có dự báo chênh lệch điểm trên ảnh độc lập tốt hơn CLIP gốc, một phép trộn 50/50, và dự báo tuyến tính từ chính các đầu vào hay không. Khi mượn hai cặp đại diện độc lập, kết quả cũng phải tái hiện. Chỉ đo đại lượng này cho một cặp từ chưa đủ xác lập lợi ích trên toàn gallery. Phần cần chứng minh là khả năng dùng phép đo để lấy bằng chứng xuyên miền từ nội dung riêng của sketch.

FREEDOM đã khai thác từ vựng và ảnh truy hồi để chuyển miền. Relative Representations đã dùng quan hệ với các mốc làm hệ tọa độ. MixDiff đã đo thay đổi đầu ra sau một phép nhiễu chung cho phát hiện mẫu ngoài phân bố. Việc dùng từ, mốc, hay phép trộn tự thân đều có tiền lệ. [FREEDOM, WACV 2025](https://openaccess.thecvf.com/content/WACV2025/papers/Efthymiadis_Composed_Image_Retrieval_for_Training-Free_Domain_Conversion_WACV_2025_paper.pdf) · [Relative Representations, ICLR 2023](https://arxiv.org/abs/2209.15430) · [MixDiff, ECAI 2024](https://journals.sagepub.com/doi/abs/10.3233/FAIA240724)

### Quy đổi độ dịch về cùng đơn vị CLIP

Gọi $v(X)$ là vector ảnh sau phép chiếu thị giác và trước chuẩn hóa L2 cuối của CLIP. Với hai khái niệm A và B, đặt $H(X)=v(X)^\top(t_A-t_B)$ từ hai prompt photo và $m(X)=H(X)/\lVert v(X)\rVert$. Tìm một ảnh chuẩn $V_*$ trên dải giữa hai ảnh đại diện sao cho khi thêm sketch $X$, đáp ứng cho A và B bằng nhau. Với tỷ lệ sketch $\alpha$, điều kiện là $H((1-\alpha)V_*+\alpha X)=0$. Phép đọc độ mạnh có dấu được đề xuất là

$$
\widehat m(X)=-\frac{1-\alpha}{\alpha}\frac{H(V_*)}{\lVert v(X)\rVert}.
$$

Đặt $M=(1-\alpha)V_*+\alpha X$. Phần đáp ứng vượt mô hình cộng tính bằng $\epsilon=H(M)-(1-\alpha)H(V_*)-\alpha H(X)$. Tại một điểm cân bằng chính xác, ta có $\widehat m(X)-m(X)=\epsilon/(\alpha\lVert v(X)\rVert)$. Do đó nếu việc đưa sketch vào chỉ cộng hai tín hiệu, phép đo trả lại biên CLIP nguyên bản của sketch dưới prompt photo. Đồng nhất thức này cho phép quy các cặp từ về một đơn vị mà không khớp hệ số trên Sketchy. Nó cũng chỉ rõ hiệu ứng nào có thể bị quy nhầm cho nội dung. Một dấu hiệu phi tuyến vẫn có thể do bố cục, màu hay hai ảnh chuẩn cụ thể. Để xác nhận cơ chế cần các đối chứng trên ảnh thật và kiểm tra với các ảnh đại diện độc lập.

Đã kiểm tra đối chứng affine bằng vector CLIP của các ảnh gốc, trên 256 sketch chọn seed 42 mỗi split. Trong 1.792 phép so mỗi split, 1.730 / 1.728 phép có điểm cân bằng nằm trong đoạn. Ở các phép hợp lệ, nếu lấy cosine của ảnh chuẩn thì độ lớn biên bị nhân với hệ số trung vị **1,265 / 1,259**, mặc dù quá trình trộn vector hoàn toàn tuyến tính. Thứ tự các biên trong cùng sketch bị đảo ở 158/5.040 và 169/5.031 phép so. Phép quy đổi trên tái hiện biên gốc với sai số tuyệt đối tối đa $4,17\times10^{-17}$ trên cả hai split. Thử nghiệm chỉ đưa từng ảnh gốc qua CLIP. Đáp ứng thực khi CLIP nhìn ảnh trộn và khả năng tăng mAP vẫn chưa được xác nhận. [Mã kiểm tra](semantic_affine_meter_null.py) · [Các vector biên, điểm cân bằng và phép so theo sketch](measurement-affine-null.zip)

Nếu áp dụng cùng bộ giải mã bảy chênh lệch, đối chứng affine trở về hàng đọc chính sketch dưới template photo. Để đạt Semantic Dot +4, một phép đọc ảnh thật phải hơn hàng này ít nhất **4,98 mAP ở Ext-1 và 7,20 ở Ext-2**. Mốc cho +5 lần lượt là 5,98 và 8,20. Mọi điểm cân bằng thiếu hoặc không duy nhất phải được tính vào độ bao phủ, rồi chấm tất cả sketch khi đánh giá phương pháp.

Thời gian trung vị cho CLIP ViT-B/32 trên một L4 là 9,48 ms cho batch một ảnh, 11,23 ms cho batch bảy ảnh và 74,80 ms cho batch 192 ảnh. Phép đo dùng 40 lần lặp sau 8 lần khởi động, dữ liệu FP16 đã nằm trên GPU. Thời gian toàn pipeline của phương pháp đề xuất vẫn chưa được đo. [Chi tiết phép đo](measurement-budget-encoder-cost.json)

Lượt kế tiếp tách được phần quan hệ giữa bảy từ đối thủ, kiểm tra riêng thông tin rò qua việc chọn cặp bằng nhãn thật và xác định MI-O ở CVPR 2023 là đối chứng trực tiếp cho biến thể đọc một ảnh tham chiếu. [Kết quả cập nhật](semantic_measurement_target.md) · [Thiết kế pilot](RIVAL_EVIDENCE_PROPOSAL.md)
