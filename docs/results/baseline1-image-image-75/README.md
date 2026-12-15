# Baseline 1 kết hợp với ảnh–ảnh trên bộ dữ liệu gốc

**Đính chính về prompt.** [Mã hóa lại đủ 601 tên](../fixed-prefix-routing/README.md) xác nhận bảng đã lưu dùng `a sketch of a {t}.` và `a photo of a {t}.` Các số liệu dưới đây dùng chính bảng đó. Ký hiệu D hoặc draw trong mã cũ chỉ phía sketch.

Mục tiêu là cùng một cấu hình đạt ít nhất **75 mAP trên từng split**. Hai split Sketchy dùng để thăm dò và chọn cấu hình. Kết quả dưới đây đo trên toàn bộ sketch và toàn bộ gallery. Chưa có cấu hình trong bảng đạt 75 trên cả hai split Sketchy.

## Sau khi cho phép tuning B1

Pilot so 27 cặp (k, β), từ k = 1 đến toàn bộ 601 từ. k là số từ B1 giữ lại. β điều khiển độ tập trung của softmax trên các từ đó. Tại k = 1 mọi β cho cùng kết quả. Năm cặp được đưa vào lượt chấm toàn bộ hai split. B1, B1 + patch, B1 + patch chuẩn hóa và hai đối chứng có tín hiệu từ bổ sung đều được chấm ở cả năm cặp. Tất cả dùng chính hàm truy vấn B1 lịch sử. [Toàn bộ ablation k và β, kể cả mức tăng so với B1 cùng k và β](tuning.csv)

| Cấu hình | k | β | Ext-1 mAP@all | Ext-2 mAP@200 |
|---|---:|---:|---:|---:|
| B1 tốt nhất theo trung bình hai split | 601 | 30 | 68,4604 | 69,8868 |
| B1 tại cấu hình của nhánh ảnh | 16 | 30 | 67,6871 | 69,2927 |
| B1 + patch chuẩn hóa theo 4.096 mốc seen | 16 | 30 | 71,5083 | 71,9932 |
| Thêm phép chiếu riêng phía sketch trong tọa độ mốc | 16 | 30 | 71,6752 | 72,0061 |
| Đối chứng đổi hướng cùng góc riêng phía sketch | 16 | 30 | 71,4286 | 71,9887 |
| Đồng thuận từ bổ sung và chuẩn hóa cả hai nhánh, cấu hình có mAP trung bình cao nhất | 601 | 10 | 75,6030 | 72,5903 |

Ở cùng k = 16, β = 30, nhánh patch chuẩn hóa tăng **3,8212 / 2,7005** điểm so với B1. Khi k = 601, β = 10, hàng có đồng thuận từ đạt trung bình **74,0966**. Trên Ext-2, biến thể cùng công thức dùng k = 16, β = 10 đạt **72,6086** và đạt **75,3880** trên Ext-1. Mỗi cặp số trong báo cáo đều thuộc cùng một cấu hình.

## Can thiệp thị giác và novelty

Phép chiếu riêng sketch dùng các mốc để biểu diễn lại chính xác cosine thị giác ban đầu. Nó tính 4.096 điểm B1 giữa sketch và các photo mốc, sau đó triệt thành phần của vector thị giác cùng hướng với dãy điểm B1 đã trừ trung bình. Góc thay đổi theo sketch. Đối chứng cùng góc thay hướng triệt và giữ nguyên photo. So trực tiếp hướng theo B1 với đối chứng, mức chênh mAP là **+0,2466** trên Ext-1 và **+0,0174** trên Ext-2, với khoảng bootstrap 95% theo lớp **[−0,2208 đến 0,7696]** và **[−0,7944 đến 0,7597]**. Cả hai khoảng đều bao gồm 0. [Điểm, khoảng tin cậy và số đếm gán cặp](matched-angles.json)

Trong chẩn đoán ghép các sketch khác lớp nhưng cùng từ B1 đứng đầu, phép chiếu đúng hướng gán đúng 2.592/2.759 cặp trên Ext-1 và 2.810/3.049 cặp trên Ext-2. B1 + patch chuẩn hóa trước khi chiếu gán đúng 2.582 và 2.801 cặp. Hai split chỉ tăng thêm 10 và 9 cặp. Với k = 16, hai sketch cùng từ đứng đầu vẫn có thể nhận hai vector B1 khác nhau.

Biểu diễn bằng mốc thị giác chung và loại thành phần biểu diễn theo miền đã có tiền lệ. Phần có thể nghiên cứu ở đây là cô lập đúng phần thông tin thị giác bổ sung cho B1 dưới phép bảo toàn cosine, rồi kiểm tra bằng cùng một góc quay và các cặp sketch gây nhập nhằng. Các kết quả hiện tại chưa đủ để xem hướng triệt là một đóng góp chính ở mức hội nghị A*. [Moschella và cộng sự, ICLR 2023](https://arxiv.org/abs/2209.15430) · [Lyou và cộng sự, WACV 2024](https://openaccess.thecvf.com/content/WACV2024/papers/Lyou_Modality-Aware_Representation_Learning_for_Zero-Shot_Sketch-Based_Image_Retrieval_WACV_2024_paper.pdf)

## Số ảnh và ảnh trùng

Mỗi dòng trong manifest chính thức là một ứng viên truy hồi. Hai file có cùng nội dung vẫn có hai vị trí trong gallery và cùng tham gia tính AP. Đã đối chiếu SHA-256 của danh sách đường dẫn theo thứ tự với Baseline 1 lịch sử.

| Split | Sketch | Photo được chấm | Số dòng photo có byte giống một dòng trước | Số dòng bị loại |
|---|---:|---:|---:|---:|
| Sketchy Ext-1 | 14.179 | 17.100 | 12 | 0 |
| Sketchy Ext-2 | 12.694 | 12.552 | 47 | 0 |
| TU-Berlin Ext | 2.130 | 27.262 | 400 | 0 |

Các ngân hàng mốc seen gồm **4.096/4.096**, **22.398/22.398** và **53.150/53.150** dòng theo manifest tương ứng. Ngân hàng cuối gồm 76 lớp seen. Tên lớp chỉ quyết định ảnh nào thuộc split seen. Thuật toán nhận các vector ảnh và mã dòng. Một photo trong bộ 4.096 mốc có byte giống một ảnh trong tập đánh giá và đã được giữ đúng quy tắc. Bản thăm dò trước từng lọc theo byte ở bước dựng mốc. Bảng hiện tại lấy kết quả từ các ngân hàng đã khôi phục đủ dòng. [Đối chiếu manifest từng split và từng bộ mốc](original-rows.json)

## Ablation ở mốc k = 8, β = 30

B1 lấy 8 từ trong bộ 601 từ Open Images, dùng β = 30 để tạo vector text từ sketch. Gọi B là cosine giữa vector này và vector ảnh gốc của photo. Gọi V là cosine giữa hai vector tổng đóng góp của 49 patch ở block cuối của CLIP, mỗi ảnh có một vector riêng. Hai cột mAP dùng phần trăm.

| Cấu hình | Ext-1 mAP@all | Ext-2 mAP@200 | Trung bình mAP |
|---|---:|---:|---:|
| B1 | 66,6521 | 68,4434 | 67,5477 |
| Chỉ ảnh–ảnh qua patch | 62,7606 | 61,2435 | 62,0021 |
| 0,75 B + 0,25 V | 70,4872 | 70,5766 | 70,5319 |
| 0,75 B + 0,25 cosine patch đã chuẩn hóa từ 4.096 photo seen | 71,2289 | 71,8056 | 71,5173 |
| Chỉ độ đồng thuận giữa hai phân bố trên 601 từ | 74,2240 | 71,1543 | 72,6891 |
| Đồng thuận từ × (0,75 B + 0,25 V) | 75,0034 | 71,7738 | 73,3886 |
| Đồng thuận từ × (0,5 B + 0,5 V) | 75,4705 | 71,9646 | 73,7176 |
| Đồng thuận từ × kết hợp đã chuẩn hóa cả text–photo lẫn ảnh–ảnh theo 4.096 photo seen | 75,0380 | 72,3006 | 73,6693 |

Ở hàng chuẩn hóa riêng patch, mã trừ vector patch trung bình của các mốc rồi dùng hiệp phương sai của chúng để chuẩn hóa các hướng trước khi tính cosine. Điểm text B giữ nguyên. Mức tăng mAP so với B1 là **4,58 / 3,36 điểm**. Khoảng bootstrap 95% ghép cặp theo lớp lần lượt là **[1,46 đến 8,41]** và **[−0,25 đến 7,93]**.

Các hàng có đồng thuận từ dùng thêm hai phân bố. CLIP đọc sketch bằng prompt `a sketch of a {t}.` và photo bằng `a photo of a {t}.` trên cùng 601 từ. Tích vô hướng giữa hai phân bố softmax là hệ số nhân vào điểm truy hồi. Riêng hàng cuối còn áp hai biến đổi đối ngẫu lên vector text và vector photo. Chúng giữ tử số của tích vô hướng trước chuẩn hóa, đồng thời thay đổi mẫu số của cosine. Kết quả ở các hàng này phụ thuộc vào nhánh từ bổ sung. Công thức chia đều 0,5 dùng trực tiếp B và V, dù chương trình ablation đã nạp bộ 4.096 mốc để đánh giá các đối chứng trong cùng lượt.

Khi giữ k = 8, β = 30, quy tắc trung bình mAP hai split với trọng số bằng nhau xếp mức 75,4705 / 71,9646 trên mức 75,0380 / 72,3006. Trên Ext-1, giá trị chưa làm tròn của công thức giữ trọng số 0,75 và thêm đồng thuận từ là **75,00343351864716**. [Bảng đầy đủ, gồm precision và các đối chứng](ablation.csv)

## Kiểm chứng và phạm vi

Gói bằng chứng gồm 21 thí nghiệm có đủ hai split Sketchy, với 253 hàng đối chiếu, kể cả các lượt lặp lại đối chứng. Ở thí nghiệm so sánh tập patch của từng ảnh với tập patch của 4.096 photo seen, cấu hình dùng k = 16, β = 30 đạt **71,5300 / 71,4545**. Khi hoán vị patch giữa các mốc, kết quả là **71,3916 / 71,4305**. [Mã thí nghiệm](../../../experiments/direct_patch_correspondence/parts_study.py)

Các lượt chạy dùng OpenAI CLIP ViT-B/32 đóng băng trên Kaggle Tesla T4, seed 42. Mỗi sketch và mỗi photo được mã hóa riêng. Các mốc được dựng từ photo seen trước khi chấm. B1 được phát triển từ trước và hai split Sketchy đã tham gia lựa chọn phương pháp. Điểm Sketchy trong bảng là kết quả thăm dò. TU-Berlin dành cho phép đo sau khi khóa cấu hình.

Mỗi cặp kết quả trong bảng CSV được đối chiếu số dòng, thứ tự đường dẫn, SHA-256 mã nguồn và file metric, chỉ số của từng truy vấn cùng trung bình mAP và precision. Hai split phải dùng đúng cùng mã và cùng bộ mốc. CSV có thể chứa cùng một đối chứng chạy lại ở nhiều thí nghiệm. Cột số photo mốc ghi số dòng được nạp trong lượt chạy. Gói ZIP lưu các bảng pilot và full, cùng AP và precision theo từng sketch cho các cấu hình chính. [Biên bản kiểm tra](audit.json) · [Gói bằng chứng](evidence.zip) · [Kết quả B1 và nhánh patch đã khóa ở vòng trước, gồm TU-Berlin](../text-visual-fusion/README.md)

## Bố trí mã trên Kaggle

Mọi họ thí nghiệm dùng mã nguồn trong cùng nhánh Git. Khi tái lập, đặt các checkout riêng của commit này dưới `/kaggle/working/<tên dự án>` theo tiền tố của từng mục trong `sources` ở `audit.json`. Mỗi checkout có thư mục kết quả riêng. Cache ảnh và đặc trưng gốc dùng đường dẫn `/kaggle/working/text-query-visual-fusion/run`. Các lệnh dựng ngân hàng mốc và chạy sweep B1 thuộc checkout `fixed-photo-reference-sbir`. [Chương trình tạo cache gốc](../../../experiments/text_visual_fusion/run_kaggle.py) · [Dựng 4.096 mốc](../../../experiments/fixed_photo_reference/bank.py) · [Sweep B1](../../../experiments/fixed_photo_reference/b1_sweep.py)

Thí nghiệm tiếp theo đã đo những hướng mà B1 cho cùng đầu ra và ảnh hưởng của chúng đến truy hồi. [Kết quả trên cả hai split Sketchy](../query-cue-dependence/README.md)
