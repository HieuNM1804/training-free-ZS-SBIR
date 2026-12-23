# Bằng chứng chọn cơ chế truy hồi trên hai split Sketchy

Các phép đo dùng frozen OpenAI CLIP ViT-B/32 và seed 42. Baseline dùng 601 tên Open Images và một template mỗi miền. Các lượt chạy mới qua kernel Kaggle L4. Các tệp được lưu ở local cùng checksum và cấu hình.

## Phân rã mức tăng của 64-NN

| Cấu hình, cùng evaluator KD-SBIR | Ext-1 mAP@all | Ext-1 P@100 | Ext-2 mAP@200 | Ext-2 P@200 |
|---|---:|---:|---:|---:|
| Semantic Dot | 75,34 | 77,10 | 72,67 | 71,10 |
| Chỉ truyền phần điểm vượt hạng 65 | 75,69 | 77,28 | 73,27 | 71,19 |
| Chỉ truyền phần điểm cắt ngọn ở hạng 65 | 79,69 | 79,19 | 75,73 | 73,39 |
| 64-NN đầy đủ | 80,15 | 79,94 | 75,73 | 73,62 |

Gọi s là điểm của một sketch cho cả gallery và t là điểm hạng 65. Hai thành phần là h = max(s−t, 0) và b = min(s, t). Mỗi ảnh có cùng 64 láng giềng qua cosine ảnh CLIP, với toán tử trung bình W. Hai ablation lần lượt chấm Wh+b và h+Wb trên toàn gallery. Phân bổ mức tăng bằng trung bình hai thứ tự can thiệp cho b là +4,397 và +2,761 mAP, tương đương 91,57% và 90,34% tổng mức tăng. Thành phần b vẫn cho biết ứng viên nào nằm trên mặt bằng t. Kết quả cho biết phần vượt lên trên t của top 64 giải thích ít mức tăng. Cận xếp lại riêng top 64 chỉ là +0,369 và +6,500 mAP. Các điểm gốc và 64-NN được so với hai metric của từng sketch ở lượt trước. [Mã](score_levels.py) · [Ext-1](score-levels-sketchy_1.json) · [Ext-2](score-levels-sketchy_2.json) · [Tensor hai split](score-levels-per-query.zip)

## Thông tin về lớp khi chỉ quan sát một từ lấy theo xác suất CLIP

Mỗi split có 100 ảnh nguồn mỗi lớp. Dùng 50 ảnh nguồn mỗi lớp để chọn quy tắc và prior cho bài toán phân biệt một cặp lớp. Trên 50 ảnh còn lại, so quy tắc đã chốt với lỗi Bayes thực nghiệm nhỏ nhất của miền đối diện. Gộp các bản vẽ cùng ảnh nguồn với tổng trọng số bằng một rồi đảo hai nửa. Trên 2.500 và 2.100 ảnh nguồn, lỗi Bayes trung bình của sketch ở prior 50/50 cao hơn ảnh 5,70 và 6,39 điểm phần trăm. Với prior chọn trên nửa khám phá, sketch hơn ảnh ít nhất 1 điểm ở 8/300 và 6/210 cặp trên cả hai nửa. Ảnh hơn sketch ở 239/300 và 176/210. Hai chiều có thể xảy ra ở cùng một cặp với prior khác nhau.

Bốn lớp trùng giữa hai split. Với cả hai lớp trong cặp đều riêng cho split, template của baseline cho 5/210 và 2/136 cặp đạt ưu thế sketch. Cả năm cặp Ext-1 có horse, cả hai cặp Ext-2 có cabin. Khi cả hai miền dùng cùng template photo và cùng một góc nhìn, số cặp riêng đạt ưu thế sketch trên 1 điểm là 0/210 và 0/136. Kết quả này giới hạn cách diễn giải về tính đặc thù của bản vẽ. Phép thử đo một quan sát từ phân bố CLIP thực nghiệm. Nó chưa định lượng toàn bộ thông tin trong embedding hay trực tiếp đo AP. [Script](word_channel_test.py) · [Số liệu từng cặp và chia ảnh nguồn](word-channel-paired-sources.zip) · [So sánh biểu diễn qua bài toán quyết định, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/file/7e6f445a74cdb71931aac64f1e3f49c9-Paper-Conference.pdf)

## Dự báo tương phản giữa các vùng qua hai miền

Trên panel 64 ảnh nguồn mỗi lớp, ảnh cùng lớp khác vật thể được phân biệt với ảnh ngẫu nhiên khác lớp ở 57,88% và 56,77%. Ảnh nguồn đạt 64,25% và 61,38%. Trên cặp đúng/sai thực sự liền hạng sau khi loại ảnh nguồn, có 632/1.600 và 817/1.344 sketch đủ điều kiện. Tỷ lệ chọn đúng là 47,80% [40,49 · 54,73] và 53,75% [48,70 · 59,26]. Đối chứng tráo vùng từng từ đạt 50,12% và 48,62%. Cả hai split trượt tiêu chí đã khóa trước. Dừng hướng căn chỉnh tương phản từ qua bốn vùng. [Giao thức](regional_decision_diagnostic.md) · [Ảnh và kết quả](regional-diagnosis-objects.zip)

## Liên hệ giữa hai lựa chọn từ trên cùng ảnh

Hai prompt dùng cùng mạo từ. Lượt khám phá chọn một cặp từ làm lộ rõ nhất khác biệt về xác suất đổi lựa chọn của hai nhóm ảnh. Hai tần suất biên được đối sánh chính xác bằng đối chứng tráo độc lập danh tính ảnh giữa prompt. Trên nửa gallery giữ lại, chiều khác biệt tái lập 99,25% và 98,16%. Khi chính sketch trả lời câu hỏi, tỷ lệ chọn đúng ảnh từ quy luật ghép hai lần đọc là 58,01% và 58,31%. Đối chứng độc lập đạt 63,06% và 63,38%. Phần do ghép cùng ảnh làm giảm 5,05 [−7,92 · −2,23] và 5,07 [−8,72 · −1,34] điểm phần trăm. Chấm 5.291/14.179 và 7.800/12.694 sketch đủ điều kiện ở cùng hạng baseline, cân bằng ảnh nguồn, lớp và thứ tự đúng–sai ban đầu.

Nếu luôn trả lời rằng hai prompt giữ cùng lựa chọn, đối chứng độc lập đạt 64,57% và 64,02%. Chính các sketch thực đổi lựa chọn chỉ ở 9,39% và 7,87% phép thử sau cân bằng. Điểm của đối chứng độc lập cũng có thể xuất hiện khi query hầu như không đóng góp gì. Mức tái lập cao trong gallery chưa đủ để mang cơ chế qua miền. Dừng ở chẩn đoán này. [Giao thức](paired_word_choices_protocol.md) · [Mã](prompt_switch_test.py) · [Số liệu từng cặp cố định](prompt-switch-fixed-pairs.zip)

## Phân biệt với các hướng đã công bố

FreeDom tìm từ cho ảnh truy vấn qua truy hồi từ vựng và mở rộng bằng các ảnh tương tự. BASIC kết hợp hai điểm truy vấn thị giác và văn bản. STiTch ghép các caption đã tinh chỉnh với các ảnh đích qua chi phí vận chuyển hai chiều. Các phép kiểm tra ở trên hỏi một câu khác về tính đủ của thông tin trong biểu diễn và khả năng chuyển một quyết định trên ảnh sang quyết định trên bản vẽ. Kết quả hiện tại là bằng chứng chẩn đoán. Mục tiêu đóng góp thuật toán và chuyển giao sang TU-Berlin vẫn mở. [FreeDom, WACV 2025](https://cmp.felk.cvut.cz/~efthynik/freedom/freedom) · [BASIC, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/6391a02f02dc529cfa3f242fb4343c6a-Abstract-Conference.html) · [STiTch, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_STiTch_Semantic_Transition_and_Transportation_in_Collaboration_for_Training-Free_Zero-Shot_CVPR_2026_paper.pdf)

## Một câu hỏi phân biệt được hai nhóm ảnh có chuyển tới sketch?

Với hai ứng viên cố định, chỉ dùng một nửa ảnh lân cận để tìm từ và ngưỡng có khoảng cách Kolmogorov–Smirnov thực nghiệm lớn nhất giữa hai nhóm. Đo nửa ảnh còn lại rồi đảo hai nửa. Những tỷ lệ sau là tỷ lệ chọn đúng trên cặp kề nhau đã chọn khi biết nhãn, với thứ tự đúng/sai ban đầu, lớp và ảnh nguồn được cân bằng. Khoảng trong ngoặc là bootstrap 95% theo lớp.

| Ai trả lời câu hỏi | Ext-1 | Ext-2 |
|---|---:|---:|
| Ảnh giữ lại trong hai lân cận | 91,84% | 89,10% |
| Ảnh nguồn của sketch | 79,86% | 72,93% |
| Ảnh nguồn khác vật thể cùng lớp | 80,46% | 73,26% |
| Sketch đang truy vấn, dùng template drawing | 54,88% | 48,98% |
| Sketch lớp ngoài cả hai ứng viên | 49,70% | 45,15% |

Mức chênh giữa ảnh khác vật thể cùng lớp và sketch là +25,57 [20,59 · 30,60] và +24,28 [15,54 · 32,81] điểm phần trăm. Đây là khoảng trống khi **chuyển một quyết định trên ảnh sang bản vẽ**. Việc thay bằng ảnh cùng lớp dùng nhãn thật nên chỉ phục vụ chẩn đoán. [Giao thức](photo_question_protocol.md) · [Mã](gallery_question_transfer.py) · [Quyết định từng cặp](photo-questions-boundaries.zip)

Tôi kiểm tra thêm liệu có thể dịch ngưỡng sang miền sketch. Dịch chuyển đo bằng tương quan của cùng tên với 600 tên công khai khác trong hai miền chỉ tăng 0,04 điểm ở cả hai split. Dùng các cặp ảnh–bản vẽ ở lớp ngoài cả hai ứng viên để ước lượng trung vị độ dịch từng từ cho kết quả −0,06 [−5,69 · 5,16] và +7,22 [−2,37 · 17,65]. Ở lượt đối chứng còn lại, lấy một bản vẽ khác cùng ảnh nguồn để đo riêng độ dịch so với chính ảnh nguồn. Trên những nguồn có bản vẽ khác, mức tăng là +13,27 [8,57 · 17,99] và +17,42 [9,28 · 25,62]. Phép sau cần cả ảnh nguồn lẫn các bản vẽ cùng nguồn. Nó cho biết thông tin riêng của vật thể có thể giúp giải thích độ dịch, đồng thời vẫn để ngỏ cách tìm thông tin ấy cho một sketch độc lập. [Mã phép đo](question_scale_diagnosis.py) · [Kết quả từng cặp](question-scale-paired.zip)

## Có cần hai từ cụ thể để làm một quyết định ít phụ thuộc thang điểm?

Cùng tám danh từ được đề cử từ hai lân cận khi tìm điều kiện. So sánh dùng ngưỡng điểm, ngưỡng bách phân vị, hay chọn một tên tham chiếu để CLIP tự đặt hai tên vào thứ tự ngay trong từng ảnh. Hai prompt dùng chung mạo từ a. Khả năng phân biệt thấp hơn trong hai cách đọc trên gallery quyết định chọn cặp từ nào.

| Phép đọc trên mỗi sketch | Ext-1 | Ext-2 |
|---|---:|---:|
| Ngưỡng điểm tuyệt đối | 54,90% | 53,61% |
| Ngưỡng bách phân vị trong 601 từ | 62,82% | 56,31% |
| Hai từ, chọn dưới một prompt | 61,53% | 57,63% |
| Hai từ, yêu cầu cùng chiều ở hai prompt | 62,56% | 59,03% |

Thay sketch bằng lớp ngoài đạt 47,08% và 48,99%. Hiệu so với bách phân vị là −0,27 [−3,24 · 2,49] và +2,72 [−1,95 · 7,30] điểm phần trăm. Cả hai split trượt điều kiện để dùng một câu hỏi hai từ làm thuật toán riêng. Việc so thứ tự hai điểm trong cùng một mẫu có tiền lệ trực tiếp trong bộ phân loại Top-Scoring Pairs. Parikh và Grauman học thứ tự độ mạnh của cùng thuộc tính trên các ảnh. VisDiff dùng CLIP để đánh giá những mô tả giúp tách hai bộ ảnh. [Giao thức](ordinal_question_protocol.md) · [Kết quả và chỉ số đôi từ](ordinal-questions-full.zip) · [Geman và cộng sự](https://www.cis.jhu.edu/people/faculty/geman/publications/pdf/SAGMB_04.pdf) · [Relative Attributes, ICCV 2011](https://www.cs.utexas.edu/~grauman/papers/ParikhGrauman_ICCV2011_relative.pdf) · [VisDiff, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Dunlap_Describing_Differences_in_Image_Sets_with_Natural_Language_CVPR_2024_paper.html)
