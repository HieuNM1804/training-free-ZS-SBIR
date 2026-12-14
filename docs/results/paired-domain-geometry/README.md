# Vì sao CLIP ghép đúng một cặp nhưng lại trả về cùng một photo cho hai sketch?

Trên Sketchy Ext-1 và Ext-2, CLIP ViT-B/32 có thể ghép đúng hai sketch với hai photo khác nhau trong **71,43% / 72,54%** trường hợp cùng lớp nếu buộc dùng mỗi ảnh đúng một lần. Khi mỗi sketch tự chọn một trong hai ảnh, cả hai cùng chọn một photo ở **82,39% / 82,04%** số cặp. Một photo có thể có điểm cao với nhiều sketch, lấn át tín hiệu nhận dạng từng vật thể.

Phần ưu tiên chung này giải thích vì sao một can thiệp lên MLP tăng tới 10,88 / 16,03 điểm mAP ở truy hồi ảnh–ảnh nhưng lại làm giảm mAP ở thử nghiệm với B1. Có hai yêu cầu riêng trong SBIR. Xếp photo cùng lớp lên trước ảnh khác lớp và xếp đúng ảnh mẫu lên trước những ảnh cùng lớp có thể thay đổi ngược chiều.

## Phép đo và prior art

Dùng toàn bộ 14.179 / 12.694 sketch, 17.100 / 12.552 photo theo thứ tự chuẩn, gồm các tệp trùng. Mã ảnh nguồn trong Sketchy xác định 2.500 / 2.100 photo có bản vẽ. Việc ghép được thực hiện để phân tích sau khi tính embedding. Không dùng ID, nhãn hay thống kê unseen để suy luận. Truy hồi một sketch luôn chấm toàn gallery. Các phép thử ghép đôi xét tất cả 8.029.420 / 7.693.378 cặp sketch có thứ tự với hai photo nguồn khác nhau trong cùng lớp và 192.928.738 / 153.362.588 cặp khác lớp. Mỗi bản vẽ có một dòng. Hai split có bốn lớp chung.

Đặt a = s(qᵢ,pᵢ) − s(qᵢ,pⱼ) và b = s(qⱼ,pⱼ) − s(qⱼ,pᵢ). Gọi M = (a+b)/2 là biên ghép đúng và D = (a−b)/2 là mức ưu tiên có dấu cho pᵢ. Nếu M > 0, tổng điểm ghép đúng cao hơn ghép chéo. Để từng sketch chọn được ảnh mẫu cần M > |D|. Nếu |D| > |M|, cả hai chọn cùng một ảnh. Phép so nhị phân chia nửa khi hòa. Trong phép đo giữa nhiều ảnh cùng lớp, dùng hạng trung bình khi hòa và tính trong top 10 nếu hạng trung bình nhỏ hơn 11.

[Where Compositionality Hides, mục 4.3](https://arxiv.org/html/2611.30538v1) đã có phép tách điểm 2×2 tương đương cho Winoground. Không tuyên bố phép tách này là mới. Trong SBIR với cosine đơn vị,

~~~text
M = (qᵢ − qⱼ) · (pᵢ − pⱼ) / 2
D = ((qᵢ − pᵢ) + (qⱼ − pⱼ)) · (pᵢ − pⱼ) / 2
~~~

Đẳng thức thứ hai do (pᵢ+pⱼ)·(pᵢ−pⱼ) = 0. Chỉ hình chiếu của chênh lệch miền lên hướng phân biệt hai photo mới trực tiếp thay đổi D. Trừ một vector cố định ở phía truy vấn trước tích vô hướng giữ nguyên M, nếu không chuẩn hóa lại từng truy vấn. Điều này cho phép kiểm tra riêng vai trò của D. [MA-SBIR, mục 3](https://arxiv.org/pdf/2401.04860) học biểu diễn ngữ nghĩa và mã miền, bổ sung căn chỉnh trực tiếp khi cần ghép đúng instance. Ở đây phép đo trên CLIP đóng băng phân biệt tín hiệu còn trong biểu diễn với thông tin thực sự đổi thứ hạng của một sketch.

## Khoảng cách tâm miền và khả năng phân biệt

Khoảng cách là độ dài trung bình vector chênh lệch theo nghĩa ‖mean(qᵢ−pᵢ)‖. Mỗi ô là Ext-1 / Ext-2. Từ block 1 đến 12, lấy CLS sau attention hoặc sau MLP, trừ trung bình 768 tọa độ của từng ảnh rồi chuẩn hóa L2. Hàng LN dùng LayerNorm cuối đầy đủ và chuẩn hóa L2 trước phép chiếu. Ở B1, q là truy vấn text k = 601, β = 30. Đây là những phép đọc riêng để định vị thay đổi, chưa phải can thiệp nhân quả.

| Phép đọc | Khoảng cách tâm | Ghép đúng M > 0 (%) | Cùng chọn một ảnh (%) | Cả hai chọn đúng (%) |
|---|---:|---:|---:|---:|
| CLS sau attention 8 | 0,689 / 0,678 | 70,37 / 71,62 | 90,30 / 89,87 | 7,87 / 8,45 |
| CLS sau MLP 8 | 0,393 / 0,387 | 64,89 / 65,35 | 92,57 / 92,17 | 5,60 / 5,97 |
| CLS sau attention 11 | 0,356 / 0,356 | 75,61 / 77,80 | 80,13 / 77,25 | 17,23 / 20,36 |
| CLS sau MLP 11 | 0,318 / 0,317 | 70,69 / 72,42 | 88,11 / 86,91 | 9,58 / 10,93 |
| CLS sau attention 12 | 0,569 / 0,579 | 73,73 / 75,70 | 78,16 / 78,19 | 18,45 / 18,96 |
| CLS sau MLP 12 | 0,626 / 0,634 | 73,26 / 74,99 | 75,69 / 74,05 | 20,55 / 22,43 |
| LN trước chiếu | 0,662 / 0,662 | 73,37 / 74,90 | 81,01 / 79,19 | 16,17 / 18,09 |
| CLIP gốc sau chiếu | 0,514 / 0,520 | 71,43 / 72,54 | 82,39 / 82,04 | 14,48 / 15,16 |
| Thông điệp patch cuối | 0,386 / 0,408 | 70,92 / 73,00 | 69,50 / 67,35 | 24,86 / 27,35 |
| B1 mạnh | 0,741 / 0,752 | 67,57 / 68,60 | 69,19 / 67,70 | 23,83 / 25,34 |

Phép chiếu 768→512 làm tâm hai miền gần nhau hơn nhưng tỷ lệ ghép đúng giảm 1,93 [1,51, 2,35] / 2,36 [1,87, 2,83] điểm phần trăm. Với B1, tỷ lệ ghép đúng giảm thêm 3,86 [2,41, 5,39] / 3,94 [2,36, 5,75] điểm so với CLIP gốc. Tỷ lệ cả hai sketch tự chọn đúng lại tăng **9,35 / 10,17** điểm.

Trong chẩn đoán giữ M cố định và trừ mean(qᵢ−pᵢ) bên truy vấn, tỷ lệ đúng lớp ở hạng nhất trên toàn gallery của CLIP gốc tăng từ 36,57 / 36,77 lên 75,31 / 65,78%. Với B1, thay đổi chỉ từ 75,04 / 69,76 lên 75,44 / 70,20%. Cách tính này cần các cặp thật trên tập đánh giá. Chỉ dùng nó để kiểm tra cơ chế.

[41 cách đọc trên Ext-1](results/geometry-sketchy_1.json) · [Ext-2](results/geometry-sketchy_2.json) · [Mã phép ghép](../../../tf_sbir/paired_domain_geometry.py)

## Tín hiệu gì giữ nguyên khi vật thể được vẽ lại?

Với mỗi cặp photo, chọn hai bản vẽ khác nhau của mỗi photo và tính M, D cùng M′, D′. Tỷ số E[DD′]/E[D²] là **95,29% [94,50, 96,00] / 95,49% [94,68, 96,17]**. Tỷ số tương ứng của M là 55,42% [42,23, 65,51] / 59,17% [43,94, 68,53]. Dùng đúng kỳ vọng qua các cặp bản vẽ phân biệt. Mỗi cặp photo được cân theo tích số bản vẽ gốc của hai ảnh. Chỉ một sketch ở Ext-1 không có bản vẽ thứ hai và không thể góp vào phép đo lặp lại. Mọi dòng đều có trong bảng truy hồi.

Với n bản vẽ của một photo, tích giữa hai phép đọc a và c ở hai bản vẽ khác nhau có trung bình (n mean(a)mean(c)−mean(ac))/(n−1). Từ công thức này, E[D²−DD′] = E[M²−MM′]. Cùng lượng biến thiên tuyệt đối do vẽ lại có thể tạo tỷ số rất khác nhau vì mẫu số khác nhau. Với CLIP gốc, E[D²] gấp khoảng 9 lần E[M²]. Tỷ số 95% tự nó không chứng minh lỗi do texture hoặc do MLP.

Theo [Gandelsman và cộng sự, mục 3](https://arxiv.org/html/2310.05916v4), phân rã residual CLS thành token đầu, 12 cập nhật attention và 12 cập nhật MLP. Trừ trung bình tọa độ từng hạng, dùng độ lệch chuẩn của CLS cuối, nhân gain và ma trận chiếu, thêm bias LayerNorm đã chiếu ở một hạng riêng rồi chia mọi hạng cho cùng độ dài đầu ra gốc. Tổng tái tạo embedding đơn vị với sai số tọa độ dưới 0,00001.

Thay q trong M bằng q của một hạng, giữ nguyên hướng đối chiếu pᵢ−pⱼ. Với D, thay cả q−p bằng chênh lệch của cùng hạng. Tỷ phần đóng góp có dấu là E[MₗM′]/E[MM′] hoặc E[DₗD′]/E[DD′]. Các MLP đóng góp **19,45% / 18,96% vào M lặp lại**, nhưng **36,80% / 36,62% vào D lặp lại**. Các attention đóng góp tương ứng 80,23% / 80,78% và 65,92% / 65,89%. Token đầu và bias giải thích phần chênh còn lại, có thể âm. Phép phân bổ tuyến tính này giữ nguyên các tương tác đã xảy ra trong mạng.

[Mã moment](../../../tf_sbir/redraw_components.py) · [Vét cạn mọi cặp của ví dụ nhỏ](../../../tests/test_redraw_components.py) · [Ext-1](results/repeat-sketchy_1.json) · [Ext-2](results/repeat-sketchy_2.json)

## Can thiệp có đối chứng trên toàn gallery

Giữ toàn bộ đường tính trong mạng đóng băng. Gọi U(x) là embedding đơn vị, L(x) là tổng các hạng đầu ra được chọn sau hai phép chuẩn hóa trên. Thay trực tiếp bằng normalize(U(x) − L(x) + mean_seen L). Trung bình được cố định từ 4.096 photo seen chưa gắn nhãn. Các attention về sau vẫn nhận tín hiệu MLP gốc. Đối chứng cùng góc phía sketch dịch vòng 137 tọa độ của hướng thay đổi rồi đặt góc bằng đúng góc can thiệp trên từng sketch. Đây là ablation về đóng góp trực tiếp. [ClearCLIP](https://arxiv.org/html/2407.12442v1) thay đường residual, attention và FFN ở block cuối cho định vị dày đặc. Mục tiêu phép thử hiện tại là đối chiếu đóng góp trực tiếp giữa các miền và giữa hai mức phân biệt.

| Hạng được thay | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 |
|---|---:|---:|
| Không thay | 30,161 / 41,414 | 36,176 / 33,657 |
| MLP trên sketch | 35,346 / 51,622 | 45,179 / 41,329 |
| MLP trên photo | **41,043 / 59,809** | **52,210 / 46,997** |
| MLP trên cả hai miền | 40,611 / 55,144 | 47,799 / 43,099 |
| Cùng góc phía sketch | 27,949 / 38,010 | 33,564 / 31,135 |
| Attention trên sketch | 6,669 / 7,598 | 8,801 / 6,509 |
| Chỉ MLP 12 trên sketch | 30,826 / 42,223 | 36,938 / 35,511 |
| MLP 1 đến 11 trên sketch | 34,634 / 50,026 | 43,395 / 39,581 |

Thay phía photo tăng **10,883 [8,530, 13,210] / 16,034 [11,157, 20,519]** điểm mAP trên 24/25 và 19/21 lớp có thay đổi dương. Tỷ lệ cả hai sketch cùng chọn một photo giảm 2,72 / 4,35 điểm. Tuy nhiên tỷ lệ tìm đúng photo nguồn trong 10 ảnh đứng đầu **nội bộ cùng lớp** đổi từ 3,07 / 2,82% xuống 2,49 / 2,43%. Chênh lệch −0,59 [−1,28, 0,04] / −0,39 [−1,05, 0,22] điểm phần trăm còn có thể bằng 0.

[Mốc cố định](results/reference.json) · [Can thiệp](../../../experiments/paired_domain_geometry/intervene.py) · [Ext-1](results/ablation-sketchy_1.json) · [Ext-2](results/ablation-sketchy_2.json)

## Mức tăng đến từ ưu tiên chung hay phân biệt tốt hơn?

Với mỗi sketch, lấy mọi chênh lệch điểm của hai photo trong gallery. Tách từng chênh lệch thành trung bình qua mọi sketch, sai khác trung bình lớp so với trung bình chung, sai khác trung bình nguồn so với lớp và sai khác từng bản vẽ so với nguồn. Bốn hạng trực giao khi cộng trên các sketch của mẫu hữu hạn. Bảng là tỷ lệ phần trăm tổng bình phương chênh lệch, tính chính xác bằng ma trận hiệp phương sai của các descriptor photo sau khi đã sinh điểm. Việc trừ trung bình từng hàng ở đây triệt mọi hằng số không thay đổi thứ hạng. Các cột mô tả tổng bình phương biên điểm, không phải phần trăm lỗi.

| Chênh lệch giữa hai photo | Chung | Theo lớp | Theo nguồn trong lớp | Theo bản vẽ |
|---|---:|---:|---:|---:|
| CLIP ảnh–ảnh | 77,89 / 73,87 | 13,95 / 17,10 | 2,94 / 3,26 | 5,22 / 5,77 |
| Thông điệp patch cuối | 22,38 / 20,31 | 53,80 / 56,98 | 8,63 / 8,49 | 15,19 / 14,22 |
| B1 | 6,44 / 4,78 | 65,50 / 67,23 | 10,04 / 9,61 | 18,03 / 18,37 |
| Thay đổi do can thiệp MLP photo với CLIP | **87,95 / 89,38** | 4,76 / 3,61 | 2,42 / 2,29 | 4,87 / 4,72 |
| Cùng thay đổi với B1 | **7,16 / 9,31** | 54,40 / 51,96 | 13,27 / 13,17 | 25,17 / 25,57 |

Dùng trung bình của truy vấn **ngoài lớp đang xét** để dự đoán thay đổi do MLP. Đo bằng 1 − tổng bình phương sai số / tổng bình phương thay đổi. Ở CLIP ảnh–ảnh đạt **87,54% / 89,01%**. Với B1 chỉ còn **2,41% / 3,95%**. Đây là đối chứng có nhãn. Thay vì giả sử mọi hiệu ứng theo photo bắt nguồn từ thu hẹp khoảng cách tâm, phép đo này kiểm tra cụ thể liệu các sketch không liên quan có dự đoán được cùng thay đổi thứ hạng hay không.

Trên pilot cố định 32 sketch mỗi lớp, cùng gallery đầy đủ, phân rã thay đổi điểm q·(p′−p) thành phần chung mean(q)·(p′−p) và phần còn lại. Hai hàng tách thành phần chỉ để chẩn đoán. B1 giữ k = 601 và β = 30. Chuẩn hóa lại photo được kiểm tra bằng hai đối chứng chỉ thay tử hoặc mẫu số cosine.

| Pilot mAP | CLIP Ext-1 / Ext-2 | B1 Ext-1 / Ext-2 |
|---|---:|---:|
| Ban đầu | 30,198 / 36,110 | 68,133 / 69,699 |
| Thay toàn bộ MLP trực tiếp của photo | 41,718 / 51,922 | 66,044 / 67,723 |
| Cùng góc, hướng tráo | 26,699 / 39,587 | 64,768 / 68,947 |
| Chỉ phần chung | 44,302 / 51,522 | 67,898 / 69,082 |
| Chỉ phần còn lại | 25,813 / 33,184 | 66,514 / 68,407 |
| Chỉ tử số | 39,192 / 53,549 | 65,619 / 68,232 |
| Chỉ mẫu số | 22,323 / 23,505 | 68,176 / 68,893 |

Mức giảm của B1 khi thay MLP là −2,09 [−4,22, −0,06] / −1,98 [−5,02, 1,01] điểm. Trên điểm ảnh–ảnh, riêng phần chung đã tái hiện gần hết lợi ích. Khi chỉ giữ phần riêng từng sketch, lợi ích biến mất. Một lời giải thích phù hợp là MLP thay đổi mức thu hút từng photo đối với hướng chung của sketch, còn B1 đã giảm phụ thuộc vào hướng đó. Các phép đo chưa tách nguyên nhân ở pixel như texture, nền hay hình dạng, cũng chưa chứng minh mọi MLP đều bất lợi.

[Phép tách chênh lệch](../../../tf_sbir/ranking_anova.py) · [Ext-1](results/anova-sketchy_1.json) · [Ext-2](results/anova-sketchy_2.json) · [Pilot Ext-1](results/probe-sketchy_1.json) · [Pilot Ext-2](results/probe-sketchy_2.json)

## Phạm vi và tái lập

Toàn bộ là phát hiện thăm dò trên Sketchy. Không đưa can thiệp giảm B1 sang TU. So sánh giữ CLIP ViT-B/32, ảnh gốc, số dòng và bộ mốc. Bản sao byte được giữ, kể cả một mốc có nội dung trùng một ảnh test. [Kiểm tra dữ liệu](../baseline1-image-image-75/original-rows.json). Các khoảng 95% dùng bootstrap ghép cặp theo lớp 5.000 lần với seed 42. Không xem hàng triệu cặp dùng chung sketch là các quan sát độc lập. Chưa hiệu chỉnh cho nhiều phép so sánh.

Hai Tesla T4 trên Kaggle. Sau khi stage và encode theo [quy trình chuẩn](../../../experiments/text_visual_fusion/run_kaggle.py), dùng các module trong [thư mục thực nghiệm](../../../experiments/paired_domain_geometry) theo thứ tự capture, study, redraw, reference, intervene, probe, ranking. Commit của capture là ac9dbb4. Các tệp còn lại ghi commit, nguồn và digest. Hai worker truy vết 52.089 đường dẫn Sketchy phân biệt giữa các split. Ở ablation đầy đủ, dùng phiên bản tính theo lô của KD-SBIR, đối chiếu một truy vấn mỗi 64 hàng với TorchMetrics 1.9.0 có sẵn trên Kaggle. Pilot đối chiếu mọi hàng. Đây là bảng chẩn đoán riêng, không thay đổi bảng mAP của [phương pháp chính](../local-lexical-agreement/README.md).

~~~powershell
python -m experiments.paired_domain_geometry.verify
python -m pytest tests/test_paired_domain_geometry.py tests/test_redraw_components.py tests/test_ranking_anova.py -q
~~~
