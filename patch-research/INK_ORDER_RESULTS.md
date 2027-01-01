# Nét quan trọng đến đâu khi chọn một token sketch?

**Dừng cách chọn patch thay đổi mạnh nhất khi xáo pixel.** Giữ nguyên vị trí và lượng mực của mỗi ô rồi phá cấu trúc bên trong làm giảm mạnh tỷ lệ nhận đúng lớp. Mức dịch chuyển của từng token lại không phân biệt tốt token đúng và token sai trên các sketch khó. Khi dùng trực tiếp để chọn một patch, điểm thấp hơn FP 18,70 và 14,28 mAP trên hai split.

[Giao thức ban đầu](INK_ORDER_PROTOCOL.md) · [Hậu kiểm AP](INK_ORDER_CHECK.md) · [Hậu kiểm chuyển nửa](INK_ORDER_TRANSFER.md) · [Mã và tái lập](INK_ORDER_REPLAY.md)

## Cấu trúc nét có ảnh hưởng đến nhận diện không?

[Thử nghiệm bỏ phiếu](CORETRIEVAL_RESULTS.md) cho thấy các cặp patch cùng đề xuất đúng lớp tập trung nhiều ở ô có nét. Tuy vậy, các ô trắng rất thường lặp lại một lớp sai trên nhiều photo. Ở đây giữ nguyên cả vị trí trên lưới và số pixel của từng màu, thay đổi cách chúng nằm cạnh nhau. Biến đổi dựa trên [Zhong và cộng sự, ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Zhong_Contrastive_Learning_Relies_More_on_Spatial_Inductive_Bias_Than_Supervised_ICCV_2023_paper.pdf#page=3). Phần kiểm tra cho SBIR là quan hệ giữa độ nhạy ở từng vị trí với kết quả truy hồi riêng của vị trí đó.

Mỗi lượt dùng một sketch RGB và cùng CLIP ViT-B/32 đóng băng. Chia ảnh 224 × 224 thành 49 ô. Sau 11 block, chiếu từng vector value theo FP. Dùng cosine với vector FP của từng photo, giữ nguyên gallery. Ở mỗi ô 32 × 32, xáo 1.024 vị trí pixel bằng cùng một hoán vị, seed 42, hoặc xoay 180° trong ô. Xoay giữ quan hệ láng giềng bên trong, vẫn có thể phá kết nối ở biên. Cả hai thay đổi đồng thời mọi ô. Mỗi token đã trao đổi thông tin với cả hình nên phản ứng tại một vị trí không đo riêng nét ở vị trí đó.

Đếm một ô có nét khi ít nhất một kênh màu khác 255. Mỗi ô truy hồi 200 photo trên toàn gallery. Xem là đúng khi lớp thật có số photo cao nhất duy nhất. Lấy tỷ lệ đúng trong các ô có nét của từng sketch, sau đó trung bình đều giữa các sketch. Đây là tỷ lệ phần trăm, khác với AP và khác với lấy trung bình gộp trên tất cả các ô.

| Split | Nhóm | Gốc | Xáo pixel | Xoay 180° | Xáo trừ gốc [95%] |
|---|---|---:|---:|---:|---:|
| Ext-1 | Toàn bộ | 52,95 | 4,26 | 8,91 | −48,69 [−55,00, −41,88] |
| Ext-2 | Toàn bộ | 47,91 | 6,26 | 11,83 | −41,65 [−47,60, −35,87] |
| Ext-1 | Khó | 10,38 | 7,25 | 5,93 | −3,13 [−8,04, +2,09] |
| Ext-2 | Khó | 12,78 | 4,50 | 4,08 | −8,28 [−12,51, −2,55] |

Nhóm khó được xác định sau khi xếp hạng, khi cả QG và QG bỏ từ chi phối đều không tìm thấy ảnh đúng trong top 200. QG là đối chứng dùng từ điển CLIP và lân cận photo. Không dùng QG để chấm điểm lựa chọn. Trên nhóm này, tỷ lệ lớp sai thường gặp ở [thử nghiệm trước](CORETRIEVAL_RESULTS.md) dẫn đầu trên ô có nét lần lượt là 6,48 / 6,38 / 13,96% cho bell và 4,20 / 6,53 / 17,37% cho door theo thứ tự gốc, xáo, xoay. Cả hai can thiệp đều có thể khiến ảnh khác phân bố tự nhiên. Kết quả chưa phân tách tác dụng của tính liên tục, hướng nét và ngữ cảnh giữa các ô.

## Độ nhạy có chọn được patch đúng không?

Điểm duy nhất là **1 − cosine** giữa token của ô gốc và token cùng vị trí của ảnh đã xáo pixel. Chọn giá trị lớn nhất trong các ô có nét. Lưu điểm và chỉ số trước khi chấm. Không dùng nhãn cho phép chọn này.

Chia gallery ngẫu nhiên thành hai nửa, mỗi vị trí truy hồi 100 photo trên từng nửa. Một vị trí dương phải có đúng lớp thật dẫn đầu duy nhất ở cả hai nửa, một vị trí âm phải lặp lại cùng lớp sai dẫn đầu duy nhất. Bỏ cặp không ổn định khỏi phép so. AUC trên thang 100 là xác suất vị trí dương được xếp cao hơn vị trí âm trong cùng sketch, tính nửa khi bằng điểm rồi trung bình đều giữa các sketch đủ cả hai loại. Chọn một vị trí đứng đầu thì vẫn chấm trên tất cả các sketch, gồm cả trường hợp không có dương.

| Split | Nhóm | Đủ cặp / tổng | Độ nhạy | Cosine FP | Nhạy khi xoay | Lượng mực | Trộn vector | Đều |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Ext-1 | Khó | 652 / 1.228 | 49,14 | 53,24 | 54,21 | 52,51 | 52,65 | 50 |
| Ext-2 | Khó | 909 / 1.437 | 53,99 | 56,16 | 53,52 | 55,41 | 54,76 | 50 |
| Ext-1 | Toàn bộ | 12.472 / 14.179 | 61,47 | 84,22 | 65,24 | 63,59 | 75,11 | 50 |
| Ext-2 | Toàn bộ | 11.308 / 12.694 | 60,03 | 76,75 | 60,91 | 60,67 | 69,59 | 50 |

- So với 50 ở nhóm khó, chênh lệch là −0,86 [−4,10, +2,51] và +3,99 [−0,80, +7,49]. So với cosine FP là −4,11 [−7,57, +0,14] và −2,18 [−6,01, +3,54]. Khi ghép mỗi dương với âm có lượng mực gần nhất, AUC của độ nhạy là 47,09 và 52,82.
- Khi chỉ dùng nửa A hoặc chỉ dùng B để xác định nhóm khó, AUC của độ nhạy là 48,61 / 48,47 ở Ext-1 và 53,50 / 53,44 ở Ext-2. Cosine FP lần lượt đạt 52,67 / 53,21 và 55,91 / 55,41. Vẫn cần cả hai nửa để xác định dương và âm.
- Cột trộn dùng nhãn vị trí gốc, áp cùng ma trận trộn vào vector trước và sau can thiệp, lấy trung bình kết quả ba seed 42, 43, 44. [Ràng buộc hình học](PATCH_IDENTITY.md) áp dụng cho vector gốc. Khi xác định lại dương và âm theo từng phép trộn, còn 362 và 493 sketch khó đủ cặp ở cả bốn trường hợp. AUC thật so với trộn là 48,89 so với 58,21 và 52,23 so với 59,25. Đây là nhóm con có điều kiện.
- Tỷ lệ chọn trúng dương trong toàn bộ nhóm khó là 7,90% và 12,73%. Chọn đều có kỳ vọng 9,17% và 11,48%. Chọn theo cosine FP đạt 8,22% và 14,41%, theo lượng mực đạt 8,06% và 15,31%, theo độ nhạy khi xoay đạt 10,67% và 15,38%. Không đạt điều kiện phát triển trên split nào.

## Khi đo trực tiếp bằng AP

Đã ghi [kế hoạch hậu kiểm](INK_ORDER_CHECK.md) sau khi đọc AUC Ext-1. Chấm lại từng vị trí trên toàn gallery. Mỗi vị trí chọn theo độ nhạy chỉ dùng token **ảnh gốc** để truy hồi. Cột chọn đều là AP kỳ vọng nếu chọn đều một ô có nét. Hai cột cuối dùng nhãn để lấy AP cao nhất ở từng sketch, không cho phép giữ FP.

| Split | Nhóm | FP | Độ nhạy | Gần FP nhất có nét | Chọn đều có nét | Trần 49 ô | Trần chỉ có nét |
|---|---|---:|---:|---:|---:|---:|---:|
| Ext-1 | Toàn bộ | 69,16 | 50,45 | 66,94 | 43,80 | 83,16 | 82,52 |
| Ext-2 | Toàn bộ | 64,69 | 50,41 | 63,26 | 44,72 | 85,97 | 84,96 |
| Ext-1 | Khó | 12,44 | 11,11 | 12,62 | 11,61 | 41,87 | 38,73 |
| Ext-2 | Khó | 14,66 | 14,93 | 16,86 | 14,25 | 53,25 | 50,46 |

Ext-1 báo mAP@all và Ext-2 báo mAP@200. Trên toàn split, độ nhạy hơn chọn đều +6,66 [3,59, 9,62] và +5,68 [2,77, 8,54], nhưng kém cosine FP −16,49 [−19,50, −13,71] và −12,85 [−16,28, −9,59]. Trên 13.197 và 10.896 sketch có ít nhất một patch vượt FP, độ nhạy lấy được một trong ba hạng AP cao nhất ở 24,62% và 23,05%, so với 40,57% và 33,50% của cosine FP. Tính cả trường hợp đồng hạng tại hạng ba.

**Tiêu chí đúng lặp có thể bỏ sót patch tốt.** Trên nhóm khó có patch vượt FP, chỉ giữ ô có nét còn giữ được ít nhất một patch tốt nhất ở 911/1.219 (74,73%) và 1.177/1.425 (82,60%). Yêu cầu thêm đúng lặp làm tỷ lệ này còn 551/1.219 (45,20%) và 780/1.425 (54,74%). Có 568 và 517 sketch trong hai mẫu mà không ô có nét nào lặp lớp đúng, dù vẫn có patch vượt FP. Điều này hạn chế cách dùng AUC nêu trên để đại diện cho truy hồi.

Ở nhóm khó có ít nhất một dương (652 và 910 sketch), trần AP khi chỉ chọn trong các dương là 59,46 và 66,56. Trần từ mọi ô có nét trên chính các sketch đó là 59,87 và 66,94. Phần chênh nhỏ khi đã có ứng viên đúng cho thấy cần báo cả số sketch có dương. Không thể ngoại suy kết quả của nhóm này cho các sketch còn lại.

## Có bỏ sót thông tin ở các ô trắng?

Nếu biết nhãn và chấm trên cùng gallery, bỏ tất cả ô trắng làm giảm trần 0,64 [0,41, 0,94] và 1,01 [0,62, 1,50] điểm trên toàn split. Ở nhóm khó, chênh lệch là 3,15 [1,80, 5,21] và 2,79 [1,34, 5,66]. Có 308/1.228 và 249/1.437 sketch khó mà mọi ô đạt AP cao nhất đều trắng.

Để kiểm tra lợi thế có tồn tại trên photo khác, dùng [phép chuyển nửa](INK_ORDER_TRANSFER.md). Chọn bằng **AP có nhãn ở nửa nguồn** trong 49 ô hoặc chỉ các ô có nét, cùng ưu tiên ô có nét nếu hòa. Đánh giá nguyên hai vị trí trên nửa đích. Xác định nhóm khó chỉ từ hai danh sách ở nguồn. Ext-1 dùng AP trên cả nửa đích. Ext-2 dùng AP@100. Đây là so sánh hai cách chọn có nhãn, không so trực tiếp điểm với mAP toàn gallery.

| Split | Nguồn → đích | Sketch khó | Nguồn chọn trắng | Trắng thắng / hòa / thua trên đích | AP đích với 49 | AP đích chỉ nét | Hiệu [95%] |
|---|---|---:|---:|---:|---:|---:|---:|
| Ext-1 | A → B | 1.292 | 329 | 311 / 0 / 18 | 42,02 | 38,83 | +3,19 [1,74, 5,35] |
| Ext-1 | B → A | 1.332 | 321 | 312 / 0 / 9 | 42,02 | 39,03 | +2,99 [1,79, 4,78] |
| Ext-2 | A → B | 1.524 | 263 | 181 / 3 / 79 | 50,33 | 49,03 | +1,30 [0,49, 2,87] |
| Ext-2 | B → A | 1.496 | 258 | 174 / 4 / 80 | 47,81 | 47,42 | +0,39 [−3,34, 3,13] |

Khi bỏ khỏi đích 5 và 25 photo trùng từng byte vector FP với nguồn, các chênh lệch lần lượt là +3,19, +2,99, +1,31 và +0,41. Trên nhóm khó cố định từ toàn gallery, giữ nguyên mọi photo, chênh lệch là +3,18, +3,11, +1,21 và +0,10. Trên toàn bộ các sketch, các chênh lệch là +0,64, +0,64, +0,40 và −0,62. Khoảng 95% của cả hai chiều trên toàn Ext-2 đều chứa 0.

**Chưa đủ bằng chứng về lợi ích chung khi giữ ô trắng.** Không đạt yêu cầu cả bốn cận dưới dương trên nhóm khó. Hai nửa dùng chung tập lớp và hai chiều dùng chung sketch. Số ứng viên thay đổi khi loại ô trắng. Kết quả không xác định khả năng một ô trắng bất kỳ nhận diện đối tượng, cũng chưa xác định được một token có đang lưu thông tin từ vùng khác hay không.

### Vì sao hai chiều ở Ext-2 khác nhau?

[Phân rã sau khi thấy kết quả](INK_ORDER_CLASSES.md) dùng lại đúng các vị trí nói trên. Cột cuối chỉ mô tả độ nhạy đối với một lớp đã biết từ ảnh hằng. Bảng chính phía trên giữ nguyên tất cả lớp.

| Nguồn → đích, nhóm khó | Số lớp có hiệu AP dương | Hiệu P@100 | Hiệu AP khi bỏ riêng lớp thường gặp [95%] |
|---|---:|---:|---:|
| Ext-1 A → B | 25/25 | +4,08 | Bỏ bell, +3,15 [1,68, 5,36] |
| Ext-1 B → A | 25/25 | +3,62 | Bỏ bell, +2,95 [1,74, 4,75] |
| Ext-2 A → B | 16/21 | +1,35 | Bỏ door, +1,08 [0,38, 2,34] |
| Ext-2 B → A | 17/21 | +0,65 | Bỏ door, −0,01 [−3,97, 2,29] |

Ở Ext-2 B → A, trong 34 sketch khó thuộc lớp scissors có 31 lần vị trí trắng thắng nghiêm ngặt ở nguồn. Cả 31 đều thua trên đích, trong đó 21 trường hợp chỉ vị trí có nét tìm được ít nhất một photo đúng trong 100 hạng đầu. Tính trên 34 sketch, chênh lệch là −58,36 AP@100 và −46,32 P@100. Hướng ngược lại có 38 sketch khó của lớp này, 8 lần chọn trắng và 7 lần thắng trên đích. Các nhóm được xác định theo nửa nguồn nên thành phần sketch có thể khác. Kết quả cho thấy một số ít lỗi lớn có thể làm thay đổi trung bình, dù vị trí trắng thắng nhiều lần hơn thua. Chưa xác định được nguyên nhân riêng của lớp scissors.

Tại Ext-1, hiệu dương ở cả 25 lớp trong mẫu và vẫn còn khi bỏ bell. Đây là quan sát về lựa chọn bằng nhãn trên nửa nguồn. Không có kiểm định riêng cho từng lớp. [Theo lớp Ext-1](patchstudy/ink_classes_1.json) · [Theo lớp Ext-2](patchstudy/ink_classes_2.json)

## Quyết định nghiên cứu

Dừng chọn theo biên độ thay đổi của token và không điều chỉnh hướng điểm, ngưỡng mực hoặc layer. Phép đo này cũng không ủng hộ việc coi mọi vị trí không có mực là vô dụng. Trước khi đề xuất bộ chọn mới, cần phân biệt một token mang thông tin đặc thù của sketch với một token chủ yếu lặp thiên lệch vốn có của vị trí hoặc gallery. Dữ liệu hiện tại cho thấy cả rủi ro bỏ sót lẫn rủi ro chọn sai. Chưa có cách phân biệt hai trường hợp khi thiếu nhãn.

Bộ chọn theo gallery [đã có](README.md) đạt 74,36 / 69,80, hơn FP 5,20 / 5,10 điểm trên hai split phát triển. Mở rộng trực tiếp bằng tâm photo đạt 78,67 / 69,25 nên lợi thế riêng của bước chọn patch chưa thuyết phục. Đợt này chưa có cải thiện mới hoặc bằng chứng đủ để công bố một cơ chế mới. Chưa dùng TU-Berlin.

## Kiểm chứng

Các khoảng 95% dùng 10.000 lượt bootstrap ghép cặp theo lớp, seed 42. Hai split Sketchy đã dùng nhiều lần để phát triển, có bốn lớp chung. Các hậu kiểm mô tả chưa hiệu chỉnh cho nhiều phép so.

- Đối chiếu RGB hai phép biến đổi và ánh xạ ngược trên đủ 49 ô. Kiểm tra bằng vòng lặp độc lập 7.196 phép so AUC, gồm ghép gần lượng mực và hòa. Xem [kiểm tra nhỏ](patchstudy/ink_test.py).
- Xác nhận lại 282.240 danh sách top 200 gốc và trộn lấy mẫu trên cả hai split. Mã hóa lại từng ảnh đơn ở 9 sketch mỗi split, gồm gốc và hai biến đổi, sai khác tối đa dưới 0,0000022 mỗi tọa độ. Tính lại AUC và tỷ lệ chọn đúng bằng NumPy trên toàn bộ và nhóm khó, sai khác dưới 0,000005 điểm.
- Đối chiếu 192 thứ hạng mẫu với KD-SBIR, sai khác AP dưới 0,000023 điểm. Mốc FP và trần 49 ô khớp [lần đo trước](PATCH_IDENTITY.md). Chuyển nửa có quyền chọn FP khớp [mốc chuyển trước](RIVAL_RESULTS.md) trong 0,005 điểm. Đối chiếu lại số sketch, các chênh lệch, số lần thắng / hòa / thua và tổng theo lớp bằng [mã kiểm toán ngoại tuyến](patchstudy/ink_audit.py).
