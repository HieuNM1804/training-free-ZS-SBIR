# Phân biệt các ảnh cạnh tranh bằng patch sketch

**Quyết định.** Dừng cách dùng chính patch làm đảo thứ tự để kiểm chứng từng cặp cạnh tranh. Ở cả hai split, mAP thấp hơn QG trên toàn gallery và ở cả hai chiều tách gallery. Khi mỗi sketch được đổi cùng số cặp, patch thật cách đối chứng trộn dưới 0,01 điểm mAP. Kết luận chỉ áp dụng cho cách tạo và kiểm chứng cặp này.

[Giao thức trước khi chạy](RIVAL_PROTOCOL.md) ở `0e288d95`. Sử dụng duy nhất OpenAI CLIP ViT-B/32 gốc, kết hợp encoder ảnh và từ của cùng checkpoint trong QG. Mỗi lần một sketch. Hai split đều đã được khảo sát, đánh giá là thăm dò.

[Kết quả chính](#kết-quả-chính) · [Thí nghiệm chuyển nửa](#patch-tốt-có-giữ-giá-trị-trên-các-photo-khác) · [Thay nhóm ảnh](#bộ-chọn-thất-bại-ở-đâu) · [Kết luận](#kết-luận-và-hướng-tiếp-theo) · [Tái lập](RIVAL_REPLAY.md)

## Kết quả chính

QG dùng CLS hiện tại của sketch đọc 49 key/value ở block cuối, giữ residual và MLP. Điểm là tích vô hướng giữa phân bố từ của sketch và chỉ mục photo. Với mỗi photo, chỉ mục gộp phân bố từ của 200 photo CLIP gốc gần nhất, loại chính nó, rồi bình phương và chuẩn hóa. Cả hai phía dùng cùng 32.875 mục từ của CLIP và hệ số logit 90. Chi tiết trong [báo cáo QG](COUNTEREVIDENCE.md). Tài nguyên này khác FP thuần thị giác.

Tạo một danh sách đối thủ bằng cách bỏ tọa độ từ đóng góp nhiều nhất cho top 200 của QG. Ghép các ảnh ra và vào top 200. Với mỗi cặp, chọn token sketch mà khi bỏ khỏi attention cuối khiến tỷ số điểm của đối thủ so với ảnh gốc lớn nhất. Chỉ đổi hai vị trí nếu đối thủ vượt ảnh gốc và chính token được chọn, đọc qua nhánh value của FP, cũng gần photo đối thủ hơn. Trước khi dùng nhãn chấm, lưu thứ tự toàn gallery, cặp, vị trí, tỷ số và hiệu cosine của tất cả đối chứng. [Mã tạo quyết định](patchstudy/ce_decision.py) · [Ext-1](patchstudy/ce_decision_1.json) · [Ext-2](patchstudy/ce_decision_2.json)

| Phương pháp | Ext-1 mAP@all | P@100 | Ext-2 mAP@200 | P@200 |
|---|---:|---:|---:|---:|
| FP | 69,159 | 76,854 | 64,692 | 61,531 |
| Bộ chọn 12/200/400 | 74,358 | 79,521 | 69,795 | 67,669 |
| QG | **84,047** | 83,576 | **77,655** | **76,897** |
| QG và kiểm chứng bằng patch | 83,962 | **83,655** | 77,599 | 76,803 |

Trên 14.179 sketch với 17.100 photo ở Ext-1 và 12.694 sketch với 12.552 photo ở Ext-2, mức tăng của cả hệ thống so với FP là +14,803 và +12,907. QG đã tăng +14,888 và +12,963 trước khi có bước kiểm chứng. Vì vậy mốc +5 so với FP không đo được đóng góp mới. [Mốc Ext-1](patchstudy/ce_base_1.json) · [Mốc Ext-2](patchstudy/ce_base_2.json)

| Split | Gallery | QG | Kiểm chứng | Δ mAP [95%] | Sketch AP tăng / giảm |
|---|---|---:|---:|---:|---:|
| Ext-1 | Đủ | 84,047 | 83,962 | −0,084 [−0,142, −0,037] | 515 / 531 |
| Ext-1 | Tách | 83,977 | 83,894 | −0,082 [−0,139, −0,036] | 572 / 547 |
| Ext-2 | Đủ | 77,655 | 77,599 | −0,056 [−0,318, +0,189] | 670 / 864 |
| Ext-2 | Tách | 77,638 | 77,595 | −0,043 [−0,295, +0,182] | 747 / 908 |

Tách gallery theo seed 42, lập chỉ mục độc lập với 100 lân cận, chọn từ trên A, tạo cặp và chấm trên B rồi đảo chiều. Lấy trung bình hai chiều trên mỗi sketch, xét AP toàn nửa ở Ext-1 và AP@100 ở Ext-2. Cả hai nửa có các lớp giống nhau. Hai split Sketchy có lớp trùng nhau. Khoảng 95% lấy từ 10.000 lần bootstrap ghép cặp theo lớp, seed 42, không hiệu chỉnh đa kiểm định. Đếm tăng giảm với dung sai 0,00001 AP. Khoảng ở Ext-2 chứa 0. Không kết luận tác động âm chắc chắn trên split này.

| Split | Gallery | Đã đổi | Sửa đúng | Làm sai | Δ mAP |
|---|---|---:|---:|---:|---:|
| Ext-1 | Đủ | 51.676 | 9.435 | 7.521 | −0,084 |
| Ext-1 | A → B | 25.206 | 4.417 | 3.596 | −0,077 |
| Ext-1 | B → A | 24.666 | 4.395 | 3.762 | −0,087 |
| Ext-2 | Đủ | 54.592 | 11.300 | 13.670 | −0,056 |
| Ext-2 | A → B | 26.350 | 5.442 | 6.295 | −0,032 |
| Ext-2 | B → A | 25.122 | 5.067 | 6.512 | −0,054 |

“Sửa đúng” đưa ảnh cùng lớp vào thay ảnh sai. “Làm sai” là chiều ngược lại. Các cặp còn lại giữ nguyên trạng thái liên quan ở hai vị trí. Ext-1 tăng 1.914 hit, tương đương +0,067 điểm P@200. Tuy vậy, đóng góp vào mAP của các sketch tăng AP là +0,046 và của các sketch giảm là −0,131. AP tính cả vị trí lẫn độ chính xác tích lũy ở từng ảnh đúng nên không thể dùng số hit để thay AP. Ext-2 mất ròng 2.370 hit, tương đương −0,093 điểm P@200, đóng góp AP lần lượt +0,454 và −0,510. Trong nhóm định nghĩa sau chấm bằng P@200 QG dưới 10%, AP tăng từ 17,744 lên 17,941 và từ 1,163 lên 2,824. Phần tăng này không bù được phần mất ở các sketch khác. Nhóm được xác định bằng nhãn.

[Mã chấm](patchstudy/ce_rivaleval.py) · [Ext-1](patchstudy/ce_rivaleval_1.json) · [Ext-2](patchstudy/ce_rivaleval_2.json)

## Giá trị của đúng vị trí

Các hàng dưới cùng dùng điều kiện đảo sau khi bỏ patch. Cột tự quyết định dùng dấu hiệu cosine riêng của từng hàng. Cột khớp số lần đổi giữ cùng số cặp với phương pháp thật **trong từng sketch** rồi lấy các cặp có hiệu lớn nhất, theo [quy định trước khi chấm](RIVAL_PROTOCOL.md) ở `8eb66d89`. Mỗi dòng đối chứng thay đúng bước kiểm chứng. FP toàn ảnh ở đây chỉ dùng so đối thủ với ảnh gốc trong từng cặp.

| Bằng chứng thị giác | Ext-1 tự quyết định | Ext-1 khớp | Ext-2 tự quyết định | Ext-2 khớp |
|---|---:|---:|---:|---:|
| Patch cùng vị trí | 83,96231 | 83,96231 | 77,59853 | 77,59853 |
| FP toàn ảnh | 83,77629 | 83,96223 | 77,20158 | 77,60722 |
| CLS CLIP gốc | 83,55325 | 83,96088 | 77,03462 | 77,58725 |
| Trung bình 49 vector | 83,55227 | 83,95943 | 76,65791 | 77,61986 |
| Tráo vị trí, không điểm cố định | 83,53069 | 83,95937 | 76,76960 | 77,60009 |
| Trộn khớp hình học, trung bình ba seed | 83,69564 | 83,96190 | 77,14126 | 77,60500 |
| Chỉ xét việc đảo sau xóa | 83,27293 | 83,96204 | 76,46744 | 77,73667 |

Đối chứng [trộn](PATCH_IDENTITY.md) giữ từng chuẩn, góc với FP, trung bình và moment bậc hai của các vector. Vị trí do can thiệp trên token thật vẫn được dùng để tra vector phía kiểm chứng. Do đó phép so sánh này đo lợi ích dùng đúng vector ở bước cuối. Tác dụng của can thiệp tạo cặp và quyết định số lần đổi là câu hỏi riêng.

| Patch thật trừ đối chứng cùng số lần đổi | Ext-1 Δ mAP [95%] | Ext-2 Δ mAP [95%] |
|---|---:|---:|
| FP | +0,00008 [−0,00155, +0,00168] | −0,00869 [−0,02924, +0,01009] |
| Tráo vị trí | +0,00295 [−0,00014, +0,00630] | −0,00156 [−0,05990, +0,04832] |
| Trộn | +0,00041 [−0,00124, +0,00214] | −0,00647 [−0,02265, +0,00907] |
| Trộn, tách gallery | +0,00052 [−0,00114, +0,00221] | −0,00849 [−0,02353, +0,00738] |

Chênh lệch lớn khi tự quyết định gần như biến mất khi khớp số lần đổi. Phép khớp dùng lại số lần đổi do patch thật xác định. Không thể từ kết quả đó suy ra toàn bộ xử lý patch là vô ích.

## Dư địa của cặp

Gốc là QG. Cột lý tưởng dùng nhãn chọn mọi cặp đưa thêm một ảnh đúng vào top K. Đây là phép đo chẩn đoán. Ở Ext-1, mỗi lần đưa ảnh đúng lên trên ảnh sai không giảm AP và các cặp rời nhau nên đây là trần AP cho các cặp đã cho. Ext-2 chia AP@K cho số hit tìm được trong K. Việc thêm hit có thể làm giảm AP@K. Cột lý tưởng chỉ tối đa số hit trên Ext-2.

| Split | Gallery | Cặp | Sửa được | Có thể làm sai | Gốc | Lý tưởng | Đổi hết |
|---|---|---:|---:|---:|---:|---:|---:|
| Ext-1 | Đủ | 1905807 | 109482 | 647882 | 84.047 | 84.950 | 74.566 |
| Ext-1 | A → B | 956733 | 53055 | 317668 | 84.099 | 84.962 | 74.805 |
| Ext-1 | B → A | 932407 | 53638 | 325217 | 83.854 | 84.733 | 74.267 |
| Ext-2 | Đủ | 1528472 | 126331 | 491143 | 77.655 | 82.237 | 64.870 |
| Ext-2 | A → B | 748691 | 59728 | 235069 | 77.791 | 82.111 | 65.576 |
| Ext-2 | B → A | 743233 | 57550 | 247526 | 77.485 | 81.723 | 64.074 |

Mốc +1 cho Ext-1 vượt trần +0,903 của tập cặp này. Mức mất tối đa tính theo số ảnh đúng vào top 200 lớn hơn số có thể sửa khoảng 5,9 lần và 3,9 lần. Không điều chỉnh cách tạo cặp sau khi thấy trần. Thí nghiệm tiếp theo kiểm định giá trị đọc đúng vị trí patch trong các cặp có sẵn.

[Mã](patchstudy/ce_rivals.py) · [Ext-1](patchstudy/ce_rivals_1.json) · [Ext-2](patchstudy/ce_rivals_2.json)

## Can thiệp ở lần đọc cuối

Giữ 11 block đầu. Từ một sketch, tính 49 trường hợp bỏ một key/value khỏi lần đọc cuối của CLS và một trường hợp gốc. Mỗi head được chuẩn hóa lại trên các vị trí còn lại. Cách tính này giữ thông tin của vị trí đã đi qua các block trước. Không diễn giải là xóa một nét bút.

Đã đối chiếu kết quả khi giữ nguyên 49 patch trên toàn bộ 26.873 sketch, sai lệch tuyệt đối lớn nhất theo tọa độ dưới 2,4 × 10⁻⁷. Kiểm tra thêm ba sketch trên mỗi split, từng trường hợp bỏ các vị trí 0, 18, 24, 48 và giữ nguyên. So với chạy attention trực tiếp sau khi bỏ key/value tương ứng, sai lệch tối đa dưới 1,2 × 10⁻⁷. Tổng cộng 1.316.777 biểu diễn bỏ một vị trí. [Mã](patchstudy/ce_retract.py) · [Ext-1](patchstudy/ce_retract_1.json) · [Ext-2](patchstudy/ce_retract_2.json)

Lần thử đầu dùng lô 96 cho bước xếp hạng, có 1.905.809 cặp Ext-1 thay vì 1.905.807 như lô 128 của giai đoạn 1. Dừng ở kiểm tra số lượng và không dùng đầu ra đó để chấm. Bản chạy chính dùng lô 128, giữ thứ tự ảnh và kiểm tra lại số cặp từng truy vấn. Gộp các truy vấn theo hàng khi nhân ma trận để tiết kiệm tài nguyên, không chia sẻ bằng chứng giữa sketch.

## Kiểm tra quyết định và giới hạn của tập cặp

Số cặp có thể sửa đúng được ký hiệu là G, số có nguy cơ làm sai là B, còn lại là những cặp có cả hai ảnh cùng đúng hoặc cùng sai. Đếm sau điều kiện xóa patch làm đảo thứ tự và trước bước xác minh thị giác. Với C cặp đủ điều kiện trong một sketch và đúng m lần đổi, số hit tăng kỳ vọng nếu chọn đều là m(G−B)/C. Nếu C bằng 0 thì m cũng bằng 0 và thay đổi bằng 0. Số hit tăng tối đa tại cùng m là

$$
\min(G,m)-\max(0,m+B-C).
$$

Giới hạn đạt được bằng cách lấy các cặp có lợi trước, tiếp theo là cặp trung tính, cuối cùng mới lấy cặp gây hại. Đây là giới hạn của precision, không thay thế AP. Phép kiểm tra này được bổ sung sau khi có kết quả ban đầu ở Ext-1. Nó phân biệt khả năng chọn cặp trong một sketch với việc xác định tổng số lần đổi cho sketch đó.

| Split | Cặp đảo | G | B | Sketch có cả G và B | Δ P@200 ngẫu nhiên | Thực tế | Tối đa cùng m |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ext-1 | 263.828 | 50.346 | 85.026 | 42 / 14.179 | +0,061 | +0,067 | +0,126 |
| Ext-2 | 254.422 | 55.315 | 93.018 | 93 / 12.694 | −0,102 | −0,093 | +0,012 |

Khi đã cố định số lần đổi theo từng sketch, chọn đúng cặp hơn ngẫu nhiên +0,007 [0,001, 0,014] và +0,008 [0,002, 0,015] điểm P@200. Dùng nhãn chọn hoàn hảo ở cùng số lần đổi chỉ còn thêm được +0,059 / +0,105 so với thực tế. Bỏ giới hạn m, nếu có nhãn và chỉ được chọn đổi tất cả cặp đủ điều kiện hoặc giữ nguyên một sketch, số hit tăng tối đa là max(G−B, 0) thay vì G khi được tự chọn từng cặp. Chênh lệch bằng min(G, B). Cộng theo sketch, quyết định chung cho mỗi sketch đã lấy lại 50.277 / 50.346 và 55.145 / 55.315 hit có thể cứu, tương ứng 99,86% và 99,69%. Ở hai chiều tách gallery tỷ lệ này vẫn trên 99,6%. Các cặp trung tính vẫn ảnh hưởng khi phải đổi đúng m cặp.

Nếu biết chính xác sketch nào sẽ tăng AP và được quyền bỏ qua toàn bộ thay đổi trên các sketch khác, mức tăng tối đa dưới từng hành động cố định là trung bình phần dương của ΔAP. Cột “mất” là độ lớn trung bình phần âm khi luôn thực hiện. Tất cả lấy mẫu số là tổng số sketch.

| Hành động cố định cho một sketch | Ext-1 tăng tối đa | Mất | Ext-2 tăng tối đa | Mất |
|---|---:|---:|---:|---:|
| Thực hiện quyết định patch thật | 0,046 | 0,131 | 0,454 | 0,510 |
| Đổi tất cả cặp đã đảo sau khi xóa | 0,395 | 1,169 | 2,084 | 3,271 |
| Đổi tất cả cặp ban đầu | 0,868 | 10,349 | 4,498 | 17,283 |
| Xếp lại toàn bộ bằng cùng phân bố đã bỏ từ | 2,506 | 21,451 | 4,814 | 17,665 |

Hai dòng cuối có cùng tập ảnh top K cho từng sketch, đã so sánh từng chỉ số trên cả 6 trường hợp. Khác biệt nằm ở thứ tự. Xếp lại toàn bộ có dư địa cao hơn, nhưng nguy cơ giảm AP rất lớn. Kết quả này củng cố việc dừng sửa từng cặp biên. Nó chưa cung cấp cách xác định an toàn lúc cần xếp lại.

[Giới hạn ở cùng số lần đổi](patchstudy/ce_locality.py) · [Ext-1](patchstudy/ce_locality_1.json) · [Ext-2](patchstudy/ce_locality_2.json) · [Phân rã theo sketch](patchstudy/ce_budget.py) · [Ext-1](patchstudy/ce_budget_1.json) · [Ext-2](patchstudy/ce_budget_2.json)

## Có tín hiệu phân biệt trong một sketch không?

Phân tích bổ sung sau khi biết kết quả. Với mỗi sketch có cặp sửa đúng lẫn cặp làm sai, tính xác suất hiệu cosine của một cặp có lợi lớn hơn của một cặp gây hại, cộng nửa điểm nếu hòa, sau đó trung bình đều theo sketch. Đây là AUC nhân 100, chỉ dùng nhãn khi đánh giá. Các cặp trung tính được bỏ qua. Có thể tính trước khi lọc vì đã lưu vị trí có tác động lớn nhất cho mọi cặp.

| Split | Tập cặp | Sketch / lớp | Thật | FP | Tráo vị trí | Trộn | Thật trừ trộn [95%] |
|---|---|---:|---:|---:|---:|---:|---:|
| Ext-1 | Trước lọc | 1.736 / 20 | 76,40 | 82,74 | 50,84 | 76,37 | +0,02 [−5,37, +5,44] |
| Ext-1 | Đã đảo | 42 / 10 | 67,16 | 60,06 | 57,68 | 62,87 | +4,29 [−4,55, +16,93] |
| Ext-2 | Trước lọc | 1.845 / 16 | 69,19 | 68,79 | 48,72 | 66,28 | +2,91 [−0,17, +5,97] |
| Ext-2 | Đã đảo | 93 / 11 | 65,97 | 58,14 | 54,75 | 61,34 | +4,63 [−4,05, +16,97] |

Trước lọc, vị trí thật vượt tráo vị trí +25,56 và +20,47 điểm AUC. Phép tráo còn thay đổi góc với FP tại vị trí được chọn. Đối chứng khớp góc và moment làm lợi thế thu hẹp mạnh. Khi chỉ xét các cặp đã đảo, mẫu đủ điều kiện rất nhỏ. Khoảng bootstrap chỉ dùng những lớp có sketch đủ điều kiện. Chưa chứng minh được giá trị riêng ổn định của đúng vector so với FP và đối chứng trộn.

## Khi cả hai top 200 cùng trượt

Trong 1.858 và 2.051 sketch mà QG không có ảnh đúng trong top 200, chỉ 630 và 614 có ít nhất một ảnh đúng đi vào sau khi bỏ từ. Sau điều kiện đảo còn 262 và 279. Bước kiểm chứng thị giác thực tế đưa được ảnh đúng vào cho 177 và 197 sketch. Với 1.228 và 1.437 sketch còn lại ngay từ bước tạo đối thủ, cả hai danh sách đều trượt. Dù biết nhãn cũng không thể cải thiện top 200 bằng bất kỳ hoán vị cặp nào trong tập đã tạo.

Đối chiếu đúng những sketch này với [kết quả chấm 49 patch riêng lẻ trên toàn gallery](PATCH_IDENTITY.md). Các cột lý tưởng cho phép dùng nhãn chọn tốt nhất giữa FP và 49 vector riêng cho từng sketch. Cột trộn lấy trung bình kết quả của ba phép trộn có cùng quyền chọn.

| Split | QG | FP | Bộ chọn 12/200/400 | Lý tưởng thật | Lý tưởng trộn | Chênh lý tưởng [95%] |
|---|---:|---:|---:|---:|---:|---:|
| Ext-1 | 12,60 | 12,44 | 13,06 | 41,90 | 33,01 | +8,89 [7,07, 10,71] |
| Ext-2 | 0,00 | 14,66 | 13,30 | 53,31 | 43,66 | +9,64 [6,57, 12,29] |

Ext-1 vẫn có AP khi ảnh đúng đầu tiên ở sau hạng 200. Với bộ chọn không nhãn cũ, chênh thật trừ trộn chỉ +0,41 [−0,43, +1,09] và −0,12 [−1,60, +1,09]. Nhóm này được nhận diện bằng nhãn sau khi chấm và thiên về các trường hợp QG thất bại. Không dùng kết quả có điều kiện để ước tính lợi ích triển khai.

[Mã đo AUC và nhóm trượt](patchstudy/ce_pairauc.py) · [Ext-1](patchstudy/ce_pairauc_1.json) · [Ext-2](patchstudy/ce_pairauc_2.json)

## Patch tốt có giữ giá trị trên các photo khác?

[Kế hoạch bổ sung](RIVAL_PROTOCOL.md) tại `7fb70dc8` sau phân tích nhóm trượt và trước khi chạy chuyển nửa. Chọn một chỉ số theo AP **có nhãn ở nửa nguồn**, dùng đúng chỉ số đó để xếp hạng toàn bộ photo nửa đích theo cosine FP. Đổi vai rồi trung bình hai chiều trên từng sketch. Cả tập 12 và tập 49 đều cho phép giữ FP, nên có 13 và 50 lựa chọn. Cột cũ dùng 12/100/200 với nửa nguồn không nhãn và phải chọn một patch. “Đích 49” chọn bằng AP của chính nửa đích, chỉ dùng đo giới hạn. Ext-1 đo AP toàn nửa, Ext-2 đo AP@100. Nhóm trượt trong bảng lấy từ hai danh sách gốc trên toàn gallery.

| Split | Tập | FP | Cũ | Nguồn 12 | Nguồn 49 | Nguồn 49 trộn | Đích 49 |
|---|---|---:|---:|---:|---:|---:|---:|
| Ext-1 | Tất cả | 69,20 | 74,34 | 81,89 | 83,22 | 79,07 | 83,32 |
| Ext-1 | Trượt | 12,50 | 13,15 | 36,18 | 41,94 | 33,04 | 42,01 |
| Ext-2 | Tất cả | 65,19 | 70,07 | 82,98 | 83,22 | 78,88 | 86,61 |
| Ext-2 | Trượt | 15,65 | 13,88 | 45,24 | 48,78 | 39,07 | 55,33 |

| Split | Tập | 49 thật trừ trộn [95%] | 49 trừ 12 [95%] | Nguồn chọn ngoài 12 |
|---|---|---:|---:|---:|
| Ext-1 | Tất cả | +4,14 [3,15, 5,22] | +1,33 [0,95, 1,73] | 12,33% |
| Ext-1 | Trượt | +8,90 [7,09, 10,72] | +5,76 [4,16, 7,99] | 37,17% |
| Ext-2 | Tất cả | +4,34 [3,13, 5,66] | +0,25 [−2,84, 2,25] | 17,09% |
| Ext-2 | Trượt | +9,71 [6,62, 12,53] | +3,54 [1,13, 5,96] | 27,49% |

Lợi thế của token thật so với trộn vẫn hiện diện khi tách photo dùng để chọn và chấm. Trong nhóm trượt, cả hai split đều mất thông tin khi chỉ giữ 12 patch gần FP. Trên toàn bộ Ext-2, mở 49 có tác dụng trái dấu theo chiều chia. Ở A → B đạt 84,38 thay vì 82,99, còn ở B → A đạt 82,07 thay vì 82,96. Không đủ bằng chứng để mở rộng ứng viên trên mọi truy vấn rồi kỳ vọng điểm tự tăng. Trên cả hai split, ngay trong 12 vị trí đã có khác biệt lớn giữa chọn theo nhãn nguồn và bộ chọn không nhãn.

[Mã chuyển nửa](patchstudy/ce_transfer.py) · [Ext-1](patchstudy/ce_transfer_1.json) · [Ext-2](patchstudy/ce_transfer_2.json)

### Xác định nhóm chỉ từ nửa nguồn

Kiểm tra độ nhạy được [ghi lại ở `ae32fdb9`](RIVAL_PROTOCOL.md) sau khi có số chuyển nửa Ext-1. Trên **nửa nguồn**, tính hai top 100 của QG và QG bỏ từ chi phối ở chính nửa đó. Giữ các sketch trượt cả hai, dùng AP nguồn chọn rồi chấm trên nửa đích. So thêm một lựa chọn có nhãn giữa FP và patch do bộ chọn cũ trả về. Hàng này có cùng quyền giữ FP với hai cột tiếp theo.

| Nguồn → đích | Số sketch | Cũ | Cũ hoặc FP | 12 hoặc FP | 49 hoặc FP | 49 thật trừ trộn [95%] |
|---|---:|---:|---:|---:|---:|---:|
| Ext-1 A → B | 1.292 | 13,20 | 15,96 | 36,11 | 42,04 | +8,74 [6,94, 10,54] |
| Ext-1 B → A | 1.332 | 13,66 | 16,44 | 36,41 | 42,05 | +8,82 [7,07, 10,48] |
| Ext-2 A → B | 1.524 | 14,12 | 20,01 | 46,11 | 50,36 | +9,84 [7,40, 12,47] |
| Ext-2 B → A | 1.496 | 13,27 | 18,91 | 44,54 | 47,68 | +9,45 [6,05, 12,45] |

Cho phép bộ chọn cũ giữ FP giải thích một phần chênh lệch. Vẫn còn 19,97–20,15 và 25,62–26,10 điểm AP để đạt mức có thể chọn trong 12 bằng nhãn nguồn. Mở rộng lên 49 giúp thêm 5,64–5,93 và 3,14–4,25 điểm trong nhóm này. Khoảng 95% cho 49 trừ 12 ở Ext-2 B → A là [−1,22, +6,44]. Mức tăng chưa nhất quán khi mở 49. Chênh lệch giữa 12 và cách cũ có quyền giữ FP có cận dưới dương ở cả bốn chiều.

[Mã nhóm nguồn](patchstudy/ce_source.py) · [Ext-1](patchstudy/ce_source_1.json) · [Ext-2](patchstudy/ce_source_2.json)

## Bộ chọn thất bại ở đâu?

Thí nghiệm thay nhóm ảnh đã ghi ở `64107257`. Giữ nguyên 12 patch, công thức chấm và cosine truy hồi. Tất cả các cách chọn trong bảng dưới phải trả một patch. Cố định m theo lớp ít ảnh nhất của nửa nguồn, tối đa 200. Lấy m ảnh đầu theo thứ tự tham chiếu cũ, hoặc m ảnh đầu thuộc đúng lớp, hoặc m ảnh đầu của lớp sai hay gặp nhất trong 200 ảnh tham chiếu cũ. Chỉ dùng nhãn nguồn. Cột AP nguồn chọn patch có AP cao nhất trên nguồn. Tất cả điểm báo cáo đo trên nửa đích. Đối chứng sai lớp giúp kiểm tra tác dụng của một nhóm thuần nhất nhưng nhầm đối tượng.

| Nhóm trượt ở nguồn | m | Tỷ lệ đúng nhóm cũ | Cũ | Đúng lớp | Sai lớp | Chọn theo AP nguồn | Phần lấy lại |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ext-1 A → B | 182 | 7,60% | 13,17 | 35,10 | 10,35 | 36,07 | 95,77% |
| Ext-1 B → A | 196 | 7,76% | 13,68 | 35,47 | 10,70 | 36,37 | 96,03% |
| Ext-2 A → B | 140 | 12,84% | 14,20 | 42,71 | 8,88 | 46,09 | 89,39% |
| Ext-2 B → A | 121 | 11,88% | 13,51 | 41,38 | 9,13 | 44,49 | 89,96% |

“Phần lấy lại” chia chênh giữa đúng lớp và cũ cho chênh giữa chọn theo AP nguồn và cũ, dùng trung bình trên cùng nhóm sketch. Mốc AP nguồn có thể khác mức tối đa ở đích. Hiệu khi thay bằng nhóm đúng lớp là +21,94 [18,74, 24,57] và +21,79 [18,62, 24,43] ở Ext-1, +28,51 [24,50, 33,10] và +27,87 [23,63, 32,98] ở Ext-2. Cả bốn cận dưới của chênh lệch so với mốc lấy lại 50% đều dương. Trên toàn bộ truy vấn, tỷ lệ lấy lại nằm trong 83,29–87,88%. Giữ lại m thay cho 200 làm điểm cũ thay đổi dưới 0,24 điểm trên các nhóm trượt.

Như vậy, dưới phép can thiệp đã xác định, cùng công thức chấm patch có thể tiến gần mức chọn theo AP nguồn nếu được cấp ảnh đúng lớp. Đây là chẩn đoán có điều kiện. Dùng nhãn để tạo nhóm đúng đã cung cấp trực tiếp thông tin mà truy hồi phải tìm. Tỷ lệ 89–96% không thể diễn giải là phần trăm lỗi của CLIP do một nguyên nhân hay mức tăng triển khai được.

[Mã thay nhóm](patchstudy/ce_reference.py) · [Ext-1](patchstudy/ce_reference_1.json) · [Ext-2](patchstudy/ce_reference_2.json)

### Cùng ảnh tham chiếu, dùng tâm nhóm để truy hồi trực tiếp

[Kế hoạch](RIVAL_PROTOCOL.md) tại `554e4160`. Lấy trung bình các vector FP photo của nhóm tham chiếu sau khi trừ trung bình nguồn và chuẩn hóa từng hàng. Chấm photo nửa đích đã chuẩn hóa theo cùng trung bình nguồn. Mỗi ô là AP của **patch / tâm**, trên nhóm trượt xác định bằng hai top 100 của nửa nguồn. Mỗi bên dùng đúng cùng m photo.

| Nguồn → đích | Nhóm cũ | Cấp đúng lớp | Cấp sai lớp |
|---|---:|---:|---:|
| Ext-1 A → B | 13,17 / 14,84 | 35,10 / 97,98 | 10,35 / 8,23 |
| Ext-1 B → A | 13,68 / 14,95 | 35,47 / 97,55 | 10,70 / 8,14 |
| Ext-2 A → B | 14,20 / 13,22 | 42,71 / 99,55 | 8,88 / 0,52 |
| Ext-2 B → A | 13,51 / 12,54 | 41,38 / 99,33 | 9,13 / 0,35 |

Tâm của nhóm đúng lớp gần như giải được bài toán. Tâm của nhóm sai lớp có kết quả rất kém. Trong điều kiện thứ hai, patch vượt tâm ở cả bốn chiều nhưng vẫn thua FP của chính sketch. Với nhóm cũ, patch giảm 1,67 và 1,27 AP so với tâm ở Ext-1. Tăng 0,98 và 0,96 AP ở Ext-2 với cả hai khoảng 95% chứa 0. Trên toàn bộ sketch, cùng xu hướng, chênh −4,48 / −4,64 ở Ext-1 và +2,09 / +1,15 ở Ext-2. Chưa có bằng chứng về lợi ích riêng nhất quán của bước chọn patch khi đã cấp cùng bằng chứng photo.

[Mã đối chứng trực tiếp](patchstudy/ce_directmean.py) · [Ext-1](patchstudy/ce_directmean_1.json) · [Ext-2](patchstudy/ce_directmean_2.json)

### Trộn ảnh đúng và sai có kiểm soát

[Kế hoạch](RIVAL_PROTOCOL.md) tại `05db0017`. Thay đổi tỷ lệ ảnh đúng trong cùng nhóm có kích thước m, làm tròn đến số ảnh gần nhất. Giữ nguyên lớp sai ở mỗi sketch. Mỗi ô dưới các tỷ lệ là AP của **patch / tâm**. Nhãn nguồn chỉ dùng tạo nhóm và chọn những sketch trượt. Điểm QG của bảng là trên nửa đích với từ chi phối không bị xóa. Nhóm trượt ở nguồn không nhất thiết trượt ở đích.

| Nhóm trượt ở nguồn | FP | QG | 25% đúng | 50% đúng | 75% đúng |
|---|---:|---:|---:|---:|---:|
| Ext-1 A → B | 12,60 | 12,94 | 13,92 / 20,03 | 21,68 / 45,35 | 31,60 / 92,34 |
| Ext-1 B → A | 12,97 | 13,00 | 14,00 / 19,80 | 21,96 / 45,69 | 32,06 / 92,72 |
| Ext-2 A → B | 16,37 | 0,23 | 13,15 / 1,96 | 23,45 / 32,05 | 36,00 / 98,08 |
| Ext-2 B → A | 15,18 | 0,18 | 12,21 / 1,21 | 21,62 / 27,73 | 34,68 / 98,31 |

| Toàn bộ sketch | FP | QG | 25% đúng | 50% đúng | 75% đúng |
|---|---:|---:|---:|---:|---:|
| Ext-1 A → B | 69,50 | 84,10 | 69,37 / 28,22 | 75,61 / 73,38 | 79,58 / 93,86 |
| Ext-1 B → A | 68,91 | 83,85 | 68,29 / 27,64 | 75,11 / 73,12 | 79,14 / 93,78 |
| Ext-2 A → B | 65,32 | 77,79 | 62,90 / 8,24 | 72,36 / 70,11 | 78,25 / 94,88 |
| Ext-2 B → A | 65,05 | 77,48 | 62,23 / 13,32 | 71,66 / 68,66 | 77,78 / 94,54 |

Ở tỷ lệ 50% trên **toàn bộ** sketch, patch cao hơn tâm 2,00–3,00 điểm nhưng cả bốn khoảng 95% đều chứa 0 và điểm thấp hơn QG. Trên **nhóm trượt**, patch thấp hơn tâm ở tỷ lệ đó trong cả bốn chiều. Ở tỷ lệ 25% trên Ext-2, patch vượt tâm nhưng thua FP. Không mức nào trong ba mức đã thử vượt đồng thời FP và tâm trên nhóm trượt trong cả bốn chiều. Không suy rộng sang mọi tỷ lệ hoặc mọi kiểu nhầm lớp. Nhóm nhân tạo chỉ chứa hai lớp và cùng thứ tự ưu tiên do hệ thống cũ cung cấp.

[Mã thay tỷ lệ](patchstudy/ce_purity.py) · [Ext-1](patchstudy/ce_purity_1.json) · [Ext-2](patchstudy/ce_purity_2.json)

## Kết luận và hướng tiếp theo

**Dừng đổi từng cặp ở biên top 200.** Không đạt mốc +1 mAP riêng đã đặt, không tăng điểm khi tách gallery, số cặp sửa đúng thấp hơn số làm sai ở Ext-2 và chưa vượt đối chứng trộn cùng số lần đổi. Kết quả dương về AUC so với tráo vị trí và mức tăng nhỏ về P@200 ở Ext-1 không đủ để đề xuất phương pháp. Chưa có cơ sở tuyên bố tính mới đủ cho bài báo.

**Dừng chỉnh công thức chọn patch theo một nhóm ảnh do FP tạo.** Dùng nhóm đúng lớp giúp bộ chọn cũ tiến gần lựa chọn theo AP nguồn. Tuy nhiên khi có nhóm đủ tốt, tâm nhóm thường đã là truy vấn mạnh hơn. Khi nhóm sai nặng, bằng chứng từ photo lại hướng bộ chọn về phía đối tượng sai. [Phép thử trước về chọn và chấm vùng theo từng phần gallery](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/bda5a7c538331cd754500d860bab277dd78bac6d/docs/results/gallery-stable-region-evidence/README.md) cũng không cho lợi thế mAP nhất quán. Chỉ tách gallery chưa tạo ra đóng góp mới.

**Câu hỏi còn đáng thử là liệu patch có tìm ra cách hiểu thứ hai trước khi cố định nhóm ảnh tham chiếu hay không.** Trong nhóm trượt, lợi thế chọn có nhãn của 49 vector thật so với trộn vẫn khoảng 9 AP khi chấm trên photo khác. Mở rộng ứng viên đơn thuần không giải quyết bước chọn. [Theo dõi vị trí nét khi dịch lưới](patchstudy/strokegrid_report.md) và [đổi danh sách theo độ lệch điểm](PATCH_SKEW.md) cũng đã thất bại.

Phép đo nên làm tiếp là cho từng patch đề xuất photo trên toàn gallery, trước khi nhìn vào danh sách của FP hoặc QG. Kiểm tra một giả thuyết duy nhất, liệu nhiều token thật hơn dự kiến cùng chỉ về một nhóm ảnh đúng bị QG bỏ lỡ hay không. Đối chứng là số lần cùng xuất hiện dưới phép trộn giữ chuẩn, góc với FP và moment của chính sketch. Cố định số đề xuất và số ảnh, kiểm tra khả năng tìm thêm ảnh đúng ngoài top của QG trên một nửa gallery rồi đo lại trên nửa còn lại. Dùng nhãn sau khi đóng băng đề xuất. Kiểm tra cả số nhóm sai nhất quán, vì một đối tượng sai có thể được nhiều patch cùng ủng hộ. Nếu độ phủ không vượt trộn và FP ở cả hai split, dừng trước khi thiết kế bộ chọn. Nếu vượt, vẫn phải so với truy hồi trực tiếp bằng chính nhóm vừa phát hiện, QG và các đối chứng ngang tài nguyên. Chưa có điểm triển khai hay tuyên bố ưu tiên cho giả thuyết này.

[Cách tái lập, sai số và kiểm tra độc lập](RIVAL_REPLAY.md) · [Mã kiểm toán](patchstudy/ce_audit.py) · [Hàm băm báo cáo gốc](patchstudy/ce_run_hashes.json)
