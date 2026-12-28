# Theo dõi ngưỡng 80 trên hai split Sketchy

Cùng một cấu hình phải đạt ít nhất 80 ở từng cột. Hai split đều dùng để phát triển. Mỗi hàng dùng một từ điển, cùng một CLIP ViT-B/32, một sketch RGB và chỉ mục photo độc lập giữ mọi bản trùng. Không dùng TU-Berlin. Dấu … là chưa kiểm chứng đủ dữ liệu.

## 28/12 · Phạm vi hiện hành

Theo phạm vi đã duyệt ngày 28/12, được sửa một hoặc cả hai phía và hàm điểm từng cặp. DD là đối chứng. Top 32 chỉ dùng chẩn đoán. Không dùng thống kê gallery.

## Toàn tập

| Cấu hình | Ext-1 @all | Ext-2 @200 |
|---|---:|---:|
| [Cosine CLIP gốc](P241/scores.csv) | 30.161 | 36.176 |
| [CLIP qua 32.875 từ](P241/scores.csv) | 74.313 | 72.871 |
| [Route ở photo](P241/scores.csv) | 75.072 | 74.345 |
| [Route ở hai phía](P241/scores.csv) | 76.469 | 73.458 |
| [Route, 20.931 tên](P243/scores.csv) | 77.222 | 71.608 |
| [Route, prompt drawing chung](P249/scores.csv) | 76.251 | 74.527 |
| [Chuyển ngữ cảnh qua token nội dung](P249/scores.csv) | 76.591 | 73.957 |
| [CLIP qua 601 tên](P253/scores.csv) | 74.518 | 72.056 |
| [Route qua 601 tên](P253/scores.csv) | 73.963 | 67.965 |
| [Giữ 601 tọa độ, giữ mẫu số gốc](P254/scores.csv) | 69.274 | 69.466 |
| [Query tự nhiên trên 49 patch, photo DD](P376/scores.csv) | 76.442 | 75.322 |

## Pilot

Chênh lệch so với Route chấm lại cùng mẫu, đơn vị điểm mAP. Mỗi split lấy 40 sketch mỗi lớp trên toàn gallery. P245 dùng mẫu khác P244.

- [P244 min](P244/README.md)  -0.985 / -0.314
- [P245 max](P245/README.md)  +0.398 / +0.424
- [P246 leverage](P246/README.md)  -0.225 / -0.483
- [P247 null](P247/README.md)  -29.130 / -20.076
- [P248 nounP](P248/README.md)  -0.091 / -0.345
- [P250 tilt](P250/README.md)  -0.216 / -2.441
- [P251 quotient](P251/README.md)  -0.169 / +0.376
- [P252 mass](P252/README.md)  -0.169 / -0.229
- [P255 collision](P255/README.md)  -0.172 / +0.037
- [P256 subject](P256/README.md)  -0.610 / -0.904
- [P257 exclusive](P257/README.md)  -1.654 / -1.002
- [P258 d10](P258/README.md)  -2.480 / -0.411
- [P259 K10](P259/README.md)  -0.520 / -0.582
- [P260 disjoint](P260/README.md)  -4.459 / -2.428
- [P262 phase](P262/README.md)  +0.454 / +1.518
- [P265 center](P265/README.md)  -0.094 / -0.113
- [P266 axis](P266/README.md)  -0.180 / -3.293
- [P267 aligned](P267/README.md)  -0.485 / +0.568
- [P268 ratio](P268/README.md)  -0.313 / -0.472
- [P271 referent](P271/README.md)  -13.260 / -12.190
- [P272 early](P272/README.md)  +0.558 / +1.497
- [P273 alias](P273/README.md)  -2.398 / -3.176
- [P275 local](P275/README.md)  -3.052 / -5.203
- [P278 ambiguity](P278/README.md)  -1.314 / -1.323
- [P281 reverseKL](P281/README.md)  -34.295 / -18.835
- [P282 polar](P282/README.md)  -9.348 / -9.030
- [P283 exclude](P283/README.md)  -6.565 / -9.112
- [P284 collapse](P284/README.md)  +0.014 / -0.434

Phân rã phần AP mất và giới hạn chọn từ ở [P269–P270](P270/README.md).

## Chẩn đoán theo từ trên mẫu 40 sketch mỗi lớp

Các cột chọn tốt nhất dùng nhãn sau truy hồi. Chỉ dùng chúng để kiểm tra giới hạn của một họ phép chọn.

| Split | Route | Chỉ từ đầu | Bỏ từ đầu | Tốt nhất trong 10 | Tốt nhất trong 32 | 32 từ tráo | Cùng 32 từ đổi lớp |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 76.633 | 59.596 | 74.389 | 78.973 | 85.484 | 28.111 | 19.009 |
| 2 | 72.941 | 57.557 | 71.613 | 80.386 | 89.727 | 51.329 | 29.037 |

Nguồn [P261](P261/scores.csv), [P263](P263/scores.csv), [P264](P264/specificity.csv). Mọi hàng pilot đều dùng toàn bộ gallery.

## 27/12 · Giai đoạn chỉ sửa sketch, kết thúc 28/12

Photo DD cố định. [P289](P289/README.md) kiểm soát mã lớp nhân tạo, [P290](P290/README.md) kiểm tra 24 cách đọc và [P291](P291/README.md) đối chiếu theo ảnh nguồn. [P292](P292/README.md) tăng top 5 chủ yếu ở truy vấn dễ và không cải thiện mAP. [P293](P293/README.md) gần như toàn bộ lợi ích phép đổi đến từ tọa độ tên đúng. [P294](P294/README.md) cho thấy chỉ nâng tên đúng lên hạng 32 trên ca có hạng kém hơn đạt 81,93/82,63 khi dùng nhãn. Các kết quả dùng nhãn chỉ để chẩn đoán, không tính vào ngưỡng.

[P295](P295/README.md) loại phép bỏ riêng từng kênh MLP. Khôi phục 1/132 và 0/160 trường hợp hạng >512 vào top 32, ΔmAP +0,081/−0,947 trên pilot 40 sketch/lớp. Không có mốc mới trong suy luận không nhãn.
## P297 · sketch-head-confirmation

Loại chọn patch chéo giữa head. Mẫu 40 sketch mỗi lớp, toàn gallery. DD 76,42 / 74,51. Chọn chéo 67,75 / 61,03. Tự chọn tăng ròng 41 / 47 lượt vào top 32 nhưng giảm 0,75 / 4,48 mAP. Xem scores.csv và tail.csv.

## P298 · sketch-vocabulary-control

Chỉ chẩn đoán. Biết trước danh sách tên lớp có mặt trong từ điển vẫn chỉ đúng top 1 ở 20,27% / 25,67% nhóm tên đúng ngoài hạng 512. Nâng từ dự đoán lên hạng 32 chỉ đạt 77,48 / 75,48. Không dùng cho suy luận.

## P299 · sketch-layer-rivals

Xem selection.csv. Đối thủ cố định từ nửa ảnh nguồn riêng. AUC patch10a trên nhóm DD khó cao hơn nhưng lợi thế biến mất khi lấy hợp nhóm khó của hai cách đọc. Không suy luận mất thông tin từ so sánh này. CI theo lớp mục tiêu chưa xét phụ thuộc do đối thủ chung.

## P300 · sketch-path-intercept

Loại đường truyền tuyến tính từ chênh lệch patch qua cổng cố định. Mẫu 40 sketch mỗi lớp chỉ đạt 24,63 / 25,18. Tín hiệu còn đi qua các cổng nên chưa thể kết luận nguyên nhân.

## P301 · sketch-word-sufficiency

Oracle chọn theo AP từng sketch, toàn bộ photo. Từ đầu 63,55 / 59,41. Tốt nhất trong 32 đạt 86,28 / 90,37. Giữ cả 1074 / 1630 sketch thiếu tên trong mẫu số. Đây là phép đo dùng đáp án.

## P302 · sketch-word-transfer

Oracle chuyển nửa gallery. DD 76,28 / 73,97. Chọn theo AP nửa kia 86,22 / 87,96. Tráo tập ứng viên 20,72 / 23,96. Hai chiều lấy trung bình từng sketch. Chia theo vector photo giống hệt, giữ bản sao. Nhãn thật vẫn được dùng khi chọn. Không so trực tiếp với mAP toàn gallery.

## P303 · Cặp từ và hướng của sketch

Loại. Pilot 40 sketch/lớp, toàn gallery. 74,270 / 74,252 so với DD 76,423 / 74,508. Δ −2,153 [−3,496, −0,892] / −0,257 [−3,650, 2,567]. Không cứu được tên nào từ ngoài 512 vào top 32 trong 132 / 160 trường hợp. Chênh với mẫu số cố định +0,018 / −0,583, cả hai CI chứa 0. Chưa chứng minh hình học của cặp từ giúp chọn vật thể.
## P304 · Có bao nhiêu từ thay thế hữu ích?

Chẩn đoán sau chấm, có dùng đáp án. Tên đúng ở ngoài hạng 512. Chọn từ tốt nhất theo AP trên nửa A rồi chấm nửa B và đổi vai. Nếu loại từ đó và chọn từ đứng thứ hai theo AP, Ext‑1 giảm từ 42,70 xuống 30,75 và Ext‑2 từ 59,98 xuống 47,75. DD trên cùng nửa ảnh đạt 17,10 và 26,37. Mất 46,7% và 36,4% phần tăng. Chênh so với mất một nửa là −0,85 [−1,89, 0,26] và −4,58 [−6,87, −0,94] điểm. H1 chưa thuyết phục ở Ext‑1 và bị bác ở Ext‑2. Có ít nhất hai từ hơn DD trên 20 AP ở cả hai chiều cho 480/1.929 và 1.064/2.369 sketch nhóm khó. Đây là xác nhận có phương án dự phòng, chưa có cách chọn bằng sketch. Không tính là điểm benchmark hay bằng chứng đạt 80.

## P305–P317 · Từ gây nhầm và bằng chứng cần giữ

Theo thứ tự Ext‑1 / Ext‑2. P305 lấy kỳ vọng hậu nghiệm theo vị trí một head chỉ +0,062 / +0,093 trên pilot. P306–309 ở nhóm tên đúng ngoài hạng 512, hai từ sai cùng trỏ về một lớp sai trong 19,25% / 19,31% trường hợp so với 8,81% / 9,95% khi tráo có điều kiện. Dùng nhãn chia đôi gallery, chấm chéo hai chiều. P311 ghép cùng từ mạnh nhất và tổng xác suất bị loại, lợi thế loại cụm đối thủ +1,85 / +4,46 giảm còn +0,40 / +0,69 khi P313 cũng bảo vệ nhóm đúng. P310 hiệu chỉnh attention theo phép hoán vị giúp thêm 64 / 71 hit nhưng −3,62 / −5,76 AP trên pilot. P312 kiểm soát thiên lệch chọn. P314 tách thành phần affine không qua kiểm định. P315–316 dùng đáp án để xóa cụm sai trên toàn tập được 78,298 / 80,563 so với DD 76,251 / 74,527. P317 ngay cả chọn có nhãn một đề xuất P310 đặt hạng 32 chỉ được tối đa +0,796 / +1,122. Mọi phép cần đáp án chỉ chẩn đoán.

## P318–P324 · Giới hạn khi chỉ đưa một tên về hạng 32

P318 dùng nhãn và giữ thay đổi có lợi. Nếu chỉ cứu tới hạng gốc 512, 2048, 8192 và không giới hạn, lần lượt đạt 77,53 / 76,13, 78,76 / 77,79, 80,18 / 79,73 và 81,93 / 82,70. Giới hạn này chỉ cho phép can thiệp đã nêu. P319–320 ở nhóm ngoài 8192, chọn từ trong top 32 bằng nửa gallery rồi chấm nửa kia được 28,96 / 52,13 so với đổi sang sketch lớp khác cùng khoảng hạng 22,52 / 30,17. P321–324 dùng đảo láng giềng hoặc độ giàu manh mối. Đã có tín hiệu ở đuôi nhưng kể cả có đáp án để chọn, ba phép thử chỉ tăng +0,727 / +1,697, +0,655 / +1,752 và +0,851 / +2,317. Dừng cả ba.

## P325–P329 · Mất AP dù xác suất từ phù hợp tăng

P325 chiếu biểu diễn sketch vuông góc với trung bình từ điển, chuẩn hóa lại, giữ nguyên DD photo và dot. Tổng hit32 tăng 9.035 → 9.205 và 6.257 → 6.707. Số mới vào / rơi ra là 460 / 290 và 675 / 225. Chỉ 0 / 8 từ phục hồi từ ngoài hạng 512. Toàn tập 76,727 / 72,149, Δ +0,476 [−1,741, 3,100] / −2,378 [−7,807, 1,920]. Loại. P326 chỉ đổi độ dài đóng góp +0,037 / −0,149. Ba lớp thiếu tên trên Ext‑2 đóng góp −2,314 điểm, trong đó songbird −2,003. P327 khôi phục xác suất bird chỉ gỡ 3,795 AP. Khôi phục logit thô không có nghĩa vì softmax bất biến với dịch chung.

P328 chẩn đoán có nhãn. Dùng AP từng từ trên nửa photo A để gán nhóm từ theo lớp, đo trên B rồi đổi vai. Phân rã Shapley đủ 8 tổ hợp, 6 thứ tự. Khối lượng nhóm phù hợp tăng 37,94 → 52,16% / 31,49 → 44,70%. Đóng góp AP khi đổi DD sang P325 theo thứ tự tổng xác suất đúng, phân bố trong nhóm đúng, phân bố giữa từ cạnh tranh là +2,278 +2,130 −3,931 / +1,885 +4,094 −7,794. CI 95% phần cạnh tranh [−4,665, −3,201] / [−11,019, −5,566]. Riêng songbird giảm 44,169 AP, phần cạnh tranh chiếm 37,218 [35,484, 38,924]. Đây là tác động của phép chiếu lên hai nửa gallery, chưa xác định nguyên nhân gốc ở CLIP. P329 khôi phục xác suất một từ tăng mạnh nhất chỉ −0,392 / +0,481 so với P325, chênh với khôi phục từ đứng đầu +0,005 / +0,014. Ở songbird mất thêm 0,215. File stable0 và stable1 đã sửa triệt tiêu số học, kiểm tra lại đúng từng AP DD và P325.

## P330 · Bảo toàn tỉ số xác suất giữa các từ ít bằng chứng

Dùng DD làm phân bố gốc. Với từ có xác suất DD cao hơn 1/32.875, giữ xác suất sau P325. Trên phần bù, giữ tỉ số DD và khớp tổng khối lượng còn lại. Một cơ chế, không chỉnh hệ số. Cùng photo DD. Kết quả [toàn tập](P330/gate.csv) 77,129 / 72,195. Chênh +0,878 [−1,191, 3,298] / −2,332 [−7,742, 1,949] so với DD. Tăng ròng 220 / 503 hit nhưng chỉ 2 / 14 sketch được cứu từ ngoài 512. Loại. [Phân rã](P330/accounting.csv) cho Ext‑2 theo năm ô không trùng. Nhóm mới vào +0,664, rời −0,155, giữ −0,675, vẫn ngoài +0,146, thiếu tên −2,311. Chọn ô sau khi biết kết quả nên chỉ diễn giải mô tả. P331 kiểm tra nguyên nhân bằng can thiệp.

## P331 · Tác dụng của tọa độ tên đúng

[Can thiệp có nhãn](P331/interaction.csv) trên 13.105 / 11.064 sketch có tên. Đo độ thay đổi của chênh lệch AP so với DD khi che tên đúng thay vì từ khác có xác suất DD gần nhất. P325 −2,028 [−4,082, −0,374] / −2,310 [−4,689, −0,341]. P330 −1,643 [−3,487, −0,160] / −2,256 [−4,620, −0,313]. P330 trên nhóm ngoài 512 là −2,230 / −2,973 dù chỉ 2 / 14 sketch lọt top 32. Tác động hữu hạn của tọa độ này trên chênh lệch giữa hai cách đọc, chưa suy rộng cho lớp thiếu tên tự nhiên. Mẫu khác tên có thể lệch khối lượng.

## P332–333 · Trọng số tên có ích kể cả khi đứng thấp

[P332](P332/effects.csv) trên 1.929 / 2.369 sketch hạng DD trên 512. Hiệu ứng che tên tương đối của P330 là 2,230 / 2,973. Riêng ca vẫn ở ngoài top 32 đóng góp 2,208 [0,482, 4,712] / 2,844 [0,103, 6,680]. Cùng dấu khi dùng P325. [P333](P333/odds.csv) tách xác suất tên và phân bố có điều kiện của các từ còn lại. Từ DD sang P325, trung bình hai thứ tự trên toàn tập, tên +2,458 [1,061, 4,037] / +2,595 [1,029, 4,504], còn lại −1,982 / −4,973. Tên ở nhóm ngoài 512 đóng góp +3,882 / +4,520. Kiểm định phần tên vượt một nửa chưa qua Ext‑1. Chỉ chẩn đoán. P276 trước đây đo cắt bỏ đuôi, hai thí nghiệm mới đo thay đổi của cả hệ khi can thiệp vào biểu diễn.

## P334–P335 · Giới hạn của phép chiếu

[P334](P334/scores.csv) tối thiểu hóa phương sai thay đổi logit theo xác suất DD khi loại hướng trung bình text. Pilot 40 sketch mỗi lớp, 1.000 / 840 truy vấn trên toàn gallery, dot theo lô 512. DD khớp từng AP, P325 lệch tối đa 0,00119 điểm trên Ext‑1. Đọc thẳng vector thu được +0,075 / +0,039 với CI chứa 0. Chuẩn hóa về độ dài gốc làm phương sai tăng từ 0,00163 / 0,00181 lên 8,199 / 8,096 và mAP còn 62,300 / 72,516 so với DD 76,423 / 74,508. Loại. Không dùng lần chấm lô 12 do DD lệch. [P335](P335/ceiling.csv) dùng đáp án để chọn riêng cho từng truy vấn trong bốn ô P333, tối đa 80,305 / 79,252. Không thể đạt cả hai mốc chỉ bằng chọn giữa bốn ô.

## P336 · Chỉ đổi thang logit

[Đối chứng](P336/scale.csv) khớp từng AP của P334. Mỗi hàng lần lượt là DD, chỉ chiếu, chiếu rồi chuẩn hóa, chỉ đổi thang DD. Hai hàng trước ánh xạ chỉ dùng chẩn đoán làm tròn.

- Ext-1 KD → 76.423 / 76.498 / 62.300 / 62.301. Số sketch trùng top 1 và tập 32 từ giữa hai lần đọc cùng hướng là 1000 và 1000 trên 1000.
- Ext-1 before_map → 76.423 / 76.498 / 68.931 / 68.833. Số sketch trùng top 1 và tập 32 từ giữa hai lần đọc cùng hướng là 1000 và 1000 trên 1000.
- Ext-2 KD → 74.508 / 74.547 / 72.516 / 72.384. Số sketch trùng top 1 và tập 32 từ giữa hai lần đọc cùng hướng là 840 và 840 trên 840.
- Ext-2 before_map → 74.508 / 74.548 / 73.344 / 73.320. Số sketch trùng top 1 và tập 32 từ giữa hai lần đọc cùng hướng là 840 và 840 trên 840.

Hệ số chuẩn hóa trung vị 0,00262 / 0,00259. Phép nhân dương co logit, giữ hạng từ và làm xác suất tiến về đều. Trên Ext‑1, CI của phần vượt một nửa tổn thất là [5,76, 8,34]. Trên Ext‑2, CI [−0,63, 2,95] chưa xác nhận H1. Hòa điểm tăng sau ánh xạ của bộ chấm nhưng ngay cả trước ánh xạ vẫn giảm 7,59 / 1,19 điểm khi chỉ đổi độ lớn. Chỉ áp dụng cho P334.

## P337 · Tráo hệ số của sketch

Chỉ hậu kiểm. Tráo hệ số chiếu giữa các sketch, giữ từng vector DD. Chênh lệch mAP = ghép đúng trừ tráo. Khoảng tin cậy có điều kiện theo hoán vị đã khóa.

- Ext-1 permuted đạt 76.799, chênh -0.072 [-0.167, 0.041], giữ 98.0% ca mới vào top 32.
- Ext-1 mean đạt 76.821, chênh -0.094 [-0.189, 0.015], giữ 97.6% ca mới vào top 32.
- Ext-2 permuted đạt 72.222, chênh -0.072 [-0.244, 0.120], giữ 98.2% ca mới vào top 32.
- Ext-2 mean đạt 72.218, chênh -0.069 [-0.248, 0.139], giữ 98.8% ca mới vào top 32.


P337 sử dụng fixed0 và fixed1 sau khi sửa metadata. AP, các chỉ số hạng, hệ số chuẩn hóa và hoán vị không đổi.

## P338 · Tương tác giữa CLS và patch

Trên 13.105 / 11.064 sketch có tên trong từ điển, bỏ tương tác ở lớp 11a hạ độ chính xác giữa các tên lớp −0,221 / −0,416 điểm phần trăm. Tỉ số biến thiên cùng nguồn so với khác nguồn tăng 0,00175 / 0,00331. Loại giả thuyết. Không suy ra mAP từ chỉ số này. Xem [phân tích](P338/evidence.csv).

## P339 · Cặp từ thay thế chung

Hậu kiểm có nhãn, loại tên lớp. Khi hai nửa photo cùng xác nhận ưu tiên trái nhau, hiệu hạng hai sketch khớp ưu tiên 56,83 / 57,37% trên nhóm hạng DD ngoài 512. So riêng từng sketch 52,64 / 53,50%. Tính theo truy vấn đủ điều kiện, các cặp không độc lập. Một phía của cặp ở nhóm khó, phía còn lại không bắt buộc khó. Chưa phải thuật toán và không phải mAP. Xem [số liệu](P339/pairs.csv).

## P340 · Cả hai sketch đều khó

Cả hai sketch có tên ở ngoài hạng 512. Độ đúng theo cặp 52,79 / 53,28%, theo từng sketch 52,35 / 52,90%. Lợi thế chỉ 0,44 / 0,38 điểm phần trăm. Hai cách đếm trùng khớp trên mẫu kiểm tra. Không dùng để suy luận. Không phải mAP. Xem [cặp](P340/pairs.csv) và [kiểm tra](P340/check.csv).

## P341 · Chọn từ có ích hơn trên từng sketch

Trên nhóm ngoài hạng 512, độ chính xác chọn từ hữu ích hơn theo DD khi ưu tiên các cặp cách xa nhau về AP ở nửa gallery kia là 51,08 [49,30, 52,89] / 51,03 [49,77, 52,52] %. Hai nửa photo đồng thuận có trọng số 99,80 / 94,47%. Cả hai split không qua giả thuyết. Lưu ý chọn nhóm theo hạng DD tạo ra sai lệch có điều kiện. Không phải mAP. Xem [số liệu](P341/order.csv).

## P342 · Tách sai lệch khi chọn truy vấn khó

Phân tích theo nguồn. Trong cùng lớp, độ đúng có trọng số của các bản vẽ khác cùng nguồn với bản khó thấp hơn các nguồn còn lại 3,87 / 2,03 điểm phần trăm. Trong một nguồn, bản có hạng >512 giảm 10,28 / 6,42 so với các bản có hạng ≤512. Hai nhóm có thể khác tập từ, không kết luận do mất bằng chứng hay chỉ sai thứ tự. Đây là hậu kiểm có nhãn. Xem [số liệu](P342/sibling.csv).
## P343 · Giữ nguyên ảnh nguồn và cặp từ

[Bảng đầy đủ](P343/common.csv). Sau khi giữ cùng cặp từ thay thế trên cùng nguồn, nhóm ngoài 512 có tỷ lệ đúng thấp hơn 11,512 [−14,234, −8,967] / 9,394 [−11,763, −6,986] điểm phần trăm. Bỏ trọng số AP vẫn giảm 9,478 / 7,405. Chỉ 1.171/1.783 và 1.542/2.147 sketch đủ điều kiện. Đây là lỗi xếp thứ tự có điều kiện, chưa suy ra tác động mAP.

## P344 · Chuyển thứ tự từ trong cùng nguồn

Trên P343, thay thứ tự từ chung trong nhóm ghép +0,402 / +0,833 AP. Đóng góp toàn tập +0,033 / +0,101. So với tráo ngẫu nhiên +0,034 / +0,074, CI Ext‑2 chứa 0. Loại hướng này. Dùng thứ tự và ID từ đã lưu P301. Bản order_approx.py tính lại sai số từ chung ở một cặp, đã bỏ. [Kết quả](P344/transfer.csv).

## P345 · Các nhóm từ cùng nguồn

Phân rã P345, khớp cả hai đầu mút từng cặp. Chênh AP 47,111 / 44,491 trên các cặp P343. Tên đúng +22,342 / +18,773. Các từ chung +0,782 / +1,219. Còn lại +23,987 / +24,499. CI cho phần vượt nửa của nhóm còn lại đều chứa 0. Không dùng để suy luận. Xem [số liệu](P345/effect.csv).

## P346 · Các từ chỉ xuất hiện ở một phía

Bốn đầu mút khớp P345. Các nhóm mới vào, mất và phần bù loại tọa độ tên đúng. Hậu kiểm trên cặp bản vẽ cùng nguồn. Phân rã có điều kiện hai đầu mút, không nhất thiết cộng đúng Shapley nhóm còn lại của P345.

- Ext-1 new +9.241 [6.924, 11.545]
- Ext-1 lose +4.389 [3.762, 5.105]
- Ext-1 outside +10.431 [8.192, 13.181]
- Ext-1 new_minus_lose +4.852 [2.272, 7.430]
- Ext-2 new +9.800 [7.531, 12.928]
- Ext-2 lose +6.831 [4.858, 8.256]
- Ext-2 outside +7.968 [5.535, 9.888]
- Ext-2 new_minus_lose +2.969 [0.456, 6.554]

Xem [số liệu](P346/effect.csv).

## P347 · Tên và từ thay thế

Trong mẫu ghép P343, tương tác AP giữa tên và phần còn lại là −18,127 / −18,368 điểm. Phần tương tác giữa từ chung và phần còn lại có CI chứa 0. Đây là tương tác trên ranking. Chưa quy về encoder. [Kết quả](P347/interactions.csv).

## P348 · Giao các photo cùng được tìm lại

Phân tích có nhãn trên mẫu P343. Số photo đúng mới tìm lại trong top 200 cùng xuất hiện ở hai phép thay. Đối chứng ngẫu nhiên giữ số lượng trong mỗi khoảng 200 hạng, trung bình theo sketch khó. Đơn vị là số photo.

- Ext-1 new giao 24.30 so với 17.40, dư 6.90 [3.17, 11.28].
- Ext-1 rest giao 30.26 so với 22.53, dư 7.74 [3.28, 12.88].
- Ext-2 new giao 23.76 so với 16.43, dư 7.33 [3.40, 12.75].
- Ext-2 rest giao 28.80 so với 19.96, dư 8.84 [4.14, 14.71].

Xem [số liệu](P348/overlap.csv).

## P349 · Chiếu theo vị trí giữa các head

Pilot 40 mỗi lớp trên toàn gallery. DD 76,423 / 74,508. Chiếu 76,100 / 74,438, giảm 0,323 / 0,070. Hơn đối chứng lệch vị trí nhưng không hơn phép co theo năng lượng trên cả hai split. Hồi phục 0/132 và 0/160 tên đúng ngoài 512. Loại. [Bằng chứng](P349/README.md).

## P350 · Ngắt từng cập nhật

Cả 22 phép giảm điểm. Chọn bằng nhãn trong DD và 22 phép đạt 88,26 / 93,02. Nếu chỉ thay khi tên đúng mới về top 32 và AP tăng thì trần còn 81,18 / 79,02. Chuyển lựa chọn từ các sketch cùng nguồn làm mất 5,71 / 5,15. [Chẩn đoán](P350/README.md).

## P351 · Đối chứng cùng từ, cùng hạng

Với tên đúng ngoài hạng 512, siết ghép hạng giảm độ chắc chắn của kết quả trên Ext-2. Chuẩn hóa độ dịch logit theo góc chưa tách được nguyên nhân. [Bảng đối chứng](P351/tight.csv).

## P352 · Miền dịch chuyển

Chênh pilot +0,665 / −0,617. Không vượt phép quay hoặc miền đẳng hướng một cách ổn định. Loại. [Báo cáo](P352/README.md).

## P353 · Chẩn đoán cố định xác suất tên thật

Dùng nhãn chọn cập nhật trên nửa gallery, đánh giá trên nửa kia với xác suất tên đúng giữ bằng DD. Chênh trên các lớp có tên là +7,93 / +11,05 AP. Không phải kết quả benchmark. [Phân rã](P353/README.md).

## P354 · Thứ tự từ và dãy xác suất

Trên các lớp có tên trong từ điển, giữ xác suất tên đúng, thay thứ tự từ còn lại theo lựa chọn có nhãn +7,34 / +10,15 AP. Chỉ thay dãy xác suất +0,51 / +0,91. [Phân rã](P354/README.md).

## P355 · Vai trò của các từ ngoài cả hai top 32

Đóng góp Shapley +3,92 / +4,33 AP, lớn nhất trong bốn nhóm ở các lớp có tên. Chưa đủ bằng chứng chọn tăng từ mới hay giảm từ cũ. [Phân tích](P355/README.md).

## P356 · Tín hiệu bất đối xứng

Ở các lớp có tên, từ ngoài cả hai top 32 của sketch nhưng trong top 32 của từng photo đóng góp +3,19 / +3,93 AP. Những từ ngoài cả ba chỉ +0,63 / +0,21. Chẩn đoán dùng nhãn trên nửa gallery, chưa loại được tác động độ lớn tự nhiên. [Đối chứng](P356/README.md).

## P357 · Phép chiếu 32 từ đầu

Xếp lại phần sau 32 bằng hình chiếu lên các hướng đầu làm giảm 3,87 / 2,33 mAP. Không đạt kiểm định biên phân biệt. [Báo cáo](P357/README.md).

## P358 · Vì sao dự báo dưới 50%?

85,38% / 85,79% cặp có biên khác 0 vắng cả hai từ ở top 32 photo cùng lớp. Trên cặp có một từ trở lên xuất hiện, P357 đúng 55,32% / 55,07%. Không vượt đối chứng đổi nhãn ổn định. [Kết quả](P358/README.md).

## P359 · Tách hai lớp bằng hai từ suy ra từ photo có nhãn

AUC chẩn đoán của DD là 99,545 / 99,271 sau khi bỏ hai tên thật. Không cải thiện mAP khi ngắt theo loại cập nhật. [Báo cáo](P359/README.md).

## P360 · Thắng từng cặp và thắng tất cả

Bỏ tên thật từng cặp, thắng 94,99% / 95,20% đối đầu. 37,09% / 28,04% phần mAP mất ở sketch thắng mọi đối đầu trong chẩn đoán dùng nhãn. [Đối chứng](P360/README.md).

## P361 · Phân bổ AP mất

Đối thủ thua so từ gây 62,06% / 36,25% phần AP mất. Ext-2 còn 18,68% không gán do thiếu positive ở top 200. [Phân rã](P361/README.md).

## P362 · Chấm chéo độ sâu

Tỷ lệ AP mất do lớp thua so từ giảm trên cả hai split khi chỉ chấm 200 hạng, kể cả khi chỉ xét phần gán được cho đối thủ. [Phân rã](P362/README.md).

## P363 · Hướng sai số khi ngắt đường truyền

Không gian 22 lần ngắt chứa gần 9% năng lượng hướng đảo hạng. Không gian 22 từ DD đầu chứa gần 39%. [Đối chứng](P363/README.md).

## P364 · Phân rã hướng lỗi giữa hai nửa gallery

Photo sai trội ở toàn gallery. Ở độ sâu 100 kết quả khác nhau giữa hai split, mẫu đủ điều kiện cũng khác. [Bảng](P364/parts.csv).

## P365 · Chuẩn hướng đọc của từng từ

Chia chuẩn làm giảm điểm ở cả hai split. Nhân ngược tăng 23 / 34 lượt trúng ròng nhưng chênh mAP +0,967 / −2,746. Nhóm thiếu tên có thiệt hại tập trung vào một lớp. [Báo cáo](P365/README.md).

## P366 · Đóng góp của các nhóm từ

Ở songbird, các từ tăng ngoài từ cực trị giải thích −27,86 trong −45,97 AP của đối chứng P365. [Báo cáo](P366/README.md).

## P367 · Đọc tiền tố cố định của văn bản

Khóa tỉ lệ trong tiền tố −0,259 / +0,250. Khóa tổng attention thêm ròng 34 / 48 lượt trúng nhưng mAP −2,238 / −0,495. [Báo cáo](P367/README.md).

## P368 · Vị trí tương đối trong attention

Thay bằng trung bình tại cùng độ lệch −0,315 / −0,299. Xóa cả số hạng −2,511 / −2,485. [Báo cáo](P368/README.md).

## P369 · Phần tăng do quyền chọn bằng nhãn

Hướng thật trừ ngẫu nhiên +2,283 / +1,782 AP trên hai nửa gallery có dùng nhãn. [Báo cáo](P369/README.md).

## P370 · Cùng 23 cơ hội, khóa tên từ đầu

Lợi thế ngắt thật so với quay +3,243 / +2,765 AP khi dùng nhãn để chọn. So với quay giữ 32 logit +2,268 / +1,603. [Báo cáo](P370/README.md).

## P371 · Chọn theo đồng thuận giữa các từ

AUC cặp 0,589 / 0,510. Chọn cực đại giảm 28,185 / 31,224 mAP. [Báo cáo](P371/README.md).

## P372 · Cặp từ gần nhất hai chiều

Chỉ giải thích 7,06% / 3,51% mức tăng tiêu chí. Bỏ đóng góp không phục hồi AP. [Báo cáo](P372/README.md).

## P373 · Tách lỗi do chọn loại block

Trên Ext-2 chọn theo từng sketch còn thua hoán vị trong lớp 5,151 điểm AP. [Báo cáo](P373/README.md).

## P374 · Bất đồng giữa cách đọc CLS và DD

Nhóm bất đồng cao có AP DD cao hơn 6,278 / 8,218. Ghép trong lớp theo AP gốc không cho chênh lệch rõ về cơ hội sửa. [Báo cáo](P374/README.md).

## P375 · Tách thay query và bỏ tự chú ý CLS

Khi chỉ đọc 49 patch, thay query tự nhiên bằng query cố định cho +0,185 / −0,302 trong pilot. [Báo cáo](P375/README.md).

## P376 · Đối chứng toàn tập cùng photo DD

Query tự nhiên trên 49 patch 76,442 / 75,322. Hiệu ứng so với DD chưa rõ qua CI lớp. [Kết quả](P376/README.md).

## P377 · Kiểm định ảnh hưởng mẫu số AP@200

Phần do chuẩn hóa +0,055 / +0,059. Khi cố định mẫu số, chênh về độ sâu dương rõ ở Ext-1, còn bất định ở Ext-2. [Báo cáo](P377/README.md).

## P378 · Lỗi tên kéo dài qua bốn cách đọc

1.275 / 1.607 sketch có tên ngoài 512 ở cả bốn cách đọc. Đổi giữa bốn cách đọc trong nhóm này chỉ có thể cứu tối đa 0,315 / 0,790 điểm toàn tập. [Báo cáo](P378/README.md).

## P379 · Lợi thế của ngắt thật trong nhóm ngoài 512

Giữ xác suất tên, chọn bằng nhãn. Hơn quay cùng Gram 11,133 / 11,859 AP trong nhóm, tương đương 0,946 / 1,454 trên mẫu. [Báo cáo](P379/README.md).

## P380 · Tách đường patch khỏi CLS

Ở nhóm ngoài 512, cho phép chọn ngắt riêng theo nhãn cho lợi thế patch +17,029 / +19,472 AP. [Báo cáo](P380/README.md).

## P381 · Ghép góc khi ngắt patch và CLS

Khác biệt thu hẹp. Trên nhóm khó, cho chọn riêng bằng nhãn còn +3,205 / +2,057 AP, CI của Ext-2 gồm 0. [Báo cáo](P381/README.md).

## P382 · Phần attention chung cho mọi patch

Tách và chuẩn hóa lại làm mất 4,496 / 6,098 điểm mAP. [Báo cáo](P382/README.md).

## P383 · Hỗ trợ từ các vùng không kề nhau

Kém hơn lưới bị tráo 2,730 / 2,592 điểm trên pilot. [Báo cáo](P383/README.md).

## P384 · Kiểm soát thứ hạng khi đo quan hệ kề

Chưa thấy lợi thế ổn định trong nhóm sâu trên cả hai tập. [Báo cáo](P384/README.md).

## P385 · Ghép mức thay đổi logit

Với quyền chọn riêng bằng nhãn, lợi thế patch trong nhóm khó là +1,596 / −0,039 AP. Cả hai CI gồm 0. [Báo cáo](P385/README.md).

## P386 · Độ chính xác khi chọn từ liền hạng

Đồng thuận giữa CLS và patch chỉ đạt 43,694% / 47,545% ở nhóm tên ngoài hạng 512. [Báo cáo](P386/README.md).

## P387 · Trần khi ưu tiên từ cố định

Trên nhóm ngoài 512 trần chính xác cặp từ là 94,336% / 95,597%. Gần nửa trọng số đến từ cặp chỉ gặp một lần. [Báo cáo](P387/README.md).

## P388 · Ưu tiên giữa các từ khi đổi lớp

Chấm chéo nửa gallery cho 39,717% / 24,874% trên cặp có mặt ở lớp khác. [Báo cáo](P388/README.md).

## P389 · Đối chứng hoán vị lớp

Độ chính xác chuyển thứ tự từ lớp khác thấp hơn 39 lần tráo trên toàn tập. Trong nhóm ngoài 512, p = 0,100 / 0,025. [Báo cáo](P389/README.md).

## P390 · Một phiếu mỗi lớp

Các cặp có mặt ở lớp khác cho độ chính xác 45,712% / 36,592%. Trong nhóm ngoài 512, cả hai CI gồm 50%. [Báo cáo](P390/README.md).

## P391 · Bất biến theo vùng đọc

Chiếu bỏ hướng thay đổi theo patch làm mất 11,166 / 7,543 điểm trên pilot. [Báo cáo](P391/README.md).

## P392 · Ghép góc dịch chuyển

So với trung bình đối chứng Gaussian −9,005 / −5,137 mAP. Một đối chứng riêng chưa rõ trên Ext-2. [Báo cáo](P392/README.md).

## P393 · Ghép độ thay đổi logit khi chiếu bỏ sai khác giữa patch

Thiệt hại so với đối chứng hoán vị −4,302 / −1,208 điểm. CI Ext-2 chứa 0. [Báo cáo](P393/README.md).

## P394 · Độ tin cậy khi đổi vùng đọc

AUC nhóm ngoài 512 là 51,314% / 49,764%. Không hơn biên thô. [Báo cáo](P394/README.md).

## P395 · Tương tác nội dung và vị trí tại LayerNorm đầu ViT

Bỏ tương tác làm giảm 2,465 / 5,313 điểm. Chưa tách được hướng và độ lớn can thiệp. [Báo cáo](P395/README.md).

## P396 · Chuẩn nội dung patch và vị trí

Bỏ tương tác vị trí qua chuẩn patch làm mất 2,496 / 5,355 điểm trên mẫu. Đối chứng tráo kênh chưa rõ trên Ext-1. [Báo cáo](P396/README.md).

## P397 · Đường gián tiếp của từ qua dấu chấm

Chỉ giữ đường trực tiếp +0,390 / −0,528 trên mẫu. Đường vòng đưa 14 / 11 tên ngoài 512 vào 32 nhưng −15,013 / −5,836 mAP. [Báo cáo](P397/README.md).

## P398 · Kiểm tra tên được đẩy lên

Kỳ vọng 7,39 / 8,05 trong 14 / 11 khi kiểm soát hạng DD cùng từ ở lớp khác. CI cho chênh lệch tỷ lệ chứa 0 ở Ext-2. [Báo cáo](P398/README.md).

## P399 · Đối chứng ghép hạng toàn tập

Giữ cùng từ và hạng DD gần nhau, tỷ lệ được đẩy lên 32 chênh +0,52 / −1,22 điểm phần trăm với CI gồm 0. [Báo cáo](P399/README.md).

## P400 · Đọc lại 49 patch trên các ca khó DD

Xác suất thắng hạng của natural49 trừ DD +11,30 / +10,31 điểm phần trăm khi ghép theo DD. Cần kiểm tra chọn mẫu đối xứng. [Báo cáo](P400/README.md).

## P401 · Đảo chiều ghép hạng

Chênh xác suất thắng trên nhóm khó chung sau khi ghép hai chiều còn +5,44 / +4,53 điểm phần trăm, CI chứa 0 ở Ext-2. Không xem là gain mAP. [Báo cáo](P401/README.md).

## P402 · Hạng tên và mAP

Nhóm cùng ngoài top 32 có ít nhất một hạng ≤512 đóng góp +0,357 / +0,729 mAP. Cùng ngoài 512 chỉ +0,131 / −0,139. [Báo cáo](P402/README.md).

## P403 · Tên đúng chưa vào 32 vẫn ảnh hưởng mAP

Trên nhóm P402, riêng xác suất tên đúng đóng góp +0,357 / +0,423 mAP qua phân rã Shapley có nhãn. [Báo cáo](P403/README.md).

## P404 · Hạng và hình dạng phân bố

Trong nhóm P403, thay đổi hạng đóng góp +0,378 / +0,454 điểm. Thay đổi dãy xác suất khi giữ hạng −0,021 / −0,031. Chỉ hậu kiểm. [Báo cáo](P404/README.md).

## P405 · Can thiệp thứ tự patch

Chỉ thay thứ tự patch tăng +0,248 / +0,431 mAP trên mẫu, cả hai CI chứa 0. Loại. [Báo cáo](P405/README.md).

## P406 · Trần chọn bốn cách đọc đã đo

Oracle chọn một trong bốn cách đọc P376 trên từng sketch chỉ đạt 79,259 / 80,355. Loại bộ chọn giữa bốn cấu hình này. [Báo cáo](P406/README.md).

## P407 · Đối chứng ghép chuẩn phản ứng MLP

Không có R dương ở khối 49 patch gộp trong 20.240 cặp sketch và block. Thứ tự AP của hai đối chứng đảo khi ghép chuẩn. [Báo cáo](P407/README.md).

## P408 · MLP đổi hướng cập nhật attention

Thành phần dọc giảm nhưng phần vuông góc làm tăng năng lượng ở patch. Chưa biết ảnh hưởng lên AP. [Báo cáo](P408/README.md).

## P409 · Bỏ thành phần vuông góc ở block 11

Chiếu cập nhật lên hướng attention và giữ chuẩn giảm 1,561 / 2,079 điểm trên mẫu. Loại. [Báo cáo](P409/README.md).

## P410 · So sánh cùng ngưỡng chấm

Đổi từ @all sang @200 làm chênh mAP natural49 trừ DD tăng 0,855 / 0,530 điểm trên cùng dự đoán. [Báo cáo](P410/README.md).

## P411 · Đóng góp của 200 vị trí đầu

Cùng dự đoán P376, phần sau hạng 200 thay đổi −0,090 / +0,039 mAP@all. Cả hai CI chứa 0. [Báo cáo](P411/README.md).

## P412 · Tách key và value danh từ

Key trung bình tăng ròng 26 / 44 lượt đúng top 32 nhưng mAP giảm 3,468 / 1,553 điểm trên mẫu. Loại. [Báo cáo](P412/README.md).

## P413 · Tách ảnh hưởng xác suất tên và từ khác

Ở nhóm tên lên hạng và giữ trong 32, AP −2,807 / +0,581. Kết quả chỉ chẩn đoán. [Báo cáo](P413/README.md).

## P414 · Key tương đối so với tiền tố

Thay độ dài tăng ròng 47 / 69 tên đúng top 32 nhưng mAP giảm 4,055 / 0,732 trên mẫu. Kiểm tra sai số softmax cho kết luận không đổi. [Báo cáo](P414/README.md).

## P415 · Dư địa bên ngoài top 32

Trên Ext-2, chỉ cải thiện 7.154 sketch có tên đúng trong 32 ở ít nhất một cách đọc P376 cho trần 78,494. [Báo cáo](P415/README.md).

## P416 · Các từ thay thế trên nhóm cùng trượt

Trong nhóm có tên nhưng cả bốn cách đọc đều trượt 32, chọn từ theo nhãn trên nửa gallery cho +23,082 / +27,272 AP khi chấm nửa kia. Chỉ hậu kiểm. [Báo cáo](P416/README.md).

## P417 · Đối chứng cùng từ đầu

Chọn từ theo nhãn trên nửa gallery khác, giữ 31 từ đi kèm hơn đổi chéo +14,272 / +12,261 AP. Chỉ chẩn đoán trên các cặp ghép. [Báo cáo](P417/README.md).

## P418 · Thông tin trong 31 từ ngoài hạng đầu

Giữ đúng danh sách thay vì đổi chéo cho +3,528 / +3,901 AP ở lựa chọn đều. Hạng 2 chưa tốt hơn lựa chọn đều trong phép đối chứng này. [Báo cáo](P418/README.md).

## P419 · Góc có điều kiện theo từ đầu

AP khi chọn một từ trên nhóm khó thấp hơn hạng 2 ở cả hai tập. Lợi thế giữ đúng danh sách chưa vượt chọn đều. [Báo cáo](P419/README.md).

## P420 · Trần chọn một từ theo hạng cố định

Ở nhóm cả bốn cách đều trượt 32, chọn một từ theo hạng cố định kém DD 13,288 / 14,053 AP trên hai nửa gallery. [Báo cáo](P420/README.md).

## P421 · Phiếu của patch trên cặp từ liền hạng

Độ chính xác trên nhóm cả bốn cách đọc trượt 32 là 48,94% / 50,27%. Loại. [Báo cáo](P421/README.md).

## P422 · Đóng góp ảnh đúng, ảnh sai và thang điểm

Trên nhóm P416, phần ảnh đúng lớn hơn ở ba thang thử nhưng dấu không bất biến qua dịch điểm. [Báo cáo](P422/README.md).

## P423 · Đổi lớp đối thủ khi chọn từ

Từ được chọn bằng nhãn giữ lợi thế AUC +22,354 / +18,666 điểm phần trăm so với từ đầu khi đổi cả ảnh và lớp đối thủ. [Báo cáo](P423/README.md).

## P424 · Cùng từ đầu và xác suất gần nhau

Lợi thế giữ đúng danh sách khi chọn đều là +3,860 / +3,889 AP so với đổi chéo. Chỉ 196 / 231 sketch được ghép. [Báo cáo](P424/README.md).

## P425 · Có nhiều từ thay thế hữu ích

Hạng 2 theo AP có nhãn ở nửa gallery kia hơn DD cùng nửa 11,47 / 16,85 điểm AP trong nhóm khó. [Báo cáo](P425/README.md).

## P426 · Hai từ thay thế tốt nhất theo nhãn

Ghép đều kém từ tốt nhất 2,142 / 1,941 AP và hơn kỳ vọng chọn ngẫu nhiên một trong hai 3,665 / 3,271 AP. Chỉ hậu kiểm. [Báo cáo](P426/README.md).

## P427 · Quyết định trong cặp từ hữu ích

Trong các cặp xác định bằng nhãn ở nửa gallery đối diện, chọn từ có hạng DD cao hơn thua giữ đều cặp 4,486 / 3,845 AP, thua rút đều 0,821 / 0,574. Chỉ là chẩn đoán nhóm khó. [Báo cáo](P427/README.md).

## P428 · Dịch miền theo danh từ liên tục

Pilot 1.000 / 840 truy vấn. Giảm 5,414 / 6,201 điểm, mất ròng 149 / 86 tên trong top 32. Không hơn phép dịch chung. Loại, không đổi cường độ. [Báo cáo](P428/README.md).

## P429 · Bội số nội dung trước mã vị trí

Giảm 1,798 / 2,774 điểm trên mẫu. Block cuối đặt 30,19% / 31,81% attention vào các patch có nội dung lặp. Không giữ can thiệp. [Báo cáo](P429/README.md).

## P430 · Thông tin nhập vào patch lặp

Đồng nhất thông tin nhập từ ngoài nhóm giảm 0,604 / 0,909 điểm. Đảo vòng cũng giảm 0,540 / 0,710 điểm. Vị trí mang thông tin có ích trong đối chứng này. [Báo cáo](P430/README.md).

## P431 · Độ trải khi cố định số patch có nội dung riêng

Cùng nguồn, độ trải đi cùng 5,308 / 8,278 điểm AP. Giữ thêm số patch có nội dung riêng còn −0,780 / +0,022 nhưng khoảng biến thiên độ trải cũng thu hẹp. Loại hướng chuẩn hóa vị trí. [Báo cáo](P431/README.md).

## P432 · Độ phủ có điều kiện theo loại patch

Cân bằng tổng attention giữa các head trên nhóm riêng làm giảm 1,673 / 0,866 điểm. Mất ròng 24 / 6 lượt trúng top 32. Loại. [Báo cáo](P432/README.md).

## P433 · Cặp có cùng nguồn và khoảng chênh

Sau ghép theo độ trải, tăng n liên quan −0,101 / +1,486 AP. CI đều chứa 0. P429 trùng nguyên lý P252, không tính là đóng góp mới. [Báo cáo](P433/README.md).

## P434 · Hướng thị giác của mô hình khi chỉ có mã vị trí

Thử trên mẫu, +0,246 / −1,246 điểm. Đóng góp của nhóm khó +0,269 / +0,211, CI chứa 0. Không giữ. [Báo cáo](P434/README.md).

## P435 · Vai trò của vật và hình giống vật

Chọn từ qua shaped like kém DD 2,923 / 3,858 điểm phần trăm trên 16 cặp liền hạng. Không suy ra mAP. [Báo cáo](P435/README.md).

## P436 · Khả năng thay thế từ

Trung vị phần gốc còn khoảng 1% khi trải toàn từ điển. Giảm 17,683 / 14,447 điểm. Làm tròn không giải thích được. [Báo cáo](P436/README.md).

## P437 · Từ gần nhất hai chiều

Toàn tập 76,117 / 74,162. Trần hậu kiểm biết nhãn chọn giữa DD và P437 đạt 76,900 / 75,810. Không giữ. [Báo cáo](P437/README.md).

## P438 · Tên mới và từ ghép có sẵn

70/150 và 206/377 ca mới trúng đã có từ ghép. Nếu chỉ nâng AP nhóm này lên 100 cho toàn bộ lượt mới vào, trần là 76,471 / 74,989. [Báo cáo](P438/README.md).

## P439 · Cận khi giữ thứ tự đồng thuận

Chỉ sửa nhóm trượt tên 32 trong cả bốn cách đọc, giữ các cặp đồng thuận và các truy vấn còn lại ở DD cho cận trên 78,732 / 80,013. Phải vượt ra khỏi điều kiện này. [Báo cáo](P439/README.md).

## P440 · Ngắt cập nhật và cặp đồng thuận

Trên mẫu, không có phép ngắt nào sửa ròng cặp đồng thuận trên tổng thể, kể cả tính hòa thuận lợi. [Báo cáo](P440/README.md).

## P441 · Hạng của phép chiếu patch và năng lượng giữ lại

Không gian hàng conv1 giữ trung vị 95,59% / 95,65% biến thiên. Sau ghép theo nguồn và số vị trí riêng không có dấu hiệu tỷ lệ cao giúp AP. [Báo cáo](P441/README.md).

## P442 · Lặp lỗi theo ảnh nguồn

Nhóm lỗi đồng thuận chiếm 50,17% / 63,75% phần mất. Xác suất chọn trùng lớp sai tăng 6,108 / 5,878 điểm phần trăm giữa các sketch cùng nguồn sau ghép theo độ nặng. [Báo cáo](P442/README.md).

## P443 · Đối chứng với từ đứng đầu

Giữ từ đầu và độ nặng trên cùng tập neo, chênh trùng lớp sai còn +2,591 / +0,727 điểm phần trăm. [Báo cáo](P443/README.md).

## P444 · Từ đầu và lỗi nghiêm ngặt

Bỏ từ đầu giảm 2,423 / 1,039 điểm. Hậu kiểm chọn DD, bỏ từ đầu hoặc từ hai chỉ đạt 76,844 / 76,256. [Báo cáo](P444/README.md).

## P445 · Một từ bất kỳ không đủ

Có thể chứng minh giảm một từ không đủ trong 71,15% / 65,44% nhóm P442. Hậu kiểm dot, không phải mAP. [Báo cáo](P445/README.md).

## P446 · Độ nhạy theo hướng can thiệp

Giảm 10,257 / 8,462 điểm trên mẫu dù có lợi ở nhóm P445 chẩn đoán. Loại. [Báo cáo](P446/README.md).

## P447 · Đưa photo đúng lên đầu bằng một từ

Trong nhóm P445 có tên ngoài 32, một từ trong danh sách có thể sửa 9,64% / 13,53%, tên thật 88,31% / 92,62% ở cùng lượng tăng. Chỉ hậu kiểm. [Báo cáo](P447/README.md).

## P448 · Từ nằm ngoài 32 và toàn bộ thứ hạng

Chỉ sửa nhóm P445 có tên ngoài 32 với đáp án. Chọn tốt nhất trong 32 đạt 76,55 / 75,55, thêm tên thật đạt 82,91 / 83,45. Chỉ hậu kiểm có nhãn. [Báo cáo](P448/README.md).

## P449 · Phân biệt khi cùng mắc lỗi

Vector DD cao hơn sau softmax 5,44 / 6,34 điểm AUC trên nhóm sâu P448. Trung bình patch 11 kém CLS. Chỉ chẩn đoán. [Báo cáo](P449/README.md).

## P450 · Biên trên cặp từ cùng giải thích sketch

Giảm 2,112 / 4,751 mAP trên mẫu, không đưa được tên nào từ sau 512 vào 32. Loại. [Báo cáo](P450/README.md).

## P451 · Sửa nhóm lỗi nặng bằng logit

Nhóm P449 tăng 2,16 / 3,87 AP nhưng trên mẫu đủ lớp ngay cả chọn bằng đáp án giữa DD và logit chỉ đến 77,42 / 78,35. Loại. [Báo cáo](P451/README.md).

## P452 · Ghép cùng từ đầu khi trừ hai logit

Thắng hai tên 85,72% / 82,31% nhưng chỉ đạt hit32 2,91% / 3,75%. So đối chứng khác từ đầu không đủ 5 điểm phần trăm. [Báo cáo](P452/README.md).

## P453 · Đường CLS gửi lại patch

Thay value bằng CLS chạy một mình giảm 1,652 / 1,347 trên mẫu. Cắt cạnh và chuẩn hóa lại giảm 49,294 / 44,088. Loại. [Báo cáo](P453/README.md).

## P454 · Tách điều tiết và value trên đường CLS tới patch

Cả hai tác dụng đều lớn. Thay g bằng trung bình trong mỗi head mất 10,266 / 11,415 trên mẫu. [Báo cáo](P454/README.md).

## P456 · Tần suất từ sau ngắt từng cập nhật

Ghép hạng cho +2,62 / +5,55 AP một từ trên nhóm trượt 32. Chọn từ mới lặp nhiều nhất giảm 17,30 / 19,97 so DD trên cùng nhóm. Loại. [Báo cáo](P456/README.md).

Kiểm soát thêm hạng ban đầu của DD và cùng ID từ còn +1,18 / +3,19 AP một từ ở nhóm trượt, CI hai bên chứa 0. Với cùng độ dài danh sách, tỷ lệ thu hồi tên ngoài top 32 thay đổi +6,34 / −4,26 điểm phần trăm. [Chi tiết](P456/conditioned.csv).

## P455 · Tráo patch nhận thông tin từ CLS

Mất 19,80 / 21,27 điểm khi giữ phân bố trong từng head rồi tráo nơi nhận, nhiều hơn đặt bằng trung bình 9,53 / 9,86. Xác nhận độ nhạy vị trí trên mẫu. [Báo cáo](P455/README.md).

## P457 · Cạnh tranh trong mẫu số của attention

Xếp lại xác suất đọc CLS theo độ phù hợp trực tiếp, giữ nguyên dãy 49 xác suất. Mất 2,84 / 4,54 mAP và mất ròng 37 / 28 tên đúng trong top 32. Loại. [Báo cáo](P457/README.md).

## P458 · Tên sau 512 và các từ gần nghĩa

So với chính tên đó ở sketch sai lớp cùng hạng, tỷ lệ thắng đối thủ sát hạng tăng 1,33 / 5,41 điểm phần trăm, CI chứa 0. Đã loại. [Báo cáo](P458/README.md).

## P459 · Độ khó cố định của cặp tên

Trừ trung vị chênh log hạng ngoài cặp lớp chỉ tăng 0,66 / 0,95 điểm phần trăm trong phép chọn giữa hai tên có nhãn. Cả hai CI chứa 0. [Báo cáo](P459/README.md).

## P460 · Biên logit thật trên cùng cặp P459

Ghép theo logit hơn ghép theo hạng 4,70 / 3,57 điểm phần trăm. Trừ độ khó cố định theo từ không qua ngưỡng. [Báo cáo](P460/README.md).

## P461 · Thêm tên đối thủ thực

Tỷ lệ ghép đúng còn 15,65 / 19,51% so với 59,85 / 58,63% khi thêm tên ngẫu nhiên trên cùng nhóm lỗi nặng. Đây là hậu kiểm có nhãn. [Báo cáo](P461/README.md).

## P462 · Đối thủ thật và hạng tuyệt đối của tên đúng

Kiểm tra mọi sketch. Trên nhóm top 1 sai có đủ tên, tên đúng vượt tên đối thủ trong 1.723 / 1.885 trường hợp. Trong đó ngoài top 32 có 1.370 / 1.574 trường hợp, chiếm 6,26 / 7,06 điểm mAP mất toàn tập. [Báo cáo](P462/README.md).

## P463 · Khi hai từ cùng phản ứng với một lần ngắt

Áp dụng phân bố biên k-DPP theo 22 phản ứng. Mẫu tăng 0,021 / 0,148 điểm, hai CI chứa 0, không phục hồi tên từ sau 512. Loại. [Báo cáo](P463/README.md).

## P464 · Giới hạn của việc đổi thứ tự hai tên

Khi tên đúng thắng tên đối thủ nhưng ngoài 32, 98,25 / 99,11% lỗi top 1 vẫn bị chặn với mọi cách chia lại tổng xác suất hai tên. Trung vị lượng cần thêm để vượt riêng photo sai đầu tiên là 12,36 / 21,94 lần tổng đó. Dùng nhãn chỉ để chẩn đoán. [Báo cáo](P464/README.md).

## P464ap · Cận mAP khi giữ tổng của hai tên

Cận trên 78,636 / 77,160 theo dot FP64 khi được sửa mọi sketch đủ hai tên. Oracle thêm xác suất vào tên thật chỉ trên nhóm chính P464 đạt 81,138 / 81,030. Chỉ chẩn đoán. [Chi tiết](P464ap/README.md).

## P465 · Độ sâu khi biết đáp án

Chỉ sửa nhóm P464 và chỉ tìm trong 512 từ đầu của DD cho 77,995 / 76,688. Cần tìm sau hạng 5.049 / 12.253 để chạm 80 với phép sửa cụ thể này. [Hậu kiểm](P465/README.md).

## P466 · Cận có sai số FP32

Cận trên khi chia lại tổng của hai tên, giữ mọi tọa độ khác, là 78,811 / 77,258. Không có vi phạm ở DD và hai đầu mút. [Báo cáo](P466/README.md).

## P467 · Vật thể hay chữ viết

Loại. Trong 1.918 / 2.357 ca ghép sau hạng 512, không tên nào vào 32 theo hiệu object trừ word. Riêng word thắng 79,05% / 83,01%, nhưng cùng từ trên sketch khác lớp thắng 80,21% / 82,87%. [Kiểm tra](P467/README.md).

## P468 · Tách bốn vùng con trong conv1

Loại. Lặp token có bù khối lượng tái lập DD. Tách vùng thật có bảo toàn trung bình cho 64,342 / 62,084 trên mẫu, giảm 12,081 / 12,424. Các ca đưa tên vào 32 đóng góp +0,931 / +0,795 nhưng làm rơi nhiều tên và mất cả ở nhóm không đổi trạng thái. [Đo và đối chứng](P468/README.md).

## P469 · Ghép theo hạng của cùng một tên

Tái lập chính xác P468. Lợi thế log₂ hạng +0,629 / +0,810. Lợi thế qua ngưỡng 32 chưa vững. [Phân tích](P469/README.md).

## P470 · Trần lựa chọn của các cách đọc

Dùng nhãn để chọn giữa DD và P468 trên mẫu đạt 79,354 / 79,001. So với hợp P350 và P376, thêm P468 chỉ còn +0,235 / +0,267 khi được chọn tốt nhất. [Hậu kiểm](P470/README.md).

## P471 · Độ liên tục theo chiều sâu

Hiệu ứng block gần không vượt đối chứng quay giữ Gram. [Đo trên P370](P471/README.md).

## P472 · Ngắt đôi

Cứu thêm 48 tên trên mỗi mẫu khi xem toàn bộ 231 cặp. Phần tương tác không phân biệt bền vững với từ khác có cùng vị trí tốt nhất. [Kết quả](P472/README.md).

## P473 · Hướng tương tác trung bình

Loại. Mẫu 75,525 / 72,646, giảm 0,898 / 1,862. [Đối chứng](P473/README.md).

## P474 · Cùng hình học và cùng số cơ hội

Số tên được cứu khi phản xạ 63 / 66, cao hơn 48 / 48 của ngắt thật. [Đối chứng](P474/README.md).

## P475 · Đối chứng từ

Sau ghép cùng từ, lợi thế riêng phản xạ có CI chứa 0 trên cả hai tập. [Phân tích](P475/README.md).

## P476 · Phần trực giao của cặp

Không đạt ngưỡng hai tập. Lợi thế trong trừ ngoài là +13,12 / +4,69 điểm phần trăm. [Phân tích](P476/README.md).

## P477 · Màu trong ngữ cảnh văn bản

Hiệu ứng thắng 81,24% / 80,44% trước ghép, khác đối chứng −0,39 / +0,65 điểm. [Kết quả](P477/README.md).

## P478 · Cận của độ lệch theo từ

Khi cả hai sketch chung hai từ trong 32 vị trí đầu, chỉ 53,29% / 54,04% xung đột cho phép sửa cả hai bằng một ngưỡng. [Đo](P478/README.md).

## P479 · Cùng nguồn

Giữ cả hai bản thay thế sau 512 chỉ tăng 2,24 / 4,30 điểm phần trăm. [Đối chứng](P479/README.md).

## P480 · Giữ cặp nguồn và từ

Nhóm tên trong 32 có biên đúng hơn 18,73 / 15,21 điểm phần trăm so với sau 512. [Đo](P480/README.md).

## P481 · Trừ hướng tên thật

Chênh lệch P480 còn 13,58 / 10,97 điểm phần trăm. [Phân tích](P481/README.md).

## P482 · Đổi chéo

Chênh lệch sau bỏ hướng tên còn 14,63 / 12,99 điểm phần trăm trên cặp giữ được nhóm khi đổi chéo. [Kiểm tra](P482/README.md).

## P483 · Đổi miền câu ở sketch

Loại. Không tên nào trong nhóm ghép từ sau hạng 512 vào 32 khi đổi sang photo. [Đo](P483/README.md).

## P484 · Biên logit ngoài hướng tên

Attention vượt trung bình chiếm 53,32% / 55,23% chênh lệch. [Phân rã](P484/README.md).

## P485 · Tích bốn thừa số

Độ khớp attention và value chiếm 85,33% / 84,77% phần chênh lệch attention của P484. [Bảng](P485/README.md).

## P486 và P487 · Đối chứng số chiều

Phần ngoài 12 hướng logit [P486](P486/README.md) chiếm 97,41% / 97,58%, dưới mốc ngẫu nhiên 98,44%. CI chênh lệch đều chứa 0. [Kiểm tra](P487/README.md).

## P488 và P489 · Đổi vị trí đọc patch

Loại [P488](P488/README.md). Mẫu 75,286 / 72,695. [P489](P489/README.md) quy 90,6% / 91,8% mức giảm cho đổi thứ tự từ. Nhóm 33–512 gây tổn thất lớn nhất ở cả hai.

## P490–P494 · Đầu đọc patch

[P491](P491/README.md) tăng lượt trúng tên nhưng mất 5,51 mAP Ext-2 trên mẫu. [P494](P494/README.md) cho thấy chọn đối thủ sau can thiệp làm lệch kết luận về nguyên nhân.

## P495 · Bỏ MLP cuối

[P495](P495/README.md) thêm 58 / 75 lượt trúng tên nhưng ΔmAP −0,065 / −0,649 trên mẫu. Loại.

## P496 · Thứ tự và xác suất

[P496](P496/README.md) bỏ MLP nhân đôi xác suất đầu. Đóng góp thứ tự −0,430 / +0,008, đuôi +0,156 / −0,523 trên mẫu.

## P497 · Đọc đồng vị trí

[P497](P497/README.md) ΔmAP với DD 0.2055 / -0.065 trên pilot.

## P498 · Kiểm tra lại bỏ MLP

[P498](P498/README.md) tách hiệu ứng của σ. Bỏ MLP và tính lại LayerNorm đổi -0.1990 / -0.7388 trên pilot.

## P499 · Bias của text

[P499](P499/README.md) ΔmAP với DD -0.6442 / -0.2438 trên pilot.

## P500 · Phân rã chuẩn từ

[P500](P500/README.md) phần chung chiếm 79.8% / 81.4% khi phá chuẩn text.

## P501 · Chứng nhận không thể vào top 32

[P501](P501/README.md) giới hạn trục nghịch đảo chuẩn trên toàn tập.

## P502 · Đối thủ chung

[P502](P502/README.md) ngưỡng hạng khi cho phép tổ hợp logit không âm.

## P503 · Trung điểm

[P503](P503/README.md) trần bổ sung 20 / 11 tên sau 512 tại trung điểm 253 cặp so với hợp của 23 hướng đơn trên mẫu.

## P504 · Vai trò từ

[P504](P504/README.md) dự đoán từ tốt hơn bằng phần tương tác 50.098 [49.000, 51.251] / 50.519 [49.448, 51.562] trên mẫu.

## P505 · Trần ngoài tên

[P505](P505/README.md) oracle chuyển nửa gallery vẫn đạt 83,965 / 87,082 khi không cho dùng từ đúng tên.

## P506 · Đồng thuận giữa head

[P506](P506/README.md) chọn từ được 50,202% / 50,376%, loại.

## P507–P509 · Hậu kiểm nhãn

[P507](P507/README.md) hụt chuyển nửa Ext-2. [P508](P508/README.md) và [P509](P509/README.md) tách hiệu ứng mẫu số AP@200 khỏi hòa điểm.

## P510 · Chọn từ qua split

[P510](P510/README.md) trùng 37,024% ở 4 lớp chung, chỉ dùng nhãn hậu kiểm.

## P511 · Sai khác về AP

[P511](P511/README.md) khi khác từ, chênh trong 5 điểm ở 53,203% / 78,327% trên bốn lớp chung.

## P512 · Biên từ

[P512](P512/README.md) ΔmAP với DD -0.3257 / -2.008 trên pilot.

## P513–P514 · Từ riêng

[P513](P513/README.md) và [P514](P514/README.md) giữ số từ và hạng, oracle hưởng lợi 18,773 / 17,072 điểm từ danh sách riêng.

## P515 và P515b · Giữ đuôi phân bố

[P515b](P515b/README.md) tái lập với ID trùng P301. Chỉ dùng từ riêng kém DD −3,929 / −2,184 điểm ở nhóm P513.

## P516 · Đổi dấu theo lớp

[P516](P516/README.md) bỏ từ chung mất 17,164 / 14,614 trên cặp không dùng nhãn.

## P517–P518 · Mức tối đa có điều kiện và thay đối tác

[P517](P517/README.md) oracle 78,624 / 79,064 khi giữ DD ở truy vấn không ghép, [P518](P518/README.md) cùng sketch, thay đối tác.

## P519 · Phân rã và đối chứng âm

[P519c](P519c/README.md) phần ngoài tên 4,952 / 10,540, chỉ dùng chẩn đoán.

## P520 · Bằng chứng theo từ đầu

[P520](P520/README.md) −4,129 / −3,853, loại.

## P521–P522 · Bố cục và hình học

[P521](P521/README.md) loại Gram ghép vị trí. [P522](P522/README.md) kiểm tra AUC khi cùng từ đầu, loại trùng nguồn, chưa đủ CI ở Ext-1.

## P523 · Cùng từ đầu trên toàn tập

[P523](P523/README.md) AUC logit trừ xác suất +5,421 / +3,847 trên 8.121 / 8.402 neo. Chưa qua ngưỡng.

## P524 · Liên hệ giữa AUC và AP

[P524](P524/README.md) r cùng nguồn 0,081 / 0,121. Chọn theo đáp án giữa DD và logit không đạt 80.

## P525–P527 · Đổi vị trí theo tên

[P525](P525/README.md) 89/132 và 105/160. [P526](P526/README.md) và [P527](P527/README.md) đối chứng cùng từ không qua ngưỡng.

## P528 · Loại chọn chéo vị trí

[P528](P528/README.md) chỉ 13/132 và 15/160 tên sau hạng 512 trở về top 32.

## P529–P532 · Độ đặc hiệu của chọn patch

[P529](P529/README.md), [P530](P530/README.md), [P531](P531/README.md) và [P532](P532/README.md). Đẩy được cả tên sai khi ghép hạng. Loại.

## P533 · Chiếu lên không gian của 32 từ

[P533](P533/README.md) không qua đối chứng cùng từ.

## P534 · Hai chiều

[P534](P534/README.md) đảo chiều phân bổ không làm tăng AUC ổn định trên đối chứng ghép chặt.

## P535 · Phần dư affine

[P535](P535/README.md) −1,791 / −1,060 trên mẫu. Loại.

## P536 · Cạnh tranh giữa từ

[P536](P536/README.md) 48,636 / 57,408 trên mẫu, loại.

## P537 · Giữ nguyên điểm của tên đích

[P537](P537/README.md) cho đối thủ tự chọn vị trí làm ngưỡng thứ 32 tăng 4,199 / 4,265 logit. Chỉ chẩn đoán.

## P538–P539 · Chọn đường đọc

[P538](P538/README.md) 74,092 / 71,357. [P539](P539/README.md) oracle 86,774 / 92,206, không dùng khi suy luận.

## P540 · So cùng từ, khác cách chọn

[P540](P540/README.md) lợi thế đảo theo tiêu chí chọn.

## P541–P543 · Đổi xác suất từ và ngữ cảnh

[P541](P541/README.md), [P542](P542/README.md), [P543](P543/README.md). Có liên hệ khi chọn bằng nhãn, chưa có bộ chọn đơn ảnh qua ngưỡng.

## P544–P546 · Tách hiệu quả chọn từ và chọn attention

[P544](P544/README.md) 63,100 / 62,694, loại. [P545](P545/README.md) và [P546](P546/README.md) đổi tiêu chí chọn cùng lớp chỉ +0,513 / +0,242 trên nhóm ghép được. CI đều chứa 0.

## P547–P549 · Vai trò của tọa độ tên

[P547](P547/README.md) và [P548](P548/README.md) so sánh hai trần. [P549](P549/README.md) kiểm soát từ liền kề và DD. Chênh độ nhạy +0,783 / +0,659, CI đều chứa 0.

## P550 · Chọn và chấm khi thiếu tọa độ tên

[P550](P550/README.md) giảm khi chọn 1,690 / 1,363 và khi chấm 11,932 / 8,178 điểm AP trên nhóm 33–512. Chỉ hậu kiểm.

## P551 và P551b · Tần suất vào top 32

[P551b](P551b/README.md) không qua đối chứng cùng từ khác lớp ở cả hai split.

## P552–P553 · Giới hạn chọn

[P552](P552/README.md) chọn hoàn hảo giữa DD và P538 vẫn dưới 80 trên mẫu. [P553](P553/README.md) kiểm tra giải pháp thứ hai và khi đổi nửa gallery.

## P554 · CLS gốc kiểm tra attention

[P554](P554/README.md) 71,684 / 69,803 trên mẫu. Loại.

## P555 · Đối chứng chọn ngẫu nhiên

[P555](P555/README.md) P554 hơn chọn đều trong 32 phương án +9,496 / +8,504 nhưng vẫn thua DD. Trần chọn DD hoặc P554 chỉ 78,534 / 78,730 trên mẫu.

## [P556](P556/README.md) ·  Phân biệt biết danh sách lớp với biết đáp án

## [P557](P557/README.md) ·  Hai cách đọc trên từng phía có đủ không?

## [P558](P558/README.md) · Hai từ khác nhau

76,111 / 73,600 trên mẫu, dưới DD. Loại.

## [P559](P559/README.md) · Ảnh đúng phụ thuộc một từ cũng bị phạt

63/67 cặp đảo khi chỉ xét phạt lặp từ. 62/67 ca vẫn sai khi chấm toàn gallery.

## [P560](P560/README.md) · So ở điểm DD gần bằng nhau

Chênh mức tập trung +4,17 / +1,32 điểm phần trăm trên 203 / 402 truy vấn ghép được. Cả hai CI chứa 0.

## [P561](P561/README.md) · Cùng nhóm truy vấn

Chọn nhóm ghép được ở top 200 làm thay đổi mạnh kết quả hai cực đại.

## [P562](P562/README.md) · Phân rã chênh mAP theo trạng thái ở hạng đầu

Chọn theo nhãn giữa DD và P558 chỉ đạt 76,750 / 75,515 trên mẫu. Loại.

## [P563](P563/README.md) · Đối chứng hoán vị tên từ

Tỷ lệ thắng cặp 49,52% / 50,78% trên nhóm ghép được. Loại.

## [P564](P564/README.md) · Tương tác hai phía có nhãn

+2,48 / +1,41 điểm. CI chứa 0 ở Ext‑2. Chỉ hậu kiểm.

## [P565](P565/README.md) · Đối chứng tích hai mức tăng

Bỏ phần điểm do cùng tăng xác suất tên đúng làm tương tác còn −0,55 / −0,81. Chỉ hậu kiểm có nhãn.

## P566–P570 · Can thiệp vào từ dẫn đầu

- [P566](P566/README.md) Phần vượt của từ dẫn đầu
- [P567](P567/README.md) Tách khối lượng và hình dạng phân bố
- [P568](P568/README.md) Đảo vai khi phân tích
- [P569](P569/README.md) Đổi mốc cắt trên cùng các cặp
- [P570](P570/README.md) Độ nhạy với mốc cắt và mẫu số

P566–P567 chấm toàn tập theo giao thức chính. P568–P570 chỉ hậu kiểm chiều truy hồi và mốc cắt.

## P571–P573 · Từ đứng đầu của photo khi sketch có nhiều dự đoán gần nhau

- [P571](P571/README.md) Độ chắc chắn của sketch
- [P572](P572/README.md) Khác từ đứng đầu
- [P573](P573/README.md) Tác động của từ dẫn đầu photo

Các phép phân rã AP chỉ dùng hậu kiểm.

## [P574](P574/README.md) · Tập giả thuyết ở sketch

Mẫu 40 sketch mỗi lớp. Ảnh đầu đúng lớp tăng 3,90 / 2,26 điểm, mAP mất 8,66 / 2,00. Loại.
