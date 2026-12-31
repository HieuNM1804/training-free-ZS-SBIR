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

## [P575–P590](P575/README.md) · A/B/D, tách nhận dạng nguồn và nhận dạng lớp

Mẫu Ext‑1 và Ext‑2 gồm 40 sketch mỗi lớp, đầy đủ gallery. Không có method nào được giữ. D chỉ dùng tập tham chiếu 83 lớp ngoài hai split. Đổi từ ảnh nguồn sang ảnh khác cùng lớp với cùng 15 ảnh âm làm giảm tỷ lệ thắng 14,79 điểm khi căn bản đồ patch đã trừ trung bình, 1,26 điểm với fixed-prefix. Hiệu ứng 13,53 [12,15, 14,93] là tỷ lệ thắng cặp trên 83 lớp, không phải mAP. P587 bác giả thuyết chỉ do trừ trung bình. P588–P590 chỉ ra ưu tiên vị trí và chọn nội dung đều có ích. [P581](P581/README.md) thay chuẩn đóng góp patch bằng trung bình attention làm hại sketch nhiều hơn photo. [P579](P575/d579v.csv) đảo xếp hạng hướng co cùng phổ cho thấy cặp thật thua cách chọn theo phương sai. Không tối ưu thêm. Kiểm tra tiếp khả năng chuyển sang ảnh khác cùng lớp bằng ứng viên giữ biên độ của toàn bộ head. Không truy cập TU.

## P591 · Biên độ đóng góp và vị trí

Cố định hướng đóng góp từng patch, chỉ tráo độ lớn giữa các vị trí đối xứng sao cho cùng khoảng cách đến tâm. Bảo toàn tập giá trị trong từng nhóm, giữ nguyên ảnh đầu vào. [P591](P581/ab591.csv) cho chênh AP của can thiệp sketch so với photo −6,11 [−9,38, −3,08] / −12,16 [−16,91, −7,61]. Trọng số đúng vị trí quan trọng hơn ở sketch trong phép thử này. Chưa tách được cấu trúc nét vẽ khỏi nền trắng. Xem [kiểm tra độ ổn định](P581/stability591.csv), tái lập bằng `python compare.py ab591` và `python stability.py`. Chỉ dùng mẫu P575. Không chọn cấu hình theo kết quả.

## [P592–P596](P593/README.md) · Chênh hai phía yếu đi qua text. Ext‑2 mất chủ yếu số ảnh đúng trong top 200.

## P597 · Dao động của từ trong các cặp tham chiếu

Phương sai logit giữa hai sketch cùng nguồn đo trên 83 lớp tham chiếu tương quan hạng 0,995 với ghép sai nguồn trong cùng lớp. Trừ nửa phương sai ước lượng trước softmax làm thay đổi mAP −0,91 [−1,54, −0,32] / −0,23 [−1,74, +1,81]. Đổi sang cặp thật từ đối chứng tráo cùng phân bố hệ số chỉ thay đổi +0,048 / −0,003 điểm. Loại. Thống kê dao động theo từ chưa xác định được thông tin riêng của từng nguồn. Xem [bảng D](P575/d597.csv) và [kế hoạch](P575/p597.md). Thử tiếp độ nhất quán của bộ phận giữa các vật thể khác nhau trong cùng lớp thay vì đối sánh cứng tọa độ ảnh nguồn.

## P598 · Vị trí có thể hoán đổi

So khớp moment bậc hai trên 83 lớp tham chiếu, không dùng tọa độ để so từng patch. Tỷ lệ thắng trên ảnh đúng lớp khác nguồn đạt 92,44%, hơn trung bình có trọng số 1,91 điểm [1,14, 2,74] nhưng chênh −0,21 [−0,91, +0,54] so với FP. Không vượt tiêu chí. [Kết quả](P575/d598.csv) chỉ là chẩn đoán. Kiểm tra tiếp vai trò liên kết cặp bằng toàn bộ tập tham chiếu.

## P599–P601 · Sai lệch gắn với ảnh nguồn

83 lớp tham chiếu, 1.328 ảnh nguồn, 2.656 sketch. Trong 760 lượt DD có AP <20, bản vẽ thứ hai cùng nguồn đạt AP ≥80 ở 15,39%, so với 23,19% khi ghép bản vẽ nguồn khác cùng lớp. Chênh −7,80 [−10,81, −5,20] điểm phần trăm. Hai bản cùng nguồn cũng có xác suất chọn cùng lớp sai cao hơn 5,69 điểm trong toàn bộ lượt DD. Ghép điều kiện khó trên cả hai nhánh và hai bản vẽ còn 297 lượt, chênh FP trừ DD về phần tăng xác suất cùng lớp sai +1,72 [−3,34, +6,94]. Chưa thể kết luận ngôn ngữ khắc phục nhầm lẫn do cùng nguồn. Không giả định các bản vẽ cùng nguồn có người vẽ khác nhau. Tiếp theo kiểm tra xem tín hiệu nhầm lẫn có hiện diện ở photo trước khi được vẽ không. [Kết quả ghép](P575/d601.csv).

## P602–P603 · Sự đồng thuận giữa hai bản vẽ và ảnh nguồn

Trong 83 lớp tham chiếu, DD trùng lớp sai nổi trội với ảnh nguồn ở 31,74% lượt, so với 29,70% khi thay bằng ảnh khác cùng lớp, chênh 2,04 [1,15, 2,94] điểm phần trăm. P602 tính sau chấm trên 50 ảnh sai đầu tiên. Đây là bằng chứng liên hệ với ảnh nguồn. Không suy ra mọi lỗi này có trước khi vẽ. [Bảng P602](P575/d602.csv).

P603 lấy độ chồng lấp của ba phân bố trên 1.328 nguồn tham chiếu theo từng từ. Tăng trọng số cho từ đồng thuận đạt 75,08 / 72,99 so với DD 76,42 / 74,51. Chênh so cặp tráo cùng lớp, cùng phân bố hệ số là −0,085 [−0,344, +0,162] / −0,006 [−0,464, +0,446]. Loại. [Bảng P603](P575/d603.csv). Kiểm tra tiếp liệu bằng chứng phân biệt được nhiều vật thể khác nguồn trong một lớp có giá trị hơn đồng thuận cùng nguồn. Không dùng cặp ở tập đánh giá lúc suy luận.

## P604–P605 · Đồng thuận có thể thiếu tính phân biệt

Trong hai nửa lớp tham chiếu P604, trọng số P603 có tương quan hạng 0,442 và 0,426 với khối lượng trùng từ giữa lớp khác nhau. Tỷ số khối lượng ghép đúng lớp khác nguồn với ghép sai giảm từ 180,69 xuống 116,21 và từ 129,15 xuống 90,76. Đây là chẩn đoán theo khối lượng, không phải mAP. P605 hiệu chỉnh đồng thuận theo kỳ vọng tráo độc lập trên 1.328 nguồn, vẫn đạt 75,05 / 72,92 so với DD 76,42 / 74,51. Chênh −1,37 [−2,46, −0,36] / −1,59 [−3,50, +0,24]. Loại cách gán trọng số từ cố định này. Không dùng nhãn hay liên kết nguồn của tập đánh giá khi chấm. Tiếp theo kiểm tra trực tiếp khả năng chuyển tín hiệu giữa các vùng tương ứng khác nguồn, giữ cấu trúc head của FP. [P604](P575/d604.csv) và [P605](P575/d605.csv).

## P606–P608 · Trọng số thiệt hại AP trên tập tham chiếu

Trong các cặp DD xếp ngược, cả bản vẽ thứ hai lẫn photo nguồn sửa đúng 64,91% khi đếm cặp (P606). Khi mỗi ảnh sai đứng trước ảnh đúng thứ r nhận trọng số 1/(16r), các cặp đó chiếm 57,25% tổng phần AP mất. P607 kiểm chứng tổng đúng từng truy vấn. Với cùng cặp đảo nghiêm ngặt và loại quan hệ tự truy hồi khỏi thống kê, bạn vẽ cùng nguồn sửa 64,54% phần thiệt hại, đối chứng khác nguồn cùng lớp sửa 71,05%. Chênh −6,51 [−7,80, −5,24] điểm phần trăm. Phiên bản d608v sửa mẫu số của đường chéo trọng số 0, qua kiểm tra trực tiếp. [P607](P575/d607.csv), [P608](P575/d608.csv). Chưa thể suy diễn sang hai split.

## [P609–P611](P609/README.md) · Trên cả hai tập @all, ghép AP vẫn còn chênh tỷ lệ sửa đảo hạng −3,00 / −3,41 điểm phần trăm. Chỉ hậu kiểm.

## P612 · Độ lặp lại ở từng photo

Dùng 1.328 cặp tham chiếu tách lớp ước lượng căn trung bình tích điểm của hai bản vẽ với một photo. Chia điểm DD cho đại lượng này trước khi xếp hạng. Trên mẫu 40 sketch mỗi lớp, thay đổi −1,68 [−5,08, +1,45] / −0,20 [−6,12, +5,01]. So với tráo cặp cùng lớp, chênh +0,14 / −1,12. Các khoảng tin cậy chứa 0. Loại theo ngưỡng đã chốt. Xem [kế hoạch](P575/p612.md) và [kết quả](P575/d612.csv). Không kết luận mọi cách dùng tham chiếu đều thất bại.

## P613 · Có phải một vài ảnh nguồn chi phối kết quả?

Không thấy dấu hiệu đó trong đối chứng này. Giữ phép ghép AP@all P611, tính trung bình theo thiệt hại AP trong từng nguồn, rồi cho mỗi nguồn cùng trọng số. Bản vẽ cùng nguồn có tỷ lệ sửa cặp xếp sai thấp hơn đối chứng khác nguồn cùng lớp 2,03 [1,49, 2,69] điểm phần trăm ở Ext‑1 và 2,80 [2,00, 3,74] ở Ext‑2. Chênh âm ở 25/25 và 21/21 lớp, 1.696/2.499 và 1.544/2.100 nguồn. Kết quả mô tả có điều kiện trên AP. Không dùng quan hệ nguồn để suy luận. [Bảng](P609/equal_source613.csv) · [Mã](P609/source613.py).

## P614 · [Quan hệ cặp vùng](P614/README.md)

A / B giảm 0,552 / 0,349 điểm phần trăm tỷ lệ thắng trên photo khác nguồn cùng lớp so với FP. Không chấm toàn gallery.

## P615 · Các truy vấn có AP thấp

Trong phép ghép P611, nhóm AP@all dưới 20 có 1.600 và 1.743 truy vấn, chiếm 43,08% và 38,06% phần thiệt hại đo được tương ứng ở Ext‑1 và Ext‑2. Chênh tỷ lệ sửa cặp đảo giữa cùng nguồn và khác nguồn cùng lớp là −2,37 và −3,35 điểm phần trăm. Phân nhóm sau chấm. [Bảng](P615/results.csv).

## P616–P622 · Thông tin ở patch và xếp hạng theo lớp

Ở 1.328 cặp sketch, bản nhạy hơn với việc bỏ patch có AP thấp hơn 4,59 điểm. Bỏ patch ảnh hưởng nhất lại mất 1,96 điểm. Với cosine gần nhau, patch photo chứa tín hiệu bổ sung trên 66/83 lớp. P622 dùng trực tiếp hình học này, đạt 49,958 so với 49,140 FP trên 2.656 sketch tham chiếu. Tăng 0,818 [0,403, 1,247], còn 0,783 [0,358, 1,218] khi chỉ tính ảnh khác nguồn sau chấm. Dừng biến thể này theo ngưỡng +2, không chạy trên hai split. [Mã, lập luận và bảng](P616/README.md).


## P623–625 · So sánh hai bản vẽ sau kiểm soát biên của ảnh nguồn

Khi cả hai photo nguồn đều xếp đúng và biên lệch tối đa 0,0025, bản vẽ cùng nguồn sửa ít hơn 5,62 điểm phần trăm ở 16,48% thiệt hại được ghép. Tín hiệu trong không gian patch không qua kiểm tra sau chuẩn hóa theo lớp. [P623](P623/README.md)

## P626–629 · Đóng góp của head vào lỗi lặp lại

Bỏ head 7, có chênh lệch lớn nhất ở lỗi cùng nguồn, làm mất 3,19 mAP trên 83 lớp. Dấu chênh khi ghép theo cosine phụ thuộc vào bản vẽ dùng để ghép. [P626](P626/README.md)

## P630–642 · Dịch miền, phép chiếu và lỗi ngược chiều

Dịch hai phía về trung điểm giữ nguyên tỷ số chéo của bốn điểm DD. Chiếu lên mặt phẳng trung trực đạt 76,972 / 75,385 trên mẫu 1.000 / 840 sketch. Hơn phép dịch 0,083 / 0,178, cả hai CI chứa 0. Loại theo ngưỡng. [Báo cáo](P630/README.md) và [đối chứng](P630/contrast640.csv).

## P643–657 · Phân bố từ, đóng góp theo độ sâu và phản chứng

Phân bố đầy đủ cho phép khôi phục gần sát vector DD. Trong bảy cách đọc, dùng nhãn chọn từng truy vấn đạt 83,20 / 81,70, chỉ là trần chẩn đoán. Chỉ sửa nhóm trượt toàn bộ top 200 đóng góp tối đa 0,54 / 0,55. FP photo tăng 2,17 trên Ext‑1 nhưng giảm 3,24 trên Ext‑2. Thành phần thứ tự chung của AP@200 giảm ở cả hai. P655 khớp độ tập trung đạt 77,53 / 72,30. Loại. [Chi tiết](P643/README.md) · [Phân rã](P643/results657.csv).

## P658–660 · Kiểm tra cặp sketch tham chiếu

Không qua đối chứng hoán vị nguồn và cột. Trên tham chiếu đạt 48,995 so DD 63,058. Loại. [P658–660](P658/README.md)

## P661 · Ảnh dễ tăng điểm với nhiều sketch khác lớp

Hiệu ứng yếu hơn ở top 200. Bác bỏ giải thích riêng cho đầu bảng. [P661](P661/README.md)

## P662–663 · Phản ứng MLP phía photo

Phản ứng sau can thiệp đạt 75,89 / 71,50. So với DD giảm 0,53 / 3,01. Không qua ngưỡng kể cả đối chứng trần trên Ext‑1. [Kết quả](P662/README.md)

## P664–668 · Thay gallery và tách nguồn

Chênh log riêng lớp bị nhầm +1,109 / +1,177. Đối chứng ngược gần 0. [Bằng chứng](P664/README.md)

## P669 · Thứ tự từ và dãy xác suất

Cả hai đóng góp vào mức tăng log điểm của photo sai. Đổi riêng thứ tự đạt 77,15 / 72,48, đổi dãy xác suất đạt 75,87 / 71,95. Loại. [Báo cáo](P669/README.md)

## P670–671 · Ghép theo cặp lớp

Chênh log theo lớp giữ được trên top 200, chênh thiệt hại AP giữa hai chiều chưa rõ. [Bảng](P670/README.md)

## P672 · Ghép mức nhầm ban đầu

Hai chiều đều dương. Chênh giữa hai chiều có CI chứa 0 trên Ext‑2. Không quy lỗi riêng cho FP. [Báo cáo](P672/README.md)

## P673 · Xác suất trùng từ khi chọn chung

Không qua 8 điều kiện CI trên các cặp ghép sát theo điểm DD. Không chấm mAP. [Đối chứng](P673/README.md).

## P674–678 · Nhiều vùng photo hay một trục mạnh?

Không qua ngưỡng khi kiểm soát điểm DD, FP, đảo vai và dùng sketch khác lớp. Cùng ảnh đúng có thể cho đáp ứng patch trái dấu. [Kết quả và giới hạn](P674/README.md).

## P679–680 · Cặp cùng nguồn và cùng lớp

Dùng chung sai photo có thể làm hai hiệu sketch–photo giống nhau hơn. Lợi thế ghép đúng nguồn rõ hơn với phân biệt cá thể trong cùng lớp. [Bảng và phân rã](P679/README.md).

## P681–682 · Giảm cạnh tranh giữa các từ theo vùng của từng ảnh

Không qua ngưỡng trên tham chiếu. Sửa ròng nhiều cặp vẫn có thể mất AP vì lợi thế ở hạng sâu. [Phân rã và kiểm tra](P681/README.md).

## P683–685 · Mất thứ hạng dù vẫn tìm được ảnh đúng

775/840 truy vấn Ext‑2 có hit ở hai cấu hình đóng góp −2,97 trong −3,24 điểm. Quy lỗi theo điểm phụ thuộc thang đo. [Bảng và giới hạn](P683/README.md).

## P686 · Mốc tham chiếu chưa đủ phân giải thứ hạng cao

Không xác định được chiều của chênh lệch khi tách riêng phía ảnh đúng và ảnh sai. [Kết quả](P686/README.md).

## P687–689 · Bất đồng từ đầu trên photo

Chênh so với tráo ngẫu nhiên có CI âm ở cả hai mẫu @200. Sau ghép cùng lớp theo độ tự tin, chưa đủ bằng chứng trên Ext‑2. [Báo cáo](P687/README.md).

## P690 · Ép hai bản vẽ dùng cùng một từ

Giảm 0,66 điểm so với hai bản được dùng từ riêng. Chẩn đoán D, không hợp lệ cho suy luận một sketch. [Chi tiết](P690/README.md).

## P691 · Hai sketch cùng yếu

Tăng so với trung bình hai bản tập trung ở nhóm chênh nhiều điểm. Chưa có lợi thế so với bản tốt hơn ở nhóm cả hai AP dưới 20. [Chi tiết](P690/README.md).

## P692–693 · Tách loại nhiễu khỏi đưa vào thông tin mới

Nhóm chênh lớn tăng 23,48 điểm khi biết trước sketch tốt. Trong đó 21,57 điểm do đưa thông tin từ bản tốt vào. Chỉ bỏ thành phần patch trên toàn tham chiếu chưa giúp rõ. [Chẩn đoán](P692/README.md).

## P694–696 · Dư địa sửa các từ gần hòa

[Tín hiệu ở từng từ](P692/README.md) chưa chuyển thành mAP. [P695 và cận P696](P695/README.md) loại đổi chỗ một lượt các cặp liền kề cách nhau tối đa 0,1 logit trong top 32.

## P697 · Chỉ sửa từ dẫn đầu

Tốt nhất theo nhãn từng sketch đạt 79,168 / 81,044 trên hai mẫu. Không có bộ chọn hợp lệ nào trong ba đối chứng đạt mức tăng 1,5 trên cả hai. [Kết quả](P695/README.md).

## P698–702 · Từ hữu ích và quyền lựa chọn

80% / 92% AP mất vẫn ở nhóm có từ hữu ích. Phân rã lợi thế khi dùng nhãn và chuyển gallery. [Kết quả](P698/README.md).

## P703–704 · Thứ hạng và nội dung từ

Chọn hạng cố định theo lớp chưa giúp. Lợi thế của hạng từ được CLIP đề cử trên chính sketch chưa rõ ở Ext‑2. [Chi tiết](P698/README.md).

## P705–706 · Kiểm tra đồng xuất hiện có nhãn

Ưu tiên từ thường xuất hiện cùng nhau làm mất 0,917 / 1,583 điểm so với đếm riêng trên hai mẫu. [Báo cáo](P698/README.md).

## P707 · Chia đều một phiếu trên mỗi sketch hỗ trợ

Tốt hơn đếm riêng nhưng CI so DD chứa 0 trên Ext‑2. Chỉ chẩn đoán có nhãn. [Bảng](P698/results707.csv).

## P708 · Chia phiếu giữa các patch của một sketch

Giảm 3,514 điểm trên tập tham chiếu và không hơn tráo vị trí. [Kết quả](P708/README.md).

## P709–712 · Độ phủ của từ đại diện

Lợi thế cosine ở từ sau hạng 512 không còn rõ sau khi ghép cùng hạng. [Chẩn đoán](P708/README.md).

## P713–714 · Đối chiếu lân cận sau ghép mềm

Dùng cùng vector chọn và đọc vùng buộc tích hai hiệu không âm. Khi tách hai nửa vẫn chưa hơn tráo lân cận trên 19.661 cặp. [Đối chứng](P713/README.md).

## P715–723 · Kiểm tra block 11 và đối chứng mô tả

[Block 11](P715/README.md) chưa đạt điều kiện can thiệp. [Mô tả 601 tên](P717/README.md) cho thấy logit đối thủ tăng nhanh hơn tên đúng. [Thay từng tên](P720/README.md) cải thiện rõ ở harp. Bộ câu ưu tiên mAP chỉ tăng 0,69 và 0,33 điểm trên mẫu tách nguồn. Đã dùng nhãn phát triển để chọn câu nên không tính vào mục tiêu zero-shot.

## P724–743 · Lỗi trùng giữa các cách đọc và đối chứng hình học

[Khôi phục khoảng cách vùng](P724/README.md) không cải thiện P376 rõ rệt. [P726–743](P726/README.md) cho thấy các lớp sai đã gây thiệt hại từ phía ảnh. Chia đôi từ điển hoặc giữ hiệp phương sai logit không giải quyết vấn đề. Các kết quả là chẩn đoán.

## P744–748 · Đảo dấu logit và đáp ứng theo vùng

[Phép đo](P744/README.md) không cho thấy lợi thế ổn định của attention cao so với tráo vị trí khi chấm đủ cặp khác nguồn.

## P749–754 · Entropy và thứ tự từ

[So sánh hai bản cùng nguồn](P749/README.md) cho thấy thứ tự từ giải thích phần lớn chênh AP. Độ tự tin không chọn được cách đọc tốt hơn một cách ổn định.

## P756–759 · Mô tả cho lớp giảm và cạnh tranh giữa các tên

[Đổi câu theo phía](P756/README.md) và [đối chứng ba từ cạnh tranh](P758/README.md) trên 601 tên. Trong 32 phép chỉ sửa sketch, 30 giảm AP ở mẫu chọn. Giữ câu sketch ngắn, đổi riêng câu photo của harp tái lập +5,44 AP. Khi giữ câu window mặc định và kéo dài 600 câu khác, trả ba đối thủ về câu ngắn khôi phục 72,8% thiệt hại. Không tái lập với skyscraper. Hai bộ câu không tăng mAP ổn định. Dùng nhãn phát triển để chọn câu, chỉ chẩn đoán.
## P760–775 · Từ chẩn đoán mô tả đến độ ổn định khi đổi bản vẽ và photo

[P760](P760/README.md) bác dùng đồng thuận 2 bản tham chiếu để chọn mô tả. [P761–763](P761/README.md) phân tích mức nhạy với bản vẽ khi thay cosine bằng truy hồi qua text. [P764–766](P764/README.md) loại nghịch đảo hình học từ điển, vì khuếch đại các trục yếu. [P767–775](P767/README.md) kiểm tra các hiệu ứng trên 920 cặp nguồn trong hai tập phát triển. Khác biệt giữa các cặp ảnh giải thích 79,0% và 76,5% mức giảm phương sai thứ tự. So trong cặp, với P376, bản có lỗi tập trung hơn thấp hơn 5,91 và 5,09 AP. Chỉ đo sau chấm. Không áp dụng nhãn, thống kê gallery hay liên kết nguồn vào thuật toán. Chưa có cấu hình mới đạt 80.
## P776–783 · Trần khi chỉ xử lý các truy vấn trượt top 200

[P767, các mục P776 đến P783](P767/README.md) dùng P376 toàn tập, chạy lại 997 và 671 truy vấn trượt top 200 ở hai split. Trên Ext‑2, 591/671 có AP toàn bảng cao hơn kỳ vọng giữ 200 đầu sai và xáo phần đuôi. Chọn bằng nhãn giữa năm phép so trên cùng vector chỉ trong nhóm trượt có trần 76,778 và 76,313 toàn tập. Không chuyển cách đọc chỉ cho nhóm này. Muốn tăng điểm cần thay thứ tự ngay cả khi đã có ảnh đúng ở đầu bảng. Không có kết quả chính thức mới.
## P784–786 · Truy vấn đã có ảnh đúng và lỗi do từ trội

[P784–786](P784/README.md). Có 1.926 và 2.331 truy vấn đã có ảnh đúng ở top 200 nhưng AP dưới 50. Phần thiệt hại tương ứng 9,90 và 14,99 mAP. Xóa từ trội ở từng ảnh đang thắng sau khi ghép độ khó có tỷ lệ sửa và phá gần như nhau. Không ưu tiên phạt từ trội.
## P787 · Kiểm tra từ chung

[P787b](P784/README.md) đã sửa sai khác do đồng điểm và kiểm chứng lại. Chiếu bỏ hướng từ trội chung không thắng cosine. Chỉ 3,23% / 8,62% khối đảo trong nhóm có trúng nhưng AP thấp ở P785 là cặp cùng từ trội. Xét nguyên nhân ở các cặp khác từ.
## P788–790 · Tách hai phía và ảnh hưởng của cách chọn nhóm

[P788 đến P790](P784/README.md). Không có bằng chứng quy toàn bộ lỗi cho riêng sketch hay photo. Thay tổng bằng cực đại giảm 1,734 / 0,246 mAP trên mẫu phát triển. Mức tăng trong nhóm AP thấp Ext‑2 không chuyển rõ ràng sang bản vẽ khác. Loại theo kế hoạch. Tập trung thay cách hình thành bằng chứng thị giác trước khi so khớp, tránh chọn tiếp giữa các thứ tự có sẵn.
## P791 · Mẫu số AP@200

[P791](P784/results791.csv) tách tử và mẫu theo hai thứ tự thay. Trong nhóm khó Ext‑2, P@200 tăng 5,82 điểm phần trăm nhưng toàn mẫu giảm 0,57. Mẫu số không giải thích mức tăng cục bộ. Chưa có cấu hình mới vượt P376.
## P792–796 · Độ nhạy khi đổi vị trí value

[Chẩn đoán](P792/README.md). Năng lượng sai phân thô không bất biến với dịch logit. Hiệu giữa hai từ khắc phục điểm này nhưng không phân biệt hai ảnh tốt hơn đối chứng. Dừng hướng độ nhạy vị trí tại block cuối.
## P797–804 · Lược bỏ, value và đối chứng cùng mức thay đổi biên

[P797–804](P797/README.md). Không giữ chuẩn hóa photo theo tập từ của sketch hoặc trừ thành phần theo bán kính. Các block 9–11 đóng góp 87–88% biến thiên qua value trên các cặp đảo hạng. Đối chứng vẫn đúng có tỷ trọng gần tương đương. Không quy tỷ lệ này thành phần trăm lỗi. Chưa có kết quả toàn tập mới.

## P805–807 · Mô tả trên 601 tên

[Thử dấu câu và cụm định nghĩa](P805/README.md). Harp +4,378 và dolphin +1,732 AP. Chọn câu có dùng nhãn, đổi chung −0,024 / +0,175 mAP trên mẫu phát triển mở rộng. Không giữ, không cập nhật điểm chính.

## P808–828 · Phân biệt thiếu từ và sai trọng số

[Báo cáo](P808/README.md). Loại P813, P820 và P823. P825 giữ tọa độ tên, thêm từ từ bản vẽ thứ hai tăng 3,103 / 4,080 trên mẫu, chỉ hậu kiểm. P828 chọn bằng nhãn giữa bốn cách đọc cũ chỉ đạt 79,259 / 80,355 toàn tập. Mốc hợp lệ giữ P376. TU vẫn khóa.

## P829–838 · Từ được xác nhận và tác dụng truy hồi

[Báo cáo](P829/README.md). Loại P832. Mức tăng số từ trùng không đảm bảo tăng AP. Chưa dùng kết quả P836b. P837–838 dùng thông tin ghép chỉ sau chấm. P376 vẫn là mốc toàn tập.

## P836b và P839–845 · Chuyển từ giữa các bản vẽ

Đã chấm [P836b](P829/README.md) trên cache khớp hash. Bằng số từ và khối lượng vẫn chưa hơn lấy các hạng 33–64. [P844](P839/README.md) tìm thấy liên hệ giữa hai nhóm từ tách rời trên hai nửa gallery, chỉ hậu kiểm. Loại [P845](P845/README.md), D giảm 7,07 / 8,66 điểm so P376 trên mẫu. P376 vẫn là mốc toàn tập.

## P846–851 · Từ ngoài top 32 và độ sâu truy hồi

[P846–848](P846/README.md) loại đồng thuận vị trí. Đối chứng có dấu dự báo từ hữu ích nhưng chỉ hơn 2,56 / 2,17 điểm khi so cùng hai từ ở hạng tương đương của lớp khác. [P849–851](P849/README.md) đã chấm lại trên mẫu P767. Loại phép chiếu cung, +0,559 / −0,616 theo chuẩn chính so P376. Hiệu ứng đổi @all sang @200 là −0,428 / −0,829 điểm, CI đều âm. Kết quả chính giữ đủ lớp, nguồn và bản trùng. Không công nhận goal.

## P852–855 · Mô tả ba lớp với 601 tên

[Báo cáo và mã](P852/README.md). Trên 7.023 / 6.374 bản vẽ khác nhưng chung nguồn với P852, đổi câu sketch làm tăng 3,09 điểm AP lớp parrot và 6,80 cho window, giảm 8,27 cho snail. Chênh mAP gộp của từng thay đổi đều có CI chứa 0. P854 kiểm chứng sai số khi thay batch. P855 cho thấy top 1 không giải thích hết thay đổi. Đây là chẩn đoán có dùng nhãn, không phải hệ zero-shot.

## P856–862 · Câu mô tả và lớp cạnh tranh

[P856](P856/README.md), [P857–859](P857/README.md), [P860](P860/README.md), [P861–862](P861/README.md). Có 26.873 sketch ở bảng 601 tên. Câu glass panes cho window tăng 7,27 điểm AP lớp, door giảm 7,00. Hai cặp chọn bằng nhãn cho thấy phần dịch logit chung giải thích phần lớn đổi AP trong cả hai giao thức. P861 vi phạm kiểm tra sai số. P862 đã qua. Chỉ hậu kiểm.

### P863–864 · Phần chung và phần phân biệt

[P863](P863/README.md) cho thấy trừ dịch câu đo bằng đọc đều 49 patch xóa lợi ích trên parrot. [P864](P864/README.md) kiểm tra mọi token trên mẫu 1.000/840 sketch. Dùng chênh lệch hai giả thuyết thay phân bố gốc giảm 2,84/0,82 điểm. Bác bỏ cả hai cách trừ.

### P865–869 · Đối chiếu review về biểu diễn qua từ điển

[P865](P865/README.md) kiểm tra lại Z trên hai tập. Z gốc 75,10/73,29, Z Route 76,72/73,10 và P376 76,44/75,32. Khi thay riêng F49 bằng N49 phía sketch trong Z Route, đạt 77,17/74,15. Chưa có một cấu hình đạt cả hai mục tiêu.

[S01 toàn tập](P866/README.md) xác nhận tương tác Route × từ điển +2,71/+4,68 điểm. [S01 tách thành phần](P867/README.md) trên mẫu cho thấy cần phân biệt bỏ tự chú ý CLS với thay query. [S02–04](P868/README.md) kiểm tra giữ moment, xoay và phép chiếu tuyến tính. [S05](P869/README.md) cho thấy hạ từ đầu làm sai hướng của phân bố photo. Các kiểm tra trên mẫu chưa xác lập phương pháp. Ưu tiên tách vai trò của việc chuyển khối lượng sang patch với bỏ giá trị CLS trong attention cuối và kiểm tra đối chứng giữ dãy xác suất. Không mở TU hay thay backbone.

[P870](P870/README.md) tách thứ tự từ và dãy xác suất khi chuyển N50 sang N49. Hiệu ứng tương tác liên quan dãy xác suất là +1,165/+3,088 điểm, phần thứ tự là +1,418/+1,026. Chênh lệch hai phần có CI chứa 0 ở cả hai tập. Không đủ bằng chứng ưu tiên chỉ sửa thứ tự từ.

### P871–880 · Tách hai đường CLS và kiểm tra D

[P871–872](P871/README.md) cho thấy bỏ self-attention CLS có tương tác với từ điển ngay cả khi thay query trước. [P873](P873/README.md) bị loại, hơn 91% hệ số trả về 0. [P874](P874/README.md) và [P875](P875/README.md) cho thấy đối nghịch giữa hai đường còn hiện diện khi tráo ảnh, không chuyển thành quy tắc đổi dấu hai phía. [P876](P876/README.md) và [P877](P877/README.md) tìm thấy tích chéo giữa head gây mất 29,01 / 24,98 điểm trong chẩn đoán BB. [P878](P878/README.md) khớp head hỗ trợ từ trên phân bố đầy đủ gần như không đổi mAP. Loại. [P879](P879/README.md) và [P880](P880/README.md) chỉ trên D, 83 lớp tham chiếu. Hạng cạnh tranh có ích khi dự báo sai lệch softmax, nhưng ghép cùng nguồn chưa hơn tráo nguồn trong lớp. Không chọn cơ chế cặp này.

[P881–883](P881/README.md) dùng 3 bản vẽ cho 1.324 nguồn tách biệt. Dùng lại một bản khi đo góc làm cos² Fisher tăng gần gấp đôi. Hai hướng thay cách đọc đều không vượt tráo nguồn cùng lớp ổn định ở Fisher khi tách bản vẽ.


[P884](P884/README.md) và [P885–886](P885/README.md) trên D. N49 giảm 4,79 / 4,51 ảnh sai chung trong top 200. Các lỗi lặp biến mất, trừ chiều ngược, đóng góp +0,82 / +0,91 điểm AP.

## [P887–P889](P887/README.md) và [P890](P890/README.md) · Ảnh được nhiều lớp sai truy hồi

Hậu kiểm D trên 83 lớp tham chiếu. Hai số trong mỗi cặp ứng với hai nửa lớp chẵn và lẻ. Khi đổi N50 thành N49 ở sketch, nhóm photo gây mất AP nhiều ở các lớp khác đóng góp +3,27 / +3,50 điểm AP. Nhóm còn lại đóng góp −1,44 / −1,17. Cách chia nhóm dựa trên N50. Khi chia theo F49, cả hai khoảng tin cậy của chênh lệch giữa tác động của thứ tự từ và dãy xác suất đều chứa 0. Chưa đủ bằng chứng để ưu tiên chỉnh thứ tự từ.

## P891–895 và P896–897 · Lỗi chung

[D](P891/README.md) không xác nhận lợi ích riêng nguồn bền vững. [P896–897](P896/README.md) có tương tác cách đọc và từ điển trên số ảnh sai chung. Chưa cải thiện cả hai tập. Không đổi P376.

## [P898](P898/README.md) · Tách số lỗi và phân bố ảnh sai

Ở 32.875 token, phần do phân bố là −0,195 / −0,191 ảnh chung. Chưa chứng minh giảm số lỗi hay tăng AP hai tập.

## [P899–900](P899/README.md) và [P901](P901/README.md)

Dấu hiệu CLS của photo đi ngược dự đoán. Ảnh gây nhầm phổ biến cũng hay được tìm đúng. Tương tác CLS trong các bộ ba gần hòa chưa đạt.

## [P902–905](P902/README.md) · Chia đôi attention theo nội dung photo

Loại. Lợi ích xuất hiện sau hạng 200 ở cả hai tập. Trên mẫu, Δ so P376 theo cutoff chính là +0,594 / −0,305.

## [P906–907](P906/README.md) · Tách hai yếu tố ở photo

Hai yếu tố đều đóng góp sau hạng 200. Chưa có khác biệt rõ giữa chúng. Giữ quyết định loại.

## [P908–912](P908/README.md) · Ghép hai phần

Loại. Ép ghép một đối một giảm mAP@all so với ghép cho phép lặp. Bằng chứng trên top 200 chưa ổn định.

## [P913–920](P913/README.md) · Chuẩn photo

Lợi ích dot so cosine có thật trên mẫu. Loại diễn giải chuẩn là độ tin cậy phổ quát. Tráo trước ghép cho tỷ lệ thắng cao, đổi điểm ghép đổi dấu.

## [P921](P921/README.md) · Mâu thuẫn khi sửa bằng một độ bù cố định cho photo

Khối lượng lỗi ban đầu cần sửa trái chiều trong cùng cặp photo đạt 2,57 / 3,37 điểm trên toàn bảng, chỉ 0,74 ở Ext‑2 @200. Không suy ra trần AP.

## [P922–923](P922/README.md) · Nhóm ảnh sai lập bằng DD trên các lớp tách biệt

Nhóm cao có đóng góp cả lỗi lẫn hit cao hơn. Chênh lợi ích N49 trừ N50 giữa hai nhóm là +0,33 / +0,06 điểm, cả hai CI chứa 0. Không xác nhận cơ chế ưu tiên sửa nhóm này qua thay đổi thứ tự từ.

## [P924–926](P924/README.md) · Đổi N50 sang N49 làm thay đổi photo nào được tìm thấy

Chênh giữa hai nhóm photo về mức giảm mất AP sau điều chỉnh là +3,33 / +2,65. Trên Ext‑2 @200, bỏ gC và trả gM có vai trò tương đương trong chênh này. Nhóm giảm lỗi sai nhiều hơn cũng giảm lượt đúng nhiều hơn, cả 100 cách chia lớp ở cả hai tập. Thống kê nhóm, chưa phải phương pháp.

## [P927](P927/README.md) và [P928–929](P928/README.md) · Biên log đúng trừ sai

Lợi ích trung bình qua toàn gallery mất ở top 200 của DD. Hai phần của thay đổi có dấu trái ngược trên top này.

## [P930–932](P930/README.md), [P933–936](P933/README.md), [P937–938](P937/README.md) và [P939](P939/README.md) · Đối sánh phần bị giữ lại

Trên mẫu 1.000/840, khớp độ dời và quan hệ giữa patch đều không đạt tiêu chí. Tác động của cắt các cạnh theo vị trí đảo dấu khi khống chế lượng attention bị chuyển. Đồng thuận tách hai nhóm kém DD trên cặp từ cố định. Đã loại.

## [P940–942](P940/README.md) · Kiểm tra chuyển giao

Thay đổi cách chia làm lợi thế chọn ngắt bằng nhãn biến mất. Không giữ.

## [P943–944](P943/README.md) · Dự đoán quan hệ vùng

Độ dịch dự đoán được phần lưới giữ lại trên photo đúng nhưng ảnh sai sát điểm cũng hưởng lợi. Loại.

## [P945–946](P945/README.md) · Kiểm tra cùng diện tích và ảnh nguồn

Lợi ích khớp hình học cũng xuất hiện cho sketch khác lớp. Ngay trên ảnh nguồn, bộ đo không tốt hơn giữ nguyên vị trí. Dừng cách khớp này.


[P947–949](P947/README.md) · Hiệu ứng chọn từ chuyển giữa hai nửa gallery nhưng cần nhãn. Oracle một cặp chỉ +0,79 / +2,45 mAP trên mẫu. Cặp tự lặp khác nguồn thiếu độ phủ.

[P950–951](P950/README.md) · Chênh AP có tín hiệu đặc thù theo lớp, thiếu cơ sở ưu tiên riêng phía ảnh đúng hay sai.

[P952–954](P952/README.md) · Vị trí phân biệt ảnh nguồn, không đạt 55% ở cặp sát điểm. Loại ghép trực tiếp vị trí.

[P955](P955/README.md) · Phần dư vị trí trong sketch không phân biệt đáng tin cậy từ tốt hơn theo AP. Không chuyển sang MVP.

[P956b](P956/README.md) · Trần di chuyển một ảnh nguồn P376 +0,053 / +6,90 ở mẫu. 39/840 trường hợp không hit đóng góp 4,64 điểm Ext-2. Không dùng oracle làm retrieval.

[P957](P956/README.md) · Chấm chéo trên cùng mỗi tập xác nhận oracle một ảnh rất nhạy với mẫu số @200, yếu ở @all trên cả hai tập.

[P958](P956/README.md) · P376 Ext‑1 cần ngân sách tối thiểu 38 ảnh đúng hoặc 193 ảnh sai mỗi truy vấn để trần di chuyển một phía chạm +4 điểm trên mẫu.

[P959](P959/README.md) · Cùng từ trội chỉ chiếm 2,76% / 5,43% phần mất AP ở P376. Loại hướng chỉ xử lý nhóm đó.

[P960](P959/README.md) · Ưu tiên cùng từ của ảnh thắng không tách được đảo đúng và sai khi ghép chênh log.

[P961–963](P961/README.md) · Loại đối sánh hai nửa từ điển và bỏ nhóm từ trội. P962 sửa đối chứng nội suy bằng thứ hạng, không thay kết luận P953–954.

[P964–965](P964/README.md) · Bỏ tương tác CLS và patch trong MLP phá nhiều thứ hạng hơn sửa ở sketch.

[P966–969](P964/README.md) · Bác bỏ giả thuyết về dấu tương tác CLS và patch. Thắng bộ ba 62,95% nhưng ΔmAP −0,018 trên Ext-1.

[P970](P964/README.md) · Chênh mAP gần 0 phần lớn vì các sketch phản ứng khác chiều. Mười hit đầu đóng góp chưa tới 0,02 điểm tuyệt đối.

[P971](P971/README.md) · Loại bộ chọn MLP. Dùng nhãn chọn bốn nhóm hoặc giữ nguyên P376 cũng chỉ đạt 78,347 / 80,415 trên mẫu.

[P972](P972/README.md) · Cả hai họ còn thất bại ở 135 / 104 truy vấn dưới 50 AP. Đóng hướng chọn can thiệp.

[P973](P973/README.md) · Trong nhóm khó chung, top 32 có từ qua hai nửa ở 53/135 và 45/104 sketch.

[P974](P974/README.md) và [P975](P975/README.md) · DD có ưu thế so với chọn đều ở top 32. Top 512 chịu ảnh hưởng mạnh từ số cơ hội.

[P976](P976/README.md) · Tín hiệu nhận ra lớp đúng còn yếu khi so với lớp sai mạnh nhất. Kiểm tra chéo độc lập trước khi kết luận.

[P977](P977/README.md) · Khối lượng từ dự báo lớp cạnh tranh xuyên nửa gallery. Kiểm tra tác dụng riêng từng truy vấn.

[P978](P978/README.md) · Đối thủ của chính sketch gắn với phần mất AP nhiều hơn đối thủ của sketch khác cùng lớp khác nguồn. Kiểm tra hiệu ứng chung với cách chấm.

[P979](P979/README.md) · Chưa xác nhận lợi thế riêng của nhiều từ ở Ext‑2 sau đối chứng cùng lớp.

[P980](P980/README.md) · Chênh lệch theo sketch chỉ 2,54 / 3,99 điểm phần trăm ở cosine CLIP gốc. Tách phần AP mất tuyệt đối.

[P981](P981/README.md) · Không xác nhận text làm tăng phần mất tuyệt đối do lớp cạnh tranh. Kiểm tra thiên lệch chọn đối thủ.

[P982](P982/README.md) · Kết luận phụ thuộc nguồn chọn đối thủ. Tách phần tăng AP mất trên từng lớp.

[P983](P983/README.md) · Đối thủ P977 chiếm 43,73% / 49,68% phần tăng mất AP theo lớp. Cần tách biến động do hạng.

[P984](P984/README.md) · Phân rã theo từng ảnh đúng bác giải thích đảo hạng phổ quát.

[P985](P985/README.md) · Tăng đảo hạng lặp lại ở 78,20% / 78,00% cặp sketch và lớp sai có tăng ở nửa kia. Cần kiểm soát độ khó từng sketch.

[P986](P986/README.md) · Lỗi theo cặp sketch và lớp sai lặp lại sau kiểm soát độ khó và lớp. Chưa có quy tắc phát hiện không nhãn.

[P987](P987/README.md) · Loại kiểm tra phương sai chênh logit. Không đạt 55% trên bộ ba sát điểm.

[P988](P988/README.md) · Trượt kiểm tra chéo kênh và đối chứng tráo vùng.

[P989](P989/README.md) · Nhóm lỗi lặp lại tăng đảo hạng sau chiếu tuyến tính, cần kiểm tra đường phân rã khác.

[P990](P990/README.md) · Đóng góp phép chiếu đổi dấu theo đường phân rã. Điểm của đối chứng phi tuyến vượt miền KD, không công nhận benchmark.

[P991](P991/README.md) · Phép làm trắng trước softmax không đạt. Đóng góp phép chiếu phụ thuộc đường phân rã.

[P992](P992/README.md) · Độ dài từng hàng giải thích phần lớn lỗi của đối chứng làm trắng. Không suy rộng sang P376 gốc.

[P993](P993/README.md) · Giữ nguyên dãy xác suất và chỉ đổi thứ tự từ vẫn giảm 22,37 / 22,96 điểm trên mẫu. Loại.

[P994](P994/README.md) · Lớp có tỷ lệ đảo tăng ở nửa kia chịu thêm 4,504 / 4,945 điểm AP mất. Đây là chẩn đoán có nhãn.

[P995](P995/README.md) · Ảnh sai thực sự vượt lên trong nhóm P994. Phân rã không phải điểm có thể thu hồi.

[P996](P996/README.md) · Đồng vị trí của từ đạt 57,45% / 47,58% trên bộ ba P376. Loại.

[P997](P997/README.md) · Khi đổi về cùng độ sâu, P996 vẫn trượt kiểm tra trên Ext-2.

[P998](P998/README.md) · Với cùng ảnh đúng và hai biên tương đương, không cách đọc nào đạt 55% ở cả hai phía xung đột.

[P999](P999/README.md) · So với đổi cả hai phía, chỉ đổi photo không tăng rõ tỷ lệ thắng đồng thời cả hai phía xung đột.

[P1000](P1000/README.md) · P998 giữ các ảnh đúng quan trọng nhưng các cặp riêng lẻ chỉ chiếm 0,66% / 3,17% phần thiệt hại mới trong mẫu.

[P1001](P1001/README.md) · Đổi riêng photo sang CLIP gốc qua text không qua ngưỡng trên cả hai mẫu.

[P1002](P1002/README.md) · Chỉ thay photo giữ khoảng 93% phần đúng khi hai cách bất đồng, nhưng sửa 35,64 / 35,28% phần sai theo trọng số AP. Loại.

[P1003](P1003/README.md) · Cả bảy cách cùng xếp sai chiếm 7,486 / 3,162 điểm mất. 39 sketch không hit ở Ext-2 tính riêng.

[P1004](P1004/README.md) · Hạng đúng đầu tiên trung vị 588 / 460 trên nhóm P376 không hit trong top 200.

[P1005](P1005/README.md) · Cosine cứu ít nhất 10 hit ở 32/83 và 15/39 truy vấn trượt, không đạt điều kiện tăng AP toàn gallery.

[P1006](P1006/README.md) · Dừng ở block text 11 giảm 11,62 / 11,19 điểm trên hai mẫu so với P376. Loại.

[P1007](P1007/README.md) · Đổi thứ tự từ đóng góp 9,836 / 9,100 điểm trong chênh lệch hai tầng cuối text, lớn hơn đổi dãy xác suất.

[P1008](P1008/README.md) · Từng bên được lợi từ thứ tự tầng 12, tương tác −0,34 / +0,20 điểm. Dừng.

[P1009](P1009/README.md) · KL cập nhật photo thắng 46,85 / 54,10% ở cặp sát điểm. Loại.

[P1010](P1010/README.md) · Đường Euler chọn đúng 49,00 / 48,16% trên bộ ba P376. Loại.

[P1011](P1011/README.md) · Cận tăng do giải quyết cặp sát điểm 0,607 / 1,039 trên mẫu P376.

[P1012](P1012/README.md) · Đủ hai tập. Cận nếu chỉ sửa trong 0,05 log là 77,073 / 76,379.

[P1013](P1013/README.md) · Trên mẫu, dù chọn bằng nhãn, xóa tối đa một từ chung cho truy vấn có cận 79,711 / 81,332. Loại.

[P1014](P1014/README.md) · Chạy lại từ RGB, khóa đọc tệp trước photo, KD từng truy vấn. Cả 26.873 hàng khớp P1012.

[P1015](P1015/README.md) · Chọn tối đa một head F49 trên sketch bằng đáp án trên mẫu chỉ đạt 78,09 / 77,73. Loại.

[P1016](P1016/README.md) · Phân rã ba yếu tố theo nhóm patch lặp. Tối đa có nhãn trên mẫu 78,10 / 77,56. Loại.

[P1017](P1017/README.md) · Hậu kiểm P1014 trên hai sketch mỗi tập. Đổi thứ tự truy vấn giữ điểm, đổi gallery nằm trong dung sai.

[P1018](P1018/README.md) · Tách hai luồng không có lợi thế ổn định trước phân nhóm ngẫu nhiên. Loại.

[P1019](P1019/README.md) · Cận nếu phải cùng phản đối trên mẫu 78,184 / 80,817. Loại.

[P1020](P1020/README.md) · Độ đa dạng chọn đúng 51,40 / 50,51% cân bằng trên cặp bất đồng. Loại.

[P1021](P1021/README.md) · Kiểm hai cutoff không khẳng định hiệu ứng hình học, chênh lệch chủ yếu ở một phía phân nhóm.

[P1022](P1022/README.md) · Đã cân bằng vị trí. Δ ngẫu nhiên trừ xen kẽ +3,47 / +1,59, CI Ext-2 chứa 0. Dừng hướng này.

[P1023](P1023/README.md) · Hậu kiểm toàn tập. Tỷ số chênh lệch bình phương cùng nguồn so khác nguồn của Δ N49 trừ DD xấp xỉ 0,96 trên cả hai.

[P1024](P1024/README.md) · Tên ở hạng 33 trở đi chiếm 71,25% / 75,11% phần mất AP.

[P1025](P1025/README.md) · Hậu kiểm cùng nguồn, cùng đích. Chênh khoảng cách AP xa trừ gần 21,50 / 19,17.

[P1026](P1026/README.md) · Khác nguồn ghép hạng tái tạo chênh lệch đó. Hiệu −0,036 / −0,172, cả hai CI chứa 0.

[P1027](P1027/README.md) · Tên thật đóng góp 10,14 / 5,56 điểm. Chênh xa trừ gần vẫn dương sau bỏ tên nhưng trượt tiêu chí một nửa ở Ext-1.

[P1028](P1028/README.md) · Tên tiến hạng dù AP giảm trên 1.876 / 1.706 sketch.

[P1029](P1029/README.md) · Hạng và xác suất cùng tăng nhưng 637 / 898 sketch vẫn giảm ít nhất một điểm AP.

[P1030](P1030/README.md) · Cận bốn lựa chọn DD/N49 theo nhãn đạt 78,018 / 77,424. Loại.

[P1032–P1051](P1032/README.md) · Loại sửa cặp hẹp. Tách thiệt hại do lớp gây nhầm và do phép chiếu. Chưa có phương pháp đạt 80.

[P1052](P1052/README.md) · 37 đối chứng toàn tập. P376 76,442 / 75,322. Dot so với cosine sau softmax tăng 5,574 / 7,159.

[P1053](P1053/README.md) · Cùng nhóm sketch có hạng tên sau 32 theo P1028 chiếm 70,36% / 73,06% phần mAP mất của Z và 71,25% / 75,11% của P376. Chỉ phân tích sau chấm.

[P1054](P1054/README.md) · Rà soát Z và các biến thể từ kết quả đã lưu. Tách 25 cấu hình cố định khỏi các phép chọn dùng nhãn. Không có phương pháp mới được chấm.

## P1063–P1099 · Phân tích lỗi ViT-B/32

Chưa có cấu hình vượt 80 trên cả hai tập. Các phép dùng nhãn và AUC đối thủ chỉ để chẩn đoán. P1097–1099 kiểm tra việc cố định từ đầu của DD trong câu hai danh từ.

[P1063](P1063/README.md) · Giao của các lỗi ở ViT-B/32

[P1064](P1064/README.md) · Có nên sửa phân bố vùng phủ ở cả hai phía?

[P1065](P1065/README.md) · Có nên gỡ hướng thay đổi prompt theo từng cặp từ?

[P1066](P1066/README.md) · Tách miền tham chiếu khỏi cách chọn truy vấn khó

[P1067](P1067/README.md) · Khi hai sketch cùng thiên về một photo

[P1068](P1068/README.md) · Chia vùng nhỏ khi giữ trọng số của patch gốc

[P1069](P1069/README.md) · Vùng do từ đề xuất có được xác nhận trước MLP 10?

[P1070](P1070/README.md) · Khi nào có cơ hội sửa và khi nào bộ chọn thực sự sửa được?

[P1071](P1071/README.md) · Giữ tổng attention trên mỗi patch, thay phân bổ giữa các head

[P1072](P1072/README.md) · Độ tự tin dự báo cơ hội sửa sau khi ghép độ khó?

[P1073](P1073/README.md) · CLS có gửi lại phần thông tin dư thừa cho từng patch?

[P1074](P1074/README.md) · Cận khi phân bổ lại xác suất từ của photo

[P1075](P1075/README.md) · Khi hai photo cùng chọn từ đứng đầu của sketch

[P1076](P1076/README.md) · Để từng photo chọn cách đọc sketch

[P1077](P1077/README.md) · Đóng góp của tên khi các cách đọc cùng thất bại

[P1078](P1078/README.md) · Thông tin ở các hạng 33–512 của DD

[P1079](P1079/README.md) · Các từ còn lại có nhận ra từ hữu ích?

[P1080](P1080/README.md) · Các vector ảnh có nhận ra từ hữu ích ở hạng 33–512?

[P1081](P1081/README.md) · Hai từ gần hòa theo DD có được FP phân biệt đúng?

[P1082](P1082/README.md) · Khớp cả biên từ và độ khó trước khi so sketch

[P1083](P1083/README.md) · Ép query cho cùng logit trên các patch giống nhau trước mã vị trí

[P1084](P1084/README.md) · Chặn đường từ drawing vào token chỉ vật

[P1085](P1085/README.md) · Có bao nhiêu từ hữu ích sau hạng 32?

[P1086](P1086/README.md) · Các từ gần nghĩa có chỉ ra từ hữu ích?

[P1087](P1087/README.md) · Có bao nhiêu từ cùng mô tả vật thể?

[P1088](P1088/README.md) · Ghép vị trí của các head ở cả sketch và photo

[P1089](P1089/README.md) · Chọn theo AP có nhãn trên cùng nhóm sketch

[P1090](P1090/README.md) · Chỉ sửa lớp thiếu tên nguyên vẹn có đủ không?

[P1091](P1091/README.md) · AP của một từ đúng khi sketch xếp từ ấy rất thấp

[P1092](P1092/README.md) · Hạng sau 32 và bằng chứng từ trong top 32 DD

[P1093](P1093/README.md) · Lớp đúng thắng đối thủ mạnh nhất bao nhiêu lần?

[P1094](P1094/README.md) · FP có phân biệt được đối thủ mà DD chọn?

[P1095](P1095/README.md) · CLS và trung bình patch qua 12 block khi đối thủ do từ chọn

[P1096](P1096/README.md) · Kích hoạt ở các patch kề nhau có phân biệt được đối thủ của DD?

[P1097](P1097/README.md) · Cố định từ DD đứng đầu ở vế mô tả hình dáng

[P1098](P1098/README.md) · Đối chứng câu cùng độ dài

[P1099](P1099/README.md) · L2 có giải thích được đảo hạng?

[P1100](P1100/README.md) · Lặp tên trong câu hai danh từ. Khi cố định A hoặc B ở vế sau, CLIP chọn từ kia trong cả hai chiều ở 85,84% / 87,66% cặp đầu. Thay ảnh bằng hướng tổng hai vector chữ cũng đạt 86,80% / 87,76%. Hiệu mức đảo chiều ròng giữa đầu và cuối danh sách sau khi trừ hiệu ở đối chứng chữ là +7,08 [3,90, 10,19] / +7,51 [5,14, 9,85] điểm phần trăm. Tín hiệu này đối xứng nên chưa chọn được từ nào đúng.

[P1101](P1101/README.md) · Tách tín hiệu chung của hai từ. Loại. Sau khi chiếu bỏ hướng tổng hai từ, chọn từ tốt hơn trong 51,57% / 50,79% cặp, so với 51,05% / 52,17% theo DD. Chênh +0,52 [−1,93, 2,93] / −1,38 [−3,40, 0,67]. Giữ 10.120 / 8.769 cặp mà cùng một từ tốt hơn từ kia ít nhất 5 AP trên cả hai nửa gallery P302.

[P1102](P1102/README.md) · Loại. ShapeQ 72,89 / 79,40 trên mẫu thử.

[P1103](P1103/README.md) · Cố định từ hạng hai không cải thiện quyết định trên cặp đầu.

[P1104](P1104/README.md) · Query của photo đọc sketch đạt 75,18 / 79,23 trên mẫu thử. Loại.

[P1105](P1105/README.md) · Chọn theo AP đúng giữa P376 và P1104 chỉ đạt 75,98 / 81,08 trên mẫu thử.

[P1106](P1106/README.md) · Hậu kiểm không ủng hộ lợi ích của query riêng cho từng photo.

[P1107](P1107/README.md) · Độ lệch của mẫu 12 sketch mỗi lớp.

[P1108](P1108/README.md) · Đảo điều kiện attention không cải thiện so với P376 trên mẫu 1.000 / 840.

[P1109](P1109/README.md) · Trùng lớp đối thủ ở bản vẽ cùng nguồn chênh AP lớn.

[P1110](P1110/README.md) · Phân biệt cùng hai tên trên sketch và ảnh nguồn. Khi tên đúng sau hạng 32 DD, xét các cặp có cả hai tên trong từ điển. N49 đạt 63,50% / 71,69%, photo F49 đạt 99,38% / 99,14%. Có 267 trên 295 và 299 trên 312 sketch đủ điều kiện. Hạng và đối thủ chọn bằng sketch, nên có thiên lệch chọn mẫu.

[P1111](P1111/README.md) · Kiểm tra cả phần ảnh mở rộng. Giữ đối thủ P1110. Trên 14.600 / 10.452 ảnh ngoài danh sách nguồn, tỷ lệ chọn đúng giữa hai tên là 99,11% / 96,99%. Hơn sketch 35,61 [26,32, 45,30] / 25,30 [16,89, 33,65] điểm phần trăm. Cần kiểm soát cách chọn đối thủ trước khi diễn giải nguyên nhân.

[P1112](P1112/README.md) · Đối thủ mạnh nhất riêng từng ảnh. Với 23/25 và 18/21 tên có đối chiếu, sketch N49 chọn đúng 83,70% / 80,14%, ảnh nguồn F49 đạt 97,07% / 97,08%. Chênh lệch 13,37 [8,98, 18,33] / 16,94 [10,28, 25,00] điểm phần trăm. Dùng F49 cho cả hai vẫn chênh 13,37 / 18,33 điểm. Đây là phân loại trên tập tên thu hẹp. Không suy ra nguyên nhân chỉ từ phép đo này.

[P1113](P1113/README.md) · Phân rã phần mAP mất trên mẫu P1078. P376 đạt 76,01 / 76,55 trên mẫu. Chỉ ảnh nguồn đúng ở 137 / 136 truy vấn, AP trung bình 18,62 / 25,41. Nhóm này chiếm 46,47% / 51,51% tổng thiếu hụt so với 100, tính cả lớp không ánh xạ được trong mẫu số. Nhóm cùng đúng còn chiếm 44,36% / 26,78%. Các tỷ lệ mô tả vị trí lỗi, chưa dự báo số điểm có thể khôi phục.

[P1114](P1114/README.md) · Với 89/137 và 82/136 ca ảnh nguồn đúng nhưng sketch sai, mọi phép cộng cố định theo từ sửa được từng ca đều làm hỏng ít nhất một sketch đang đúng. Cho phép hòa điểm. Chỉ có 56 / 56 cặp xung đột trực tiếp rời nhau, dưới ngưỡng 50% đặt trước. Không suy ra trần mAP.

[P1115](P1115/README.md) · Trong 89 / 82 xung đột P1114, CLIP gốc chọn đúng 4 / 5, FP thuần 8 / 20, F49 chỉ 0 / 2. Có 78 / 61 ca sai với cả bốn cách đọc. Chưa xác định được tầng gây lỗi.

[P1116](P1116/README.md) · Trên 78 / 61 ca sai ở cả bốn cách đọc P1115, AUC tốt nhất trong 26 phép đọc tín hiệu trung gian P1095 đạt 55,01 ở patch09 Ext‑1 và 53,49 ở patch10 Ext‑2. Không đạt tiêu chí đã đặt trước trên cả hai tập.

[P1117](P1117/README.md) · Trong 137 / 136 ca ảnh nguồn đúng và sketch sai, có 98 / 91 ca cả bốn cách đọc đều sai, 44 / 53 ca cùng chọn một tên sai. Mức trùng vượt đối chứng tráo trong lớp 28,80 / 27,72 điểm phần trăm.

[P1118](P1118/README.md) · Trên 44 / 53 ca trùng tên sai, trong các cặp ảnh nguồn được lấy mẫu khác nguồn truy vấn, ảnh lớp nhầm thắng lớp đúng 84,46% / 78,01% với P376 và 82,08% / 76,47% với FP.

[P1119](P1119/README.md) · Chọn lỗi chỉ bằng N49. So với CLIP gốc, FP giảm tỷ lệ ảnh sai thắng ảnh đúng ở các lớp còn lại 14,95 / 12,78 điểm phần trăm. Với lớp N49 gọi nhầm, thay đổi +5,78 / +3,96 có khoảng tin cậy chứa 0.

[P1120](P1120/README.md) · Khi ghép đối thủ có tỷ lệ lỗi CLIP gốc gần bằng nhau, FP giảm lỗi ở lớp đối chứng 19,23 / 22,30 điểm phần trăm. Lớp N49 chọn sai có mức thay đổi cao hơn đối chứng 26,20 / 30,07 điểm.

[P1121](P1121/README.md) · Ở 69/150 và 72/143 lỗi tên N49, lớp nhầm đã thắng ở cả hai nửa mẫu khi đọc CLS sau block 11. Chưa xác định phía gây lỗi.

[P1122](P1122/README.md) · Chỉ đổi query sketch N49 sang F49, giữ photo F49. Trong nhóm lỗi N49 đã nghiêng về lớp nhầm ở CLS11, tên đúng quay lại 5/69 và 5/72. AP qua từ thay đổi gần 0 và −0,85 điểm.

[P1123](P1123/README.md) · Bốn lớp có mAP P376 dưới 50 gồm ray ở Ext‑1 và saw, raccoon, bat ở Ext‑2. Chúng chiếm 8,22% / 35,25% phần thiếu hụt so với 100.

[P1124](P1124/README.md) · FP đưa đúng ID ảnh nguồn lên hạng đầu 67/14.179 và 67/12.694 lượt. Chênh R@1 giữa FP và NP có khoảng tin cậy chứa 0 ở cả hai tập.
