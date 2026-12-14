# CLIP dùng sự tương phản giữa các vùng của sketch ở đâu?

**Phát hiện.** Một hướng không gian tính trước transformer nhận khoảng 43% năng lượng biến thiên theo vị trí trong các thông điệp attention của sketch, so với 15–16% ở ảnh mẫu. Ngay cả khi giữ nguyên mọi tích vô hướng giữa token sau block 8, thay đổi hướng kênh gắn với tín hiệu này vẫn có thể làm mAP thị giác giảm. Ngược lại, tăng khả năng khớp bố cục bằng cách bảo vệ tín hiệu đầu vào có thể phá hỏng nhận dạng lớp. Đây là điểm cần phân biệt khi thiết kế phương pháp dùng hai miền ở hai độ sâu khác nhau.

## 1. Một hướng trong 49 vị trí là gì?

Trong từng ảnh, đặt xᵢ bằng đầu ra conv1 ở patch i cộng embedding vị trí. Đặt rᵢ = (Var theo kênh của xᵢ + ε)⁻¹ᐟ², dùng đúng ε của ln_pre. Đặt u = (r − mean(r)) / ‖r − mean(r)‖. Với ảnh có mẫu số bằng 0, dùng u = 0. Khi u khác 0, P = uuᵀ là phép chiếu hạng một trong **49 vị trí**, áp dụng riêng cho từng kênh. Dấu của u không ảnh hưởng P. Hai ảnh không dùng chung u. [Kiểm tra trước đó](../depth-asymmetry-controls/README.md) cho thấy r giúp nhận ra bố cục ngay cả trước khi CLIP trao đổi thông tin giữa các patch.

Với Y là bảng 49 × 768, đặt H là phép trừ trung bình các vị trí, e(Y) = ‖uᵀY‖² / ‖HY‖²_F. Trong thí nghiệm này một block nhận X, tạo A = Attention(LN₁(X)) rồi trả X + A + F(X+A), với F = MLP ∘ LN₂. Các phép đo không gian bỏ hàng CLS. Đối chứng A tự chú ý dùng đúng đường chiếu value và đầu ra ở **cùng đầu vào block gốc**, nhưng mỗi patch chỉ nhận giá trị của nó.

| Trung bình e theo ảnh và tám block, % | Đầu vào | A | Tự chú ý | Sau cộng A | F | Đầu ra |
|---|---:|---:|---:|---:|---:|---:|
| Sketch Ext-1 | 26,94 | 43,27 | 29,87 | 24,79 | 25,26 | 26,93 |
| Ảnh mẫu Ext-1 | 9,54 | 14,65 | 9,57 | 9,16 | 7,90 | 9,90 |
| Mọi photo Ext-1 | 11,38 | 16,93 | 11,87 | 10,59 | 9,83 | 11,46 |
| Sketch Ext-2 | 27,31 | 43,46 | 29,96 | 25,15 | 25,51 | 27,28 |
| Ảnh mẫu Ext-2 | 10,25 | 15,80 | 10,20 | 9,84 | 8,63 | 10,66 |
| Mọi photo Ext-2 | 12,28 | 18,09 | 12,71 | 11,42 | 10,66 | 12,34 |

Trên toàn bộ 14.179 / 12.694 truy vấn, so theo từng cặp sketch và ảnh mẫu. Một ảnh mẫu có thể được vẽ nhiều lần. Chênh lệch e(A) bằng **28,623 [27,078, 30,001] / 27,658 [25,922, 29,252]** điểm phần trăm. Lấy e(A) trừ e khi chỉ tự chú ý ở mỗi miền trước khi so hai miền, chênh còn **8,321 [7,634, 8,993] / 7,894 [7,147, 8,614]**, dương ở 25/25 và 21/21 lớp. Hiệu chỉnh này âm ở block 3 và 5. Không thể phát biểu đồng nhất cho mọi block. Tráo vị trí r bằng cùng một hoán vị seed 42 cho e(A) của sketch là 3,20 / 3,27%. Một hướng đều ngẫu nhiên trong phần trực giao với vector hằng sẽ có kỳ vọng 1/48 theo tính đối xứng. Một hoán vị cố định không cần đạt đúng kỳ vọng đó.

![Trên là tỉ lệ năng lượng attention trên toàn bộ dữ liệu, dưới là thay đổi mAP trên pilot khi can thiệp một lần](contrast.png)

[Đo trên GPU](../../../experiments/sketch_contrast_transport/energy.py) · [Ext-1](results/energy-sketchy_1.json) · [Ext-2](results/energy-sketchy_2.json)

## 2. Điều gì xảy ra khi chặn việc ghi theo u?

[So sánh hai miền](../photo-context-origin/README.md) cho thấy ở phía sketch, khôi phục đầy đủ thay đổi theo vị trí trong attention có thể làm giảm số trúng mẫu. Giả thuyết ban đầu là chỉ chặn thay đổi dọc u trên đường cộng trực tiếp trong tám block đầu, giữ nguyên việc MLP đọc thông điệp gốc tại mỗi block. Đầu ra patch trở thành X + A − PA + F(X+A). Đây là thay đổi nhỏ nhất theo chuẩn Frobenius để uᵀ(A−PA) = 0. MLP và các block sau vẫn có thể thay đổi tương phản. CLS cập nhật theo trạng thái của nhánh đang chạy.

Thử trên 800 / 672 sketch, 32 mỗi lớp, với 17.100 / 12.552 photo. **Bố cục** là so cosine của [R](../relation-origin/README.md) sau block 8 cả hai phía, đo tỉ lệ ảnh mẫu thắng photo khác cùng lớp. **Thị giác** là mAP của cosine V sau lần đọc cuối. **Kết hợp** là mAP của [hệ thống dùng bộ lọc cố định](../static-patch-read/README.md) chỉ thay V phía sketch. Các cột dùng hai phép đọc khác nhau. B1, hệ số trùng từ, hiệp phương sai, photo và chuẩn hóa trên 4.096 mốc seen đều giữ nguyên. Thứ tự là Ext-1 / Ext-2.

| Phần chặn ở tám block | Thắng theo bố cục (%) | mAP thị giác | mAP kết hợp |
|---|---:|---:|---:|
| Không chặn | 71,084 / 71,001 | 69,718 / 68,455 | 77,124 / 76,354 |
| PA ở đường trực tiếp | 72,907 / 72,652 | 12,816 / 14,383 | 72,614 / 74,040 |
| PA theo vị trí tráo | 71,111 / 71,128 | 67,826 / 66,682 | 76,941 / 76,349 |
| PA chỉ ở đầu vào MLP | 72,443 / 72,307 | 39,622 / 38,464 | 74,926 / 74,836 |
| PA ở cả hai đường | 72,130 / 71,922 | 14,516 / 15,941 | 72,189 / 73,033 |
| Chỉ giữ trung bình và PA trên đường trực tiếp | 66,102 / 66,142 | 24,748 / 26,660 | 73,607 / 73,779 |
| Chỉ giữ trung bình trên đường trực tiếp | 71,525 / 71,359 | 8,127 / 9,557 | 72,408 / 73,537 |

Chặn PA trực tiếp giúp xác suất thắng theo bố cục +1,823 [0,848, 2,742] / +1,651 [0,457, 2,955] điểm phần trăm. Nhưng mAP thị giác giảm 56,902 / 54,072 điểm và mAP kết hợp giảm 4,510 / 2,314. Cấu hình này bị loại. Tín hiệu giúp hình thành ngữ nghĩa và tín hiệu giữ bố cục có thể phụ thuộc vào cùng một thành phần.

[Thiết kế pilot](../../../experiments/sketch_contrast_transport/study.py) · [Ext-1](results/contrast-pilot-sketchy_1.json) · [Ext-2](results/contrast-pilot-sketchy_2.json)

## 3. Có phải chỉ vì ta đã bỏ quá nhiều năng lượng?

Thay đường cộng trực tiếp **một lần** rồi chạy các block còn lại bình thường. Từng phép đo độc lập. Phản chiếu (I−2P)A giữ toàn bộ ma trận AᵀA vì I−2P trực giao, đồng thời giữ trung bình không gian. Đối chứng co đều phần HA theo hệ số √(1−e(A)) có đúng năng lượng còn lại như A−PA. Không có phép nào tác động vào token ảnh gốc trước CLIP.

| Thay đổi mAP thị giác, trung bình đều tám block | Ext-1, khoảng 95% | Ext-2, khoảng 95% |
|---|---:|---:|
| Bỏ PA | −2,133 [−2,797, −1,512] | −2,586 [−3,632, −1,623] |
| Phản chiếu qua mặt vuông góc u | −9,106 [−10,912, −7,372] | −9,413 [−12,126, −6,875] |
| Co đều HA | −0,369 [−0,608, −0,166] | −0,414 [−0,666, −0,184] |
| Bỏ hướng tráo vị trí | −0,066 [−0,146, 0,012] | −0,104 [−0,228, 0,019] |
| Bỏ PA trừ co đều | −1,764 [−2,257, −1,278] | −2,172 [−3,083, −1,329] |

Block 5 có e(A) thấp nhất trong tám block, khoảng 27%, nhưng phản chiếu ở đây làm giảm mAP nhiều nhất, 15,528 / 16,279 điểm. Cùng phép phản chiếu ở block 1 có e(A) khoảng 64% mà giảm 6,119 / 6,130 điểm. Độ lớn của một thành phần không xác định mức cần thiết của nó. Phản chiếu cũng dịch chuyển mạnh hơn bỏ thành phần tương ứng. Vì vậy cần một đối chứng cùng độ dịch chuyển.

[Can thiệp riêng từng block](../../../experiments/sketch_contrast_transport/intervene.py) · [Ext-1](results/single-pilot-sketchy_1.json) · [Ext-2](results/single-pilot-sketchy_2.json)

## 4. Giữ nguyên quan hệ giữa mọi token

Tại block 8 gọi X là bảng 50 × 768 gồm cả CLS và Y là 49 patch. Chiếu Yᵀu lên phần bù trực giao của ba vector gồm vector toàn 1, CLS và patch trung bình, rồi chuẩn hóa thành d. Tạo h từ Yᵀu tráo vị trí theo cùng cách, đồng thời loại d. Phản chiếu bên phải X(I−2ddᵀ) giữ nguyên XXᵀ, trung bình kênh mỗi token, trung bình patch và CLS. Bởi vậy R không đổi. Phản chiếu theo h giữ thêm Yᵀu.

Để khớp chuẩn dịch chuyển trên từng ảnh, lấy n đơn vị vuông góc với các hàng X và vector toàn 1, từ một vector ngẫu nhiên cố định seed 42. Đặt b = min(‖Xd‖, ‖Xh‖). Với mỗi v trong {d, h}, thay trục v bằng t v ± √(1−t²)n, t = b/‖Xv‖. Khi đó cả hai dịch chuyển đều bằng 2b. Hai dấu chạy riêng, không gộp. Sau can thiệp chạy tiếp các block gốc để đọc V. Sai số Gram tương đối trong số học double dưới 1,4 × 10⁻¹⁵, sai khác lớn nhất của R sau chuyển float32 dưới 3 × 10⁻⁸.

| Can thiệp | mAP thị giác Ext-1 / Ext-2 | mAP kết hợp |
|---|---:|---:|
| Gốc | 69,718 / 68,455 | 77,124 / 76,355 |
| Phản chiếu d, chưa khớp độ dài | 37,632 / 35,017 | 74,535 / 74,654 |
| Đối chứng h, khớp độ dài | 65,244 / 62,713 | 76,818 / 75,878 |
| Khớp d, dấu cộng | 54,441 / 51,776 | 75,567 / 75,366 |
| Khớp d, dấu trừ | 61,081 / 59,787 | 76,891 / 76,246 |

Khoảng cách tương đối trung bình ‖ΔX‖/‖X‖ là 0,346 / 0,347 ở các hàng khớp. So với h, chênh lệch mAP thị giác của d với dấu cộng là −10,804 [−15,135, −6,545] / −10,937 [−15,567, −6,574], dấu trừ là −4,164 [−9,551, 0,615] / −2,926 [−6,822, 0,734]. Dấu trừ không cho bằng chứng chắc chắn về ưu thế tác động của d. Hướng n vẫn ảnh hưởng mạnh đến kết quả. Kết luận vững hơn là cùng một hình học token **có thể** dẫn tới xếp hạng ngữ nghĩa khác nhau sau các block tiếp theo. Chưa biết độ bền với các hướng n khác hoặc phân bố ngoài Sketchy.

[Biến đổi và bất biến](../../../tf_sbir/sketch_gram_intervention.py) · [Ext-1](results/gram-pilot-sketchy_1.json) · [Ext-2](results/gram-pilot-sketchy_2.json)

## 5. Thử giữ tỉ lệ nhưng để hướng kênh thay đổi

Vì bỏ hẳn PA làm mAP thị giác giảm mạnh, [biến thể thứ hai](../../../tf_sbir/sketch_contrast_fraction.py) chỉ sửa đường cộng trực tiếp khi tỉ lệ năng lượng tương phản giảm. Đặt C là phép trừ trung bình theo cả vị trí và kênh. Với CX trước attention, đặt (c,s) là độ dài hai thành phần PCX, (I−P)CX chia cho ‖CX‖. Với Z = C(X+A), gọi d,t là độ dài PZ và (I−P)Z. Nếu ds < tc, thay hai độ dài bằng (c,s)(cd+st) và giữ hướng của mỗi thành phần sau cập nhật. Phần bị C loại vẫn nguyên vẹn. MLP tiếp tục dùng X+A ban đầu, trạng thái đã sửa đi sang block kế tiếp.

Theo Cauchy–Schwarz, với hai độ dài bất kỳ, phương án gần Z nhất giữ nguyên hướng. Bài toán còn lại là chiếu điểm (d,t) trong góc phần tư dương lên miền ds ≥ tc. Điểm vi phạm được chiếu lên tia biên (c,s). Thuật toán này ràng buộc tỉ lệ **ngay sau đường cộng attention**, MLP có thể thay đổi tỉ lệ tiếp. Phép trừ trung bình theo cả hai trục ở đây tương ứng với R, khác phần 1 chỉ trừ theo vị trí.

| Điều kiện cùng pilot | Thắng theo bố cục (%) | mAP thị giác | mAP kết hợp |
|---|---:|---:|---:|
| Gốc | 71,084 / 71,001 | 69,718 / 68,455 | 77,124 / 76,355 |
| Giữ cận dưới | 71,799 / 71,718 | 67,786 / 67,659 | 76,871 / 76,363 |
| Cận dưới cho hướng tráo | 71,063 / 70,976 | 69,676 / 68,446 | 77,108 / 76,348 |
| Cận trên | 71,065 / 71,004 | 69,737 / 68,489 | 77,108 / 76,386 |
| Giữ hướng cũ, dùng độ dài sau cập nhật | 70,252 / 69,943 | 27,811 / 27,611 | 73,205 / 73,745 |

Hai pilot có cùng điều kiện mở rộng. Mỗi mAP kết hợp phải vượt 75. Trung bình hai split phải hơn cả bản gốc và hướng tráo về ba đại lượng trong bảng. Cận dưới giúp thắng theo bố cục +0,715 / +0,717 điểm phần trăm nhưng mAP thị giác giảm 1,932 / 0,796. Cả hai đề xuất đều dừng. Không dùng đối chứng để chọn lại công thức hoặc chấm TU.

Kiểm thử cho trường hợp thành phần chiếu có độ lớn gần 0 phát hiện việc chuẩn hóa có thể khuếch đại sai số làm tròn. [Bản đầu đã lưu](../../../experiments/sketch_contrast_transport/fraction_initial.py) và [bản xử lý trường hợp suy biến](../../../tf_sbir/sketch_contrast_fraction.py) chạy ở hai thư mục Kaggle khác nhau. Mọi hàng điểm, hạng và tỉ lệ năng lượng khớp từng phần tử ở cả 1.472 lượt truy vấn. [Ext-1 ban đầu](results/fraction-pilot-sketchy_1.json) · [Ext-2 ban đầu](results/fraction-pilot-sketchy_2.json) · [Chạy lại Ext-1](stable/results/fraction-pilot-sketchy_1.json) · [Chạy lại Ext-2](stable/results/fraction-pilot-sketchy_2.json)

## 6. Hướng u còn được dùng để đọc patch ở cuối không?

Giữ nguyên CLIP qua block 11. Tại từng head, tách trọng số a trên 49 vị trí của [đầu đọc đã khóa](../static-patch-read/README.md) thành trung bình, Pa, và phần còn lại. Khi chặn hoặc đảo một thành phần, trọng số có thể âm dù tổng vẫn là 1. Đây là đối chứng tuyến tính trên phép gộp value trước khi chuẩn hóa. Bảng dưới chỉ can thiệp phía sketch.

| Phần giữ lại | mAP thị giác | mAP kết hợp |
|---|---:|---:|
| Đầy đủ | 69,718 / 68,455 | 77,124 / 76,355 |
| Trung bình | 50,663 / 47,948 | 75,281 / 75,099 |
| Trung bình và Pa | 65,736 / 65,943 | 76,537 / 76,087 |
| Bỏ Pa | 63,690 / 59,737 | 76,438 / 75,822 |
| Đảo dấu Pa | 30,438 / 26,226 | 71,560 / 74,264 |
| Bỏ thành phần theo hướng tráo | 69,638 / 68,279 | 77,116 / 76,334 |
| Trung bình và thành phần theo hướng tráo | 52,938 / 50,657 | 75,384 / 75,174 |

Pa mang trung bình 34,51% / 35,75% năng lượng sau trừ trung bình trọng số, đối chứng tráo mang 2,63% / 2,56%. Khi lấy trung bình hai thứ tự thêm Pa và phần còn lại, Pa đóng góp 10,551 [8,051, 13,145] / 13,356 [10,130, 16,765] điểm mAP thị giác trên mức gộp đều. Phần còn lại đóng góp 8,504 / 7,150. Sự khác biệt khi bỏ Pa thật so với tráo là −5,949 / −8,541. Chỉ bỏ ở đầu đọc cuối ít gây hại hơn nhiều so với chặn tám block đầu. Điều này phù hợp với việc tín hiệu được dùng cả khi tạo biểu diễn và khi gộp patch.

[Thiết kế](../../../experiments/sketch_contrast_transport/readout.py) · [Ext-1](results/readout-pilot-sketchy_1.json) · [Ext-2](results/readout-pilot-sketchy_2.json)

## 7. Khi đổi query, lợi ích đến từ hướng nào?

Giữ nguyên toàn bộ photo, mốc và B1. Ở sketch thay logit của query gốc l bằng logit của query cố định l₀. Với mỗi head, trừ trung bình 49 vị trí của Δ = l₀ − l. Thử riêng PΔ, (I−P)Δ và cả hai. Mọi hàng đều dùng softmax trên 49 patch. Phép thay này tương đương đổi riêng một tương phản của log xác suất vì tổng các phần tử u bằng 0. Thử pilot rồi chấm cùng công thức trên toàn bộ hai split để định lượng cơ chế, không chọn phương pháp mới.

| Thành phần thay ở phía sketch | mAP thị giác Ext-1 / Ext-2 | mAP kết hợp Ext-1 / Ext-2 |
|---|---:|---:|
| Không thay | 67,548 / 65,601 | 76,694 / 75,289 |
| PΔ | 68,777 / 67,427 | 76,848 / 75,433 |
| (I−P)Δ | 68,509 / 66,553 | 76,853 / 75,359 |
| Cả hai | 69,389 / 68,045 | 76,964 / 75,498 |
| PΔ sau tráo vị trí u | 67,671 / 65,770 | 76,710 / 75,297 |
| (I−P)Δ sau tráo vị trí u | 69,350 / 67,971 | 76,956 / 75,492 |

Trên 14.179 / 12.694 sketch, PΔ chiếm trung bình 47,911 / 47,206% năng lượng Δ đã trừ trung bình, tính riêng từng head trước khi lấy trung bình. Khi tráo u còn 3,321 / 3,400%. Lấy trung bình hai thứ tự thay đổi, PΔ đóng góp +1,055 [0,459, 1,686] / +1,659 [0,667, 3,011] điểm mAP thị giác trên tổng +1,841 / +2,444. Phần hơn đối chứng tráo là +0,974 [0,412, 1,582] / +1,537 [0,623, 2,767]. Phần hơn (I−P)Δ là +0,269 [−0,224, 0,753] / +0,874 [0,338, 1,427]. Chỉ Ext-2 có khoảng dương khi so với phần còn lại.

Trên nhóm ngoài pilot, đóng góp của PΔ vẫn +1,066 / +1,661 điểm mAP thị giác. Ở mAP kết hợp đầy đủ còn +0,132 [0,023, 0,245] / +0,142 [−0,025, 0,332]. Không thể quy mức tăng lớn của toàn hệ thống cho việc khôi phục tương phản. [Thiết kế](../../../experiments/sketch_contrast_transport/transfer.py) · [Ext-1](results/transfer-full-sketchy_1.json) · [Ext-2](results/transfer-full-sketchy_2.json)

## Giới hạn của kết luận và tài liệu liên quan

[Revisiting Residual Connections](https://papers.neurips.cc/paper_files/paper/2025/file/67c15da4a9340140c60783d9a175fd3f-Paper-Conference.pdf) nghiên cứu cập nhật trực giao với trạng thái residual. [AttnScale và FeatScale](https://arxiv.org/abs/2203.05962) tách thành phần hằng với biến thiên không gian và học cách đổi độ lớn. [GEM](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Bousselham_Grounding_Everything_Emerging_CVPR_2024_supplemental.pdf) phân tích độ tương phản theo vùng vật thể khi có mặt nạ. Ở đây, hướng chỉ gồm 49 hệ số từ chuẩn hóa đầu vào của chính ảnh. Chưa chứng minh hướng này nhận diện được tiền cảnh. Phép chiếu trực giao và phản chiếu là công cụ đã biết. Phần bằng chứng riêng là tác động đối lập của cùng thành phần lên bố cục và mAP, chênh lệch với photo, và sự phụ thuộc của mAP vào hướng kênh ngay cả khi giữ nguyên hình học giữa token.

Các can thiệp tạo trạng thái mà CLIP có thể ít thấy trong huấn luyện. Cùng một ảnh có thể có nhiều bản vẽ và hai split chung bốn lớp. Mọi số liệu ở đây chỉ là thăm dò trên Sketchy. Hai T4 Kaggle, seed 42, CLIP ViT-B/32 đóng băng, một ảnh gốc mỗi lần đánh giá từng điều kiện, không gradient, không gộp điểm của các điều kiện. Giữ mọi bản sao trong gallery. AP@all và P@100 ở Ext-1, AP@200 và P@200 ở Ext-2. Các khoảng 95% ghép cặp, 5.000 lần lấy mẫu lại theo lớp, chưa hiệu chỉnh nhiều phép thử. Chỉ dùng nhãn để chọn pilot và tính chỉ số. B1 và chuẩn hóa kế thừa từ [cấu hình trước](../static-patch-read/README.md), không dò k hay β. Thí nghiệm ở phần 1 không cần từ điển hay mốc. Chạy lượt đầy đủ ở phần 7 bằng hàm run của mô-đun transfer với đối số phase bằng full.

```sh
python -m pytest -q tests/test_sketch_contrast_transport.py
python -m experiments.sketch_contrast_transport.verify
python -m experiments.sketch_contrast_transport.verify_energy
python -m experiments.sketch_contrast_transport.verify_intervene
python -m experiments.sketch_contrast_transport.verify_gram
python -m experiments.sketch_contrast_transport.verify_readout
python -m experiments.sketch_contrast_transport.verify_transfer
python -m experiments.sketch_contrast_transport.figure
```
