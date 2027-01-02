# Patch có giá trị truy hồi đi theo nét vẽ, nhưng độ giống nhau sau lật chọn nhầm ô gần trắng

[Giao thức b587e0ca](FP_REFLECTION_PROTOCOL.md) · [Mã hóa 6ceee1a1](patchstudy/fp_reflect_encode.py) · [Chấm 6f80e50d](patchstudy/fp_reflection.py) · [Đặc trưng Ext-1](patchstudy/fp_reflect_encode_1.json) · [Ext-2](patchstudy/fp_reflect_encode_2.json) · [Số liệu Ext-1](patchstudy/fp_reflection_1.json) · [Ext-2](patchstudy/fp_reflection_2.json)

**Dừng cách chọn theo cosine phần dư.** Nó chọn ô có nét ở 1,35% / 0,93% sketch, chỉ đạt 4,91 / 7,11 mAP. Dù vậy, trong các cặp gần FP tương đương, biết thứ tự AP ở hình phản chiếu dự báo đúng patch thắng ở hướng kia 72,29% / 70,30%. Con số này dùng nhãn trên cùng gallery nên không dùng để báo điểm phương pháp. Dữ liệu ủng hộ việc xét quan hệ giữa vị trí và nội dung khi chọn patch. Việc hai vector giống nhau sau lật không đủ cho quyết định đó.

## Truy hồi không nhãn, nhánh FP thuần

Mỗi sketch và bản lật ngang được mã hóa độc lập. Vector toàn hình là FP, còn mỗi vector patch là một hàng value trước gộp, qua cùng phép chiếu của FP sau 11 block. Giữ nguyên một vector FP trên từng photo gốc. Chỉ dùng cosine. Mọi hàng dùng hai hướng đều lấy trung bình hai điểm của cùng photo, trừ hai hàng một hướng ghi rõ. Không dùng text hoặc thống kê gallery. [P376 là đối chứng riêng](MATCHED_BASELINES_RESULTS.md).

| Đầu đọc sketch | Ext-1 mAP@all / P@100 / trắng % / hạng đầu TB | Ext-2 mAP@200 / P@200 / trắng % / hạng đầu TB |
|---|---:|---:|
|FP gốc|69,159 / 76,854 / 3,512 / 38,053|64,692 / 61,532 / 2,600 / 21,009|
|FP bản lật|69,050 / 76,675 / 3,583 / 38,028|64,828 / 61,572 / 2,560 / 20,914|
|FP hai hướng|69,765 / 77,545 / 3,265 / 35,403|65,389 / 62,164 / 2,222 / 19,099|
|Patch gần FP nhất trên hai hướng|67,985 / 75,105 / 5,198 / 52,608|64,246 / 61,193 / 3,773 / 32,969|
|Giống nhất trước tách FP|14,571 / 14,069 / 53,241 / 545,626|12,656 / 9,391 / 68,977 / 818,537|
|Phần dư, cùng tọa độ|4,574 / 2,730 / 70,661 / 1020,083|5,778 / 4,027 / 78,762 / 1063,023|
|Phần dư, đi theo nét|4,905 / 3,373 / 60,695 / 625,345|7,115 / 3,980 / 74,815 / 880,183|

Trắng nghĩa là không có ảnh đúng trong 200 kết quả đầu. Hạng đầu bắt đầu từ 1. So với FP gốc, phương pháp trừ phần dọc FP thay đổi mAP −64,25 [−69,54 đến −58,75] / −57,58 [−66,77 đến −47,67]. So với FP hai hướng, riêng bước thay toàn hình bằng patch được chọn thay đổi −64,86 [−70,21 đến −59,31] / −58,27 [−67,56 đến −48,24]. Các khoảng là CI 95% ghép theo lớp.

Với patch p và FP f, tính r bằng cách chuẩn hóa p − (pᵀf) f. Chọn i tối đa cosine giữa rᵢ và phần dư ở vị trí phản chiếu của i. Dùng chính p để chấm. Đối chứng giữ tọa độ thay vị trí phản chiếu bằng i. Hàng gần FP dùng trung bình hai cosine với FP ở từng hướng. Hàng trước tách đo cosine giữa chính hai p.

| Tiêu chí | Ext-1 có nét % / cosine với FP / top 3 % | Ext-2 có nét % / cosine với FP / top 3 % |
|---|---:|---:|
| Patch gần FP nhất trên hai hướng | 98,26 / 0,817 / 42,68 | 98,44 / 0,810 / 40,75 |
| Giống nhất trước tách FP | 12,68 / 0,209 / 5,20 | 7,40 / 0,184 / 5,74 |
| Phần dư, cùng tọa độ | 0,27 / 0,040 / 0,47 | 0,43 / 0,061 / 1,25 |
| Phần dư, đi theo nét | 1,35 / 0,115 / 0,48 | 0,93 / 0,130 / 2,62 |

Có nét nếu ít nhất một pixel có trung bình RGB dưới 128. Ô không có nét theo ngưỡng này có thể chứa nét rất nhạt. Top 3 xét patch được chọn ở hướng gốc, dùng AP để hậu kiểm. Độ gần FP lấy trung bình hai hướng. Không suy ra mọi ô trắng đều kém, xem [đối chứng với các patch trắng hoàn toàn](INPUT_PATHS_RESULTS.md).

## Chuyển vị trí giữa hai hướng, chỉ dùng đánh giá

Ở hướng nguồn, dùng đáp án để chọn một patch tốt nhất trong 49, rồi giữ nguyên lựa chọn khi chuyển sang hướng đích. Cách theo nét đổi cột c sang 6 − c, cách cùng tọa độ giữ cột, cách cùng hạng lấy patch có hạng cosine với FP giống patch nguồn. Lấy trung bình trên hai chiều chuyển trong mỗi sketch. Cột cuối mỗi ô cho phép giữ FP ở đích nếu FP thắng ở nguồn. Trong phép chuyển này so với trung bình AP của hai hướng FP riêng lẻ 69,104 / 64,760. FP hai hướng ở bảng truy hồi phía trên lấy trung bình **điểm trước khi xếp**, cho giá trị khác.

| Chuyển có đáp án | Ext-1 AP / top 1 % / top 3 % / cho giữ FP | Ext-2 AP / top 1 % / top 3 % / cho giữ FP |
|---|---:|---:|
| Theo nét | 75,40 / 40,82 / 72,42 / 75,67 | 73,04 / 44,17 / 66,69 / 74,60 |
| Cùng tọa độ | 46,48 / 15,64 / 31,31 / 48,59 | 47,61 / 21,44 / 33,18 / 52,77 |
| Cùng hạng | 63,69 / 17,20 / 40,56 / 64,21 | 59,73 / 23,53 / 38,46 / 61,17 |

So với trung bình AP hai hướng FP, khi cho giữ FP, chuyển theo nét chênh 6,56 [4,77 đến 8,47] / 9,85 [4,43 đến 14,01]. Cả hai ước lượng vượt 5, hai cận dưới còn nhỏ hơn 5. Khi chọn tối ưu trong FP và 49 patch trên ngay hướng gốc, lặp lại mốc có nhãn 83,27 / 86,00. Hòa lấy chỉ số nhỏ nhất lúc chọn, đồng hạng khi tính top 1 và 3. Ext-2 có 3.332 / 3.357 sketch hòa ở hạng đầu theo hai hướng, Ext-1 không có. Do đó kiểm tra riêng trường hợp nguồn có duy nhất một patch đứng đầu.

| Hiệu AP trên hướng đích | Ext-1 [95%] | Ext-2 [95%] |
|---|---:|---:|
| Theo nét trừ cùng tọa độ | 28,92 [25,98 đến 31,72] | 25,43 [17,29 đến 31,31] |
| Theo nét trừ cùng hạng | 11,71 [10,05 đến 13,46] | 13,31 [8,63 đến 16,63] |
| Khác chỉ số, trừ cùng tọa độ | 40,28 [36,42 đến 44,19] | 35,70 [23,51 đến 44,90] |
| Khác chỉ số, trừ cùng hạng | 15,72 [13,62 đến 17,94] | 17,13 [10,98 đến 21,35] |
| Không hòa cao nhất, trừ cùng tọa độ | 28,92 [25,98 đến 31,72] | 27,23 [23,57 đến 30,97] |
| Không hòa cao nhất, trừ cùng hạng | 11,71 [10,05 đến 13,46] | 17,64 [15,68 đến 19,85] |

Hai phép chuyển khác chỉ số ở 20.362 / 18.086 trường hợp với đối chứng tọa độ, 21.134 / 19.732 với đối chứng theo hạng. Đếm cả hai chiều. Cùng chỉ số cho đúng cùng AP.

## Khống chế độ gần FP

Trong 12 patch gần FP nhất ở hướng đích, so hai patch cùng trạng thái nét, chênh cosine đến FP tối đa 0,01. Hỏi patch nào có AP cao hơn ở hướng nguồn, sau đó kiểm tra ở đích. Báo trung bình tỷ lệ đúng khi dự báo theo và ngược hướng gần FP hơn, chia nửa ca hòa. Có 95.284 / 88.350 cặp liền hạng trên 14.081 / 12.630 sketch. Mở rộng mọi cặp đủ điều kiện cho 122.813 / 114.690 cặp.

| Dự báo bằng AP ở hướng kia | Ext-1 % [95%] | Ext-2 % [95%] |
|---|---:|---:|
| Liền hạng · Theo nét | 72,29 [71,23 đến 73,32] | 70,30 [69,01 đến 71,53] |
| Liền hạng · Cùng tọa độ | 53,99 [52,96 đến 55,13] | 54,88 [53,64 đến 56,21] |
| Liền hạng · Cùng hạng | 50,19 [49,77 đến 50,59] | 49,98 [49,62 đến 50,35] |
| Mọi cặp · Theo nét | 72,51 [71,46 đến 73,55] | 70,41 [69,12 đến 71,63] |
| Mọi cặp · Cùng tọa độ | 54,01 [52,94 đến 55,17] | 54,87 [53,54 đến 56,27] |
| Mọi cặp · Cùng hạng | 50,05 [49,60 đến 50,47] | 49,96 [49,60 đến 50,31] |

Ý tưởng kiểm tra tương ứng hình học tham khảo [Wang và cộng sự, CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/papers/Wang_Self-Supervised_Equivariant_Attention_Mechanism_for_Weakly_Supervised_Semantic_Segmentation_CVPR_2020_paper.pdf). Phép chuyển vẫn dùng cùng gallery và nhãn, có thể chia sẻ cả lỗi trên các photo cụ thể. Một token có ngữ cảnh toàn hình. Chưa chứng minh nét tại ô đó là nguyên nhân trực tiếp. Bước có giá trị tiếp theo là kiểm tra tín hiệu dự báo cùng cặp vị trí mà không biết AP, với điều kiện khớp độ gần FP và mực có sẵn, trước khi đề xuất một cách gộp.

## Tái lập

Từ môi trường [đối chứng](MATCHED_BASELINES_RESULTS.md) với ce_tokens, gallery_fp, mirror và matched_grade đã xác thực, chạy trong thư mục `out` qua training-free.ipynb trên A100-SXM4-40GB. Chạy `python -u ../patchstudy/fp_reflect_encode.py > fp_reflect_encode.log` rồi `python -u ../patchstudy/fp_reflection.py > fp_reflection.log`. Dùng 10 worker đọc ảnh. Chỉ lưu các số liệu tổng hợp trên Git. Dùng đặc trưng gốc đã băm và bản phản chiếu mới. Sai lệch lớn nhất khi dựng lại các patch gốc theo lô dưới 5,11 × 10⁻⁵.

Dựng lại từ pixel 12 cặp mỗi split, thay sketch khác và thêm, bỏ, đảo, lặp photo gồm cả ảnh điểm cao hơn. Các chỉ số patch chọn trùng nhau, lệch điểm tối đa dưới 2,18 × 10⁻⁶. Giữ mọi ảnh trùng, seed 42 cho phá hòa và bootstrap 10.000 lượt ghép lớp. Chấm đủ 14.179 × 17.100 và 12.694 × 12.552. Phát lại KD-SBIR cả 7 hàng không nhãn trên toàn tập với 7 tiến trình và 16 sketch × 49 patch cho mỗi hướng mỗi split. Sai khác AP và P@K từng truy vấn dưới 0,000024 điểm. Hai split đã dùng để phát triển, chưa kiểm tra chuyển giao và không mở TU-Berlin.
