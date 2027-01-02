# Một photo đúng có thể chỉ ra patch tốt hơn nhưng chấm chéo làm giảm mAP

[Giao thức bb2c0742](FP_CROSS_CHECK_PROTOCOL.md) · [Mã ad5a68e5](patchstudy/fp_cross_check.py) · [Ext-1](patchstudy/fp_cross_check_1.json) · [Ext-2](patchstudy/fp_cross_check_2.json)

**Dừng cơ chế chấm chéo.** X đạt 65,80 / 63,49 mAP. So FP gốc, giảm 3,36 / 1,20 điểm. So FP hai hướng, giảm 3,97 / 1,90. Cùng hai lựa chọn, chấm trên hướng kia giảm 2,76 / 1,66 điểm so với chấm tại nơi chọn. Không dò hệ số giữa hai phép chấm.

## Chấm từng cặp không nhãn

Ở từng hướng của sketch, photo FP chọn một trong 50 vector theo cosine lớn nhất. Các lựa chọn gồm FP toàn hình và 49 patch qua phép chiếu FP. X chấm patch ở vị trí tương ứng trên bản lật, trung bình hai chiều. M giữ điểm ở hướng chọn. J tối đa hóa trung bình hai hướng với cùng lựa chọn. M ≥ J ≥ X ở mọi cặp. D = M − X là mức giảm điểm. Các đối chứng chuyển giữ đúng lựa chọn rồi đọc vị trí theo tọa độ màn hình, theo hạng cosine với FP, hoặc kỳ vọng khi tráo 49 vị trí. FP luôn chuyển tới FP. Kết quả P376 ở [nhánh riêng](MATCHED_BASELINES_RESULTS.md).

| Hàng | Ext-1 mAP@all / P@100 / trắng % / hạng đầu TB | Ext-2 mAP@200 / P@200 / trắng % / hạng đầu TB |
|---|---:|---:|
|FP gốc|69,159 / 76,854 / 3,512 / 38,053|64,692 / 61,532 / 2,600 / 21,009|
|FP hai hướng|69,765 / 77,545 / 3,265 / 35,403|65,389 / 62,164 / 2,222 / 19,099|
|M · chọn và chấm cùng hướng|68,556 / 77,885 / 4,013 / 41,688|65,143 / 62,189 / 2,970 / 24,630|
|J · chọn chung hai hướng|68,337 / 77,585 / 4,048 / 41,313|64,751 / 61,698 / 3,033 / 24,669|
|Chuyển theo tọa độ|54,902 / 70,346 / 3,942 / 38,924|58,905 / 52,450 / 3,632 / 29,416|
|Chuyển theo hạng gần FP|62,309 / 72,915 / 3,978 / 39,336|60,407 / 55,784 / 3,096 / 25,596|
|Kỳ vọng khi tráo vị trí|45,792 / 63,961 / 4,323 / 43,224|56,281 / 45,660 / 3,498 / 31,603|
|M chỉ có 49 patch|67,588 / 77,221 / 4,556 / 44,027|64,763 / 61,873 / 3,317 / 26,667|
|X chỉ có 49 patch|63,585 / 74,704 / 4,528 / 41,418|62,335 / 58,497 / 3,482 / 26,476|
|X · chọn một hướng và chấm ở hướng kia|65,800 / 76,132 / 4,105 / 39,687|63,487 / 59,767 / 3,064 / 23,831|

Trắng nghĩa là không có ảnh đúng trong 200 ảnh đầu. Hạng đầu tính từ 1. So với FP hai hướng, M thay đổi −1,21 [−2,72 đến 0,30] / −0,25 [−2,38 đến 1,72]. Các khoảng sau ước lượng là CI 95% ghép lớp.

| X trừ từng mốc | Δ mAP Ext-1 | Δ mAP Ext-2 |
|---|---:|---:|
| FP gốc | −3,36 [−4,54 đến −2,22] | −1,20 [−2,94 đến 0,33] |
| FP hai hướng | −3,97 [−5,20 đến −2,78] | −1,90 [−3,63 đến −0,38] |
| M · chọn và chấm cùng hướng | −2,76 [−3,47 đến −2,05] | −1,66 [−2,28 đến −1,05] |
| J · chọn chung hai hướng | −2,54 [−3,07 đến −2,01] | −1,26 [−1,72 đến −0,83] |
| Chuyển theo tọa độ | 10,90 [8,95 đến 12,83] | 4,58 [2,42 đến 6,77] |
| Chuyển theo hạng gần FP | 3,49 [2,38 đến 4,61] | 3,08 [1,20 đến 4,99] |
| Kỳ vọng khi tráo vị trí | 20,01 [16,27 đến 23,84] | 7,21 [3,13 đến 11,38] |
| M chỉ có 49 patch | −1,79 [−2,86 đến −0,69] | −1,28 [−2,86 đến 0,54] |
| X chỉ có 49 patch | 2,21 [1,51 đến 3,01] | 1,15 [−0,26 đến 2,81] |

## Tại sao so trung bình có thể dẫn tới kết luận sai?

| Đo trên toàn gallery rồi lấy trung bình theo sketch | Ext-1 | Ext-2 |
|---|---:|---:|
| D trung bình ở ảnh đúng | 0,02913 [0,02521 đến 0,03345] | 0,03026 [0,02635 đến 0,03412] |
| D trung bình ở ảnh sai | 0,03508 [0,03360 đến 0,03657] | 0,03410 [0,03279 đến 0,03541] |
| D ảnh sai trừ ảnh đúng | 0,00595 [0,00254 đến 0,00904] | 0,00384 [0,00075 đến 0,00700] |
| Hai hướng chọn khác nhau, đúng (%) | 46,40 [43,06 đến 49,66] | 49,98 [45,77 đến 54,12] |
| Hai hướng chọn khác nhau, sai (%) | 69,69 [68,70 đến 70,65] | 69,61 [68,44 đến 70,79] |
| Hai hướng chọn FP, đúng (%) | 31,29 [25,86 đến 36,47] | 26,99 [20,83 đến 33,30] |
| Hai hướng chọn FP, sai (%) | 3,46 [2,80 đến 4,10] | 4,37 [3,31 đến 5,48] |

Ảnh sai bị giảm nhiều hơn trên toàn tập. Nhưng khi chỉ xét hai photo liền nhau theo M, một đúng một sai, không thấy bằng chứng cơ chế trừ nhiều hơn ở ảnh sai. Phép ghép dùng toàn bộ thứ hạng sau chấm. Cân bằng hai trường hợp ảnh đúng trước và sau rồi chia đôi trường hợp D hòa. Phân tích này đo một tập cặp sát nhau, không giải thích tất cả các lần đảo hạng.

| Cặp liền hạng | Ext-1 | Ext-2 |
|---|---:|---:|
| Ảnh sai bị trừ nhiều hơn (%) | 49,75 [48,13 đến 51,12] | 48,72 [46,96 đến 50,29] |
| Khoảng cách M | 0,000150 [0,000136 đến 0,000167] | 0,000163 [0,000141 đến 0,000190] |
| D ảnh sai trừ ảnh đúng | 0,000305 [−0,003264 đến 0,003326] | −0,002708 [−0,005670 đến −0,000241] |
| Ảnh sai bị trừ nhiều hơn khi cả hai đổi lựa chọn (%) | 51,75 [48,60 đến 54,45] | 47,63 [45,18 đến 49,84] |

## Photo nào đoán đúng patch thắng AP?

Dùng đúng 95.284 / 88.350 cặp patch ở [thí nghiệm lật](FP_REFLECTION_RESULTS.md). Trong 12 vị trí gần FP nhất, chọn hai vị trí liền hạng, cùng trạng thái có mực hoặc không và chênh cosine với FP tối đa 0,01. Dùng photo ở hướng đối diện để đoán patch nào thắng AP ở hướng đang xét. Bảng sau cân bằng hai chiều thắng AP gần và xa FP, tính nửa điểm lúc hòa. Cột AP hướng kia của phép đo trước cân bằng theo chiều dự báo nên hai phép tính có thể chênh nhẹ. Nhóm photo cùng lớp khác nguồn chỉ bỏ đúng ID ảnh gốc, không lọc ảnh gần trùng. Nhãn và ID nguồn chỉ dùng chẩn đoán.

| Tín hiệu chọn giữa hai patch | Ext-1 đúng % | Ext-2 đúng % |
|---|---:|---:|
| Photo nguồn | 62,12 [61,09 đến 63,15] | 60,70 [59,33 đến 62,04] |
| Photo đúng cùng lớp, bỏ ID nguồn | 62,24 [61,35 đến 63,13] | 60,32 [58,67 đến 61,86] |
| Photo sai lớp | 48,55 [47,82 đến 49,24] | 48,84 [48,05 đến 49,62] |
| Đúng khác nguồn trừ sai (điểm phần trăm) | 13,69 [12,51 đến 14,93] | 11,48 [9,72 đến 13,23] |
| AP của patch ở hướng kia, dùng nhãn | 72,29 [71,23 đến 73,32] | 70,30 [69,01 đến 71,53] |

Ảnh cùng lớp có tín hiệu hướng tới patch tốt hơn. Khi truy hồi, không biết photo nào đúng, còn ảnh cạnh tranh cũng tự chọn patch có lợi cho nó. Cách tự chọn này không tạo ra cải thiện. Quan sát hai hướng đều chọn FP ở nhiều photo đúng hơn có thể do cosine FP ban đầu vốn cao. Cần khống chế điểm nền trước khi coi đây là cơ chế hữu ích.

## Tái lập

Tham khảo nguyên tắc đánh giá bằng quan sát khác của [van Hasselt, NeurIPS 2010](https://proceedings.neurips.cc/paper_files/paper/2010/hash/091d584fced301b442654dd8c23b3fc9-Abstract.html) và kiểm tương ứng hình học của [Wang và cộng sự, CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/papers/Wang_Self-Supervised_Equivariant_Attention_Mechanism_for_Weakly_Supervised_Semantic_Segmentation_CVPR_2020_paper.pdf). Hai hướng phụ thuộc nhau. Chưa chứng minh tính không chệch hay đóng góp mới. Không huấn luyện, không dùng gradient, text hay ảnh khác để lập chỉ mục.

Từ đầu ra của [thí nghiệm trước](FP_REFLECTION_RESULTS.md), chạy `python -u ../patchstudy/fp_cross_check.py > fp_cross_check.log` trong `out` qua training-free.ipynb trên A100-SXM4-40GB. Băm cả 10 ma trận điểm trước khi dùng nhãn. Dựng lại 12 cặp mỗi split từ pixel, thêm ảnh mạnh và ảnh có D lớn, bớt, lặp, đảo và thay các sketch khác. Sai lệch tối đa dưới 4,18 × 10⁻⁶ trên các hàng, dưới 4,18 × 10⁻⁷ so công thức độc lập trên CPU cho X. Cùng thứ tự phá hòa seed 42, mọi bản trùng. Phát lại 10 hàng KD-SBIR với tối đa 9 tiến trình, sai lệch từng truy vấn dưới 0,000024 điểm. Kiểm AP của 16 × 49 patch mỗi hướng trên mỗi split. Bootstrap 10.000 lượt seed 42 theo lớp. Hai split đều đã dùng phát triển, chưa hiệu chỉnh nhiều phép thử. Không mở TU-Berlin.
