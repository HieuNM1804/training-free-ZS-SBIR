# Buộc đồng thuận theo từng phép biến đổi chưa vượt trung bình cộng

[Thiết kế 5596f53a](VIEW_AGREEMENT_PROTOCOL.md) · [Mã e0ed4629](patchstudy/view_agreement.py) · [Ext-1](patchstudy/view_agreement_1.json) · [Ext-2](patchstudy/view_agreement_2.json)

**Dừng quy tắc bắt cùng từ khi lật, cùng photo khi tô.** So với đảo vai, chênh +0,06 [−0,00, 0,13] / −0,03 [−0,26, 0,16]. So với trung bình cộng bốn bản −0,45 [−0,71, −0,20] / −0,29 [−0,73, 0,21]. Mức tăng +9,01 [6,31, 11,84] / +13,92 [9,38, 18,59] so FP và +1,73 [0,58, 3,15] / +3,29 [1,58, 5,16] so P376 bao gồm tác dụng của tô và lật vốn có ở đối chứng.

## Trùng ở đâu?

Gọi a, b, c, d là các phân bố từ của cùng sketch gốc, lật, tô, rồi lật bản tô. W(x,y) lấy trung bình nhân từng xác suất rồi chấm với p của một photo. V(x,y) chấm từng bản trước rồi lấy trung bình nhân hai điểm. Tỷ lệ W/V đo mức trùng giữa hai phân bố từ khi đã biết cặp ảnh. Điểm chính là căn của W(a,b)W(c,d). Đảo vai ghép a với c, b với d. Ghép chéo dùng a với d, b với c. W₄ và V₄ áp dụng phép trung bình nhân lên cả bốn bản. [Thiết kế](VIEW_AGREEMENT_PROTOCOL.md) nêu tiền lệ và khác biệt so [P690](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/research/image-text/image-text/P690/README.md).

| Cách chấm | Ext-1 mAP@all / P@100 / trắng % / hạng đầu TB | Ext-2 mAP@200 / P@200 / trắng % / hạng đầu TB |
|---|---|---|
|FP|69,159 / 76,854 / 3,512 / 38,053|64,692 / 61,532 / 2,600 / 21,009|
|P376|76,442 / 82,218 / 7,032 / 74,090|75,322 / 73,286 / 5,286 / 38,084|
|Gốc và tô|77,861 / 84,110 / 5,924 / 59,318|78,098 / 76,071 / 4,884 / 34,870|
|Bốn bản, trung bình cộng|78,619 / 85,054 / 5,600 / 56,687|78,900 / 76,858 / 4,553 / 32,622|
|W₄, trùng một từ ở cả bốn|78,032 / 84,526 / 5,635 / 56,652|78,640 / 76,552 / 4,530 / 32,285|
|V₄, cùng photo|78,259 / 84,563 / 5,663 / 57,001|78,620 / 76,601 / 4,569 / 32,618|
|Ghép chéo|78,052 / 84,531 / 5,649 / 56,623|78,643 / 76,559 / 4,498 / 32,318|
|Buộc trùng từ khi tô|78,110 / 84,533 / 5,621 / 56,588|78,642 / 76,575 / 4,467 / 32,338|
|Buộc trùng từ khi lật|78,169 / 84,549 / 5,692 / 57,088|78,614 / 76,580 / 4,498 / 32,531|

- V₄ trừ W₄ là +0,23 [0,14, 0,33] / −0,02 [−0,31, 0,24]. Cho phép mỗi bản dùng từ riêng có một hiệu ứng nhỏ ở Ext-1 và không lặp lại ở Ext-2.
- V₄ trừ trung bình cộng là −0,36 [−0,61, −0,11] / −0,28 [−0,72, 0,20]. Buộc thêm trùng từ khi lật làm thay đổi tiếp −0,09 [−0,12, −0,06] / −0,01 [−0,05, 0,04]. Trung bình trên từng sketch, điểm giảm khoảng 2,2% / 2,4% ở cặp đúng và 2,4% / 2,5% ở cặp sai so V₄. Mức giảm trên mọi cặp không cho biết cách đổi thứ hạng những cặp cạnh tranh.
- [Thứ tự lớp đúng J](EARLY_COVERAGE_RESULTS.md) thay đổi +0,03 [0,01, 0,05] / +0,01 [−0,00, 0,02] so trung bình cộng. Tổn thất [nhóm C](INVERSION_TERMS_RESULTS.md) khi hai tên đủ phân biệt ảnh đúng và sai là 8,23 / 4,31 điểm, so 7,76 / 4,14 của đối chứng trung bình. Phân nhóm theo P376 gốc. Không thấy ưu thế đối sánh cần thiết.

## Tái lập

Chạy A100 qua training-free.ipynb, cache như [lượt bỏ tên](NAME_REMOVAL_RESULTS.md), từ thư mục đầu ra với ab_src trong PYTHONPATH chạy `python -u ../patchstudy/view_agreement.py`. Dựng lại từ pixel với 12 cặp mỗi split khi thêm, bớt, nhân bản, đảo thứ tự, đổi cả sketch khác và thêm ảnh đứng đầu. Lệch tuyệt đối dưới 5,75×10⁻⁷. Kiểm tra công thức Bhattacharyya bằng phân bố trực tiếp, sai số dưới 3×10⁻¹⁵. Kiểm W₄ ≤ điểm ghép ≤ V₄ ≤ trung bình cộng trên mọi cặp. Chấm lại KD-SBIR đủ chín hàng trên mọi ảnh gốc với 9 tiến trình, chênh AP và P dưới 0,000024 điểm. Giữ ảnh trùng, phá hòa và bootstrap ghép theo lớp 10.000 lần seed 42. Chỉ đánh giá hai tập phát triển, không mở TU-Berlin.
