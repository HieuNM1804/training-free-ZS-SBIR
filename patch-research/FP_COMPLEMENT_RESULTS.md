# Patch FP có giữ thông tin mà cả FP toàn hình và P376 cùng bỏ sót?

[Giao thức c178b752](FP_COMPLEMENT_PROTOCOL.md) · [Mã 440aa56e](patchstudy/fp_complement.py) · [Ext-1](patchstudy/fp_complement_1.json) · [Ext-2](patchstudy/fp_complement_2.json)

**Có dư địa, nhưng chưa có cách khai thác hiệu quả khi không biết nhãn.** Ở 2.043 / 1.864 sketch mà bốn mốc đều dưới 50 AP, 802 / 1.048 có ít nhất một patch gốc đạt 50 AP, tức 39,3% / 56,2%. Chọn patch có cosine cao nhất với FP chỉ tìm được 93 / 126 trong số đó, tương đương 11,6% / 12,0% số trường hợp có cơ hội. Trên toàn tập, cách chọn gần FP kém FP gốc ở cả hai split.

## Các hàng hợp lệ khi truy hồi

FP gốc dùng một vector trên mỗi ảnh. FP bốn bản lấy trung bình điểm của bản gốc, lật, tô, tô lật. P376 dùng cùng checkpoint với đầu đọc Q, B và 32.875 token cố định, có phiên bản bốn bản tương ứng. Trong hàng cuối, chọn một patch trên bản gốc, giữ photo FP. Các hàng dùng một sketch và một photo, không biết nhãn hay ảnh khác.

| Cách chấm | Ext-1 mAP@all / P@100 / trắng % / hạng đầu TB | Ext-2 mAP@200 / P@200 / trắng % / hạng đầu TB |
|---|---:|---:|
|FP gốc|69,159 / 76,854 / 3,512 / 38,053|64,692 / 61,531 / 2,600 / 21,009|
|FP bốn bản|70,768 / 78,979 / 2,835 / 28,769|67,840 / 64,400 / 1,977 / 16,930|
|P376 gốc|76,442 / 82,218 / 7,032 / 74,090|75,322 / 73,286 / 5,286 / 38,084|
|P376 bốn bản|78,619 / 85,054 / 5,600 / 56,687|78,900 / 76,858 / 4,553 / 32,622|
|Patch gần FP nhất|66,964 / 73,893 / 5,833 / 57,114|63,286 / 60,258 / 4,317 / 35,555|

Trắng nghĩa là không có ảnh đúng trong 200 vị trí đầu. Hạng bắt đầu từ 1. Điểm tăng của bốn bản trên FP là 1,61 [0,60 đến 2,80] / 3,15 [1,30 đến 5,09]. Trên P376 là 2,18 [1,12 đến 3,53] / 3,58 [1,85 đến 5,44]. Hàng patch gần nhất so FP gốc là −2,19 [−3,66 đến −0,88] / −1,41 [−3,52 đến 0,68].

## Các phép dùng nhãn chỉ để hậu kiểm

Chọn theo AP thật trên chính gallery tạo ra kết quả lạc quan. “Tốt nhất trong bốn” là chọn một trong bốn bảng xếp hạng nguyên vẹn cho mỗi sketch. “Thêm 49 patch” cho phép chọn thêm một trong 49 bảng xếp hạng từ các patch sketch gốc, với toàn bộ photo giữ FP, không thay đổi thứ tự trong bảng. Ba patch tốt nhất cũng dùng AP thật, tính kỳ vọng nếu chọn đều một trong ba. Các phép này đều không triển khai được nếu thiếu đáp án.

| Lựa chọn theo AP | Ext-1 [95%] | Ext-2 [95%] |
|---|---:|---:|
| Tốt nhất trong bốn | 81,302 [77,635 đến 84,817] | 83,635 [77,954 đến 88,447] |
| Patch tốt nhất | 83,160 [79,389 đến 86,618] | 85,972 [81,480 đến 90,027] |
| FP gốc hoặc patch tốt nhất | 83,270 [79,566 đến 86,692] | 86,000 [81,503 đến 90,055] |
| Rút đều trong ba patch tốt nhất | 77,691 [73,307 đến 81,867] | 80,198 [74,683 đến 85,281] |
| Bốn mốc hoặc một trong 49 patch | 86,254 [83,127 đến 89,073] | 90,266 [86,330 đến 93,553] |

| Thay đổi khi có nhãn, điểm mAP | Ext-1 [95%] | Ext-2 [95%] |
|---|---:|---:|
| Chọn FP gốc hoặc bốn bản, trừ FP gốc | 3,643 [2,818 đến 4,616] | 5,448 [3,969 đến 7,019] |
| Chọn P376 gốc hoặc bốn bản, trừ P376 gốc | 3,698 [2,750 đến 4,929] | 5,795 [4,203 đến 7,527] |
| Tốt nhất trong bốn, trừ P376 gốc | 4,859 [3,679 đến 6,610] | 8,313 [6,253 đến 10,665] |
| Tốt nhất trong bốn, trừ P376 bốn bản | 2,682 [2,014 đến 3,421] | 4,735 [3,418 đến 6,067] |
| Thêm 49 patch vào FP, trừ FP gốc | 14,111 [11,734 đến 16,605] | 21,309 [17,837 đến 24,787] |
| Thêm 49 patch vào bốn mốc, trừ tốt nhất trong bốn | 4,952 [3,806 đến 6,226] | 6,631 [4,891 đến 8,574] |
| Thêm 49 patch vào P376 bốn bản, trừ P376 bốn bản | 7,256 [5,606 đến 9,076] | 10,973 [8,277 đến 13,820] |

So với mốc chọn tối ưu trong bốn bảng, quyền chọn thêm patch tăng 4,952 / 6,631 điểm. Ext-1 dưới 5 điểm trên mẫu hiện có, khoảng bootstrap chứa 5. Mốc tối ưu trong bốn bảng cũng dùng nhãn. Không lấy mức này thay cho mục tiêu +5 trên FP hay giới hạn trên phép chấm từng cặp mới.

## Phân nhóm thất bại

AP dưới 50 là ngưỡng mô tả đã đặt trước, khác sự kiện không có ảnh đúng trong top 200. Bốn nhóm từ “Cả hai gốc dưới 50” đến “Cả hai gốc từ 50” phân hoạch mọi sketch. Hai hàng cuối nằm trong nhóm cả hai gốc dưới 50. Mốc 10 tính bằng điểm AP so với bảng tốt nhất trong bốn.

| Nhóm | Ext-1 số sketch / có patch ≥50 / patch gần FP ≥50 / có patch hơn ≥10 | Ext-2 cùng thứ tự |
|---|---:|---:|
| Tất cả | 14179 / 12528 / 9804 / 2068 | 12694 / 11441 / 8075 / 2286 |
| Cả hai gốc dưới 50 | 2680 / 1228 / 179 / 1424 | 2643 / 1628 / 241 / 1705 |
| Chỉ FP gốc dưới 50 | 1228 / 1036 / 241 / 196 | 1715 / 1482 / 420 / 187 |
| Chỉ P376 gốc dưới 50 | 243 / 240 / 128 / 130 | 358 / 354 / 222 / 199 |
| Cả hai gốc từ 50 | 10028 / 10024 / 9256 / 318 | 7978 / 7977 / 7192 / 195 |
| Cả bốn dưới 50 | 2043 / 802 / 93 / 1239 | 1864 / 1048 / 126 / 1494 |
| Cả bốn và mọi patch dưới 50 | 1241 / 0 / 0 / 468 | 816 / 0 / 0 / 461 |

Trong nhóm cả bốn dưới 50, có 284 / 393 sketch có một patch đạt 80 AP. Chọn gần FP chỉ đưa 14 / 26 sketch trong nhóm lên mức đó. 1.241 / 816 sketch vẫn dưới 50 ngay cả khi chọn tốt nhất trong 53 lựa chọn.

| Nhóm | Ext-1 AP trung bình, FP / P376 / gần FP / tốt nhất trong bốn / patch tốt nhất / rút trong ba | Ext-2 cùng thứ tự |
|---|---:|---:|
| Tất cả | 69,16 / 76,44 / 66,96 / 81,30 / 83,16 / 77,69 | 64,69 / 75,32 / 63,29 / 83,63 / 85,97 / 80,20 |
| Cả hai gốc dưới 50 | 16,78 / 20,31 / 17,47 / 34,81 / 48,63 / 37,48 | 16,69 / 12,88 / 18,87 / 38,09 / 57,59 / 46,01 |
| Chỉ FP gốc dưới 50 | 31,35 / 73,73 / 30,97 / 80,22 / 73,64 / 60,28 | 26,97 / 83,85 / 31,68 / 88,97 / 76,98 / 64,79 |
| Chỉ P376 gốc dưới 50 | 61,93 / 36,62 / 51,11 / 69,44 / 81,49 / 71,40 | 66,08 / 24,40 / 58,28 / 75,80 / 89,20 / 82,32 |
| Cả hai gốc từ 50 | 87,96 / 92,74 / 84,98 / 94,15 / 93,60 / 90,72 | 88,64 / 96,46 / 85,02 / 97,93 / 97,16 / 94,74 |
| Cả bốn dưới 50 | 14,91 / 17,68 / 15,48 / 23,86 / 44,50 / 33,87 | 14,21 / 9,78 / 16,38 / 21,89 / 54,37 / 43,19 |
| Cả bốn và mọi patch dưới 50 | 10,56 / 14,11 / 10,73 / 19,20 / 25,96 / 20,72 | 8,34 / 7,00 / 10,00 / 15,59 / 28,09 / 21,80 |

## Nhóm nào đóng góp bao nhiêu trên toàn bộ mẫu?

Các hiệu đều tính cho từng sketch, cộng trong nhóm rồi chia cho **toàn bộ** số sketch. Ba cột đầu cho phép giữ mốc khi AP tốt hơn và dùng đáp án để chọn. Cột cuối áp dụng patch gần FP thay FP gốc ở mọi truy vấn trong nhóm. Phân nhóm theo nhãn không phải quy tắc chọn trong suy luận.

| Nhóm | Ext-1 thêm patch vào FP / thêm vào tốt nhất trong bốn / thêm vào P376 bốn bản / gần FP trừ FP | Ext-2 cùng thứ tự |
|---|---:|---:|
| Tất cả | 14,111 / 4,952 / 7,256 / −2,195 | 21,309 / 6,631 / 10,973 / −1,405 |
| Cả hai gốc dưới 50 | 6,023 / 3,513 / 4,206 / 0,130 | 8,521 / 5,301 / 7,137 / 0,455 |
| Chỉ FP gốc dưới 50 | 3,666 / 0,391 / 0,658 / −0,032 | 6,757 / 0,387 / 0,942 / 0,635 |
| Chỉ P376 gốc dưới 50 | 0,341 / 0,240 / 0,583 / −0,186 | 0,659 / 0,417 / 1,280 / −0,220 |
| Cả hai gốc từ 50 | 4,081 / 0,808 / 1,809 / −2,107 | 5,372 / 0,527 / 1,614 / −2,275 |
| Cả bốn dưới 50 | 4,267 / 3,183 / 3,745 / 0,083 | 5,899 / 4,861 / 6,376 / 0,319 |
| Cả bốn và mọi patch dưới 50 | 1,350 / 0,800 / 0,986 / 0,015 | 1,272 / 0,896 / 1,319 / 0,107 |

| Riêng nhóm cả bốn dưới 50, đóng góp trên toàn tập | Ext-1 [95%] | Ext-2 [95%] |
|---|---:|---:|
| Thêm 49 patch vào FP gốc | 4,267 [3,261 đến 5,392] | 5,899 [4,088 đến 7,931] |
| Thêm 49 patch vào P376 bốn bản | 3,745 [2,731 đến 4,885] | 6,376 [4,392 đến 8,608] |
| Thêm 49 patch vào tốt nhất trong bốn | 3,183 [2,346 đến 4,137] | 4,861 [3,389 đến 6,496] |
| Thay FP gốc bằng patch gần FP nhất | 0,083 [−0,110 đến 0,273] | 0,319 [−0,045 đến 0,709] |

Nhóm này chiếm 64,3% / 73,3% phần lợi ích của việc thêm 49 ứng viên vào bốn mốc tối ưu. Nó cũng chiếm 54,1% / 61,7% phần thiếu hụt so với 100 của P376 bốn bản. Nếu chỉ sửa FP gốc ở đúng nhóm này bằng 49 lựa chọn có sẵn, khi biết đáp án mức tăng ở Ext-1 là 4,267. Nếu chỉ sửa P376 bốn bản ở nhóm này, để đạt thêm 2,823 / 1,422 điểm tới P376 gốc cộng 5, phải lấy được khoảng 75,4% / 22,3% phần tăng tối đa từ nhóm này mà không làm hỏng các truy vấn khác. Chưa có bằng chứng thực tế cho hiệu quả đó.

## Giới hạn và tái lập

Các kết quả không giới hạn một vector mới, một phép kết hợp trước xếp hạng hay quan hệ từng cặp. Điều kiện “cả bốn dưới 50” được xác định sau chấm, có thiên lệch chọn mẫu. [P1063](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/research/image-text/image-text/P1063) xét một tập cấu hình khác, không so trực tiếp số lượng nhóm. Khoảng 95% bootstrap lớp 10.000 lần, seed 42, không hiệu chỉnh số lần thăm dò. Cả hai split đã dùng phát triển, không đánh giá TU-Berlin.

Chạy `python -u ../patchstudy/fp_complement.py > fp_complement.log` tại `out` qua training-free.ipynb, A100-SXM4-40GB, dùng đầu vào của [đối chứng](MATCHED_BASELINES_RESULTS.md) và [phản chiếu](FP_REFLECTION_RESULTS.md). Giữ đủ 14.179 × 17.100 và 12.694 × 12.552 cặp, kể cả ảnh trùng. Chấm lại KD-SBIR cho 5 hàng không nhãn với 5 tiến trình và kiểm 16 × 49 hàng patch mỗi split. Sai lệch từng truy vấn dưới 0,000022 điểm. Kiểm lại bốn mốc với tệp đã khóa, sai khác dưới 10⁻⁷. AP patch gần FP khớp cách tính từ ma trận 49 vị trí với sai số tuyệt đối trung bình dưới 10⁻¹². Kiểm tra từ pixel dùng lại kết quả của hai lần mã hóa gốc. Không phát sinh cách chấm mới.
