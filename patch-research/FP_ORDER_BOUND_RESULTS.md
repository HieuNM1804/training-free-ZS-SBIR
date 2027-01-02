# Tách hai nhóm theo việc FP thắng 49 patch không đủ để tăng 5 điểm trên Ext-1

[Giao thức a758d536](FP_ORDER_BOUND_PROTOCOL.md) · [Mã đánh giá b74c2c56](patchstudy/fp_order_bound.py) · [Lập trình động](patchstudy/fp_order_dp.cpp) · [Ext-1](patchstudy/fp_order_bound_1.json) · [Ext-2](patchstudy/fp_order_bound_2.json)

**Dừng hướng chỉ đổi thứ tự giữa hai nhóm.** Dù biết đáp án và được tùy ý xen kẽ hai nhóm cho từng sketch, mAP@all tối đa trên Ext-1 là 72,200. FP gốc đạt 69,159. Mức tăng tối đa 3,041 chưa đủ 5 điểm. Kết luận chính xác trên hai danh sách đã cố định của mỗi sketch. Không giới hạn các cách thay đổi thứ tự bên trong nhóm, dùng thông tin liên tục hay thay đặc trưng ảnh.

## Hướng của tín hiệu đổi khi khống chế cosine

Đặt B=1 khi FP toàn hình có cosine với photo lớn hơn hoặc bằng mọi patch ở cả hai hướng của sketch. [Lần trước](FP_CROSS_CHECK_RESULTS.md), tỷ lệ B=1 trên ảnh đúng là 31,29% / 26,99%, trên ảnh sai chỉ 3,46% / 4,37%. Đây là chênh lệch tính trên cả danh sách. Điểm nền là trung bình hai cosine FP. Hai ảnh có cùng B được xếp theo điểm nền, kể cả thứ tự phá hòa.

Lần này xét hai photo liền nhau theo điểm nền của một sketch, một ảnh đúng và một ảnh sai. Cân đều hai trường hợp đúng đứng trước và đúng đứng sau. Nếu tín hiệu phân biệt hai ảnh, hỏi ảnh có B=1 có phải ảnh đúng không. Khi không phân biệt, tính nửa điểm trong các hàng xét mọi cặp.

| Thước đo ghép liền hạng | Ext-1 [95%] | Ext-2 [95%] |
|---|---:|---:|
| Độ chính xác mọi cặp (%) | 47,74 [46,68 đến 48,73] | 47,38 [45,39 đến 49,19] |
| Chỉ cặp khác B (%) | 40,72 [35,46 đến 45,16] | 39,70 [32,18 đến 46,87] |
| Khoảng cách điểm, khác B | 0,000218 [0,000190 đến 0,000253] | 0,000227 [0,000202 đến 0,000259] |
| Độ chính xác mọi cặp top 200 (%) | 42,98 [38,95 đến 46,46] | 43,89 [40,82 đến 46,75] |
| Tỷ lệ khác B trong top 200 (%) | 43,64 [42,26 đến 45,22] | 39,33 [36,23 đến 42,21] |
| Chỉ cặp khác B trong top 200 (%) | 33,91 [25,02 đến 41,82] | 34,46 [27,35 đến 41,59] |
| Khoảng cách điểm top 200, khác B | 0,000743 [0,000683 đến 0,000821] | 0,000770 [0,000704 đến 0,000830] |

Trong 138.969 / 215.002 cặp khác B nằm trong top 200, chọn photo có B=1 đúng 33,91% / 34,46% sau cân bằng. Ảnh có một patch vượt FP ít nhất một lần lại thường đúng hơn khi xét ở cùng mức điểm. Kết quả có điều kiện theo hai hạng rất gần nhau, không đảm bảo đảo dấu rồi áp dụng cho các cặp xa sẽ cải thiện mAP. Chưa xác định nguyên nhân nhân quả.

## Cận trên dùng nhãn, không được dùng trong suy luận

| Hàng | Ext-1 mAP@all / P@100 / trắng % / hạng đầu TB | Ext-2 mAP@200 / P@200 / trắng % / hạng đầu TB |
|---|---:|---:|
|FP gốc|69,159 / 76,854 / 3,512 / 38,053|64,692 / 61,532 / 2,600 / 21,009|
|FP hai hướng|69,765 / 77,545 / 3,265 / 35,403|65,389 / 62,164 / 2,222 / 19,099|
|Trộn tối ưu có nhãn, B thật|72,200 / 80,807 / 2,532 / 27,097|72,396 / 61,142 / 0,906 / 12,573|
|Trộn tối ưu có nhãn, B tráo|70,099 / 78,752 / 0,938 / 10,671|69,941 / 50,191 / 0,260 / 6,674|

Trắng là không có ảnh đúng trong 200 hạng đầu. Chỉ tối ưu AP cho mỗi truy vấn ở hai hàng cuối. Precision, trắng và hạng đầu ứng với một cách trộn tối ưu có thể không duy nhất. Không suy từ những chỉ số này rằng cách trộn đạt cận cũng tốt cho mục tiêu khác.

| Hiệu giữa các mức AP | Ext-1 [95%] | Ext-2 [95%] |
|---|---:|---:|
| Cận thật trừ FP gốc | 3,04 [2,53 đến 3,58] | 7,70 [6,49 đến 9,04] |
| Cận thật trừ FP hai hướng | 2,43 [1,95 đến 2,95] | 7,01 [5,70 đến 8,43] |
| Cận thật trừ cận tráo | 2,10 [1,68 đến 2,55] | 2,46 [1,64 đến 3,32] |
| Cận tráo trừ FP hai hướng | 0,33 [0,27 đến 0,41] | 4,55 [3,60 đến 5,81] |

Tách nhóm ngẫu nhiên giữ nguyên số photo mỗi nhóm cho từng sketch. Ngay cả B tráo cũng cho cận cao ở Ext-2 do evaluator được dùng nhãn. AP@200 chia cho số ảnh đúng trong 200, nên việc tối đa AP có thể đi kèm ít ảnh đúng hơn. Cận tráo tại Ext-2 cho P@200 chỉ 50,19 so với 62,16 của FP hai hướng. Do đó phần tăng 7,70 điểm của cận thật trên FP gốc ở Ext-2 không thể xem là lợi ích riêng do B.

## Vì sao là cận chính xác?

Với một thứ tự đã định của các lần gặp ảnh đúng từ hai nhóm, có thể trì hoãn các ảnh sai tới ngay trước ảnh đúng bắt buộc phải lấy chúng. Vì vậy các hạng sớm nhất cho từng ảnh đúng đạt đồng thời. Nếu đã gặp i và j ảnh đúng ở hai nhóm thì hạng sớm nhất của lần gặp cuối là tổng hai vị trí trong từng nhóm. [Công thức quy hoạch động](FP_ORDER_BOUND_PROTOCOL.md) thử cả hai cách chọn nhóm cho lần gặp cuối. Ở mức cắt 200 chỉ xét các trạng thái có thể lấp chính xác số vị trí còn thiếu bằng các ảnh sai kế tiếp, sau đó tối ưu trên mọi số lượt trúng khả thi. Quá trình tính không cho phép ảnh sai đứng trước một ảnh đúng trong cùng nhóm vượt qua ảnh đó, hoặc ngược lại.

Vét cạn mọi cách chia nhóm, gán đúng sai, mức cắt và cách trộn cho độ dài từ 1 đến 6. Kết quả tối ưu khớp trên 30.948 trường hợp. Trên dữ liệu đầy đủ đã dựng lại một hoán vị đạt cận, kiểm thứ tự trong nhóm và chấm lại qua KD-SBIR cho cả bốn hàng. Sai lệch giữa phép tính trực tiếp trên đường đi và giá trị tối ưu bằng 0 trong hai tệp. KD-SBIR lệch dưới 0,000021 điểm trên mỗi truy vấn.

## Tái lập

Cùng thư mục `out` và đầu vào của [lần chấm FP trước](FP_CROSS_CHECK_RESULTS.md). Chạy `python -u ../patchstudy/fp_order_bound.py > fp_order_bound.log` qua training-free.ipynb trên A100-SXM4-40GB, g++ C++17 OpenMP với 10 luồng và 4 tiến trình cho KD-SBIR. Cố định điểm và bit của mỗi ảnh trước khi dùng nhãn. Điểm FP hai hướng khớp SHA-256 của lần trước. Tỷ lệ B theo lớp đúng và sai khớp ở độ lệch dưới 0,0001 điểm phần trăm. Kiểm tra lại từ pixel khi thay đổi các ảnh còn lại, 12 cặp mỗi split. Thứ tự phá hòa, tráo bit và bootstrap lớp ghép cặp 10.000 lần dùng seed 42. Giữ đủ 14.179 × 17.100 và 12.694 × 12.552 cặp kể cả bản trùng. Hai split đã được dùng phát triển. Khoảng 95% mô tả biến thiên theo lớp, không dùng để suy ra bất khả thi trên tập khác. Không mở TU-Berlin.
