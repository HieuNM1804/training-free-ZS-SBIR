# Danh sách FP tìm lại nhiều tên, lợi ích xếp hạng bị triệt tiêu

[Thiết kế cd43f34a](FP_ADMISSION_PROTOCOL.md) · [Mã c2d6d691](patchstudy/fp_admission.py) · [Ext-1](patchstudy/fp_admission_1.json) · [Ext-2](patchstudy/fp_admission_2.json)

**Dừng nâng tên theo danh sách FP.** So P376, ΔmAP −0,28 [−0,96, 0,43] / +0,15 [−1,27, 1,63] điểm trên hai split. Mức tăng so FP +7,00 [4,47, 9,63] / +10,78 [6,82, 14,80] bao gồm phần lớn lợi thế đã có của P376. So với hai bản gốc và tô −1,70 [−3,03, −0,52] / −2,63 [−5,18, −0,21]. Mốc điểm của goal không đủ để nhận đây là đóng góp.

## Đối chứng cùng gallery

F là thông điệp attention từ các patch khi đọc toàn sketch bằng query cố định ban đầu, Q là đầu đọc sketch P376. Điểm dùng F qua từ giữ nguyên B phía photo. Trừ mốc cosine FP, mọi hàng dùng cùng 32.875 từ, cùng hệ số 90. Cho phép các tên nằm trong 32 từ đầu của F và đứng sau 32 của Q. Mỗi photo đề xuất 32 từ. Nếu có tên chung w với danh sách được phép, cộng vào q·p đúng một lượng lớn nhất p[w] (q₍₃₂₎ − q[w]). Không chọn theo kết quả của photo khác.

| Cách tính | Ext-1 mAP@all / P@100 / trắng % / hạng đầu TB | Ext-2 mAP@200 / P@200 / trắng % / hạng đầu TB |
|---|---|---|
|FP|69,159 / 76,854 / 3,512 / 38,053|64,692 / 61,532 / 2,600 / 21,009|
|P376|76,442 / 82,218 / 7,032 / 74,090|75,322 / 73,286 / 5,286 / 38,084|
|P376 gốc và tô|77,861 / 84,110 / 5,924 / 59,318|78,098 / 76,071 / 4,884 / 34,870|
|F thay Q qua từ|77,969 / 80,757 / 8,682 / 90,692|69,106 / 67,703 / 11,698 / 78,029|
|Trung bình F và Q qua từ|78,479 / 81,838 / 8,273 / 87,518|71,186 / 69,950 / 10,280 / 63,927|
|Q tiếp tục, cùng số tên|76,451 / 82,247 / 7,067 / 74,056|75,315 / 73,271 / 5,262 / 38,049|
|Tráo vị trí trong danh sách yếu|76,273 / 82,101 / 7,088 / 74,039|75,182 / 73,142 / 5,317 / 38,161|
|Chỉ nhận tên mới mạnh nhất của F|76,581 / 82,447 / 7,010 / 74,219|75,392 / 73,347 / 5,286 / 38,147|
|Nhận tên mới trong 32 của F|76,159 / 82,425 / 7,095 / 76,409|75,470 / 73,139 / 5,727 / 41,824|

F bổ sung trung bình 17,59 / 17,78 từ. Trong 3.887 / 4.451 sketch có tên đơn nằm ngoài 32 đầu Q, số trường hợp tìm lại tên là **1.514 / 1.693** với F, chỉ 532 / 480 với Q lấy tiếp cùng số từ, 4 / 1 khi tráo. So với lấy tiếp theo Q, ΔmAP −0,29 [−0,97, 0,42] / +0,16 [−1,26, 1,63]. Chỉ dùng ứng viên đầu không tạo mức tăng lớn. Trong nhóm FP mạnh mà P376 trượt toàn bộ 200 kết quả đầu, chỉ 51/217 và 20/161 vượt mức trúng ngẫu nhiên phân vị 95%. Ở chiều ngược lại giữ 38/51 và 86/91. [Định nghĩa hai nhóm](DIRECT_GAP_RESULTS.md).

## Lợi và hại đo riêng từ cùng thứ hạng

Dùng nhãn sau chấm. Với hai phần A và B, lấy trung bình đóng góp biên khi thêm A trước B và khi thêm A sau B. Tương tự cho B. Tổng hai phần khớp chính xác ΔmAP trên từng sketch. Có hai cách phân chia độc lập, không cộng cả bốn dòng.

| Cách phân chia | Ext-1 / Ext-2, điểm mAP [95%] |
|---|---|
|Thay điểm các photo đúng|+1,48 [0,90, 2,20] / +2,08 [1,06, 3,34]|
|Thay điểm các photo sai|−1,76 [−2,21, −1,34] / −1,93 [−2,87, −1,20]|
|Cho phép đúng tên lớp nếu nó lọt danh sách|+0,95 [0,42, 1,66] / +1,33 [0,34, 2,57]|
|Cho phép các tên còn lại|−1,24 [−1,72, −0,78] / −1,19 [−2,13, −0,44]|

Điểm tăng ở 55,79% / 45,81% ảnh đúng và 3,32% / 3,63% ảnh sai theo trung bình từng sketch. Ảnh sai có số lượng lớn và một số ảnh được tăng có thể vượt nhiều ảnh đúng. Xét các cặp đảo hạng [nhóm C](INVERSION_TERMS_RESULTS.md), chi phí nhóm có tên thật chỉ trong 32 của photo đổi −0,28 [−0,74, 0,04] / −0,51 [−1,00, −0,12]. Nhóm có ở cả hai phía đổi +0,46 [0,27, 0,70] / +0,11 [−0,13, 0,40]. Ở đây chi phí tăng là xấu.

## Dư địa thực sự nằm ở đâu

Số truy vấn, đóng góp thực vào ΔmAP toàn tập, và đóng góp khi biết đúng tên để chỉ nâng tên đó nếu được photo đề xuất, kể cả photo sai. Cột cuối mỗi ô bỏ giới hạn danh sách FP. Mọi giá trị chia cho **tất cả** sketch. Nhiều tên khác có thể mang cùng nghĩa nên việc tách tên đúng chỉ có ý nghĩa với ánh xạ chính xác đã dùng.

| Vị trí tên đích | Ext-1 n / thực / biết tên | Ext-2 n / thực / biết tên |
|---|---|---|
|Đứng đầu các tên mới|267 / +0,10 [0,01, 0,26] / +0,14 [0,01, 0,37]|356 / +0,18 [0,02, 0,43] / +0,23 [0,03, 0,58]|
|Có trong danh sách, sau tên mới đầu|1247 / +0,56 [0,18, 1,03] / +0,89 [0,45, 1,44]|1337 / +0,89 [0,08, 1,85] / +1,16 [0,34, 2,17]|
|Sau 32 của Q, thiếu trong danh sách|2373 / −0,15 [−0,31, 0,05] / +3,72 [2,39, 5,42]|2758 / −0,52 [−0,94, −0,15] / +5,92 [3,28, 8,79]|
|Đã có ở 32 đầu Q|9218 / −0,69 [−1,11, −0,39] / 0,00 [0,00, 0,00]|6613 / −0,26 [−0,71, 0,05] / 0,00 [0,00, 0,00]|
|Không ánh xạ được|1074 / −0,09 [−0,28, 0,00] / 0,00 [0,00, 0,00]|1630 / −0,15 [−0,50, 0,12] / 0,00 [0,00, 0,00]|

Khi biết đáp án và chỉ được nâng tên trong danh sách F, lợi +1,04 [0,48, 1,77] / +1,39 [0,38, 2,65]. Mở ra toàn bộ từ yếu, cùng phép nâng có lợi +4,76 [3,04, 6,82] / +7,31 [4,04, 10,97]. Như vậy khoảng **78% / 81%** của lợi khi biết đáp án nằm ở các trường hợp bỏ sót ngay từ bước đề cử. Đây là giới hạn cho thao tác cụ thể trên đúng tên lớp. Không suy rộng cho các thuật toán chọn từ khác. Tăng độ dài danh sách sẽ cho qua cả tên gây nhiễu. Dừng hướng này thay vì chọn K theo hai split.

## Kiểm chứng

Chạy trên A100 qua training-free.ipynb. Dùng các cache và thứ tự [giao thức trước](PATCH_CEILING_PROTOCOL.md), chạy `python -u ../patchstudy/fp_admission.py` từ thư mục đầu ra với ab_src trong PYTHONPATH. Giữ bản trùng. Đối chiếu cả 9 hàng với KD-SBIR trên đủ 14.179 × 17.100 và 12.694 × 12.552 cặp, dùng thứ tự phá hòa seed 42, sai số AP và P nhỏ hơn 0,000022 điểm. AP@200 chia cho số ảnh đúng trong top 200 nếu có, nếu không trả 0. Trắng nghĩa là không có ảnh đúng trong top 200. Thử từng cặp từ pixel, thêm, bỏ, lặp, đảo các photo và sketch khác, kể cả ảnh đứng đầu và 20 cặp thật sự được nâng trên mỗi tập. Sai số tuyệt đối tối đa 4,49×10⁻⁷. Các CI lấy 10.000 lần bootstrap ghép cụm lớp, seed 42. Cả hai split đều đã dùng để phát triển. Không mở TU-Berlin.
