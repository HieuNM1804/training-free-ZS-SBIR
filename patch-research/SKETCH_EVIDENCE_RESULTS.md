# Bản thứ hai có ích phần lớn nhờ tăng trọng số các từ yếu của sketch gốc

[Giao thức e28269d6](SKETCH_EVIDENCE_PROTOCOL.md) · [Mã 468cd406](patchstudy/sketch_evidence.py) · [Ext-1](patchstudy/sketch_evidence_1.json) · [Ext-2](patchstudy/sketch_evidence_2.json)

**Dừng tối ưu trường xám.** Khi lấy trung bình P376 trên bản gốc và bản tô, khoảng 68% mức tăng mAP trên cả hai split đến từ phần tăng ở những từ ngoài 16 vị trí đầu của sketch gốc. Trong cùng phép phân rã, cách tô bằng đĩa cố định cho mức đóng góp gần như vậy. Kết quả này giới hạn cách diễn giải biến đổi đầu vào như một cơ chế riêng. Nó giúp xác định bằng chứng nào cần kiểm tra ở những truy vấn còn trượt.

## Phần tăng so P376

Lấy trung bình sáu thứ tự thêm ba phần thay đổi điểm, kiểm tra tổng chính xác cho từng sketch. Mỗi ô là đóng góp mAP với CI 95% ghép lớp, 10.000 lần seed 42. K là 16 từ theo xác suất trên bản gốc. Danh sách này chỉ phục vụ phân tích, cấu hình đầy đủ xét tất cả 32.875 từ.

| Phần thay đổi khi thêm bản tô | Ext-1 | Ext-2 |
|---|---|---|
|Tăng ở ngoài K|+0,96 [0,31, 1,76]|+1,89 [0,76, 3,16]|
|Tăng trong K|+0,17 [0,05, 0,34]|+0,10 [−0,02, 0,24]|
|Giảm ở mọi vị trí|+0,28 [−0,09, 0,72]|+0,78 [0,20, 1,51]|
|Tổng so P376|+1,42 [0,37, 2,76]|+2,78 [1,17, 4,51]|

Phần tăng ở ngoài K chiếm 84,48% / 83,37% tổng xác suất tăng và 67,91% / 68,19% mức tăng mAP. Các xác suất trên những từ này đều dương trước khi tô. Tỷ lệ 68% không có nghĩa 68% sketch được sửa hay từ yếu có ích hơn trên mỗi đơn vị xác suất. Trên Ext-1, tỷ số đóng góp chia khối lượng tương tự cho hai nhóm tăng. Tổng đóng góp cho tỷ lệ trắng của phần tăng ngoài K là −0,74 [−1,23, −0,32] / −0,18 [−0,54, 0,19] điểm phần trăm.

| Đóng góp của phần tăng ngoài K theo bản biến đổi, mAP | Ext-1 | Ext-2 |
|---|---|---|
|Tô theo độ bao quanh|+0,96 [0,31, 1,76]|+1,89 [0,76, 3,16]|
|Đĩa 4 pixel|+0,90 [0,31, 1,64]|+1,77 [0,77, 2,85]|
|Lật ngang|+0,68 [0,52, 0,89]|+0,79 [0,45, 1,16]|

So với đĩa cố định, chênh đóng góp +0,06 [−0,04, 0,18] / +0,12 [−0,16, 0,44]. So với lật ngang, +0,28 [−0,35, 1,07] / +1,10 [0,05, 2,31]. Không đạt tiêu chí phân biệt với lật trên cả hai split. Các trường hợp hạ trọng số có thể bao gồm cả từ đúng lẫn từ sai. Không kết luận mô hình đã biết từ nào gây nhầm.

## Giữ nguyên tổng lượng tăng, thay từ nhận

| Thành phần bật từ mốc P376 | Ext-1 mAP@all / P@100 / trắng % / hạng đầu TB | Ext-2 mAP@200 / P@200 / trắng % / hạng đầu TB |
|---|---|---|
|FP cosine|69,16 / 76,85 / 3,51 / 38,05|64,69 / 61,53 / 2,60 / 21,01|
|P376|76,44 / 82,22 / 7,03 / 74,09|75,32 / 73,29 / 5,29 / 38,08|
|Đầy đủ hai bản|77,86 / 84,11 / 5,92 / 59,32|78,10 / 76,07 / 4,88 / 34,87|
|Chỉ tăng ngoài K|77,58 / 83,84 / 6,17 / 62,88|77,51 / 75,47 / 4,99 / 35,30|
|Chỉ tăng trong K|76,69 / 82,32 / 6,92 / 73,34|75,57 / 73,56 / 5,29 / 37,73|
|Chỉ hạ|76,90 / 82,82 / 6,59 / 67,30|76,40 / 74,32 / 4,96 / 35,61|
|Bỏ hạ|77,74 / 83,87 / 6,10 / 62,54|77,59 / 75,61 / 4,99 / 35,11|
|Bỏ tăng trong K|77,76 / 84,16 / 5,95 / 59,46|78,12 / 76,01 / 4,87 / 35,02|
|Bỏ tăng ngoài K|77,06 / 82,80 / 6,54 / 66,81|76,48 / 74,46 / 4,93 / 35,41|
|Gán phần tăng ngoài K theo thứ tự cũ|76,88 / 82,79 / 6,69 / 68,45|76,16 / 74,09 / 5,00 / 36,15|
|Tráo phần tăng ngoài K|76,74 / 82,54 / 6,57 / 66,39|76,12 / 74,10 / 5,10 / 36,39|
|Hai bản dùng đĩa cố định|77,74 / 83,95 / 5,95 / 61,63|77,94 / 75,95 / 4,80 / 35,04|
|Hai bản dùng lật ngang|77,37 / 83,32 / 6,74 / 69,96|76,25 / 74,28 / 4,84 / 36,11|

Bỏ riêng phần tăng ngoài K ở điểm cuối mất 0,80 [0,16, 1,58] / 1,62 [0,54, 2,82]. Giữ phổ tăng ngoài K nhưng ưu tiên thứ tự cũ mất 0,98 [0,28, 1,86] / 1,93 [0,76, 3,26]. Tráo phần tăng mất 1,12 [0,47, 1,93] / 1,98 [0,85, 3,25]. Có bằng chứng danh tính từ nhận quan trọng ngoài khối lượng xác suất. Cả ba phép này đều có thể đổi phân bố cuối. Đây là đo sự phụ thuộc của phép chấm vào thành phần, không chứng minh đã nhận ra đúng đối tượng.

Với nhóm FP mạnh và P376 trắng, đủ hai bản khôi phục mức mạnh ở 54/217 và 26/161, bỏ tăng ngoài K còn 16 và 2. Chiều ngược, hai bản giữ 42/51 và 82/91, bỏ tăng ngoài K còn 45 và 88. Mức cải thiện mAP so FP của hai bản +8,70 / +13,41 gồm sẵn lợi thế +7,28 / +10,63 của P376. Tỷ lệ trắng và hạng ảnh đúng đầu vẫn kém FP.

## Giới hạn và quyết định

Hiệu ứng theo lớp không đồng đều. Ví dụ, toàn bộ hai bản so P376 tăng 14,49 ở ray và giảm 3,04 ở harp trên Ext-1. Ext-2 tăng 10,94 ở mouse và giảm 3,18 ở cow. Đây là ví dụ hậu kiểm, không có tên lớp nào tham gia chọn công thức. Hai split đều dùng để phát triển, chưa đánh giá chuyển giao. Những đối chứng này chưa đủ mới để đề xuất trung bình hai bản như một đóng góp chính. [P749–754](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/research/image-text/image-text/P749/README.md) từng thấy thứ tự từ quan trọng giữa hai hình vẽ khác nhau. Ở đây tất cả bản đều sinh ra từ chính sketch đang chấm.

Dừng các biến thể tô. Câu hỏi còn lại là với một sketch cho từ sai nổi bật, có thể nhận ra từ thay thế nào được chính nét vẽ hỗ trợ, đủ tin cậy để tránh mất nhóm P376 đang đúng. Phải kiểm tra cùng lượng tăng, cùng dải hạng từ và so với cả hai bản đơn giản trước khi đầu tư.

## Kiểm chứng

Chạy sketch_evidence.py sau [open_eval.py](patchstudy/open_eval.py) trên training-free.ipynb. Một A100, 4 luồng đọc SHA, 8 worker đối chiếu KD-SBIR. Lặp lại FP, P376 và ba cấu hình đủ hai bản, chênh dưới 0,0001 mAP. Sai lệch KD-SBIR từng truy vấn dưới 0,000021 điểm trên 8 cấu hình. Phép kiểm từ vector đo sai lệch của tổng 10 điểm khi thay batch cả hai phía dưới 1,3 × 10⁻¹⁴. Tổng có thể che sai số riêng lẻ. Đã kiểm tra riêng cấu hình đầy đủ từ pixel ở [lượt trước](OPEN_DISTANCE_RESULTS.md). Ảnh trùng giữ nguyên, phá hòa sau hoán vị seed 42. Không hiệu chỉnh nhiều phép thử.
