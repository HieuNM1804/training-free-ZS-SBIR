# Tên được lặp lại giúp rất ít khi giữ nguyên khối lượng xác suất

[Thiết kế 5d8fcbe3](CHALLENGER_PROTOCOL.md) · [Tích phân 17e12dc3](patchstudy/challenger_encode.py) · [Đánh giá b023e3ae](patchstudy/challenger.py) · Mã hóa [1](patchstudy/challenger_encode_1.json), [2](patchstudy/challenger_encode_2.json) · Xếp hạng [1](patchstudy/challenger_1.json), [2](patchstudy/challenger_2.json)

Dừng hướng này. Với mỗi photo, cho một tên trong C thắng ngay hoặc một tên ngoài C thắng ở lần xuất hiện thứ hai. C gồm 1.363 tên chung giữa THINGS và từ vựng P376. Tính xác suất giải tích rồi tích phân số, không thực hiện lấy mẫu. Trung vị số lượt kỳ vọng là 7,54 và 8,62. Trung vị xác suất phần ngoài C là 30,89% và 37,86%.

| Cách đọc photo | Ext-1 mAP@all | P@100 | Trắng % | Hạng đầu TB | Ext-2 mAP@200 | P@200 | Trắng % | Hạng đầu TB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP cả hai phía |69,16|76,85|3,51|38,05|64,69|61,53|2,60|21,01|
| P376 |76,44|82,22|7,03|74,09|75,32|73,29|5,29|38,08|
| Lặp lần hai ngoài C |78,93|81,30|7,00|68,35|74,53|73,28|5,22|36,09|
| Giữ khối lượng hai tập, chia theo p |78,95|81,42|7,50|73,49|73,97|72,81|5,84|42,44|
| Giữ khối lượng, ngoài C chia theo p² |78,86|81,26|6,90|67,07|74,47|73,15|5,08|35,29|
| Khởi động lại theo khối tối đa hai lượt |79,51|81,24|7,34|72,76|74,04|72,74|5,63|41,97|
| Chỉ C |78,02|79,99|7,82|79,70|71,24|69,93|6,23|49,49|
| Đề xuất một tên |79,46|81,05|7,40|74,61|73,66|72,47|5,83|44,21|
| Mọi tên phải lặp |76,40|81,12|6,24|59,91|74,41|72,96|4,71|32,59|
| Đảo vai trò hai tập |73,14|81,34|6,45|69,84|74,65|72,19|4,85|35,65|
| Thay C bằng tập ngẫu nhiên cùng cỡ |76,13|82,04|6,88|63,71|75,36|73,32|4,93|35,37|

Trắng là không có ảnh đúng trong 200 kết quả. Phân vị 50% hạng đầu bằng 1 ở mọi hàng. Giữ đủ ảnh gốc, cùng hoán vị phá hòa seed 42. Dùng [phép tính theo hạng](patchstudy/ranking_depth.py) đã so với KD-SBIR trên hai mốc từ vựng. Đây là sàng lọc, chưa chạy lại evaluator gốc cho từng biến thể.

| Chênh mAP của phép lặp lần hai | Ext-1 và khoảng 95% | Ext-2 và khoảng 95% |
|---|---:|---:|
| So FP | +9,77 [7,13, 12,53] | +9,84 [5,36, 14,50] |
| So P376 | +2,49 [1,38, 3,79] | −0,79 [−2,64, 1,62] |
| So chia theo p | −0,02 [−0,55, 0,74] | +0,56 [−0,33, 1,50] |
| So chia theo p² | +0,072 [0,045, 0,106] | +0,066 [0,001, 0,144] |

Bootstrap ghép theo lớp 10.000 lượt seed 42, hai split phát triển, không hiệu chỉnh nhiều phép thử. So với P376, độ chính xác trung bình tại hạng 100 ảnh đúng đầu tiên giảm 1,45 và 1,50 điểm, các ảnh đúng còn lại tăng 3,18 và 2,46 điểm. Vẫn có sự đánh đổi theo độ sâu. Trong [nhóm A](DIRECT_GAP_RESULTS.md) có nhiều ảnh đúng theo FP nhưng trắng theo P376, chỉ 1/217 và 3/161 truy vấn vượt lại ngưỡng số ảnh đúng. Chiều ngược lại còn 40/51 và 66/91. Đối chứng p² giữ đúng cùng số truy vấn ở cả bốn phép đếm. Đối chứng này dùng khối lượng lấy từ phép tích phân, chỉ cô lập phần chia trong tập.

## Kiểm tra và tái lập

Từ thư mục đệm có đặc trưng [trực tiếp](patchstudy/direct_core.py) và [ID THINGS](patchstudy/things_ids.py), chạy `python -Bu ../patchstudy/challenger_encode.py > challenger_encode.log` rồi `python -Bu ../patchstudy/challenger.py > challenger.log` với PYTHONPATH trỏ vào ab_src. A100, double, 48 điểm Gauss–Legendre. So với liệt kê chuỗi trên ví dụ 6 từ, sai số dưới 5e−14. Tăng gấp đôi số điểm trên mẫu, sai số L1 dưới 1,4e−13. Xác suất chưa dừng cuối miền dưới 1,8e−16. Thêm, bớt, đảo và nhân bản đặc trưng hai phía rồi tính lại từ Q và B làm đổi điểm tối đa 3,7e−15. Chưa kiểm lại từ pixel. Không dùng TU-Berlin.

Kết luận giới hạn ở quy tắc dừng này. Khoảng cách rất nhỏ với p² và kết quả ở Ext-2 không biện minh cho chi phí tích phân. Mức tăng lớn so FP bao gồm lợi thế từ vựng đã có của P376.
