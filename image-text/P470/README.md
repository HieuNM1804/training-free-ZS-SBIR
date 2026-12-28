# P470 · Phần cải thiện riêng khi tách token

Chẩn đoán bằng nhãn. Chọn AP tốt nhất cho từng truy vấn trên cùng gallery nên có thiên lệch lựa chọn. Không dùng làm phương pháp. A gồm bốn cách đọc P376. B gồm DD và tách token có giữ trung bình P468. C gồm DD và 22 phép ngắt P350. AB, AC, ABC là hợp các lựa chọn đã chấm độc lập. Không trộn điểm. Ngưỡng dưới đây chỉ áp dụng cho các đầu ra đã đo.

|Trần lựa chọn|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|A toàn tập, đối chiếu P406|79,259|80,355|
|B mẫu 40 mỗi lớp|79,354|79,001|
|AB mẫu|81,192|82,789|
|AC mẫu|88,465|93,266|
|ABC mẫu|88,700|93,533|
|ABC mẫu, chỉ cho đổi khi từ trượt thành trúng 32 và tăng AP|81,578|79,541|
|ABC mẫu, chỉ cho đổi khi giữ trạng thái trúng hoặc trượt 32|86,716|92,541|

Thêm B khi đã có AC cho +0,235 [0,081, 0,420] / +0,267 [0,056, 0,601] theo bootstrap ghép lớp. Chỉ 2 / 4 ca mới sau 512 được cứu. Điểm ước lượng dưới 0,5 ở cả hai, cận trên của Ext-2 vẫn vượt 0,5. Dừng mở rộng B. Việc chọn bằng nhãn không cho biết cách ngắt nào tốt khi chỉ có sketch. Trạng thái trúng 32 giữ nguyên vẫn cho phép xác suất từng từ thay đổi. Không kết luận tên đúng vô ích.

Chạy `python -B oracle.py` từ thư mục này. Các chỉ số 40 mỗi lớp dùng DD của P350, sai khác trung bình tuyệt đối với DD P376 dưới 0,00015. [Chi tiết](oracle.csv) và [phần riêng](extra.csv).
