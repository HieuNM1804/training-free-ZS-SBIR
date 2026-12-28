# Lỗi xếp hạng trên 1.000 truy vấn, 40 mỗi lớp unseen, Sketchy Ext-1

CLIP trực tiếp không có ảnh đúng trong 200 vị trí đầu ở 45/1.000 truy vấn. Trong 40 truy vấn butterfly có 16 ca như vậy. Ở chiều ngược lại có 7 truy vấn P@100 từ 90% nhưng AP dưới 50%. Ví dụ windmill n04587404_17891-7.png, 100/100 đúng, 131/200 đúng, AP 42,86%. Hai lỗi cần đo riêng.

z short:short cải thiện mAP 29,99 → 77,15. Có 20/45 ca không có ảnh đúng trong top 200 được cứu nhưng 57/955 ca khác mới rơi về 0 (trung vị trước đó 9 ảnh đúng). 36 ca vẫn 0 ở cả 16 prompt z. Với scissors n04148054_14287-1.png, CLIP 78/200 AP 22,07%, z 0/200 AP 9,26%; cả 16 đều 0/200. Riêng short:plain so với short:short trên z: 13 ca mới về 0 (trước đó 1 tới 5 ảnh đúng), 2 được cứu. Đọc các chuyển dịch này bên cạnh mAP, không dùng nhãn để quyết định nhánh.

Giả thuyết: một liên tưởng từ mạnh có thể che mất tín hiệu hình ảnh; chưa quy nguyên nhân cho CLIP. Cần đo nhãn sai nào chiếm ưu thế và thứ hạng khi bỏ liên tưởng mạnh nhất, so với bỏ từ cùng độ nổi bật. Dùng lại rank_errors.py và zero_transfer.py trên kết quả full để kiểm tra tần suất.
