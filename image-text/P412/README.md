# P412 · Tách key và value của danh từ trong text encoder

Pilot P350, 40 sketch/lớp, 1.000 / 840 sketch, toàn gallery 17.100 / 12.552 ảnh. Giữ CLIP, DD phía ảnh, dot, β=90 và 32.875 từ. Chỉ thay tín hiệu từ vị trí 5 đọc bởi hai vị trí 6 và 7 trong từng block của text encoder dùng cho sketch. Mỗi thử nghiệm chấm riêng. CI ghép cặp theo lớp 95%, seed 42, 10.000 lượt.

|Can thiệp|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|DD|76,423|74,508|
|Thay key bằng trung bình từ điển|72,955|72,955|
|Thay value bằng trung bình|8,274|12,287|
|Tráo key|74,480|72,262|
|Tráo value|6,203|6,843|

Thay key đưa 37 / 54 tên vào 32, mất 11 / 10 tên, cứu 3 / 2 tên ngoài 512. AP giảm −3,468 [−5,789, −1,410] / −1,553 [−6,605, 1,953]. Loại. Gỡ cả key và value khiến EOT lệch tối đa 1,27e−7 mỗi tọa độ so với từ đầu. Không diễn giải hạng trong điều kiện đó. Replay text sai số tối đa 9,54e−7, AP từng sketch lệch tối đa 0,00496 điểm. Đối chứng DD gốc khớp từng AP của P350.

Hậu kiểm sau khi đã quan sát điểm, nhóm vào 32 đóng góp +0,278 / +0,533 mAP. Trên Ext-1, nhóm vẫn giữ tên trong 32 mất 2,606 [−4,025, −1,293] điểm tính trên toàn mẫu. Trên Ext-2, 120 sketch thuộc ba lớp thiếu tên mất 1,931 [−6,103, 0,265] điểm toàn mẫu. Chưa thể quy lỗi cho từ vựng hay cho hành vi của từng head. Không dùng tên thật khi trích xuất.

Chạy launch.py, fetch.py, report.py, groups.py từ môi trường P308, P350, P351. Xem scores.csv, vs.csv, groups.csv.
