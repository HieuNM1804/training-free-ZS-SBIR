# P137 · Xung đột mới xuất hiện thế nào khi đọc patch?

**Tăng mAP đồng thời tăng phần lỗi đòi hỏi hai chiều trái nhau.** Dùng cận C của P136 trên cùng 614.400 cặp photo, CLIP → FP tăng C thêm 1,805 [0,821, 3,088] điểm khối lượng lỗi. Phân rã cho thấy tương tác giữa lỗi cũ và mới. P138 kiểm tra phần đặc hiệu cho từng cặp. C không đo số điểm mAP có thể lấy lại.

|Can thiệp|C đầu|Bỏ lỗi đã sửa|Đổi trọng số|Thêm lỗi mới|C cuối|
|---|---:|---:|---:|---:|---:|
|CLIP → NP|1,748|−1,209|+0,172|+2,423|3,133|
|CLIP → FP|1,748|−1,212|+0,179|+2,838|3,553|
|NP → Qfix|3,133|−0,624|−0,056|+1,003|3,457|
|NP → Pfix|3,133|−0,934|+0,012|+1,079|3,290|
|NP → FP|3,133|−1,049|−0,046|+1,515|3,553|

FP có 0,715 do các lỗi giữ lại, 0,362 khi chỉ xét lỗi mới, còn 2,475 [1,377, 3,751] từ tính không cộng được của min khi xét chung. C của Qfix cao hơn Pfix 0,167 [0,018, 0,299]. CLIP → NP thay cả đường đọc nên chưa tách riêng CLS. Cả ba tiêu chí giữ dấu ở hai nửa và thứ tự KD. Seed 42, bootstrap hai đầu 10.000 lượt. Xem decision.json và check.py.
