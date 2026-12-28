# P477 · Thay đổi màu trong ngữ cảnh văn bản

**Loại.** Không sửa RGB. Khi dùng hiệu logit giữa monochrome và colorful, tên sau hạng 512 thắng 81,24% / 80,44% cặp với từ ở 32 vị trí gần nhất. Cùng từ chỉ sai đối tượng, ghép trong hệ số 1,05 theo hạng DD, thắng 81,63% / 79,79%. Chênh −0,39 [−2,83, 1,90] / +0,65 [−0,90, 2,74] điểm phần trăm, bootstrap lớp đích 10.000 lần seed 42. Dữ liệu toàn tập phát triển, 1.918 / 2.357 truy vấn ghép được. Loại cả pilot không làm đổi kết luận. Chưa đủ căn cứ quy hiệu ứng cho nhận dạng vật thể.

|Mẫu 40 mỗi lớp|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|DD|76,423|74,508|
|monochrome|75,523|73,546|
|Chênh và CI 95%|−0,900 [−1,947, 0,053]|−0,962 [−2,773, 1,362]|
|colorful|73,798|72,191|
|simple|76,673|74,795|
|detailed|75,190|73,933|

Dùng P469 trên Kaggle offline. Chạy resume.py launch rồi check, matched.py, aligned.py launch rồi check, report_exact.py. run.py cũ đòi dữ liệu P462 không dùng. Chấm thử 16 hàng có sai số DD tối đa 0,0047 điểm AP. Chấm chính cùng 23 hàng như P350 tái lập đúng từng AP, không đổi cách tạo vector. [Đối chứng](test.csv) và [mAP mẫu](scores.csv).
