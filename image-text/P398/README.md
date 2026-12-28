# P398 · Từ được kéo lên có đặc hiệu cho sketch?

Chỉ chẩn đoán hậu kiểm P397. 40 sketch/lớp, ghép các sketch khác lớp khi **cùng từ đang xét** có hạng DD cùng khoảng lũy thừa hai. Mọi ca dương ngoài 512 đều có đối chứng. Giữ tập đối chứng cố định khi bootstrap 10.000 lần theo lớp đích, seed 42. Không đổi photo, không dùng ghép mẫu khi suy luận.

|Chỉ giữ đường qua dấu chấm|Ext-1|Ext-2|
|---|---:|---:|
|Tên đúng ngoài 512 vào 32|14/132|11/160|
|Số kỳ vọng trên sketch khác lớp|7,39|8,05|
|Chênh tỷ lệ, điểm phần trăm|+5,01 [0,35, 10,71]|+1,84 [−0,80, 4,73]|
|Một lớp đóng góp nhiều nhất|9/14|4/11|
|AUC theo hạng, DD → đường gián tiếp|0,9829 → 0,9736|0,9738 → 0,9700|
|Đóng góp của nhóm cứu được vào thay đổi AP trên mẫu|+0,282|+0,508|
|Đóng góp của nhóm thiếu tên trong từ điển|−1,858|−2,439|

CI Ext-2 chạm 0, chưa có bằng chứng chung về đặc hiệu. Kết quả không gán từng trường hợp cho thiên lệch. Các nhóm được nhận diện sau can thiệp, không dùng để chọn nhánh. Khoảng hạng còn rộng và bộ đối chứng dùng chung. Tái lập bằng launch.py, fetch.py, report.py sau P397. Top 32 đã kiểm tra trùng từng sketch.
