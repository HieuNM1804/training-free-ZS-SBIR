# P306 · Chọn từ giỏi truy hồi một lớp bất kỳ không đủ

Xét một từ duy nhất trong 32 từ DD. Đo AP của mỗi từ đối với từng lớp trên nửa photo A và chọn từ có AP cao nhất qua tất cả các lớp, giấu lớp thật của sketch. Chấm bằng AP trên nửa B cho đúng lớp của sketch. Đổi vai và lấy trung bình theo truy vấn. Có dùng nhãn ảnh trong phân tích này. Không hợp lệ cho suy luận. Xem plan.md, specificity.csv và classes.csv.

| Nhóm | DD | Từ đầu | Chọn theo lớp mạnh nhất bất kỳ | Biết lớp đúng | Phần tăng thu lại so với từ đầu |
|---|---:|---:|---:|---:|---:|
| Ext‑1 toàn bộ |76,28|63,59|75,32|86,22|51,8%|
| Ext‑2 toàn bộ |73,97|58,64|64,30|87,96|19,3%|
| Ext‑1 hạng >512 |17,10|11,82|15,92|42,70|13,3%|
| Ext‑2 hạng >512 |26,37|18,97|19,37|59,98|1,0%|

Chênh với ngưỡng thu hồi một nửa trên toàn tập là +0,42 [−2,30, 2,67] và −9,00 [−14,08, −4,18]. Trên nhóm khó là −11,33 [−13,65, −8,83] và −20,10 [−22,98, −17,86]. Trong nhóm này, lớp AP mạnh nhất của từ được chọn chỉ khớp sketch ở 11,98% và 13,59% lượt. Nếu lớp mạnh nhất đúng thì chọn theo lớp ấy đương nhiên tối ưu trên A, nên phần regret bằng 0 ở nhóm đó là hệ quả đại số. Không quy kết cho encoder từ số liệu này. AP@200 phụ thuộc số ảnh trong lớp. Phép tiếp theo kiểm tra phân bố đồng thuận của cả 32 từ trên từng sketch. Tái tạo bằng python report.py ở P306 với tệp P289, P301, P302 và metadata P288 từ cây kết quả.
