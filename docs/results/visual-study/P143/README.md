# P143 · Độ dài patch và lỗi đảo hạng tại attention 11

**Loại theo cận trên.** Khôi phục tỉ lệ độ dài trước MLP 10 không vượt được FP. Khi bridge mất kết nối, hai GPU đã ghi tệp nhưng chỉ thu được 140 phần, mỗi phần 100 sketch. Cho AP bằng 1 ở cả 179 dòng thiếu thì toàn tập cũng chỉ đạt tối đa 69,0824 so với FP 69,1590 và Psham 70,3526. Chưa có ước lượng đủ 14.179 dòng cho P143. Không chuyển tập. Tiếp theo P144 kiểm tra hai vai trò của ngữ cảnh bên trong MLP 10.

## Bằng chứng trên 14.000 sketch

Ext‑1 đã khảo sát. Mỗi sketch so với đủ 17.100 photo, giữ trùng. P143 chỉ thay độ dài trên cạnh đi vào phép cộng, giữ cố định thông điệp của attention. [Công thức](plan.md) · [Tiền lệ](sources.md) · [Khóa chạy](manifest-locked.json).

- So FP, số cặp sửa trừ hỏng là +63.868.669. Theo hạng ảnh đúng ở FP, các khoảng 1–200, 201–1.000, sau 1.000 đóng góp −1.445.364, −38.598.959, +103.912.992 cặp. Hai khoảng đầu có CI95 hoàn toàn âm. Khoảng sau cùng chứa 0. Số cặp không tính mức giá của từng vị trí đối với AP.
- 620 trong 4.910 sketch có số cặp đúng tăng lại giảm AP. Xác suất ảnh nguồn thắng một ảnh khác cùng lớp giảm 0,633 điểm [−1,099 đến −0,180] so FP. Hai thước đo này chỉ dùng sau chấm. [Phân rã](partial_bands.json) tách riêng số cặp theo hạng FP và đóng góp AP theo hạng CLIP, không cộng chéo hai hệ hạng.
- Tỉ lệ sửa có trọng số trong E đạt 12,46% so khớp góc 14,83%. Chênh −2,37 điểm [−3,28 đến −1,60]. 179 dòng thiếu có thể đổi dấu chênh lệch này. Cận so sánh toàn tập nằm trong [−10,32 đến +5,97] theo phép lấy mẫu đã định nếu lặp lại FP.

| Cấu hình trên 14.000 sketch | mAP@all | @200 | Both trừ hàng [CI95] | Sửa / hỏng | Vào / ra 200 |
|---|---:|---:|---:|---:|---:|
|CLIP|30.104|42.208|+38.584 [+33.921, +43.490]|26388520941 / 3124835421|1388684 / 430205|
|FP|68.978|77.261|-0.291 [-0.650, +0.132]|782222036 / 718353367|177827 / 171641|
|Qproj|70.008|78.177|-1.321 [-1.999, -0.689]|901500780 / 1148579226|204151 / 225735|
|P01|70.130|78.525|-1.443 [-2.213, -0.653]|1336752865 / 1589798136|319357 / 350055|
|Psham|70.149|78.338|-1.462 [-2.294, -0.586]|1478489697 / 1910035202|404708 / 429119|
|Shuffle|69.053|77.451|-0.366 [-0.666, -0.023]|793047236 / 788915041|195310 / 194170|
|Both|68.687|77.627|·|·|·|
|Sketch|68.969|77.390|-0.282 [-0.488, -0.071]|455506089 / 486868726|150399 / 147579|
|Photo|68.816|77.614|-0.129 [-0.487, +0.287]|607378415 / 526602049|81344 / 81673|
|Flat|68.177|77.294|+0.510 [+0.128, +0.853]|649041814 / 479773347|163814 / 152417|
|NP|63.603|75.088|+5.084 [+2.686, +7.675]|3784578094 / 1791021484|484624 / 388438|
|B10|66.667|78.201|+2.020 [-0.329, +4.357]|3466563439 / 3343504985|606930 / 600274|
|A11|61.774|74.895|+6.913 [+4.323, +9.578]|5022881774 / 2900602053|614938 / 499141|
|Matched|69.001|77.470|-0.314 [-0.610, +0.016]|868089286 / 849442791|206191 / 205189|
|Unscaled|59.481|72.260|+9.206 [+7.163, +11.210]|7007498743 / 2111785892|647831 / 466484|
|Direct|68.786|77.640|-0.099 [-0.309, +0.094]|295103688 / 285760825|74655 / 75655|
|Indirect|68.964|77.273|-0.277 [-0.624, +0.094]|639392522 / 615451316|132044 / 126084|
|NPnew|63.780|75.774|+4.907 [+2.612, +7.371]|3388750783 / 1690308816|457024 / 376123|
|CLSnew|32.030|45.764|+36.657 [+31.995, +41.567]|25069230550 / 3091262159|1331028 / 455445|

## Đối chiếu trên đủ 14.179 sketch

P113b lưu toàn bộ giao sai của CLIP, FP, Qproj và QM theo từng mẫu dấu. Trong 15,194 điểm mất AP ở giao này, 1,721 điểm ứng với B10 chưa sai rồi A11 sai, 13,473 điểm còn lại lớn gấp 7,83 [6,17 đến 9,96]. Có 6,997 điểm đã sai liên tục tại B9, B10 và A11. Đây là phép dò dùng cùng FP. Thay đổi giao sai so với P143 nên chỉ kiểm tra xu hướng, không dùng thay 179 dòng bị thiếu. [Dữ liệu](triage.json).

## Tái lập

Dùng partial.py, bands.py và triage.py trong workspace với kết quả riêng P115, P113b và 140 phần P143 đã kiểm tra. Bootstrap lại 25 lớp 10.000 lượt seed 42. Thời gian trung vị gói 19 cấu hình 28,55 ms mỗi sketch trên hai T4, một truy vấn mỗi lượt. Kiểm tra số học đạt nhưng có lệch thứ tự đồng điểm trong probe đảo gallery. Chưa xác nhận tệp cuối, chi phí lập chỉ mục hoặc bộ nhớ đỉnh. Giữ nguyên mọi ảnh. [Điểm và cận](partial14000.json).
