# P144 · Đổi vai cổng và tín hiệu MLP 10

**Loại theo quy tắc đã khóa.** Hỏi liệu attention cung cấp cường độ sai cho những kênh mà chính nó kích hoạt hay không. Ứng viên đạt 60.844 mAP@all. So với Psham, chênh lệch -9.508 [-12.876, -6.200]. Có 2 lớp tăng và 23 lớp giảm. Chưa quy được lỗi cho miền ảnh, vật thể hoặc nền. [Giả thuyết và công thức](plan.md) · [Tiền lệ](sources.md) · [Quyết định](decision.json).

Sketchy Ext‑1 đã khảo sát, 14.179 sketch, 17.100 photo, 25 lớp. Bảng dùng điểm phần trăm. Mỗi dòng so ứng viên Both với cấu hình ghi trên dòng. CI95 bootstrap ghép theo lớp 10.000 lượt, seed 42. CLIP là baseline duy nhất. Các đầu đọc sớm là phép dò bằng FP.

| Cấu hình | mAP@all | @200 | Both trừ dòng [CI95] | Cặp sửa / hỏng | Vào / ra 200 |
|---|---:|---:|---|---:|---:|
|CLIP|30.161|42.341|30.684 [24.634, 36.992]|24753977655 / 5244082564|1328000 / 491208|
|FP|69.159|77.421|-8.315 [-11.603, -5.118]|1975135838 / 5920557394|449969 / 577726|
|Qproj|70.186|78.325|-9.341 [-12.659, -6.245]|1853982401 / 6114095396|440361 / 595882|
|P01|70.326|78.678|-9.482 [-12.911, -6.202]|1961924409 / 6237507864|484152 / 649126|
|Psham|70.353|78.495|-9.508 [-12.876, -6.200]|2073308086 / 6533735807|536212 / 694981|
|Reverse|64.654|75.937|-3.810 [-7.089, -0.722]|4641412319 / 6225718775|641424 / 704813|
|Both|60.844|73.887|·|·|·|
|Sketch|64.835|73.738|-3.991 [-5.479, -2.544]|1866299496 / 3613872398|389606 / 410693|
|Photo|65.145|77.508|-4.301 [-7.176, -1.642]|1974208432 / 3932556535|284124 / 394749|
|Parallel|61.068|74.197|-0.224 [-0.904, 0.480]|1614240070 / 2256895983|225622 / 228284|
|NP|63.739|75.240|-2.895 [-7.154, 1.284]|3902100130 / 5874231774|605203 / 641502|
|A10|43.308|65.329|17.537 [11.866, 23.029]|11946278165 / 6469343203|969064 / 606707|
|B10|66.865|78.336|-6.021 [-10.456, -1.777]|3435484588 / 7327638859|638085 / 765230|
|Matched|60.828|73.982|0.016 [-0.263, 0.310]|1223184412 / 1342200215|149757 / 149550|
|B9|40.772|61.547|20.072 [15.417, 24.629]|12556660421 / 6579578709|1021145 / 558386|
|A11|61.899|75.014|-1.054 [-5.826, 3.790]|4916919253 / 6761006309|677794 / 693738|
|Gate10|57.823|73.478|3.021 [0.196, 6.002]|5323806558 / 5272224787|611767 / 569648|
|Reverse10|63.030|75.090|-2.186 [-6.939, 2.426]|5274217648 / 7417746385|776770 / 803412|
|NPnew|54.868|70.759|5.976 [3.468, 8.526]|4885678777 / 2535098280|464838 / 340308|
|CLSnew|21.758|34.165|39.087 [34.170, 44.067]|30967788227 / 4044910993|1414881 / 300778|


## Phân tích sau chấm

Nhóm E chiếm 2.225 [1.688, 2.864] điểm mất AP của FP. Phần còn lại cùng sai ở CLIP, NP và FP chiếm 15.171 [12.209, 18.239]. Nhóm ngoài giao sai nghiêm ngặt chiếm 13.445 [10.520, 16.581], hòa FP chiếm 0.000036. Ước lượng thành phần từ tối đa 16 đối thủ chia theo đoạn hạng mỗi ảnh đúng. Tổng kiểm tra đạt sai lệch tối đa 1.8e-07 theo thang AP 0–1. Các tỷ lệ nhóm không phải mAP. CI có điều kiện trên mẫu, không chứng minh độc lập ngoài Ext‑1.

Trên E, Both sửa 25.018 [20.628, 29.977]% khối lượng, còn đối chứng khớp góc sửa 24.904 [20.278, 30.023]%. Chênh 0.115 [-0.451, 0.623] điểm phần trăm với chênh biên cosine thô -0.000 [-0.002, 0.001]. Hiệu ứng riêng E so với phần còn lại của giao sai bằng 3.486 [0.461, 7.069] điểm khi lấy Reverse làm mốc.

Trên toàn bảng, so FP, số cặp đổi dấu nghiêm ngặt từ sai sang đúng là 1,975,130,289, từ đúng sang sai là 5,920,546,443. Xác suất ảnh nguồn thắng một ảnh khác cùng lớp thay đổi 0.536 [-0.121, 1.204] điểm. Phần AP của mọi ảnh đúng ngoài ảnh nguồn thay đổi -8.306 [-11.589, -5.113] điểm. Phần AP sau hạng 1000 theo hạng gốc CLIP, so Psham, thay đổi -6.366 [-8.542, -4.212] điểm. Xem [hai ví dụ cực trị và bảng ảnh nguồn](source.json), [thống kê theo lớp](classes.csv) và [cặp đảo](paired.json).

Chênh lệch tỷ lệ sửa với đảo vai ngay sau MLP10 bằng 8.835 [3.257, 14.309] điểm và sau block 11 bằng -0.883 [-5.423, 4.066] điểm.

E gồm bộ ba mà CLIP, FP và NP đều sai nghiêm ngặt, đầu đọc ngay sau attention 10 đúng nhưng sau MLP 10 sai. Do nhóm này được chọn theo kết quả trung gian, phục hồi sớm không chứng minh lợi ích chung. So với FP, phần mất từ ảnh đúng ngoài ảnh nguồn gần bằng toàn bộ mức giảm mAP. P147 kiểm tra thay đổi hướng chung ở attention 11 đồng thời giữ quan hệ hình học giữa patch.

## Tái lập và sai số do hòa

Một sketch RGB, từng photo độc lập, encoder đóng băng, chuẩn hóa L2, cosine, KD‑SBIR. Chỉ evaluator đọc nhãn sau chấm. Trong workspace đủ gói gốc P115, dùng launch.py --start với notebook Kaggle offline, sau đó pull.py --watch, finish.py và source.py. Đối chiếu mã chạy với khóa, hai tệp đầy đủ với 142 phần, truy vấn với P91 và năm mốc với P115. Dữ liệu từng sketch giữ riêng.

- GPU 0 có 25 trường hợp khác thứ hạng gốc khi hoán vị gallery, trong đó 0 khác vị trí top 200. Khởi động và lập chỉ mục 156.8 giây, đỉnh 1,671,552,512 byte, độ trễ trung vị 32.83 ms cho gói phép đo.
- GPU 1 có 25 trường hợp khác thứ hạng gốc khi hoán vị gallery, trong đó 0 khác vị trí top 200. Khởi động và lập chỉ mục 156.7 giây, đỉnh 1,671,552,512 byte, độ trễ trung vị 32.71 ms cho gói phép đo.

Kiểm tra điểm theo ID đạt sai số 0, đầu vào hai sketch bị từ chối. Nếu có đổi hạng do hòa, không công nhận bất biến thứ hạng tuyệt đối. Chi tiết ở [validation.json](validation.json). Không chuyển tập.
