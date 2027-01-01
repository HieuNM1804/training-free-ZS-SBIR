# Khả năng giữ tên khi đổi câu cải thiện chủ yếu phần sau của bảng xếp hạng

[Giao thức beb92231](TEMPLATE_RETENTION_PROTOCOL.md) · [Biên văn bản d45a8449](patchstudy/template_retention_bank.py) · [Kiểm định efe513d4](patchstudy/template_retention.py) · [Chữ](patchstudy/template_retention_bank_text.json) · [Ext-1](patchstudy/template_retention_1.json) · [Ext-2](patchstudy/template_retention_2.json)

**Dừng đề xuất dùng biên hai chiều để sửa lỗi đầu bảng.** Trên 32.875 token cố định, chuyển từ “drawing” sang tìm trong các câu “photo” làm 5.777 token không còn thắng nghiêm ngặt ở chính ID của mình. Chiều ngược lại có 1.750 token. Hợp hai tập gồm 6.331 token. Trung vị tỷ lệ biên giữ được ở chiều yếu hơn là 0,274. Tất cả con số này được tính bằng chữ trước khi đọc ảnh. Chúng không cho biết trực tiếp sketch nào CLIP sẽ nhận nhầm.

## Dự đoán ở những ảnh gần bằng điểm P376

Lấy 8 biên đầu theo [quy trình đã chốt](TEMPLATE_RETENTION_PROTOCOL.md), sau lọc có 66.254 / 51.716 cặp. Tỷ lệ chọn đúng theo phần trăm được cân bằng thứ tự hai ảnh. Tính lại trên từng sketch, biên hai chiều cho 57,40% / 50,32%. Xét biên sát hạng 200, kết quả 56,91% / 53,00%. Khoảng 95% ghép theo lớp của thước đo chính đều chứa 50%.

| Từ đứng đầu của tích có giá trị cao hơn | Ext-1 | Ext-2 |
|---|---:|---:|
| Tỷ lệ biên giữ được hai chiều |57,20 [49,13, 65,15]|50,38 [40,75, 59,04]|
| Photo sang drawing |44,97|50,05|
| Drawing sang photo |55,73|50,44|
| Biên tuyệt đối nhỏ hơn trong hai chiều |54,83|52,56|
| Cosine hai câu |48,85|45,50|
| Biên nội miền nhỏ hơn |48,18|52,87|
| Cùng ID thắng ở hai chiều |50,03|50,19|
| Hoán vị trọng số theo ID |49,91|54,29|
| Thuộc C, 1.363 ID chung với THINGS |58,29|52,13|

## Xếp hạng theo từng cặp độc lập

Thử nghiệm chính giữ q của sketch và thay p của mỗi photo bằng pᵢwᵢ / ∑ⱼpⱼwⱼ. Hai phân bố gốc là P376 “drawing” với β = 90. Trắng là phần trăm truy vấn có 0 ảnh cùng lớp trong 200 kết quả. Hạng đầu lấy trung bình trên mọi truy vấn.

| Cách tính | Ext-1 mAP@all / P@100 / trắng / hạng đầu | Ext-2 mAP@200 / P@200 / trắng / hạng đầu |
|---|---|---|
| FP |69,16 / 76,85 / 3,51 / 38,05|64,69 / 61,53 / 2,60 / 21,01|
| P376 |76,44 / 82,22 / 7,03 / 74,09|75,32 / 73,29 / 5,29 / 38,08|
| Biên hai chiều |77,705 / 82,17 / 7,24 / 73,15|75,263 / 73,69 / 5,51 / 40,41|
| Chỉ đổi tử |76,78 / 82,76 / 7,14 / 78,53|75,28 / 73,32 / 5,69 / 40,98|
| Chỉ đổi mẫu |76,47 / 80,91 / 7,25 / 62,78|74,52 / 72,89 / 5,22 / 37,12|
| Cùng ID thắng cả hai chiều |76,80 / 82,24 / 6,95 / 72,45|75,41 / 73,50 / 5,23 / 38,00|
| Biên nội miền |76,70 / 82,24 / 6,87 / 71,98|75,20 / 73,24 / 5,30 / 37,92|
| Cosine hai câu |76,43 / 82,22 / 7,03 / 74,15|75,33 / 73,29 / 5,27 / 38,09|
| Hoán vị trọng số |75,34 / 80,96 / 6,72 / 70,74|74,95 / 73,04 / 5,22 / 37,14|
| Đổi sang câu photo khi đọc photo |75,92 / 81,72 / 6,91 / 71,79|74,70 / 72,89 / 5,14 / 37,31|
| Chỉ C |78,02 / 79,99 / 7,82 / 79,70|71,24 / 69,93 / 6,23 / 49,49|

| Chênh lệch | Ext-1 và CI 95% | Ext-2 và CI 95% |
|---|---:|---:|
| mAP chuẩn so FP | +8,55 [5,98, 11,17] | +10,57 [6,69, 14,75] |
| mAP@all so P376 | +1,26 [0,76, 1,80] | +1,36 [0,61, 2,09] |
| mAP@200 so P376 | +0,01 [−0,29, 0,30] | −0,06 [−0,64, 0,50] |
| Precision tại hạng 100 ảnh đúng đầu so P376 | −0,22 [−0,52, 0,06] | −0,18 [−0,75, 0,38] |
| Precision tại hạng ảnh đúng còn lại so P376 | +1,52 [0,96, 2,13] | +1,68 [0,86, 2,47] |

Ở độ sâu chuẩn, thắng P376 trên 21/25 và 9/21 lớp. Chỉ 2/217 và 1/161 sketch nhóm FP mạnh nhưng P376 trắng quay lại mức mạnh. Chiều đối diện giữ 45/51 và 85/91. Có tín hiệu ở ảnh đúng thứ 101 trở đi nhưng thiếu bằng chứng về lợi ích ở đầu bảng. Phần lớn chênh lệch so FP đã có ở P376.

## Tái lập và giới hạn

Colab A100 qua training-free.ipynb, dùng các [đặc trưng đã kiểm tra](DIRECT_GAP_RESULTS.md) và [ID THINGS](patchstudy/things_ids.py). Trong thư mục đệm, PYTHONPATH trỏ tới ab_src, chạy `python -Bu ../patchstudy/template_retention_bank.py > template_retention_bank.log`, sau đó `python -Bu ../patchstudy/template_retention.py > template_retention.log`. Sai lệch embedding “drawing” tính lại dưới 2,4e−7, sai lệch công thức biên dưới 7e−15. Ở đầu vào Q,B, chấm lại một cặp sau khi thêm, bớt, đảo và nhân bản các ảnh hai phía cho sai lệch dưới 2,1e−15. Chưa kiểm tra lại từ pixel.

Toàn bộ 14.179 / 12.694 truy vấn và 17.100 / 12.552 photo, kể cả ảnh trùng. Chạy [KD-SBIR](ab_src/tf_sbir/metrics.py) 10 worker trên thứ hạng của đề xuất bằng [mã hóa hạng đơn điệu](patchstudy/ranking_depth.py), ở cả hai độ sâu, sai khác với cách tính theo hạng dưới 0,000020 điểm phần trăm mỗi truy vấn. Đối chứng dùng cùng thứ tự phá hòa, tính trực tiếp theo hạng. Seed 42 cho phá hòa, hoán vị ID và 10.000 lần bootstrap theo lớp. Đây là hai tập phát triển đã dùng nhiều lần, không hiệu chỉnh đa kiểm định. Không dùng TU-Berlin.
