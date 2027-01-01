# Lượng xám mỗi patch chỉ giải thích một phần thay đổi ở nhóm khó Ext-2

[Giao thức 9e641f33](FILL_MEAN_PROTOCOL.md) · [Mã hóa 1da37db7](patchstudy/fill_mean_encode.py) · [Chấm 18ffb156](patchstudy/fill_mean.py) · Mã hóa [1](patchstudy/fill_mean_encode_1.json), [2](patchstudy/fill_mean_encode_2.json) · Xếp hạng [1](patchstudy/fill_mean_1.json), [2](patchstudy/fill_mean_2.json)

Trên 3.101 sketch thuộc 5 lớp khó theo P376 ở Ext-2, san đều lượng tô trong mỗi patch tăng 5,34 [4,08, 6,81] điểm so P376 nhưng kém tô liên tục 6,29 [4,07, 8,99] điểm. Chỉ thay pixel trắng tuyệt đối đạt gần mức tô liên tục. Trên 3.177 sketch khó ở Ext-1, san đều trong từng ô giảm 2,08 [−8,61, 5,68] điểm so P376. **Dừng dùng trung bình theo ô làm đại diện cho vùng tô.**

| Điều kiện | Ext-1 mAP@all / P@100 / trắng / hạng đầu | Ext-2 mAP@200 / P@200 / trắng / hạng đầu |
|---|---|---|
| FP |69,16 / 76,85 / 3,51 / 38,05|64,69 / 61,53 / 2,60 / 21,01|
| P376 |76,44 / 82,22 / 7,03 / 74,09|75,32 / 73,29 / 5,29 / 38,08|
| Trung bình từng ô |75,71 / 81,90 / 6,68 / 70,19|75,88 / 73,91 / 5,57 / 41,47|
| Dịch lưới 16 px hai chiều |73,30 / 78,99 / 8,14 / 92,18|72,75 / 70,79 / 7,07 / 52,40|
| Đổi vị trí rồi lấy trung bình |75,53 / 81,37 / 7,45 / 77,24|74,47 / 72,61 / 5,75 / 42,53|
| Tô liên tục chỉ ở pixel trắng |75,72 / 82,02 / 6,20 / 58,59|76,89 / 74,81 / 5,48 / 39,60|
| Tô liên tục chỉ ở pixel không trắng |76,00 / 81,78 / 7,37 / 75,94|75,20 / 73,23 / 5,25 / 38,90|
| Tô liên tục toàn bộ |74,58 / 80,97 / 6,16 / 59,63|76,52 / 74,44 / 5,45 / 38,90|
| Tráo ngẫu nhiên trong từng ô |72,89 / 78,72 / 8,44 / 78,70|74,47 / 72,43 / 6,20 / 44,80|
| Trải đều trên nền trắng |75,93 / 81,72 / 7,53 / 78,65|75,07 / 73,14 / 5,33 / 39,27|

Trắng là tỷ lệ phần trăm truy vấn có 0 ảnh đúng trong 200 kết quả. Hạng đầu lấy trung bình. Khi đảo vùng, danh sách các pixel trắng theo thứ tự ô được đảo rồi phân về các ô có thể khác số pixel trắng. Dịch lưới làm đổi cả các ô biên và đưa bậc thay đổi cường độ vào giữa patch.

| Trung bình từng ô trừ đối chứng | Ext-1 và CI 95% | Ext-2 và CI 95% |
|---|---:|---:|
| FP |+6,55 [3,34, 9,88]|+11,19 [6,39, 16,20]|
| P376 |−0,74 [−2,68, 1,29]|+0,56 [−1,70, 2,64]|
| Dịch lưới |+2,40 [0,83, 3,94]|+3,13 [1,15, 5,04]|
| Đổi vị trí ô |+0,17 [−1,19, 1,55]|+1,42 [−0,37, 3,09]|
| Tô liên tục |+1,13 [0,05, 2,24]|−0,63 [−2,69, 1,45]|
| Tráo trong ô |+2,82 [1,35, 4,43]|+1,42 [−2,04, 4,83]|
| Trải đều toàn hình |−0,22 [−1,84, 1,72]|+0,81 [−0,88, 2,67]|

Đúng lưới ViT tốt hơn dịch nửa ô, nhưng đổi vị trí vùng mà giữ lưới vẫn thu được mức gần đúng vị trí. Sự khớp lưới có thể giúp tránh tác hại do tạo biên mới. Chưa thể quy cho CLIP nhận đúng miền thuộc vật thể. Trong nhóm FP mạnh nhưng P376 trắng, san đều trong từng ô khôi phục mức mạnh ở 61/217 và 23/161 trường hợp, tô chỉ ở pixel trắng khôi phục 96 và 58. Chiều ngược giữ 32/51 và 79/91 so với 32 và 73.

## Kiểm tra trên đúng các nhóm khó

Lớp được chọn trên một nửa ID nguồn và chấm nửa còn lại, đổi vai. Tên lớp và số lượng được so khớp với [lượt trước](FILL_LOCATION_RESULTS.md). Bảng ghi mAP chính trong nhóm. Nhóm được xác định sau chấm, không chọn cách tô theo lớp.

| Thiết lập | P376 | Theo ô | Trải đều | Tráo trong ô | Chỉ trắng | Chỉ không trắng | Liên tục |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ext-1 khó theo P376 |60,65|58,57|58,29|57,72|61,24|59,38|59,04|
| Ext-1 khó theo FP |61,74|63,14|61,00|61,55|64,60|61,38|63,17|
| Ext-2 khó theo P376 |50,82|56,16|51,48|61,15|61,53|51,22|62,45|
| Ext-2 khó theo FP |51,72|56,52|52,67|61,90|61,33|52,26|62,26|

Khi xác định lớp khó bằng FP, san theo ô kém tô liên tục 5,73 [3,01, 8,54] điểm trên Ext-2. So với chỉ tô ở pixel trắng, chênh của trung bình từng ô là −2,67 [−4,67, −0,40] và −5,37 [−10,09, −2,01] ở nhóm khó theo P376. Giữ các mức xám trong từng ô và tráo vị trí khác với thay các mức đó bằng kỳ vọng. Khoảng chênh riêng giữa tráo và trung bình trên nhóm khó Ext-2 vẫn rộng, CI của trung bình trừ tráo là [−13,09, 2,28].

Trần hậu kiểm nếu biết AP thật và chỉ chọn giữa P376 hoặc bản trung bình lần lượt là 79,16 / 79,74 cho từng truy vấn và 77,89 / 77,45 cho từng lớp. Dùng AP của các nguồn khác cùng lớp ở nửa đối diện cho 77,89 / 77,42. Dùng AP của bản vẽ khác cùng nguồn cho 77,49 / 76,81. Cả bốn dòng chỉ là chẩn đoán sử dụng nhãn.

## Tái lập

A100 qua training-free.ipynb. Dùng đầu vào và log [lượt trước](FILL_LOCATION_RESULTS.md), đặt PYTHONPATH trỏ tới ab_src, chạy `python -Bu ../patchstudy/fill_mean_encode.py > fill_mean_encode.log` rồi `python -Bu ../patchstudy/fill_mean.py > fill_mean.log`. 10 worker, seed 42, giữ mọi ảnh trùng. Tất cả đối chứng từ lượt trước tái hiện đủ các chỉ số trong 0,0001. [KD-SBIR](ab_src/tf_sbir/metrics.py) trên [thứ hạng của bản trung bình](patchstudy/ranking_depth.py) ở hai độ sâu khớp phép tính theo hạng dưới 0,000020 điểm mỗi truy vấn. Đối chứng tính theo hạng. Kiểm tra độc lập khi thêm, bớt, đảo, nhân bản đặc trưng hai phía cho sai lệch dưới 2,4e−15. Đã kiểm riêng việc mã hóa sketch và bảo toàn tổng mức tô, chưa kiểm lại toàn bộ từ pixel cho từng biến thể. CI ghép theo lớp 10.000 lượt có điều kiện theo nhóm đã chọn, chưa hiệu chỉnh đa kiểm định. Hai split đều để phát triển, không dùng TU-Berlin.
