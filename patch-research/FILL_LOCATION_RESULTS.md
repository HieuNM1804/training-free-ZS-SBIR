# Giữ các mức xám trong từng ô chưa đủ để lý giải lợi ích của việc tô

[Giao thức e5bb4b77](FILL_LOCATION_PROTOCOL.md) · [Mã hóa b6801f13](patchstudy/fill_location_encode.py) · [Hậu kiểm f8ffb825](patchstudy/fill_location.py) · Mã hóa [1](patchstudy/fill_location_encode_1.json), [2](patchstudy/fill_location_encode_2.json) · Xếp hạng [1](patchstudy/fill_location_1.json), [2](patchstudy/fill_location_2.json)

**Tô đúng vùng vượt đảo vị trí trong patch 7,89 / 7,87 điểm nhưng chỉ hơn tráo ngẫu nhiên trong từng patch 1,70 / 2,05 điểm.** Hai khoảng tin cậy của chênh lệch thứ hai chứa 0. Kết quả chỉ ra tác hại của một số cách bố trí vùng tô. Chưa xác nhận lợi ích riêng của vị trí chính xác so với giữ lượng tô theo từng ô.

## Giữ nguyên các nét khi tráo

Mỗi ô bảng sau lần lượt là mAP chính, P@K, tỷ lệ phần trăm truy vấn trắng top 200, hạng ảnh đúng đầu trung bình. Mọi biến thể chỉ tráo hoặc san phẳng mức tô trên các pixel trắng hoàn toàn. Phần tô ở pixel còn lại giống nhau giữa các biến thể. Chỉ hai đối chứng trong ô giữ nguyên đa tập cường độ của từng ô.

| Biến thể | Ext-1 @all / P@100 / trắng / hạng đầu | Ext-2 @200 / P@200 / trắng / hạng đầu |
|---|---|---|
| FP |69,16 / 76,85 / 3,51 / 38,05|64,69 / 61,53 / 2,60 / 21,01|
| P376 |76,44 / 82,22 / 7,03 / 74,09|75,32 / 73,29 / 5,29 / 38,08|
| Tô theo vùng bao quanh |74,58 / 80,97 / 6,16 / 59,63|76,52 / 74,44 / 5,45 / 38,90|
| Đảo trong từng ô |66,69 / 72,16 / 11,83 / 133,63|68,64 / 65,97 / 10,08 / 78,78|
| Tráo ngẫu nhiên trong từng ô |72,89 / 78,72 / 8,44 / 78,70|74,47 / 72,43 / 6,20 / 44,80|
| Trải đều trên nền trắng |75,93 / 81,72 / 7,53 / 78,65|75,07 / 73,14 / 5,33 / 39,27|
| Đảo cả ảnh |67,81 / 73,25 / 11,40 / 119,84|67,05 / 64,65 / 9,18 / 74,21|

| Tô theo vùng trừ đối chứng | Ext-1 và CI 95% | Ext-2 và CI 95% |
|---|---:|---:|
| FP | +5,42 [1,78, 9,03] | +11,83 [6,39, 17,17] |
| P376 | −1,86 [−4,36, 0,76] | +1,20 [−1,91, 4,40] |
| Đảo trong ô | +7,89 [4,25, 11,63] | +7,87 [3,84, 11,90] |
| Tráo ngẫu nhiên trong ô | +1,70 [−0,05, 3,48] | +2,05 [−1,27, 5,19] |
| Trải đều | −1,35 [−3,70, 1,28] | +1,45 [−1,58, 4,62] |
| Đảo cả ảnh | +6,77 [2,80, 10,70] | +9,47 [3,49, 15,78] |

So với đảo trong ô, mức tô đúng tốt hơn trên 20/25 và 15/21 lớp. Chênh lệch cường độ tuyệt đối trung bình giữa hai ảnh, lấy trung vị theo sketch là 0,0248 / 0,0228 ở phép đảo và 0,0212 / 0,0196 ở phép tráo ngẫu nhiên, thang 0–1. Có 66 / 9 truy vấn không thay đổi. Hai cách tráo không đối sánh về tần số không gian. Ở nhóm FP mạnh nhưng P376 trắng, tô theo vùng khôi phục mức mạnh cho 92/217 và 62/161, so với tráo ngẫu nhiên 85 và 60. Nhóm ngược giữ 33/51 và 72/91, so với tráo 30 và 68.

## Chọn lớp khó sau xếp hạng trên các ID nguồn khác

Chia 100 ID nguồn mỗi lớp thành hai nửa đều nhau. Dùng nửa đối diện để xếp AP từng lớp rồi lấy 6/25 hoặc 5/21 lớp thấp nhất. Tính chênh lệch giữa tô theo vùng và P376 gốc trên nửa đang xét. Hai nửa dùng chung tập photo. CI ghép theo lớp có điều kiện theo các nhóm đã chọn, thiếu bất định của bước chọn nhóm.

| Mốc chọn lớp khó | Số sketch khó | Nhóm khó | Phần còn lại | Khó, so tráo ngẫu nhiên |
|---|---:|---:|---:|---:|
| Ext-1 P376 |3.177|−1,62 [−9,21, 7,01]|−1,93 [−4,10, 0,30]|+1,32 [−0,81, 3,71]|
| Ext-1 FP |3.368|+1,43 [−3,70, 7,77]|−2,89 [−5,52, −0,39]|+1,62 [−0,36, 3,57]|
| Ext-2 P376 |3.101|+11,62 [8,91, 14,01]|−2,18 [−4,57, 0,19]|+1,30 [−5,16, 8,46]|
| Ext-2 FP |3.054|+10,54 [7,40, 13,40]|−1,77 [−4,24, 0,89]|+0,36 [−3,98, 5,75]|

Ở Ext-2, P376 chọn cùng năm lớp saw, raccoon, bat, songbird, mouse ở cả hai nửa. Với FP, một nửa thay mouse bằng door. So với trải đều toàn hình, mức tăng trên nhóm khó P376 là +0,75 [−5,51, 8,62] / +10,97 [6,63, 15,08]. Hiện tượng tập trung ở Ext-2, không suy rộng sang mọi lớp khó. Phép kiểm tra tiếp theo có cơ sở là giữ riêng phần trung bình theo từng ô rồi cô lập phần biến thiên bên trong.

## Mức trần hậu kiểm khi chỉ chọn gốc hoặc tô xám

| Thông tin dùng khi tính hậu kiểm | Ext-1 | Ext-2 |
|---|---:|---:|
| AP thật từng sketch |80,28|82,29|
| AP thật trung bình của cả lớp |78,17|78,97|
| AP các nguồn ở nửa đối diện cùng lớp |78,10|78,94|
| AP các bản vẽ khác cùng ảnh nguồn |77,62|78,31|

Hai hàng đầu là trần khi chọn theo truy vấn hoặc theo lớp. Hai hàng cuối là thống kê chuyển giao có nhãn. Không dùng bất kỳ giá trị nào trong bảng này khi truy hồi, không dùng sketch khác trong phương pháp. Khi không có bản vẽ khác (1 / 0 truy vấn), hàng cuối dùng bản gốc. Biết trước AP từng sketch cho +3,84 [2,62, 5,39] / +6,97 [4,78, 9,40] so P376, phần mất khi luôn tô là −5,70 / −5,78 điểm tính bình quân trên toàn bộ truy vấn.

## Kiểm tra

A100 qua training-free.ipynb. Sau [mã hóa màu](COLOR_COMPLETION_RESULTS.md), dùng `python -Bu ../patchstudy/fill_location_encode.py > fill_location_encode.log` rồi `python -Bu ../patchstudy/fill_location.py > fill_location.log` với PYTHONPATH trỏ vào ab_src. 10 worker, seed 42. Tái lập [KD-SBIR](ab_src/tf_sbir/metrics.py) trên cả hai độ sâu của bản tô, sai lệch với [cách tính từ hạng](patchstudy/ranking_depth.py) dưới 0,000019 điểm phần trăm mỗi truy vấn. Các đối chứng tính từ hạng. Thêm, bớt, đảo và lặp đặc trưng hai phía cho sai lệch dưới 2,1e−15, kiểm tra mã hóa riêng bản tô và cả lô. Bootstrap ghép lớp 10.000 lần trên hai tập phát triển, không hiệu chỉnh nhiều phép thử. Không dùng TU-Berlin.
