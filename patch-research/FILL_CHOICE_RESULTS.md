# FP chọn bản sketch theo photo có tốt hơn lấy trung bình hai điểm?

[Giao thức 30b8cff6](FILL_CHOICE_PROTOCOL.md) · [Đọc FP và Q 9107dee8](patchstudy/fill_choice_encode.py) · [Chấm 7ead73f7](patchstudy/fill_choice.py) · Mã hóa [1](patchstudy/fill_choice_encode_1.json), [2](patchstudy/fill_choice_encode_2.json) · Chấm [1](patchstudy/fill_choice_1.json), [2](patchstudy/fill_choice_2.json)

**Dừng bộ chọn FP.** Với mỗi cặp, dùng cosine FP để chọn một trong hai bản của cùng sketch, rồi dùng điểm P376 của bản đó với photo đang xét. Tỷ lệ chọn bản tô 55,29% và 58,52%. So với lấy trung bình hai điểm P376, chọn theo FP kém 0,47 [0,18, 0,77] / 0,37 [0,02, 0,93] điểm mAP. Cả hai cách đều dùng một sketch, hai lần đọc CLIP, một photo và từ vựng P376 cố định.

Trong [thí nghiệm trước về khoảng rỗng](NEGATIVE_SPACE_RESULTS.md), cả giữ khoảng rỗng lẫn tráo cùng mức xám trong patch đều là biến thể của P376. FP chỉ là mốc đối chiếu ở đó. Ở thí nghiệm này, bản tô dùng quy tắc [chỉ ở pixel trắng](FILL_MEAN_RESULTS.md) và không dùng tỷ lệ tia lẻ. Khác biệt so với bản cũ dưới 0,001 mAP do thứ tự nhân chia trong float32 và mã hóa theo lô.

| Phép chấm | Ext-1 mAP@all / P@100 / trắng / hạng đầu | Ext-2 mAP@200 / P@200 / trắng / hạng đầu |
|---|---|---|
| FP, cosine hai ảnh |69,16 / 76,85 / 3,51 / 38,05|64,69 / 61,53 / 2,60 / 21,01|
| P376, sketch gốc |76,44 / 82,22 / 7,03 / 74,09|75,32 / 73,29 / 5,29 / 38,08|
| P376, tô pixel trắng |75,72 / 82,02 / 6,20 / 58,59|76,89 / 74,81 / 5,48 / 39,60|
| FP chọn bản rồi P376 chấm |77,39 / 84,06 / 5,70 / 56,52|77,73 / 75,69 / 5,00 / 35,44|
| Trung bình cộng |77,86 / 84,11 / 5,92 / 59,32|78,10 / 76,07 / 4,88 / 34,87|
| Trung bình nhân |77,71 / 83,88 / 6,00 / 59,63|77,97 / 75,96 / 4,92 / 34,27|
| Điểm cao hơn |77,81 / 84,15 / 5,91 / 59,13|77,84 / 75,84 / 5,08 / 35,73|
| Điểm thấp hơn |75,93 / 81,99 / 6,24 / 59,22|76,40 / 74,21 / 4,79 / 34,31|
| Đảo quyết định |75,28 / 81,33 / 5,91 / 56,93|75,52 / 73,31 / 4,40 / 31,49|
| Chọn theo cosine Q và B |77,57 / 84,13 / 5,78 / 56,27|77,77 / 75,69 / 4,94 / 34,76|
| Xoay hướng FP của photo |75,81 / 82,93 / 5,21 / 49,15|76,81 / 74,34 / 4,47 / 32,19|
| FP chọn bản gốc hoặc lật |77,40 / 83,54 / 6,51 / 68,73|76,25 / 74,24 / 4,65 / 35,79|
| Trung bình bản gốc và lật |77,37 / 83,32 / 6,74 / 69,96|76,25 / 74,28 / 4,84 / 36,11|

Trắng là tỷ lệ phần trăm truy vấn không có kết quả đúng trong 200 ảnh đầu. Hạng đầu báo trung bình. So FP, bộ chọn hơn 8,23 [5,66, 10,89] / 13,04 [8,73, 17,53]. So P376, hơn 0,95 [−0,17, 2,38] / 2,41 [0,84, 4,12]. So điểm cao hơn, kém 0,41 [0,20, 0,64] / 0,11 [0,02, 0,21]. Tác dụng riêng của chọn theo FP chưa đủ bằng chứng. Trung bình cộng là đối chứng hai bản đơn giản, chưa xác lập đóng góp mới.

## Ảnh gần hòa khi hai bản xếp thứ tự ngược nhau

Tám biên đúng sai đầu theo trung bình, lọc cách nhau ≤0,01 log điểm và ngược thứ tự giữa hai bản. Có 74.119 / 59.932 cặp. Mỗi biên là một lượt so sánh đúng sai, cùng một sketch có thể có nhiều biên. Tỷ lệ đúng cân bằng hai thứ tự, hòa được nửa điểm.

| Phép đo | Ext-1 % và CI 95% | Ext-2 % và CI 95% |
|---|---:|---:|
| Chọn theo FP |51,94 [49,67, 54,16]|50,47 [47,80, 52,78]|
| Cùng chọn một bản |52,48 [50,48, 54,66]|50,29 [47,88, 52,27]|
| Chọn hai bản khác nhau |51,21 [47,87, 54,41]|50,77 [46,44, 54,70]|
| Chọn sau xoay |49,19 [46,83, 51,35]|48,22 [45,08, 50,86]|
| FP gốc xếp hạng trực tiếp |58,16 [52,73, 63,79]|51,88 [44,86, 58,60]|

Độ chính xác hơn xoay +2,76 [−0,89, 6,44] / +2,26 [−0,59, 5,40] điểm phần trăm. Dùng chính điểm trung bình để chọn biên rồi cân bằng hai thứ tự làm độ chính xác của trung bình bằng 50% theo thiết kế. Không so con số này với mAP.

Trong [nhóm FP mạnh P376 trắng](DIRECT_GAP_RESULTS.md) khôi phục mức mạnh cho 59/217 và 36/161. Trung bình cộng đạt 54 và 26. Chiều ngược giữ 42/51 và 81/91, trung bình cộng giữ 42 và 82. Chỉ dùng nhãn sau chấm.

## Tái lập

A100 qua training-free.ipynb, 10 worker. Dùng [đặc trưng gốc](DIRECT_GAP_RESULTS.md), [mã hóa lật](MIRROR_RELIABILITY_RESULTS.md) và [bản tô](FILL_MEAN_RESULTS.md), PYTHONPATH trỏ vào ab_src. Chạy `python -Bu ../patchstudy/fill_choice_encode.py > fill_choice_encode.log`, rồi `python -Bu ../patchstudy/fill_choice.py > fill_choice.log`. Không có vùng tô ở 66 / 9 sketch thì giữ bản gốc. Chấm từ pixel 12 cặp mỗi split, thêm ảnh điểm cao hơn ở cả 24 cặp, bớt, đảo, nhân bản và đổi sketch khác, lập lại cả hai phía. Không quyết định nào đổi trong mẫu. Chênh điểm tối đa dưới 1,33e−6 với ngưỡng 2e−4. Phép so dấu vẫn có thể nhạy ở cặp gần ngưỡng chưa kiểm.

Giữ toàn bộ ảnh trùng. [KD-SBIR](ab_src/tf_sbir/metrics.py) 10 worker trên [thứ hạng đơn điệu](patchstudy/ranking_depth.py) của bộ chọn ở hai độ sâu, khớp công thức theo hạng dưới 0,000020 điểm mỗi truy vấn. Đối chứng tính từ hạng. Seed 42, bootstrap ghép theo lớp 10.000 lần. Tập phát triển đã dùng nhiều lượt, không hiệu chỉnh đa kiểm định, không mở TU-Berlin.
