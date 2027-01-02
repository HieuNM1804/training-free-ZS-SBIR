# Từ sau hạng 16 của photo giúp ở cuối danh sách nhưng làm giảm precision ở đầu

[Giao thức 88083a09](TAIL_IDENTITY_PROTOCOL.md) · [Mã a20297ad](patchstudy/tail_identity.py) · [Ext-1](patchstudy/tail_identity_1.json) · [Ext-2](patchstudy/tail_identity_2.json)

Giữ đúng 16 xác suất cao nhất trên mỗi photo, thay phần còn lại bằng kỳ vọng khi tráo trên các ID ngoài 16 vị trí đó. Mọi phép biến đổi chỉ dùng photo đang xét. **So với kỳ vọng, giữ đúng danh tính và xác suất các từ sau hạng 16 làm precision tại hạng 100 ảnh đúng đầu giảm 0,34 / 0,39 điểm, còn ở các ảnh đúng sau đó tăng 1,58 / 1,48 điểm.** Dấu hiệu này có ở cả hai split, cả khi thay sketch gốc bằng [trung bình hai bản](FILL_CHOICE_RESULTS.md).

## Tách hai hiệu ứng ở cùng độ sâu

Gọi H là tích vô hướng qua 16 ID của photo, U là tổng xác suất sketch trên 16 ID này, b là tổng xác suất photo trên đó. Kỳ vọng có điểm H+(1−b)(1−U)/(32875−16). Hoán vị thật trước khi xếp và xếp theo điểm kỳ vọng là hai phép khác nhau. Không tính trung bình điểm từ các photo khác.

| Hiệu ứng và CI 95% | Ext-1 | Ext-2 |
|---|---:|---:|
| mAP@all, kỳ vọng trừ H |+1,01 [0,53, 1,58]|+0,88 [0,33, 1,46]|
| mAP@all, P376 trừ kỳ vọng |+1,30 [0,69, 1,95]|+1,11 [0,23, 2,04]|
| mAP@200, P376 trừ kỳ vọng |−0,37 [−0,58, −0,17]|−0,48 [−0,85, −0,12]|
| 100 ảnh đúng đầu, P376 trừ kỳ vọng |−0,34 [−0,54, −0,15]|−0,39 [−0,73, −0,05]|
| Ảnh đúng còn lại, P376 trừ kỳ vọng |+1,58 [0,88, 2,34]|+1,48 [0,47, 2,54]|
| Hiệu sau trừ đầu |+1,92 [1,26, 2,68]|+1,86 [1,09, 2,67]|
| Hiệu sau trừ đầu với hai bản sketch |+1,88 [1,19, 2,67]|+1,79 [1,03, 2,58]|

So P376 với trung bình chỉ số 3 lần tráo thật, hiệu ứng đầu −0,33 [−0,53, −0,14] / −0,38 [−0,72, −0,05], sau +1,73 [0,98, 2,55] / +1,54 [0,53, 2,60]. Giữ các nhóm hạng 17–32, 33–64 rồi gấp đôi độ rộng, san đều xác suất trong mỗi nhóm, mAP@all chỉ chênh với P376 0,016 / 0,008 điểm. Đây vẫn là phép dùng mọi ID. [STAIR](https://arxiv.org/abs/2301.13081) đã biểu diễn ảnh và chữ bằng token thưa, [SpLiCE](https://arxiv.org/abs/2402.10376) biểu diễn CLIP bằng tổ hợp khái niệm thưa, [Guo và cộng sự](https://proceedings.mlr.press/v119/guo20h.html) đã chỉ ra vai trò của sai số theo hướng trong tìm kiếm tích vô hướng. Không coi chia nhóm hay thu gọn top 16 là đóng góp mới.

## Chỉ số chính

Mỗi ô ghi mAP, P@K, phần trăm trắng top 200 và hạng ảnh đúng đầu trung bình. Mọi bản giữ đầy đủ từ của sketch.

| Cách đọc | Ext-1 @all / P@100 | Ext-2 @200 / P@200 |
|---|---|---|
| FP cosine |69,16 / 76,85 / 3,51 / 38,05|64,69 / 61,53 / 2,60 / 21,01|
| P376 |76,44 / 82,22 / 7,03 / 74,09|75,32 / 73,29 / 5,29 / 38,08|
| H |74,13 / 82,54 / 7,12 / 73,86|75,86 / 73,55 / 5,18 / 36,85|
| H/b |75,76 / 80,61 / 6,45 / 65,01|73,85 / 72,71 / 4,82 / 33,96|
| Kỳ vọng |75,14 / 82,52 / 7,10 / 70,61|75,81 / 73,58 / 5,14 / 36,83|
| Chia nhóm |76,43 / 82,23 / 7,07 / 74,16|75,33 / 73,29 / 5,28 / 38,12|
| Hai bản, đủ từ |77,86 / 84,11 / 5,92 / 59,32|78,10 / 76,07 / 4,88 / 34,87|
| Hai bản, H |75,58 / 84,40 / 5,95 / 58,49|78,58 / 76,33 / 4,67 / 32,96|
| Hai bản, H/b |77,05 / 82,43 / 5,39 / 49,84|76,66 / 75,48 / 4,51 / 31,56|
| Hai bản, kỳ vọng |76,56 / 84,39 / 5,90 / 55,43|78,49 / 76,34 / 4,72 / 33,22|
| Hai bản, chia nhóm |77,84 / 84,11 / 5,93 / 59,34|78,11 / 76,08 / 4,88 / 34,86|

Thứ tự của các ảnh đúng có thể đổi cùng phép chấm. Chưa biết có phải cùng một loại bằng chứng làm hại ở đầu và giúp ở cuối trên các cặp cố định hay không. Đó là điều cần kiểm chứng trước khi đề xuất cơ chế. Không chọn cách cắt theo độ sâu của evaluator.

## Tái lập

A100 qua training-free.ipynb, dùng các cache [P376](DIRECT_GAP_RESULTS.md) và [hai bản](FILL_CHOICE_RESULTS.md), đặt PYTHONPATH tới ab_src, chạy `python -Bu ../patchstudy/tail_identity.py > tail_identity.log`. Tất cả photo kể cả ảnh trùng, hoán vị ID từ seed 42, 43, 44. [KD-SBIR](ab_src/tf_sbir/metrics.py) trên [thứ hạng đơn điệu](patchstudy/ranking_depth.py) với 6 tiến trình cho P376, H, kỳ vọng, chia nhóm, hai bản đủ và hai bản kỳ vọng. Lệch so phép tính theo hạng dưới 0,000022 điểm từng truy vấn. Đối chứng khác dùng cùng cách tính theo hạng. Lặp điểm sau khi thêm bớt, đảo và lặp đặc trưng hai phía, kiểm tra công thức và bảo toàn đa tập khi tráo cho sai lệch tuyệt đối dưới 3,4e−15. Chưa chạy kiểm tra pixel với phép mới. Seed 42 cho phá hòa và CI ghép lớp bootstrap 10.000 lượt. Hai split là tập phát triển, chưa hiệu chỉnh nhiều phép thử. Không dùng TU.

Trong JSON, metrics có thứ tự trong [measure](patchstudy/ranking_depth.py). effect ghi chênh của mốc ở khóa ngoài trừ biến thể, lần lượt AP toàn bộ, AP@200, precision tại hạng 100 ảnh đúng đầu, phần còn lại, P@100, P@200, trắng, hạng đầu, số đúng trong 200. Các khóa có tên hiệu chỉ rõ chiều riêng.
