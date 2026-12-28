# P220 · Khi nào bỏ β cuối ở riêng sketch có ích?

Sketchy Ext-1, CLIP ViT-B/32, 14.179 sketch, 17.100 photo, 25 lớp. Đối chứng hồi cứu trên [P205](../P205/README.md) và [P207](../P207/README.md). Bốn cột mAP@all theo phía bỏ hệ số dịch β của LayerNorm cuối, giữ nguyên phần còn lại từng hàng.

| Đường đọc | Không bỏ | Chỉ sketch | Chỉ photo | Cả hai | Δ chỉ sketch [CI95] |
|---|---:|---:|---:|---:|---:|
| CLIP gốc |30,161|38,919|20,438|35,112|+8,759 [5,966 đến 11,543]|
| CLS qua từ |52,005|57,944|34,518|45,935|+5,939 [2,928 đến 9,121]|
| FP hai phía qua từ |67,846|75,842|70,367|75,318|+7,997 [4,889 đến 11,603]|
| FP sketch, Route photo qua từ |71,279|76,763|69,251|73,960|+5,484 [2,963 đến 8,362]|

## Trạng thái cùng một bộ ba theo KD

Xét riêng các cặp dương và âm được sửa khi bỏ β sketch và giữ β photo. Đếm theo thứ tự bật β 00, 10, 01, 11. Mã 1010 là đúng khi tắt β sketch và sai khi bật, dù phía photo ra sao. Mã 1110 chỉ sai khi cả hai cùng bật. Cận từ tổng 16 trạng thái không âm trên từng sketch, duyệt các cơ sở khả thi của bài toán đối ngẫu, kiểm tra bằng số nguyên và đối chiếu SciPy trên dữ liệu mô phỏng. Đây là khoảng nhận dạng trên mẫu, khác với CI bootstrap.

| Đường | Cặp sửa | Tỷ lệ 1010 | Tỷ lệ 1110 | Tỷ lệ 1110 khi xét riêng lượt ảnh đúng vào 200 |
|---|---:|---:|---:|---:|
| CLIP gốc |12.005.760.384|53,50–57,63%|0,03–4,05%|0,003–2,85%|
| CLS qua từ |11.108.759.755|8,49–61,15%|6,80–53,07%|0,44–33,58%|
| FP qua từ |6.972.533.286|15,41–26,72%|64,70–78,00%|6,41–32,86%|

H1 đạt ở CLIP, CI95 cận dưới [51,63 đến 55,23]%, 18 lớp vượt 50%. H2 đạt ở FP, [56,61 đến 71,11]%, 20 lớp. H3 đạt với cận chênh tỷ lệ 1110 là 60,66 điểm % [53,11 đến 66,52], 24 lớp vượt 15. Hai mẫu số chứa các tập bộ ba khác nhau. Chưa cô lập được text hay đường đọc ảnh, chưa kiểm tra đủ mẫu câu P210. Vượt ngưỡng đúng sai không chứng minh phi tuyến của điểm số. Không áp các tỷ lệ đó cho toàn bộ lỗi CLIP hoặc cho top 200.

## Ảnh nào hưởng lợi khi chỉ bỏ β sketch?

Cố định hạng của từng photo đúng trong CLIP gốc. Với mỗi truy vấn, tách AP thành tổng precision tại hạng của từng ảnh đúng chia số ảnh đúng. Các số trong bảng là thay đổi theo điểm phần trăm. Cột cuối đo chênh xác suất ảnh nguồn thắng ảnh khác cùng lớp, hòa tính nửa.

| Đường | Δ AP tới 1.000 | Δ AP sau 1.000 | Δ thắng ảnh cùng lớp [CI95] |
|---|---:|---:|---:|
| CLIP gốc |3,429|5,330|+0,871 [−0,953 đến 2,595]|
| CLS qua từ |1,444|4,495|−7,236 [−9,199 đến −5,306]|
| FP hai phía qua từ |1,422|6,574|+0,537 [−1,224 đến 2,201]|
| FP sketch, Route photo qua từ |0,611|4,873|+0,603 [−0,360 đến 1,636]|

H4 đạt. Phần sâu hơn phần còn lại 1,902 điểm [1,107 đến 2,730] ở CLIP và 5,152 [2,923 đến 8,022] ở FP. H5 trượt ở cả hai. Riêng CLS qua từ còn mất khả năng xếp ảnh nguồn. Với FP, 806.424 lượt vào và 646.771 lượt ra top 200. Với CLIP, 515.777 vào và 306.626 ra. Tránh diễn giải tăng AP lớp thành tăng phân biệt instance. Thao tác tắt β là ablation. Chưa có ứng viên mới vượt đối chứng 76,721.

[Kế hoạch](plan.md) · [Cận](decision.json) · [Bổ sung](matched.md) · [Theo độ sâu](matched.json). Chạy `check.py --test` và `matched.py` trong nhánh research/visual-offset-persistence từ thư mục chứa ket-qua. Bootstrap ghép 10.000 lượt seed 42. Phân rã AP tính theo hạng, đối chiếu KD float32. Kiểm tra ban đầu sai ở ngưỡng 2e−7. Sai khác tối đa 2,431e−7, kiểm tra lại với bốn epsilon float32. Giữ nguyên điểm KD. Trong matched.json, thứ tự là AP, AP200, bốn nhóm AP theo hạng gốc, chênh sâu với còn lại, thắng ảnh cùng lớp, biên nguồn, biên lớp, tín dụng AP còn lại. Tất cả nhân 100.
