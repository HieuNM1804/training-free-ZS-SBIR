# Ba cơ chế làm mất AP khi đọc 49 vị trí của sketch

[Kế hoạch](pair_barrier-plan.md) · [Mã T4](../../../experiments/ext1_pair_replay/pair_barrier.py) · [Kết quả](pair_barrier.npz) · [Kiểm tra](../../../experiments/ext1_pair_replay/pair_barrier_report.py) · [Ca cụ thể và CI](pair_barrier.txt)

Sketchy Ext‑1 phát triển. Kaggle T4, `research/ordinal-sketch-projection`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. 14.179 sketch, 17.100 photo, giữ bản trùng. F là Fixed-Prefix zero-data. M là [phép chiếu đã loại](ordinal_projection.md). Với P ảnh đúng, một ảnh sai j vượt ảnh đúng i hạng r đóng góp 1/(P r) vào 1−AP. Gọi X là 49 đóng góp đã tách khối lượng, R là 49 hướng tổng tiền tố theo attention giảm dần. Xét dấu của tích vô hướng với p_i−p_j. Bất kỳ tổ hợp không âm chung nào của các hướng có biên âm đều thua. Điều kiện này không còn đủ nếu đổi đầu đọc photo hoặc cho phép từng photo chọn hướng riêng.

| Phân hoạch toàn bộ cặp đảo ở F | Điểm mất [CI 95%] | Tỷ lệ |
|---|---:|---:|
| Có ít nhất một tiền tố thắng |22,370 [18,628, 26,209]|72,53%|
| Có patch thắng nhưng mọi tiền tố đều không thắng |8,293 [6,619, 10,078]|26,89%|
| Cả 49 patch đều không thắng |0,178 [0,122, 0,242]|0,58%|

Sai số tái lập từng AP dưới 0,0001 điểm. Vùng sát biên ±1e−5 chiếm 0,00365 điểm ở hai phép thử chính. Nhóm hai hơn nhóm ba 8,115 [6,463, 9,872], dương cả 25 lớp, 5.000 bootstrap ghép, seed 42. Đây là chi phí tại hạng cũ. [Chọn chung một hướng](single_ray.md) cho biết bao nhiêu sửa được cùng lúc.

## Đúng ảnh nguồn và sai đứng đầu

Đếm ảnh nguồn bị ít nhất một photo khác lớp vượt. F và M đều xếp ảnh nguồn trên mọi ảnh khác lớp ở 4.502 sketch. M làm hỏng 306, sửa 369, còn 9.002 vẫn sai. Trong 9.002 đó, 109 ca M vượt được đối thủ cũ nhưng vẫn thua đối thủ mới. 2.810 ca có tiền tố sửa được đối thủ cũ, 5.459 ca chỉ có patch riêng thắng và 733 ca không patch nào thắng. 277/306 lỗi mới đảo lại đúng nếu ép hai photo dùng chung hướng của chính ảnh nguồn. Các số đếm này đo sai khác với ảnh nguồn, tách khỏi AP theo lớp.

Dưới đây là sketch ở trung vị độ lớn biên sai từng nhóm. Hạng ghi theo thứ tự ảnh nguồn / đối thủ. [Tệp và số liệu](pair_barrier.txt) cho phép kiểm lại. Các ảnh `ext_387` thuộc hai thư mục khác nhau.

| Sketch và đối thủ | Hạng F → M | Dấu hiệu định lượng |
|---|---|---|
| Sóc `n02355227_3060-5` và gấu bông `ext_387` |392/524 → 412/357|Ảnh sóc tăng 0,0276, gấu bông tăng 0,0822. Chung hướng ảnh sóc, biên dương 0,0678.|
| Xe lăn `n04576002_2776-4` và súng `ext_387` |114/78 → 156/272|Ảnh xe lăn tăng 0,1280, ảnh súng tăng 0,0311. Hạng tuyệt đối của ảnh nguồn xấu đi dù AP lớp tăng 89,16 → 94,59.|
| Chai rượu `n04591713_727-2` và cốc `ext_155` |400/245 → 447/175|Có tiền tố biên +0,0874. M vẫn thua dù AP lớp còn 95,10.|
| Thiên nga `n01858441_9652-3` và ốc sên `n01944390_3147` |1142/1 → 1573/3|Patch tốt nhất +0,1161. Tiền tố tốt nhất −0,0547. Mọi tổ hợp không âm của các tiền tố đều thua.|
| Súng `n03416775_7405-6` và kéo `ext_225` |969/1 → 1067/1|Patch tốt nhất −0,0260. Phải thay ít nhất một hướng biểu diễn hoặc ra ngoài họ gộp không âm chung.|

Chưa có can thiệp trên nền, texture hoặc vị trí để gán nguyên nhân thị giác. Các cơ chế trên chỉ được nhận dạng ở tầng biểu diễn và so sánh.
