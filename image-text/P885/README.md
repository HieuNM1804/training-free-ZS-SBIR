# P885–886 · Ảnh sai lặp lại giữa ba bản vẽ

Cùng điều kiện tham chiếu D với [P884](../P884/README.md). Mỗi cặp âm vượt dương góp 1/(16 × hạng dương) vào 1 − AP. Phân nhóm theo số lần lỗi trên ba bản trước và sau khi đổi cách đọc. Mức giảm ảnh sai chung trong top 200 là 4,79 / 4,51. Ảnh đúng chung đổi +0,09 / −0,005. [Các chuyển trạng thái](effects.csv) · [Mã](p886.py).

|N49 so N50|Số nguồn|Đóng góp ròng vào AP của lỗi lặp chuyển hẳn sang hết lỗi, trừ chiều ngược lại, CI 95%|
|---|---:|---:|
|Nửa 0|668|+0.822 [0.091, 1.603]|
|Nửa 1|656|+0.913 [0.412, 1.497]|

Lỗi lặp xuất hiện ở ít nhất hai bản. Bootstrap ghép lớp 10.000 lần seed 42. Đây là đóng góp kế toán theo nhóm lỗi trong D. Không dùng để công nhận mốc 80 trên Sketchy.
