# P890 · Vai trò của thứ tự và xác suất khi ảnh sai lặp lại

Chẩn đoán D, 1.324 nguồn trong 83 lớp tham chiếu. Hai cột là hai nửa lớp chẵn, lẻ. Điểm AP và phần quy cho nhóm ảnh thu hút nhiều truy vấn sai khớp P884, P888. [Thiết kế](plan.md) · [Hiệu ứng và CI](effects.csv).

|Thay N50 bằng N49 ở sketch|Chẵn|Lẻ|
|---|---:|---:|
|Thứ tự, phần ở nhóm cao|+1,93|+2,30|
|Thứ tự, phần ở nhóm thấp|−1,29|−0,99|
|Dãy xác suất, phần ở nhóm cao|+1,34|+1,20|
|Dãy xác suất, phần ở nhóm thấp|−0,15|−0,18|

Theo phân nhóm N50, phần làm thay đổi chênh giữa hai nhóm của thứ tự lớn hơn dãy xác suất 1,73 [1,07, 2,48] và 1,91 [1,31, 2,50]. Với F49 làm mốc, hai khoảng đều chứa 0. Không kết luận thứ tự luôn chi phối. Bootstrap ghép lớp 10.000 seed 42.
