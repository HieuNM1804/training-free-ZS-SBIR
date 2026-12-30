# P924–926 · Ảnh nào ít được truy hồi hơn sau khi bỏ cạnh CLS tự đọc?

P924 đã chấm trên phiên Kaggle offline mới với hai T4. [Kế hoạch](plan.md). P925 và P926 chỉ dùng bảng đếm từ P900. Nhãn chỉ cho hậu kiểm, không đổi điểm. Mẫu 1.000 / 840 sketch, toàn bộ gallery, F49 photo, drawing β90, 32.875 từ. Cùng kiểm tra top 200 ở cả hai tập. Ext‑1 chính thức chấm toàn bảng.

Với từng cặp lớp, A, B là vector số lần xuất hiện chia cho số sketch theo photo ở N50 và N49. Trừ khỏi A−B phần tỷ lệ với A+B sao cho tổng bằng 0. Chỉ dùng lớp khác lớp photo để lập nhóm. Nửa lớp truy vấn này dự đoán ở nửa kia photo nào giảm xuất hiện sai nhiều hơn. Chia trung vị trong lớp photo, phân bổ hòa theo tỷ lệ. Đổi vai hai nửa. Số dương dưới đây biểu thị N50 lớn hơn N49.

|Số ảnh trong top 200 trên một truy vấn|Ext‑1|Ext‑2|
|---|---:|---:|
|P925, chênh thay đổi sai sau loại phần tỷ lệ|3,36|6,48|
|Tráo nhóm trong lớp|−0,03|−0,30|
|P926, chênh thay đổi sai, 100 cách chia|3,17 [2,19, 4,28]|5,60 [3,82, 7,63]|
|Nhóm cao giảm lượt sai|4,60 [1,08, 10,04]|2,81 [1,01, 4,68]|
|Nhóm cao giảm lượt đúng|1,86 [−1,84, 4,97]|2,99 [1,11, 4,92]|
|Nhóm thấp giảm lượt đúng|−4,90 [−9,02, −1,83]|−2,47 [−4,08, −0,73]|

Chênh thay đổi sai đã điều chỉnh và chênh thay đổi đúng giữa nhóm cao và thấp cùng dương ở 100/100 cách chia mỗi tập. Các cách chia dùng lại dữ liệu. Bootstrap ghép cụm lớp 10.000, seed 42, giữ nhóm cố định. Ext‑1 chưa xác nhận giảm tuyệt đối số ảnh đúng nhóm cao. Không quy đổi sang mAP. [P925](counts925.csv) · [P926](sensitivity926.csv).

## P924 · Trọng số AP ban đầu

Nhóm xác định bằng thay đổi mất AP, thay vì đếm lượt như P925. Loại thay đổi tỷ lệ theo trung bình của bốn trạng thái ở từng cặp lớp. Gọi g là trọng số CLS, C là value CLS, M là tổng value 49 patch đã chuẩn hóa theo từng head. Tách bước từ (1−g)M+gC sang M bằng cách lấy trung bình hai thứ tự bỏ gC và trả gM. Bảng báo chênh nhóm cao trừ thấp của mức giảm mất AP, đơn vị điểm. Không cộng các số này vào mAP.

|Phép đo|Ext‑1 @all|Ext‑2 @200|
|---|---:|---:|
|Giảm mất AP tương đối|3,329 [2,677, 4,060]|2,651 [1,622, 3,781]|
|Tráo trong lớp|0,066 [0,017, 0,117]|0,120 [−0,152, 0,463]|
|Bỏ gC|1,874|1,324|
|Trả gM|1,454|1,327|
|Bỏ gC trừ trả gM|0,420 [0,131, 0,736]|−0,004 [−0,569, 0,663]|
|Giảm đóng góp từ photo đúng|1,061|2,038|
|ΔmAP cả danh sách N49 trừ N50|2,266 [0,531, 4,368]|−0,512 [−1,910, 0,848]|

Khác biệt chuyển qua các lớp truy vấn. Không đủ bằng chứng gC chi phối cả hai tập. Đối chứng tráo Ext‑1 lệch 0 nhỏ, phép đối chiếu ghép với nhóm tráo vẫn dương ở cả hai tập. [Bảng số](effects924.csv). Bản c sửa phép so NumPy với Tensor của bản b, dựng lại F49 bằng P871. So cả năm AP từng sketch với P897.
