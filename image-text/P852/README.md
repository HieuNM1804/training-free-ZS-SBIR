# P852–855 · Đổi chủ ngữ và thuộc tính trong câu mô tả

[Thiết kế](plan.md) · [24 câu](words.json) · [Mẫu đầu](results.csv) · [Bản vẽ khác](results853.csv) · [Tương tác](effects853.csv) · [Kiểm tra số học](audit854.csv) · [Top 1](spill855.csv)

Đây là thăm dò có chọn lớp và câu bằng nhãn trên 601 tên. Mỗi lượt đổi đúng một câu bên sketch hoặc photo, giữ 600 tên còn lại. Cùng CLIP B/32 đóng băng, một sketch, natural49, photo DD, β 90 và dot. Tất cả 24 biến thể đều có 13 token trước ký hiệu đầu và cuối. P852 dùng 1.558 / 1.283 sketch. P853 chấm 7.023 / 6.374 sketch khác nhưng cùng nguồn, giữ đủ gallery. Không coi là kiểm định độc lập. CI 95% bootstrap 10.000 lượt seed 42 theo nguồn cho AP lớp, theo lớp cho mAP, chưa hiệu chỉnh nhiều phép thử.

| Chỉ đổi sketch trên P853 | AP cũ | AP mới | Δ AP lớp [CI] | Δ mAP mọi truy vấn [CI] |
|---|---:|---:|---:|---:|
| Ext‑1, parrot, the bird has a curved beak |87,89|90,97|+3,09 [2,07, 4,21]|+0,031 [−0,154, 0,332]|
| Ext‑1, snail, the snail has a spiral shell |82,26|73,98|−8,27 [−10,52, −6,08]|−0,155 [−0,919, 0,292]|
| Ext‑2, window, the window has a square frame |79,35|86,15|+6,80 [4,33, 9,48]|+0,141 [−0,441, 0,948]|

Đổi riêng photo với ba câu tương ứng giảm AP lớp 0,47 / 1,08 / 1,17. Nhắc lại tên thay vì loại chung khi giữ thuộc tính cho thay đổi −0,47 / +0,94 / +9,40. Không có quy tắc đồng nhất. Với parrot và window, nhóm giữ nguyên từ đầu đóng góp 2,71 / 4,39 điểm vào mức tăng AP lớp và 90,87% / 67,17% tổng phần AP bị mất ở lớp khác. Đây là phân rã sau chấm.

P854 tái tạo chính xác các AP mặc định ở P807 và P853 khi nhân sketch với 9 và 25 bộ câu. Đổi chiều batch của phép nhân gallery không làm thay đổi ở lần kiểm tra này. Chênh mAP mặc định dưới 0,000004 điểm. Mọi Δ trong bảng so với mặc định cùng lượt.

Tái lập từ NPZ bằng report.py, audit854.py, report853.py và report855.py. Khi tạo dữ liệu mới dùng prompts.py, build.py, build853.py và build854.py, setup.py trên cache P630, rồi transfer.py abd630 p852 launch và fetch.py p852, lặp cho p853, p854. Giữ notebook training-free.ipynb offline.
