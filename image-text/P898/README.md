# P898 · Các lớp có còn gặp cùng ảnh sai trong top 200 thật?

[Mẫu P897](../P896/README.md), từng ảnh độc lập. Chẩn đoán sau chấm trên 1.000 / 840 sketch. Photo F49, sketch N49 trừ N50, hai phía dùng drawing khi qua text. Xét hai lớp khác nhau i,j. G là số ảnh sai trùng kỳ vọng trong top 200 thật. M là tích hai số ảnh sai trung bình và K = G/M. Tách chính xác ΔG = ΔM × trung bình K + trung bình M × ΔK theo từng cặp lớp. Ghép lớp 10.000 lần seed 42, cố định gallery. Hai số hạng là phân rã đại số. Chưa có can thiệp riêng trên các photo gây lỗi.

|32.875 token|Ext-1|Ext-2|
|---|---:|---:|
|Δ số lỗi mỗi truy vấn|−3,041|+0,511|
|ΔG do lượng lỗi|−0,091|+0,026|
|ΔG do phân bố ảnh sai|−0,195 [−0,342, −0,091]|−0,191 [−0,426, −0,032]|
|ΔG toàn phần|−0,287|−0,165|

CI của lượng lỗi ở cả hai tập và ΔG toàn phần ở Ext-2 chứa 0. Phân bố ảnh sai thay đổi rõ hơn số lỗi. Cần nhận diện độc lập ảnh có hại và định lượng ảnh đúng mất hạng trước khi phạt hub. [Bảng](parts.csv) · [Mã](report.py).
