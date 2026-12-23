# Hiệu ứng đổi đầu đọc ở sketch và photo

[Kế hoạch](cross_reader-plan.md) · [Mã GPU](../../../experiments/ext1_pair_replay/cross_reader.py) · [Mã CPU](../../../experiments/ext1_pair_replay/cross_reader_report.py) · [Kết quả](cross_reader.txt) · [Dữ liệu](cross_reader.npz)

Trên Sketchy Ext‑1 phát triển, 14.179 sketch, 17.100 photo, 25 lớp, ViT‑B/32, Tesla T4. N là CLS gốc, F là fixed-prefix. Cột S dùng tâm ngoài nguồn của sketch, chỉ cho chẩn đoán. Tỷ số là trung bình theo query của độ lệch chuẩn điểm Sᵀp chia cho độ lệch chuẩn điểm (q−S)ᵀp trên mọi photo. Sai lệch khi tái lập hai đầu N/N và F/F bằng 0. Với nguồn ở đúng biên top 10, mã chia số chỗ còn lại cho số ảnh hòa. Khác câu chữ trong kế hoạch khi có hơn hai ảnh hòa.

| Sketch / photo | mAP | mAP trừ S | Tỷ số | Đúng nguồn trong lớp @10 (%) | Khi trừ S (%) |
|---|---:|---:|---:|---:|---:|
| N / N |30,161|65,355|2,088|3,075|5,452|
| N / F |49,230|71,424|1,439|3,562|4,810|
| F / N |64,591|70,778|0,533|4,676|5,191|
| F / F |69,159|73,218|0,486|5,113|4,866|

Chỉ thay sketch tốt hơn chỉ thay photo 15,361 [10,900, 19,954] điểm, sau trừ tâm như nhau trong sai số thống kê với chênh −0,646 [−2,297, 0,943]. Ảnh hưởng hai phía không cộng được trực tiếp, tương tác −14,501 [−19,611, −9,070]. Chia đều tương tác, phía sketch giảm độ nhạy với trừ tâm 23,571 điểm, phía photo 7,564 điểm. Hiệu 16,007 [12,073, 19,957], dương trên 24/25 lớp. Tỷ số cũng giảm mạnh hơn phía sketch. Hai đầu đọc chéo cùng trượt ngưỡng. F/F trừ tâm tăng 4,059 [2,350, 5,718] điểm nhưng chênh top 10 trong lớp −0,247 [−0,616, 0,128]. Chưa xác định nguyên nhân là hướng tâm, độ lớn tương đối hay tín hiệu còn lại.
