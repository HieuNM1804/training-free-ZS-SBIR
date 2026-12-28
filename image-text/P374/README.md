# P374 · Bất đồng giữa CLS và DD

Bác bỏ cách dùng độ bất đồng để tìm ca dễ sửa. Một lượt qua 11 block, đo Jensen–Shannon giữa phân bố trên từ điển của CLS gốc và DD. Trong cùng lớp, nửa bất đồng cao có AP DD cao hơn 6,278 [1,552, 10,835] / 8,218 [3,084, 13,661]. Khi ghép AP ban đầu chênh tối đa 2 điểm, chênh lệch cơ hội cải thiện nhờ được chọn ngắt tốt nhất chỉ còn +0,786 [−0,262, 1,826] / −1,532 [−4,203, 0,474] trên 298 / 267 cặp. Phần lợi thế ngắt thật so với quay P370 chênh +0,094 [−1,030, 1,076] / +1,461 [−0,610, 3,862] trên 271 / 235 cặp có tên. CI cụm lớp, có điều kiện trên các cặp được ghép. Entropy cũng mất tác dụng rõ sau ghép. Ghép theo AP chỉ dùng hậu kiểm.

Chạy start374.py read374a và measure.py với cùng cache P350 và P370. Độ lệch tối đa của đặc trưng DD dưới 9e−7. Chỉ xét hai split phát triển. Query tự nhiên trên 49 patch là đối chứng theo Chew và cộng sự, Is CLIP Cross-Eyed?, mục 5.2, arXiv 2604.05971.
