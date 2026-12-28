# P375 · Tách đóng góp của thay query khỏi bỏ tự chú ý CLS

Chẩn đoán trên 1.000 / 840 sketch P350, toàn gallery, cố định nhánh photo DD. CLS gốc đạt 73,973 / 75,321. Query tự nhiên chỉ đọc 49 patch đạt 76,238 / 74,810. Đây là đối chứng attention redistribution của Chew et al., Is CLIP Cross-Eyed?, arXiv 2604.05971v2 mục 5.2, áp dụng riêng phía sketch. Thay thêm query cố định đạt DD 76,423 / 74,508, tức +0,185 [−0,517, 0,861] / −0,302 [−1,576, 1,134]. Ròng −4 / −26 lượt trúng tên trong top 32 so với đối chứng 49 patch. Chưa có bằng chứng về đóng góp riêng của thay query.

Từ CLS gốc tới DD, phần thứ tự so với phần trọng số chênh +1,068 [−0,492, 2,831] / −0,082 [−1,760, 1,494]. Cả hai CI chứa 0. Không suy từ trần có nhãn P354 ra đóng góp của DD. Chạy launch.py, fetch.py, report.py với cache P374. Các giao điểm chỉ là đối chứng hậu kiểm. Điểm AP DD khớp từng sketch với P350. Xem terms.csv và hits.csv.
