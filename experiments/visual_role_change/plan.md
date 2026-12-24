# P123 · Một photo có tăng hạng cả khi sai và khi đúng?

Khóa 2026-12-25T04:55:03.3800243+07:00. P122 cho thấy khi chuyển NP sang Pfix, mAP tăng 2,922, chỉ số lặp chuẩn hóa tăng 0,072 [−0,089, 0,227]. Khoảng cách biến thiên toàn phần của phân bố lượt sai top 200 theo ID là 23,59% so với 17,22% của NP → Qfix. Một khả năng là can thiệp photo đổi mức hấp dẫn chung của một ảnh trên mọi lớp sketch. Giải thích cạnh tranh là cải thiện chọn lọc theo lớp.

Dùng worker P109 nguyên trạng, Ext‑1, 14.179 sketch đơn và đủ 17.100 photo. Sau khi chốt cosine, với từng ID tính G là tần suất vào 200 ở lớp đúng và B là tần suất vào 200 trung bình đều trên 24 lớp sai. Tính cùng phép đo cho cosine. So tương quan Pearson trong từng lớp photo giữa ΔG và ΔB, giữ cả ảnh không vào 200. Báo thêm precision tại hạng đúng, tổn thất AP từng photo sai, và G bỏ các cặp ảnh nguồn sau chấm. Kiểm tra tổng precision/R và tổng tổn thất bằng AP và 1−AP. Không dùng thống kê để truy hồi.

So Pfix−NP với Qfix−NP. Giữ giả thuyết dịch chung mạnh hơn phía photo chỉ khi tương quan Pfix dương và cao hơn Qfix với CI95 dương cho cả cosine và hit, kể cả bỏ cặp nguồn. Bootstrap 25 lớp photo ghép 10.000 lần seed 42, cố định các lớp truy vấn. Không nhận nếu phương sai bằng 0. Đo thêm CLIP → AR và NP → FP. Không suy ra tăng mAP từ tương quan. Nếu trượt, loại giải thích.

Tiền lệ Radovanović et al. JMLR 2010 trang 29 phân biệt lượt đúng và sai. Lin et al. CVPR 2025 NeighborRetr §3.2 hình 2 dùng phân bố lượt và huấn luyện. Đo thay đổi trên cùng ID khi đổi query ở từng miền. Không học hay dùng bộ nhớ truy vấn. https://www.jmlr.org/papers/volume11/radovanovic10a/radovanovic10a.pdf và https://openaccess.thecvf.com/content/CVPR2025/papers/Lin_NeighborRetr_Balancing_Hub_Centrality_in_Cross-Modal_Retrieval_CVPR_2025_paper.pdf
