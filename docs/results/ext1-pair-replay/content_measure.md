# Giảm khối lượng attention tới ô lặp làm giảm AP ở cả 25 lớp

18/12/2026 · Sketchy Ext‑1 phát triển · research/patch-content-measure tại e04f01ef · Kaggle Tesla T4. [Giả thuyết](content_measure-plan.md) · [MVP](../../../experiments/ext1_pair_replay/content_measure.py) · [Dữ liệu](content_measure.npz) · [Kiểm tra CPU](../../../experiments/ext1_pair_replay/content_measure_report.py) · [Bảng](content_measure.txt)

Giữ nguyên các ô và vị trí nhưng trừ log số lần lặp nội dung RGB trong logit của mỗi key ở 11 block đầu trên sketch. Mỗi ảnh dùng đúng một lượt encoder cho mỗi điều kiện. Đầu đọc R và 17.100 photo giữ nguyên. Tái lập attention và value của R không sai khác trên cả 14.179 sketch. Trung vị 33/49 ô trắng, 6 sketch có lặp thêm nội dung khác trắng.

| Chỉ số | Gốc | Can thiệp |
|---|---:|---:|
| Attention từ ô có nét đến nội dung lặp ở block 1 (%) | 31,82 | 2,85 |
| Cùng phép đo ở block 11 (%) | 33,84 | 7,46 |
| mAP | 72,526 | 69,357 |
| P@100 | 78,078 | 74,922 |
| Chênh AP phía nhiều ô trắng trừ phía ít, cùng nguồn | −2,565 | −3,255 |

Mức đổi mAP −3,168 [−4,347, −2,140], giảm ở 25/25 lớp. Ở 2.032 truy vấn khó, mức đổi −0,990 [−2,159, 0,051]. Chênh lệch ghép nguồn xấu đi 0,690 [0,181, 1,256]. Bootstrap ghép 5.000 lượt trên 25 lớp truy vấn seed 42. Tỷ lệ thắng 99 nguồn còn lại, cân nguồn, giảm 0,879 điểm phần trăm.

**Loại.** Can thiệp đã hạ attention vào ô lặp đúng như dự kiến và gây hậu quả ngược dự đoán về retrieval. Ảnh thưa có thể thiếu thông tin ngay từ đầu. Các ô cùng màu ở các vị trí khác nhau có thể phục vụ những tính toán khác nhau sau khi cộng vị trí và truyền ngữ cảnh. Chưa xác định được vai trò cụ thể từ phép thử đồng thời 11 block. Không dò hệ số hoặc chọn block để cứu MVP.
