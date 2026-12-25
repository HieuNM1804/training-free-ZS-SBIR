# P167 · Sai khác giữa các bản vẽ chiếm ưu thế trong lỗi ở cuối bảng của fixed-prefix

Với ảnh đúng sau hạng 1.000, Q chiếm 61.44 [54.19, 68.17]% mức giảm biên FP so với C. Ở CLIP gốc, N lớn nhất. Mỗi bảng chọn cặp lỗi riêng. Không suy ra FP làm tăng nhiễu của sketch từ việc so hai tỷ trọng. Cần đo trên toàn bộ cặp không điều kiện hóa theo lỗi.

|Đầu đọc|Q|P|N|I|Đảo khi đổi bản vẽ cùng nguồn|Khác nguồn|
|---|---:|---:|---:|---:|---:|---:|
|CLIP|19.84|26.54|46.00|7.62|32.15|37.89|
|NP|52.19|18.10|14.97|14.74|59.60|69.57|
|FP|61.44|14.90|9.88|13.79|65.34|75.11|
|Psham|62.52|15.58|8.62|13.27|65.25|74.19|

Bốn cột đầu là phần trăm chênh lệch có dấu giữa biên tham chiếu và biên quan sát, sau khi lấy trọng số AP. Hai cột sau là phần trăm tổn thất. H1–H3 đạt trên Psham. H4 trượt vì chênh 8.93 [6.93, 11.06] điểm phần trăm, chưa vượt ngưỡng 10. Tỷ lệ thiếu 0.017%. Kết quả toàn bảng đảo chiều P so với N. Giữ riêng phân tích theo hạng.

Cùng 56.716 hàng cosine P166. Đối chiếu E và qMean trên bốn cấu hình và hai vùng hạng sai khác dưới 0,001 điểm phần trăm. Chỉ evaluator đọc các quan hệ sau khi xếp hạng. Đổi bản vẽ ở đây gồm cả thay đổi chi tiết hình, không cô lập phong cách. [StyleMeUp, CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Sain_StyleMeUp_Towards_Style-Agnostic_Sketch-Based_Image_Retrieval_CVPR_2021_paper.pdf) đã đo biến thiên thứ hạng theo bản vẽ. Phần đang kiểm tra là cơ chế của CLIP đóng băng. [Khóa](plan.md) · [CI95](decision.json). Chạy lại check.py với agg.npz.
