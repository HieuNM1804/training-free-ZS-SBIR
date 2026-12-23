# Cân bằng đóng góp patch bằng Generalized Max Pooling

**Loại ứng viên.** Tại điểm đã khóa, ưu tiên các ô có nhiều attention giúp tăng 2,688 điểm so với GMP dùng thước đo đều trên 49 ô [1,680, 3,917]. Điểm tuyệt đối chỉ đạt 18,321 mAP, kém 50,838 điểm [−55,551, −45,387] so với đầu đọc fixed-prefix ban đầu.

| Trường hợp | Ma trận hệ chuẩn | Vế phải | mAP | P@100 | Nguồn trong top 10 (%) |
|---|---|---|---:|---:|---:|
| Fixed-prefix | $I$ | $X^\top D\mathbf 1$ | 69,159 | 76,854 | 3,759 |
| GMP đều | $X^\top X+I$ | $X^\top\mathbf 1$ | 15,633 | 21,757 | 0,197 |
| GMP đổi vế phải | $X^\top X+I$ | $X^\top D\mathbf 1$ | 57,397 | 71,487 | 2,236 |
| GMP theo attention | $X^\top D X+I$ | $X^\top D\mathbf 1$ | **18,321** | **24,367** | **0,275** |

Tất cả kết quả chỉ trên Sketchy Ext‑1, 14.179 truy vấn, 17.100 photo gồm mọi bản trùng và cùng cosine. Các biểu diễn được chuẩn hóa L2 ở cuối. Ký hiệu theo [kế hoạch và công thức đã khóa](gmp-protocol.md). Mỗi dòng dùng cùng X, gồm 49 thông điệp đã quy về cùng đơn vị năng lượng. GMP đều tái lập toán tử trong [bài gốc](https://arxiv.org/abs/1406.0312) trên X, không tái lập bộ đặc trưng hay benchmark của bài đó. Mức điều chuẩn 1 được cố định cho phép thử này.

## Bài học từ đối chứng

Giữ ma trận của GMP đều và thay vế phải bằng tín hiệu fixed-prefix tăng 41,764 mAP [36,693, 46,363]. Cùng vế phải đó, đưa khối lượng attention vào cả ma trận làm giảm 39,076 [−43,419, −34,154]. So với fixed-prefix, cả việc đưa ma trận không trọng số vào cũng giảm 11,762 [−14,145, −9,355]. Khi mục tiêu của hệ là cho mọi patch có cùng đáp ứng với vector toàn ảnh, patch đáng chú ý nhận trọng số lớn trong cả hai vế. Hệ có thể triệt tiêu một phần ưu tiên mà attention đã tạo ra. Các đối chứng xác định vị trí gây giảm điểm trong công thức. Chưa thể kết luận mọi dạng lặp thông tin đều tốt hoặc mọi cách dùng GMP cho SBIR đều kém.

Chênh lệch ứng viên so với mốc lịch sử có ảnh seen là −51,068 [−56,792, −44,373], so với B1 đã sửa là −50,482 [−56,812, −43,415]. So sánh sau khi chấm, không dùng các mốc đó khi trích đặc trưng. Bootstrap cụm 25 lớp ghép cặp 5.000 lượt, seed 42, giữ nguyên trọng số theo truy vấn và gallery. Dừng theo quy tắc, không dò hệ số điều chuẩn hay ghép với CSA.

## Kiểm chứng

Kaggle 2 × Tesla T4. Lượt đầu dừng ở lời gọi giải hệ vì môi trường CUDA không có kernel phù hợp cho phép giải theo lô. Lượt hoàn tất dùng NumPy trên CPU của **chính phiên Kaggle** cho hệ tuyến tính, còn GPU tính các ma trận, đặc trưng và cosine. Kiểm tra nghiệm của hệ 49 chiều với hệ 512 chiều trên ba ảnh đầu mỗi miền, chia một thông điệp thành hai phần giữ khối lượng, kiểm tra một ảnh tách khỏi batch. Số dư cực đại của phương trình chuẩn trên toàn bộ ảnh dưới $1,26\times10^{-14}$. Sai số lớn nhất khi dựng lại fixed-prefix dưới $1,35\times10^{-7}$. Dùng vector gốc đã kiểm chứng để chấm đối chứng, cho AP, P@100 và hạng nguồn khớp từng truy vấn.

Nhánh thử research/sbir-mass-gmp, mã nền e04f01ef40504c31c564b8cfdf6853175ac83488. Mã thăm dò và các lượt thử chỉ lưu cục bộ. Có thể chạy lại theo [quy trình](reproduce-transfer.md).

[Trích đặc trưng](../../../experiments/ext1_visual_error_audit/mvp/gmp.py) · [Xếp hạng](../../../experiments/ext1_visual_error_audit/mvp/gmp_eval.py) · [Kết quả](gmp.csv) · [Đối chứng](gmp-contrasts.csv) · [Bản kê cơ sở](results/gmp-base.json) · [Bản kê thích nghi](results/gmp-transfer.json)
