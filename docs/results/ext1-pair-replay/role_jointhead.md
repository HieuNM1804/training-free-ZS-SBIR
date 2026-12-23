# Khi giữ nguyên từng head, việc cùng chọn vị trí có giúp truy hồi?

19/12/2026 · `research/shared-competition-readout` trên `4922e206` · ViT‑B/32, Kaggle T4, chỉ Sketchy Ext‑1 phát triển. [Kế hoạch](role_jointhead-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_jointhead.py) · [Kiểm tra tổng hợp](../../../experiments/ext1_pair_replay/check_role_jointhead.py) · [Đối chiếu](../../../experiments/ext1_pair_replay/role_jointhead_report.py) · [Bảng](role_jointhead.txt) · [NPZ](role_jointhead.npz).

**Giữ phát hiện về sự phụ thuộc giữa các head, loại phương án thay R.** Thử nghiệm dùng 14.179 sketch, 17.100 photo kể cả trùng. Mỗi ảnh sinh một vector từ 49 patch. Có thể dùng các số ngẫu nhiên để mô tả mô hình toán học, toàn bộ suy luận tính chính xác bằng đại số.

| Cùng phân phối attention biên | mAP | P@100 | mAP@200 | Thắng nguồn (%) |
|---|---:|---:|---:|---:|
| Độc lập |71,273|77,698|78,222|61,437|
| Cùng biến ưu tiên theo địa chỉ |72,643|78,330|78,824|62,166|
| R, cách gộp cũ |72,526|78,078|78,559|62,376|

Dùng chung biến thay cho độc lập giúp **+1,370 [0,920, 1,899] mAP** và **+0,729 [0,536, 0,912]** điểm phần trăm thắng ảnh nguồn. Mỗi chỉ số tăng ở 24/25 lớp. Ở mAP@200, tăng +0,602 [0,219, 0,973]. Hai điều kiện có cùng trung bình và cùng các moment riêng của từng head trước chiếu. Khác biệt duy nhất là kỳ vọng của các tích chéo. Điều này cho thấy sự phụ thuộc có ích trong phép đọc này. Chưa chứng minh đó là phụ thuộc vào hình dạng hay địa chỉ của đối tượng.

So với R, chênh mAP chỉ +0,117 [−0,235, 0,478], mAP@200 +0,265 [−0,028, 0,584], phân biệt nguồn **−0,210 [−0,348, −0,065]**. Không vượt ngưỡng đã đặt. CI95 ghép 25 lớp, 5.000 lượt seed 42, cố định gallery. Những lần thử trước trên cùng tập phát triển chưa được hiệu chỉnh.

## Lập luận và phạm vi

Khi giữ trọng số vị trí p của R và thay từng value bằng trung bình theo attention của chính head đó, đại lượng $m_i/p_i$ vẫn thay đổi theo i. Trung vị tỷ số phương sai của đại lượng này so với phương sai ban đầu là 0,231 ở sketch và 0,152 ở photo. Đây là hai phép can thiệp trong cùng ảnh, các tỷ số không phải phần trăm lỗi do nền hay tỉ lệ phương sai cộng được. Khi dùng đúng một lần chọn ở mỗi head, value hằng luôn cho phương sai 0. Kết quả cho thấy sửa tính chất này là chưa đủ để thắng R.

Với hai head có phân phối A và B, biến thời điểm đến s và t, xác suất cùng chọn i là $A_i/D(r_i)$ theo [ký hiệu đã khóa](role_jointhead-plan.md). Để chọn hai vị trí khác nhau i và j cần $r_j < t/s < r_i$. Đặt $u=t/s$. Mật độ chung sau đổi biến tỉ lệ $A_i B_j s\exp[-sD(u)]$. Lấy tích phân theo s từ 0 đến vô cùng cho $A_iB_j/D(u)^2$. D là tuyến tính trên từng đoạn giữa các tỷ số liền nhau, nên có thể tính tất cả các phần tử bằng một lần sắp thứ tự và lấy tổng tích lũy. Khi có tỷ số bằng nhau, đoạn dài 0 cho xác suất 0.

Đầu đọc dùng $Y$ là tổng value sau chiếu ở các vị trí được chọn. Giữ nguyên cách lấy căn có dấu và chuẩn Frobenius của R cho $\mathbb E[YY^\top]$. Chi phí bản cài đặt trực tiếp gồm ma trận 588 × 588 mỗi ảnh và 131.328 số lưu mỗi vector. Không dùng tên, gradient, sửa ảnh hoặc thống kê ngoài ảnh. Sai số biên lớn nhất trên Ext‑1 là 3,34 × 10⁻¹⁶ hoặc nhỏ hơn. Trên dữ liệu giả, kiểm tra trường hợp nhị phân, hoán vị, phân phối trùng, tách vị trí, value hằng và hai kỳ vọng so với mô phỏng 300.000 lượt. Sai lệch lớn nhất lần lượt 1,15 và 0,94 sai số chuẩn. Lần kiểm tra đầu phát hiện lỗi thứ tự hai trục batch và cặp head, đã sửa trước khi chạy Kaggle.

Giới hạn về tính mới nằm ở tiền lệ của [Gumbel-max dùng chung biến](https://proceedings.neurips.cc/paper_files/paper/2021/file/e143c01e314f7b950daca31188cb5d0f-Paper.pdf) và [bilinear pooling](https://openaccess.thecvf.com/content_iccv_2015/html/Lin_Bilinear_CNN_Models_ICCV_2015_paper.html). Phần thử nghiệm ở đây là giữ khớp tất cả phân phối biên của CLIP và đọc đủ các tích chéo giữa địa chỉ. Không dùng kết quả trên Ext‑1 để suy rộng sang tập khác.
