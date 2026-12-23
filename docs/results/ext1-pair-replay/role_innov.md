# Kiểm tra mức đóng góp của attention cuối qua MLP

23/12/2026 · `research/attention-conditioned-write` trên `4922e206` · Ext‑1 phát triển, ViT‑B/32 đóng băng, B1 trên T4 0 và Z trên T4 1. Giữ 14.179 sketch và 17.100 photo kể cả trùng. Bootstrap ghép 25 lớp, 5.000 lượt seed 42, gallery cố định.

[Thiết kế](role_innov-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_binnov.py) · [Số liệu](role_innov.txt) · [Đối chứng hình học](role_splitnull-plan.md) · [Kết quả](role_splitnull.txt) · [Chẩn đoán trước](role_timeanchor.md).

Với x và r là CLS photo trước và sau attention cuối, F là MLP gồm LayerNorm đầu vào. Đặt u = F(x), v = F(r) − u. Thử duy nhất r + v làm biểu diễn trước bước chiếu cuối. Phép đo dùng đúng từ điển, đầu đọc và sketch của từng hệ. Một lượt bổ sung MLP trên CLS, không có tham số tự do. Chi phí tăng ở bước trích xuất từng photo. Nhãn chỉ phục vụ đánh giá.

| Trạng thái photo | B1 | Z |
|---|---:|---:|
| Gốc r + u + v |68,803|75,101|
| r |69,223|72,164|
| r + v |68,767|63,886|
| r + u |68,287|67,885|
| Gốc trừ hoán vị kênh u |68,385|69,416|

**Loại r + v**. So với gốc, B1 −0,036 [−0,867, 0,892], Z −11,215 [−15,308, −7,293]. Phép trừ hoán vị giữ chuẩn của u nhưng có thể đổi góc với r và F(r).

Tương tác AP bằng gốc cộng r rồi trừ hai hàng riêng. Trên Z là 15,493, trên B1 là 0,971. Kiểm tra hậu nghiệm bằng cách giữ phần chiếu của u lên không gian sinh bởi vector toàn 1, r và F(r), thay hướng phần trực giao bằng hướng ngẫu nhiên cùng chuẩn. Tính lại v để giữ nguyên tổng. Sai số tối đa ma trận Gram trước ép về float32 là 3,27 × 10⁻¹³. Mỗi ảnh một mẫu ngẫu nhiên, seed 42.

Ở Z, tương tác đối chứng là 15,697, chênh thực trừ đối chứng −0,204 [−2,576, 2,140]. Ở B1, đối chứng là 7,881 và chênh −6,910 [−8,180, −5,918]. Loại cách giải thích tương tác lớn bằng hai chức năng riêng. Không kết luận tương đương. Không dùng đối chứng ngẫu nhiên trong phương pháp.
