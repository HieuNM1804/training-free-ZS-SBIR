# DCLIP: mô tả công khai chưa cải thiện retrieval đáng kể

Đối chứng novelty thấp theo [DCLIP, ICLR 2023](https://openreview.net/forum?id=jlAjNL8z5cs); không chọn làm contribution. Ghép chính xác 179/601 từ với tên trong corpus ImageNet công khai, không dùng tên lớp benchmark để chọn mô tả. Mỗi miền mã hóa 1.424 câu; các từ còn lại giữ prompt gốc. Trung bình cosine từng mô tả, không chuẩn hóa lại vector trung bình.

Pilot 768 query cùng danh sách path đã lưu, toàn gallery 17.100/12.552 ảnh; CLIP B/32 đóng băng. Mọi thực nghiệm chạy Kaggle offline hai T4, không gradient/training. Phiên Kaggle reset trước khi job đầu hoàn tất; đã phục hồi cache từ dữ liệu/checkpoint gắn sẵn, xác minh path rồi chạy lại. Baseline sau phục hồi khớp pilot trước.

| Điều kiện | Ext-1 mAP | Δ | Ext-2 mAP@200 | Δ |
|---|---:|---:|---:|---:|
| Semantic | 74,054 | — | 74,645 | — |
| DCLIP hai miền, chính | 73,623 | −0,431 | 74,877 | +0,232 |
| Chỉ sketch | 73,634 | −0,420 | 74,793 | +0,148 |
| Chỉ photo | 73,698 | −0,356 | 74,819 | +0,174 |
| Hoán vị nhóm mô tả | 73,469 | −0,585 | 74,565 | −0,080 |
| Chỉ đổi norm theo bank mô tả | 73,256 | −0,798 | 74,827 | +0,182 |
| Chuẩn hóa lại vector trung bình | 72,414 | −1,640 | 73,031 | −1,614 |

Sai số chuẩn paired theo query của mức tăng chính: 0,216/0,236 điểm. Chưa có mức tăng đáng kể hoặc ổn định trên hai split; không mở full run/TU-Berlin. Chênh với hoán vị không đủ để gọi là một cơ chế cross-domain mới. Độ phủ chỉ 179 từ giới hạn kết luận; không suy rộng thành phủ định toàn bộ DCLIP. Hoán vị giữ tổng số mô tả nhưng không giữ số mô tả của từng từ.

Kiểm chứng: mean-of-cosines và nhân vector trung bình khớp dưới 2,99e-8; từ không có mô tả khớp bank gốc dưới 2e-6; hash tham số CLIP trước/sau bất biến. Mọi AP/precision được replay bằng công thức rank độc lập: sai lệch tối đa 2,39e-7/5,97e-8. Source/bank/path kiểm tra khớp.

[Protocol](DCLIP_SBIR_PROTOCOL.md), [verification](results/dclip-description/remote-snapshot/verification.json), [nguồn](../research/dclip/pilot.py). SHA-256 archive `fe3af61fd11afafd895dd7c0fe3aad4d86dc87a49407da2329d01b209eaf00b8`. Mục tiêu mới cho phép hai method có novelty và ablation riêng, hướng đến khoảng 80/77/80; kết quả này chưa đáp ứng mục tiêu và không được nâng thành contribution.
