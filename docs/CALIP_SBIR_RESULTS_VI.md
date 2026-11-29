# CALIP cho SBIR: novelty thấp, lợi ích quá nhỏ

Đã triển khai phương trình zero-shot CALIP trên CLIP ViT-B/32 và bộ 601 từ công khai. Mọi inference, chấm điểm và kiểm tra số học chạy trên Kaggle offline hai T4. Không gradient, training, cache giữa các query hoặc thay checkpoint. Đây là đối chứng prior art, không phải contribution mới.

| Cấu hình hai phía | Ext-1 delta mAP | Ext-2 delta mAP |
|---|---:|---:|
| beta2=1, beta3=0,01, cấu hình chính | +0,329 | -0,073 |
| beta2=0,1, beta3=0,001 | +0,039 | +0,042 |
| beta2=2, beta3=0,01 | +0,447 | -0,305 |
| Attention đồng đều, beta2=1, beta3=0,01 | +0,079 | -0,214 |

Pilot dùng cùng 768 query seed 42 trên mỗi split, toàn gallery 17.100/12.552 ảnh và evaluator KD gốc. Baseline mAP là 76,4591/71,6336. Chấm đủ lưới beta2={0,1;1;2}, beta3={0,001;0,01;0,1}, query-only và hai phía. Một cấu hình tăng khoảng 0,04 trên cả hai split; mức này quá nhỏ so với mục tiêu 4–5 điểm. Không mở rộng dò tham số và không chấm TU.

Native readout khớp embedding gốc dưới 1e-6; SHA-256 tham số trước/sau inference trùng nhau. Có 44 điều kiện AP/precision/delta được đối chiếu với tensor từng query. Kiểm tra ban đầu dùng ngưỡng tuyệt đối 1e-4 cho logit FP32 đã thất bại với sai khác 2,2888e-4. Hai cách viết phương trình được tính lại ở FP64 và khớp tới 1,1369e-13. Đối chiếu FP32 với tham chiếu FP64 dùng rtol=1e-5, atol=1e-5; ghi lại cả ngưỡng cũ thất bại, không xóa bằng chứng.

Mã chính thức CALIP dùng classification và có cấu hình RN101; bản này giữ ViT-B/32, dùng từ công khai thay tên lớp đích, và thay bộ đọc semantic theo query-only hoặc hai phía. Không gọi đây là tái lập toàn bộ kết quả paper. [Mã nguồn prior art](https://github.com/ZiyuGuo99/CALIP) · [Protocol](CALIP_SBIR_PROTOCOL.md) · [Kiểm chứng](results/calip-sbir-control/remote-snapshot/verification.json).

Quyết định: giữ làm đối chứng novelty thấp, không dùng attention/fusion của CALIP làm contribution. Mục tiêu method mới và +4–5 mAP vẫn chưa đạt. Archive SHA-256: `235d92bcbe52c571d75058e48af82eef47a01cc37b974fc38069cfb17e22b640`.
