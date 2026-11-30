# Đối chứng DualPrompt cho SBIR: tăng điểm nhưng novelty thấp

Cấu hình cố định tăng **1,35 / 1,87 điểm mAP** trên toàn bộ Sketchy Ext-1/Ext-2. Chưa đạt mục tiêu +4–5; không chọn đối chứng này làm contribution. Đây là thích nghi phần prompt của [DualPrompt, ICLR 2026](https://github.com/xiemk/DualPrompt), không tái lập đầy đủ paper.

| Cách đọc semantic | Ext-1 mAP / P100 | Ext-2 mAP200 / P200 |
|---|---:|---:|
| Baseline cùng cache | 75,342 / 77,098 | 72,687 / 71,100 |
| Discriminative + correlative, bằng nhau | 76,692 / 77,886 | 74,555 / 73,127 |
| Cộng embedding cùng các từ ngữ cảnh | 76,471 / 78,137 | 73,800 / 71,994 |

Các từ ngữ cảnh lấy từ tần suất CLIP cùng đề cử trên gallery không nhãn. Đây là **co-reporting**, chưa xác nhận vật thể thật cùng xuất hiện. Không dùng nhãn benchmark để xây prompt, không dùng thêm model, không gradient hoặc training. Không dò hyperparameter sau pilot. [Protocol](DUALPROMPT_SBIR_PROTOCOL.md).

Chênh lệch composition so với cộng embedding là +0,221 / +0,755 mAP. Bootstrap theo lớp của macro delta có khoảng 95% [−1,719; +2,337] / [−1,173; +2,815], chưa xác nhận lợi ích nhất quán giữa lớp. Pilot 768 sketch seed 42 cho delta +1,669 / +1,301; additive +1,136 / +2,069. Full và pilot khác thứ tự xếp hạng phương pháp ở Ext-2, nên không lấy pilot để tuyên bố composition vô ích hoặc có lợi ổn định.

Pilot correlative-only giảm −0,962 / −2,477; tráo danh sách context giữa các target giảm −3,634 / −2,901. Những kết quả này cho thấy danh tính context có tác động, nhưng không xác lập quan hệ nhân quả về ý định trong sketch, cũng không tự tạo novelty. Chưa chấm TU-Berlin.

Toàn bộ inference và đánh giá trên Kaggle offline hai T4. Ext-1 có 14.179 query và 17.100 ảnh; Ext-2 có 12.694 query và 12.552 ảnh. Encoder FP32, tham số frozen với hash trước/sau trùng nhau. Cache vừa dựng lại sau khi phiên cũ mất working directory; baseline full lệch mốc cũ khoảng −0,007 / +0,001 điểm. Pilot dùng các path đã lưu, không giả định cùng query với pilot cũ có thứ tự cache khác.

Kiểm chứng độc lập công thức AP theo rank khớp năm điều kiện pilot, sai số tối đa 2,384e-7. Lần đầu batch64 thay vì batch128 làm một số near-tie đổi thứ tự (~3,45e-5 AP tối đa); giữ log lỗi và sửa bằng batch giống phép đo gốc, không nới ngưỡng. Xây lại co-report matrix theo thứ tự gallery đảo ngược khớp từng bit. Full baseline cũng được kiểm chứng bằng công thức rank độc lập; hai điều kiện full còn lại dùng evaluator KD-SBIR gốc.

[Full Ext-1](results/dualprompt/remote-snapshot/sketchy_1-full.json) · [Full Ext-2](results/dualprompt/remote-snapshot/sketchy_2-full.json) · [Mã](../research/dualprompt/pilot.py) · [Per-query và log](results/dualprompt/evidence.zip). Archive SHA-256: `c9da8b5c6f12d17b742e46bc0135be20a7bd980d521aabced865fe23abc63257`.
