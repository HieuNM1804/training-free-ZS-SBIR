# AP và phân biệt nguồn thay đổi cùng bản vẽ hay chỉ cùng nguồn?

18/12/2026 · Sketchy Ext‑1 phát triển · research/within-source-tradeoff · 4922e206 · CPU dùng số liệu đã chấm trên T4. Không chấm thêm tập nào. Phân tích sau chấm, không đổi kết quả.

Đo đồng thời a = AP(z) − AP(đối chứng) và b = W(z) − W(đối chứng). W là tỷ lệ thắng 99 ảnh khác cùng lớp có nguồn. Chính là R, đối chứng có cùng hướng từ là h và từ điển nhỏ W₀. AP dùng evaluator gốc. W của z, h và W₀ chia đôi hòa sau ánh xạ điểm. R dùng thứ tự evaluator đã lưu. Kiểm tra độ nhạy khi tính mọi hòa ở z là thắng hoặc thua. Cân đều truy vấn để thống nhất với mAP.

Giả thuyết mất nguồn tập trung trên chính bản vẽ được tăng AP. Đặt A=1[a>0], B=1[b<0]. Đo E[AB], E[AB] − E[A]E[B], rồi E[AB] − E[E(A|s)E(B|s)] với s là nguồn. Số hạng cuối đối chiếu mọi hoán vị b giữa các bản vẽ cùng ảnh nguồn, giữ nguyên hai phân phối biên riêng cho từng nguồn. Kiểm tra cả tương quan giữa a và b sau khi trừ trung bình trong nguồn và phần tổng tăng AP dương đi kèm b âm. Chỉ giữ giả thuyết nếu hiệu sau ghép dương và tương quan âm qua hai CI95 cho R. Báo h và W₀ để định vị nguyên nhân, không dùng để chọn cấu hình. Bootstrap ghép 25 lớp, 5.000 lần seed 42. Không dùng phép kiểm như bằng chứng nhân quả.
