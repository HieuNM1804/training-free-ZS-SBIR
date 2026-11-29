# Checkpoint prior art và chẩn đoán, 30/11/2026

**Mục tiêu method mới với novelty độc lập và tăng 4–5 mAP chưa đạt.** Không có ứng viên nào trong checkpoint này được nâng thành contribution. Mọi inference và tính toán thực nghiệm chạy trên Kaggle offline; không gradient, training, thay checkpoint hoặc chia sẻ trạng thái giữa sketch. Các commit chỉ ở local, không push.

| Công việc | Kết quả kiểm chứng | Quyết định |
|---|---|---|
| TCA độc lập từng sketch, FP32 | Drop 0,1 giảm 0,93/0,84 mAP trên pilot | Giữ đối chứng âm; không dò thêm tỷ lệ |
| FreeCP một phần, không LLM/contour | Ngưỡng 0,01 giảm 1,16/1,40; kém giữ cùng số từ theo logit | Không phát triển bước sàng lọc này |
| CALIP theo phương trình zero-shot | Cấu hình chính +0,33/-0,07; cấu hình nhẹ +0,04/+0,04 | Lợi ích quá nhỏ; novelty thấp |
| Phóng cache 224 và nội suy vị trí | 320 giảm 10,86/9,32; 448 giảm 22,78/20,46 | Không hỗ trợ cách này; chưa kiểm tra được mất chi tiết raster |
| WaffleCLIP qua 5 seed mô tả | Pilot trung bình +0,69/+0,70 | Giữ prior art, không chọn seed tốt nhất |
| Phân rã WaffleCLIP full | Ext-1 chủ yếu từ gallery; Ext-2 chủ yếu từ query | Không quy cùng một nguyên nhân cho hai split |
| Oracle chọn 4 bộ đọc WaffleCLIP | Trần full +1,763/+3,089 | Bộ chọn 4 phương án cố định không đủ đạt mục tiêu |

Các hàng pilot dùng 768 query mỗi split; không thay cho full benchmark. Hai hàng phân tích WaffleCLIP full dùng đủ 14.179/12.694 query và gallery 17.100/12.552. Oracle dùng nhãn chỉ sau khi hình thành thứ hạng, không phải thuật toán triển khai. Trần chỉ áp dụng đúng bốn bộ đọc đã đo.

TCA FP16 không vượt kiểm tra độc lập batch; đã lưu thất bại và chạy lại FP32. CALIP kiểm tra logit FP32 ban đầu vượt ngưỡng tuyệt đối; hai công thức được xác nhận khớp FP64 tới 1,14e-13. Toàn bộ file sketch trong cache có kích thước 224, nên thí nghiệm tăng lưới không đo được thông tin độ phân giải gốc. Những giới hạn này được giữ trong báo cáo, không bỏ đi để làm kết quả đẹp hơn.

Mã và chứng cứ trong các báo cáo: [TCA](TCA_SBIR_RESULTS_VI.md), [FreeCP](FREECP_PARTIAL_RESULTS_VI.md), [CALIP](CALIP_SBIR_RESULTS_VI.md), [lưới token](TOKEN_GRID_RESULTS_VI.md), [WaffleCLIP attribution](WAFFLE_ERROR_ATTRIBUTION_VI.md), [seed robustness](WAFFLE_SEEDS_RESULTS_VI.md). Các nhánh kế thừa nối tiếp toàn bộ artifact; worktree hiện tại chứa mọi báo cáo trên.

Để chọn method chính vẫn còn thiếu: cơ chế mới thống nhất, bằng chứng xác định lỗi cross-domain có thể sửa, phân biệt rõ với prior art, và kết quả full tăng khoảng 4–5 mAP. Không lấy việc triển khai nhiều đối chứng, vượt verifier hoặc can thiệp sâu làm bằng chứng thay thế các yêu cầu này. Goal giữ active.
