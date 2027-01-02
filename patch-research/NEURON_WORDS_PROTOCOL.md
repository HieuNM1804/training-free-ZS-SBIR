# Một đường truyền ủng hộ bao nhiêu từ?

[ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/ff73af253974e6144c4eddf896d3095a-Paper-Conference.pdf) và [neuron-support](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/eeb84702/experiments/neuron_support/experiment.json) gợi ý tách đường MLP áp chót qua từng head cuối. Giữ attention FP trên 49 patch. Mỗi đường phát một phân bố trên 32.875 từ theo cosine có dấu ×90. Xác suất chọn đường tỷ lệ với chuẩn đóng góp thực tế ở sketch.

Đo AP từ đứng đầu trong hạng 33–512 của Q, bỏ tên thật khi hậu kiểm [như trước](TAIL_CAPACITY_RESULTS.md). Đối chứng bằng FP, cộng vector trước khi chọn và tráo neuron trong mỗi head. Đo thắng cặp liền hạng. Chỉ thử truy hồi nếu CI95 chênh AP so FP và cộng trước dương ở cả hai split.
