# P237 • Độ nhạy trên Sketchy Ext1 và Ext2

Đã chấm toàn bộ 14.179 sketch × 17.100 ảnh Ext1 và 12.694 sketch × 12.552 ảnh Ext2 trên hai T4 Kaggle. Dùng checkpoint và mã hóa P236, từng sketch một, không lưu đặc trưng sketch, không tăng cường dữ liệu hay lọc trùng. Mỗi hàng có cùng K cho hai phía. Trọng số trên K token đầu mỗi phía là exp(β × logit) × rank^(-α), rank từ 1. Chuẩn hóa theo L1 cho dot và L2 cho cosine. T = 1/β.

- `k.csv` giữ β = 100 và α = 0. Mốc đủ 32.875 token lấy từ P236, cột ties của mốc này để nan. `choice.json` chọn K theo trung bình đều mAPall Ext1 và mAP@200 Ext2, lần lượt 32.875 cho dot và 256 cho cosine.
- `temperature.csv` giữ K đã chọn, quét β khi α = 0 và quét α khi β = 100. Các cột AP, P và ties tính bằng %. Ties là tỷ lệ cặp liền nhau đồng điểm sau phép đổi điểm FP32 của KD trong danh sách chấm AP. Với β rất nhỏ, dot bị ảnh hưởng mạnh bởi làm tròn và đồng điểm. Không diễn giải các hàng này như ảnh hưởng thuần túy của phân phối.
- `summary.json` báo độ lệch theo điểm phần trăm so với cùng metric ở mốc đủ token β = 100. Khoảng 95% lấy từ 10.000 lần bootstrap ghép cặp theo lớp với seed 237. Tuning trực tiếp trên hai tập đánh giá nên kết quả mang tính khảo sát. Chưa hiệu chỉnh cho chọn tốt nhất trong nhiều phép thử.
- `sensitivity237k2` và `sensitivity237t` lưu các khối kết quả NPZ, metadata và SHA256. Thư mục 0 là Ext1, 1 là Ext2. Trục thứ hai của x lần lượt là toàn bộ hàng dot rồi cosine theo thứ tự CSV (trừ hàng kế thừa P236). Trục cuối là AP, precision, ties dạng tỷ lệ. y là chỉ số lớp. Chạy `report.py` với PYTHONPATH trỏ đến `.review` và thư mục mã P236 để tổng hợp. `sensitivity237k.tgz` là bản thử đã dừng trước khi chấm, không dùng làm kết quả.

Dot tốt nhất ở β = 90 với trung bình 74,964. β = 100 đạt 74,911 và cao hơn trên Ext1. Cosine tốt nhất ở β = 48 đạt 71,943. Mọi α dương đã thử đều làm giảm trung bình so với α = 0 ở β = 100.
