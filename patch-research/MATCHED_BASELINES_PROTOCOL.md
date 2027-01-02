# Mỗi can thiệp được đánh giá với đúng phương pháp gốc của nó

## So sánh chính

- Nhánh FP dùng cosine của hai thông điệp attention FP gốc. Mọi Δ của nhánh này đều trừ FP gốc cùng lần chấm, hoặc so hai cấu hình FP chỉ khác can thiệp đang xét.
- Nhánh P376 dùng Q, B, từ điển cố định 32.875 và hệ số 90. Mọi Δ của nhánh này đều trừ P376 gốc cùng lần chấm, hoặc so hai cấu hình P376 chỉ khác can thiệp đang xét. Không cộng lợi thế có sẵn của P376 so FP vào đóng góp mới.
- Với biến thể dựa trên bốn bản, so phần mới với bốn bản. Khi đối chiếu với gốc phải ghi rõ mức tăng toàn cấu hình. Giữ mốc FP ban đầu của dự án riêng. Không dùng mốc này để chứng nhận phương pháp phát triển từ P376 đạt +5.

## Can thiệp

Trên cùng sketch, tạo lại bốn đầu vào từ pixel, gồm hình gốc, hình gốc lật ngang, bản tô xám theo [quy tắc đã khóa](OPEN_DISTANCE_RESULTS.md) và bản tô lật ngang. Cùng một tensor pixel đi qua cả hai đầu đọc. Không chọn hướng theo AP, không thay đổi photo giữa các hàng cùng nhánh. Tính trung bình đều các điểm của các bản được chọn. Trong từng nhánh, chấm gốc, chỉ bản tô, gốc cùng lật, gốc cùng tô và cả bốn bản. Chỉ tô giúp kiểm tra phần thay thế một ảnh. Lấy trung bình hai thứ tự thêm lật và thêm bản tô để đo đóng góp mỗi thành phần. Không coi chênh bốn bản trừ chỉ tô là tác dụng riêng của lật.

Đo thêm trong nhánh P376 chênh của đọc chéo thật [E+A](HIDDEN_WORDS_RESULTS.md) khi đã dùng bốn bản, so đúng với bốn bản đủ từ và bù đều. Đối chiếu với điểm cũ trên cùng dữ liệu. Bảng này dùng 16 xác suất photo chính fp16 và dùng thêm giá trị thật tại các từ sketch đề cử, không phải bộ giải 64 byte. Không gán phép đọc qua từ cho FP thuần.

A100, training-free.ipynb, 10 worker đọc và xử lý sketch. Kiểm tra mã ảnh và thứ tự, so với các cache đã xác thực. Mỗi ảnh chỉ được so với đối tác và tài nguyên cố định. Dựng lại từ pixel khi thêm, bỏ, đảo, lặp và chèn các ảnh đứng đầu, kiểm tra cả khi thay sketch khác, sai số tuyệt đối dưới 2×10⁻⁴. KD-SBIR đủ các hàng, toàn bộ ảnh trùng giữ nguyên, seed 42 cho phá hòa và bootstrap ghép lớp 10.000 lần. Đo mAP@all, P@100 ở Ext-1 và mAP@200, P@200 ở Ext-2. Báo tỷ lệ trắng top 200 và hạng ảnh đúng đầu. Không đánh giá TU-Berlin. Đây là kiểm chứng đối chứng và quy thuộc đóng góp, không phát triển phương pháp mới.
