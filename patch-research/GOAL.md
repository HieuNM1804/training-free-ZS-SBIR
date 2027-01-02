# Mục tiêu nghiên cứu training-free ZS-SBIR trên CLIP ViT-B/32

Cập nhật ngày 02/01/2027 theo quyết định loại gallery diffusion. Mục tiêu là cải thiện khả năng nhận ra sự tương ứng giữa nét vẽ của một sketch và nội dung của từng photo. **Dừng phát triển gallery diffusion và mọi cách truyền bằng chứng từ photo mạnh sang photo yếu.** Các kết quả cũ chỉ giữ làm lịch sử và đối chứng ngoài phạm vi.

## Điều kiện để tính kết quả chính

- **Bỏ TTA.** Chỉ dùng một đầu vào gốc cho mỗi sketch và mỗi photo sau tiền xử lý chuẩn. Không tạo thêm bản lật, tô, crop, che hay biến đổi ảnh để kết hợp khi suy luận. Chỉ tính mức tăng của phương pháp trên cùng đầu vào. Các lượt dùng TTA trước đây chỉ lưu làm lịch sử.
- Một cấu hình duy nhất phải tăng ít nhất **5 điểm mAP tuyệt đối so với FP trên từng split**, Sketchy Ext-1 mAP@all và Ext-2 mAP@200. Tính chênh lệch từ điểm chưa làm tròn trên cùng gallery và cùng evaluator KD-SBIR. Không đặt ngưỡng 80. Giữ tất cả ảnh, kể cả bản trùng.
- Dùng OpenAI CLIP ViT-B/32 đóng băng. Có thể dùng thông tin ảnh, patch và text encoder của cùng checkpoint. Không thêm mô hình, không huấn luyện, không dùng gradient. Xử lý từng sketch độc lập. Chỉ dùng nhãn khi đánh giá, kể cả khi phân tích lỗi.
- Phương pháp chính chấm trực tiếp bằng `s(sketch, photo; tài nguyên cố định)`. Ảnh khác trong gallery đích chỉ là ứng viên cạnh tranh khi sắp hạng. Có thể lập chỉ mục độc lập cho từng photo và cho hai ảnh trong cặp tương tác. Không dùng sketch khác, tên lớp đích hoặc phản hồi từ danh sách kết quả.
- Loại diffusion, lan truyền điểm qua đồ thị, gộp đặc trưng hoặc xác suất của ảnh lân cận, mở rộng truy vấn bằng photo đứng đầu và các cách tương đương, kể cả khi tính sẵn ngoại tuyến. Không dùng các bước này để tăng điểm chính, cứu truy vấn khó hoặc chọn cấu hình.
- Để phân biệt tác dụng đối sánh với thích nghi theo tập ảnh, báo riêng các phép dùng từ điển, thống kê, tâm nhóm hoặc bảng tra suy ra từ chính gallery đích. Chúng có thể không dùng diffusion nhưng vẫn phụ thuộc ảnh khác. Điểm dùng để xác nhận cơ chế chính phải tái hiện được với tài nguyên cố định độc lập với gallery đích.

## Báo cáo theo đúng baseline

Với thay đổi trên FP, tính ΔmAP so với FP gốc. Với thay đổi trên P376, tính ΔmAP so với P376 gốc. Để đo riêng một thành phần, giữ các bước khác như nhau và trừ cấu hình ngay trước khi thêm thành phần đó. Ghi rõ tên baseline, điểm tuyệt đối và chênh lệch trên từng split, dùng cùng evaluator và cùng dữ liệu.

Mốc FP gốc trong mục tiêu ban đầu dùng để theo dõi toàn dự án. Phần lợi thế P376 vốn có không được tính vào mức cải thiện của nhánh P376. Chỉ báo tăng 5 điểm trên một nhánh khi phương pháp hơn đúng baseline của nhánh ấy ít nhất 5 điểm trên từng split.

## Kiểm tra trực tiếp

Chấm một cặp khi chỉ có một photo rồi chấm lại khi thêm, bỏ, nhân bản và đảo thứ tự các photo khác, kể cả ảnh có điểm cao. Dựng lại mọi bước phụ thuộc đầu vào mỗi lần, kiểm tra cả khâu lập chỉ mục. Điểm của cặp đang xét phải giữ nguyên trong sai số số học đã công bố. Hạng tuyệt đối có thể đổi khi có thêm ứng viên. Thay đổi các sketch khác cũng không được làm đổi điểm. Kiểm tra cùng checkpoint, tiền xử lý, quy tắc phá hòa và evaluator cho mọi đối chứng.

## Đóng góp và hướng tiếp theo

FP là mốc định lượng. P376 là đối chứng mạnh đã có, chấm từng ảnh qua một từ điển CLIP cố định. Không nhận lại P376 hay mức tăng sẵn có của nó làm đóng góp mới. Ưu tiên một cơ chế gọn. Đối chiếu tài liệu gốc, chỉ ra phần mới cho sketch–photo, nêu dự đoán có thể bác bỏ và đo ablation với đối chứng cùng điều kiện. Vượt mốc điểm riêng lẻ chưa đủ để kết thúc nghiên cứu.

Ưu tiên phân tích các sketch mà FP tìm được ảnh đúng nhưng P376 bỏ sót và chiều ngược lại. Tách lỗi từ nét bị lược bỏ, cách đọc patch và từ gây nhầm trên chính cặp ảnh bằng đối chứng có kiểm soát trước khi đề xuất cơ chế. Báo thêm P@100, P@200 tương ứng, tỷ lệ không có ảnh đúng trong top 200 và hạng ảnh đúng đầu tiên. Đây là chỉ số chẩn đoán. Hai mốc mAP chính giữ nguyên.

## Cách thực hiện

Tự phân tích kết quả đã có, đặt từng giả thuyết, chốt đối chứng trước khi chạy, loại hướng thất bại và quyết định bước tiếp theo. Chạy qua `training-free.ipynb`, ưu tiên A100 khi đã kết nối, tận dụng GPU và worker theo tài nguyên thực có, giữ tính độc lập của từng truy vấn. Với mỗi thí nghiệm, lưu mã, cấu hình, seed, kết quả kiểm chứng, độ bất định ghép theo lớp và giới hạn. Commit và push kèm mô tả sau từng lần hoàn tất, kể cả kết quả âm. Xác minh commit trên Git từ xa. Không đẩy dữ liệu gốc, trọng số, cache hay khóa truy cập.

Hai split Sketchy đã được dùng để phát triển. Không tinh chỉnh trên TU-Berlin. Khóa cấu hình và kiểm tra tái lập trước khi đánh giá chuyển giao. Chỉ kết luận đạt mục tiêu khi có đủ bằng chứng về điểm, tính mới và khả năng tái lập.

## Các kết quả được phân loại lại

| Thí nghiệm đã chạy | Ext-1 mAP@all | Ext-2 mAP@200 | Vai trò từ 02/01/2027 |
|---|---:|---:|---|
| [FP](WORD_GEOMETRY_RESULTS.md) | 69,16 | 64,69 | Mốc so sánh trực tiếp |
| [P376 với 32.875 token CLIP cố định](patchstudy/word_precise.py) | 76,44 | 75,32 | Đối chứng trực tiếp, đã có trước |
| [Q, 256 từ, chấm vector độc lập](MISSED_INTENTS_RESULTS.md) | 81,31 | 76,37 | Chọn 256 từ theo tần suất trên gallery đích, tách riêng |
| [Hai ID, bỏ đồ thị](INDEPENDENT_ADDRESS_RESULTS.md) | 79,94 | 75,64 | Dùng thống kê từ và nhóm photo, tách riêng |
| [QG](COUNTEREVIDENCE.md) | 84,05 | 77,65 | Gộp phân bố từ của 200 photo khác, loại khỏi hướng phát triển |

Trong [lần chấm lại cùng dữ liệu và cùng đầu vào](MATCHED_BASELINES_RESULTS.md), mốc tăng 5 điểm là 74,159 và 69,692 cho nhánh FP, 81,442 và 80,322 cho nhánh P376. Theo [thống kê truy vấn](MISSED_INTENTS_RESULTS.md), tỷ lệ không có ảnh đúng trong 200 kết quả của P376 là 7,03% và 5,29%, so với 3,51% và 2,60% của FP. Các hàng trong bảng là đối chứng đã có trước.
