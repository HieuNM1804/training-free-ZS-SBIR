# Mỗi phía đề cử một tên, cả hai cùng trả lời một phép so sánh

[Phân bổ phần mất](ERROR_TRIAD_RESULTS.md) đo 13,26 / 6,90 điểm mất ở độ sâu chính thuộc các cặp mà cả ba ảnh đều phân biệt được đúng hai tên. Mức này dùng tên thật và ảnh đối thủ sau chấm. Khi suy luận độc lập, không có cả hai. Câu hỏi là liệu bản thân sketch và một photo có đề cử được những so sánh hữu ích hay không. [P505](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/research/image-text/image-text/P505/README.md) cho thấy 32 từ đầu vẫn có từ thay thế hữu ích ở một số trường hợp ngay cả khi bỏ tên thật.

## Phép thử duy nhất

Dùng Q sketch, B photo, cùng 32.875 từ và hệ số 90 của P376. Gọi q và p là hai phân bố. Chọn độc lập i từ 32 từ đầu của q và j từ 32 từ đầu của p, tỷ lệ theo xác suất gốc bên đề cử, chuẩn hóa riêng. Phá hòa theo ID. Không lấy mẫu, tính đúng tổng 1.024 trường hợp.

Nếu i=j, chấp nhận với xác suất 1. Nếu khác nhau, hỏi mỗi ảnh chọn giữa cùng i và j, độc lập, theo xác suất có điều kiện qᵢ/(qᵢ+qⱼ) và pᵢ/(pᵢ+pⱼ). Luôn dùng đủ các xác suất gốc khi trả lời, kể cả từ không thuộc 32 của phía đó. Điểm là xác suất hai bên trả lời giống nhau. Có thể tính bằng (1+D+C)/2, D là xác suất đề cử cùng ID, C là kỳ vọng tích hai biên có dấu (qᵢ−qⱼ)/(qᵢ+qⱼ) và (pᵢ−pⱼ)/(pᵢ+pⱼ). Không gọi lại CLIP, không nhìn ảnh thứ ba.

## Phân biệt cơ chế và đối chứng

So P376, FP, hai bản gốc và tô, D, C, cùng công thức nhưng bỏ độ lớn biên chỉ giữ dấu, đề cử đều trong 32, và tráo thứ tự ghép câu trả lời của hai phía với cùng bộ xác suất. Đối chứng tráo đảo cặp (a,b) thành (a,31−b) ở biên của photo, giữ trọng số đề cử, giữ D và chỉ dùng cặp gốc khác tên ở phần C. Phân bổ phần mất theo cùng các tên hậu kiểm cho công thức chính và P376. Kiểm tra mức giảm ở nhóm 111, hiệu mAP toàn tập, P@K, trắng, hạng đầu, bootstrap lớp 10.000 lần seed 42, giữ ảnh trùng. Xác minh công thức với phiên bản liệt kê xác suất trực tiếp. Đọc lại từ pixel, thêm photo điểm cao, thay cả batch hai phía, ngưỡng sai số tuyệt đối 0,0002. KD-SBIR và cùng điều kiện đã khóa. Không dùng TU-Berlin.

Nếu không giảm phần mất ở 111 trên cả hai split hoặc không cạnh tranh với P376 và hai bản, dừng công thức này. Không quét số đề cử hoặc tỷ trọng D và C. Độ sâu 32 lấy theo chẩn đoán cũ, không dựa trên mAP của công thức.

Các so sánh xác suất nhị phân đã có trong [Bradley–Terry](https://mlhp.stanford.edu/src/chap1.html). [Weighted Kendall](https://arxiv.org/abs/1802.08526) đã nghiên cứu phép so thứ tự có trọng số. [P673](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/research/image-text/image-text/P673/README.md) đo hai biến cố chọn chung một tên trong toàn từ vựng theo nhiễu chung. Thử nghiệm này chọn hai đề cử độc lập từ một cặp sketch và photo, rồi kiểm tra đồng ý có điều kiện trên đúng hai đề cử đó. Chưa kết luận tính mới.
