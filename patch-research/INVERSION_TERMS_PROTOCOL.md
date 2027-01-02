# Khi cả ba phân biệt đúng hai tên, thứ hạng sai vì điều gì?

## Chọn vấn đề

Thay tương phản [ở cùng mức mực](INK_STRENGTH_RESULTS.md) không tái tạo lợi thế bản có chu vi lớn. [Giới hạn độ trải](FOCUS_TRANSFER_RESULTS.md) cũng yếu trong một bản. [Lỗi ba lựa chọn đúng](ERROR_TRIAD_RESULTS.md) vẫn chiếm 13,26 / 6,90 điểm mAP mất của P376. [Hai tên do ảnh đề cử](PAIRED_NAMES_RESULTS.md) và [ưu tiên từ cố định](SENSORY_WORDS_RESULTS.md) không sửa được đồng thời hai split. Việc chọn tên và việc phân biệt photo bằng chính tên đó cần kiểm tra riêng. [P1027](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/research/image-text/image-text/P1027/README.md) đã đo tác động khi xóa tên thật sau chấm. [P466](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/research/image-text/image-text/P466/README.md) cho phép chia lại xác suất trên sketch giữa hai tên của một đối thủ. Ở đây giữ xác suất, sử dụng toàn bộ các đối thủ và truy đến chính từng cặp đảo.

## Phân rã không đổi thứ hạng

Xếp đầy đủ FP, P376, P376 hai bản rồi khóa. Hậu kiểm P376 và hai bản trên từng bộ ba gồm sketch, photo đúng a đứng hạng r, photo sai b thuộc lớp c đứng trước. y là lớp sketch. Cùng phép phân bổ của [error_triad](ERROR_TRIAD_PROTOCOL.md), trọng số 100/(r H) với H là số ảnh đúng trong phạm vi đánh giá. Dùng q của từng phương pháp và p từ B. Nhóm 111 thỏa q[y] > q[c], p_a[y] > p_a[c], p_b[c] > p_b[y]. Xét đóng góp Y = q[y](p_a[y] − p_b[y]) và R = Y + q[c](p_a[c] − p_b[c]). Trên nhóm 111, phân hoạch loại trừ lẫn nhau theo thứ tự sau.

1. Y ≤ 0. Xác suất tên cần tìm còn thấp hơn hoặc bằng ở ảnh đúng. Khi đó R < 0.
2. Y > 0 nhưng R ≤ 0. Ảnh sai thắng nhờ cả xác suất tên đối thủ.
3. R > 0. Hai tên cùng ủng hộ ảnh đúng, các từ còn lại làm đảo điểm hoặc dẫn tới hòa trên toàn bộ từ điển.

So từng phần theo hai chiều. Trong trường hợp Y ≤ 0, thử xếp bằng logit từ y đã trừ trung bình logit **trong từng photo** thay vì xác suất để tách ảnh hưởng của chuẩn hóa. Hậu kiểm thêm p_y từ FP của chính photo và cosine FP giữa hai ảnh. Ở R > 0, xét y trong top 32 phía sketch và phía photo đúng, rồi đo FP có thắng trên chính cặp đó không. Báo các phần tương ứng ở 011 để đối chiếu. Lớp thiếu tên, hòa quyết định nhị phân, lỗi photo và truy vấn trắng giữ riêng. Chỉ dùng tên sau chấm, không dùng nhãn làm phương pháp.

Nếu Y ≤ 0 lớn hơn tổng hai phần kia ở cả hai split chính, ưu tiên thay bằng chứng mà photo cung cấp cho sketch. Nếu R > 0 lớn hơn phần còn lại và có độ phủ hai phía tốt, ưu tiên tách các từ gây nhầm khỏi phép ghép. Nếu không, tách theo độ sâu, kiểm tra hướng có tác dụng chung trước khi quyết định. Các con số là phân bổ lỗi có điều kiện trên thứ hạng cũ. Không xem chúng là mức tăng có thể lấy lại, vì chưa tính hại trên cặp đang đúng.

## Kiểm chứng

Dùng A100 qua training-free.ipynb. Liệt kê CUDA toàn bộ cặp đảo, so bản PyTorch độc lập trên mẫu và xác nhận tổng theo từng sketch, khớp cả nhóm 111 và 011 với lượt cũ. Chấm lại KD-SBIR trên bảng đầy đủ, không bỏ ảnh trùng. Báo hai độ sâu cho cả hai split, P@K, tỷ lệ trắng và hạng đúng đầu. Phá hòa và bootstrap cụm lớp ghép 10.000 lần seed 42. Chỉ là chẩn đoán sau đánh giá, không mở TU-Berlin.
