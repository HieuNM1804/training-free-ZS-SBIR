# Nếu chỉ sửa thứ tự những từ đã được đề cử, nên sửa phía nào?

[Hỏi hai từ do cặp ảnh đề cử](PAIRED_NAMES_RESULTS.md) đã thất bại. [Phân loại lỗi khi biết hai tên](INVERSION_TERMS_RESULTS.md) lại cho thấy nhiều photo đúng xếp tên lớp trong 32 vị trí đầu khi sketch bỏ qua tên đó. Hai quan sát chưa cho biết cải thiện thứ tự từ trong mỗi ảnh riêng lẻ giúp được bao nhiêu. [P301](https://github.com/HieuNM1804/training-free-ZS-SBIR/tree/research/image-text/image-text/P301) chọn một từ bằng AP của cả danh sách. Ở đây chọn theo tên riêng từng ảnh, không dùng AP, không loại các từ còn lại.

## Một giả thuyết

Với P376 bốn bản, giả thuyết là đổi vị trí từ **trong danh sách của photo** hữu ích hơn làm cùng việc trong danh sách sketch. Tên đã nằm trong nhóm đầu của nhiều photo nhưng phân tán ở sketch. Tuy nhiên tên đầu photo có thể vốn đã đúng, hoặc từ thay thế hoạt động tốt hơn tên chính. Giữ nguyên dãy xác suất đã sắp xếp để tách thay đổi vị trí khỏi thay đổi độ tập trung.

## Can thiệp chỉ trong evaluator

Đóng băng đầu ra không nhãn của [P376 gốc và P376 bốn bản](MATCHED_BASELINES_RESULTS.md), cùng xác suất và 32 ID đầu của từng ảnh. Lấy 32 theo các thí nghiệm trước, không chọn lại K. Bốn bản lấy trung bình phân bố rồi mới đề cử. Không dùng thống kê gallery. Mỗi photo được hỏi tên lớp của chính nó, kể cả khi là ảnh sai cho sketch. Nhãn chỉ được mở sau khi đã chấm và khóa hai thứ hạng cơ sở. **Mọi hàng sửa thứ tự là thí nghiệm giả định có đáp án.** Không dùng để nhận đạt mục tiêu.

Nếu từ đúng thuộc 32 từ đầu thì hoán vị hai xác suất ở tên lớp và ở vị trí số một, giữ nguyên các từ khác. Đã đứng đầu hoặc thiếu tên một token thì giữ nguyên. Trên mỗi nền, làm riêng phía sketch S, riêng photo P, và cả hai SP. Tính đóng góp trung bình qua hai thứ tự thay S và P. Kiểm tra P trừ S, tức hiệu hai đóng góp. Hỏi thêm ở cả hai nền nếu cho sketch dùng tên chính xác mỗi khi nằm trong 32 từ đầu của photo đối diện dù nó nằm ngoài danh sách sketch, trong khi photo giữ nguyên (X). Tách trường hợp X chỉ nhận tên do photo đề cử khi sketch bỏ qua (X ngoài). Chỉ nâng theo đúng quy tắc hoán vị trên sketch, không đổi xác suất photo. Đây là phép dùng đáp án cho từng cặp, ngay cả khi photo thuộc lớp khác.

Đối chứng về phạm vi ở nền bốn bản, cho phép đổi đúng tên dù nó đứng ở vị trí nào, riêng sketch, riêng photo và cả hai. Không chặn các thay đổi AP âm. Kết quả đo tác dụng của **một** phép đổi bắt buộc, không phải cận trên cho mọi cách sắp xếp lại. Đếm tỷ lệ thiếu tên, đã đứng đầu, ở vị trí 2–32, ngoài 32. Đo tác dụng ở nhóm sketch ngoài 32 trên cùng mẫu số toàn tập.

## Tiêu chí

Chỉ ưu tiên sửa vị trí từ phía photo trước sketch khi hiệu P trừ S dương, CI 95% ghép theo lớp nằm trên 0 trên cả hai split bốn bản. Đối chiếu hướng đó với phần còn thiếu tới +5 so với P376 gốc. Nếu X cải thiện mạnh, so X với S và với X ngoài để biết lợi ích do phía nào đề cử. Không suy diễn có thể nhận biết đúng tên nếu chưa có quy tắc không nhãn vượt đối chứng mạnh. Không thay đổi FP, không tính chênh của nhánh này so với FP.

CLIP ViT-B/32, A100 qua training-free.ipynb. Dùng đúng thứ tự phá hòa seed 42, mọi bản trùng. KD-SBIR mAP@all và P@100 cho Ext-1, mAP@200 và P@200 cho Ext-2. Báo tỷ lệ trắng top 200 và hạng ảnh đúng đầu. Bootstrap ghép lớp 10.000 lần. So điểm chưa can thiệp với tệp đã chấm và kiểm độc lập từ pixel, kiểm hoán vị trực tiếp, so điểm của cùng cặp khi ghép lô khác. Chạy lại KD-SBIR cho mọi hàng. Không mở TU-Berlin.
