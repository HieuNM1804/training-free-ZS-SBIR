# Trung bình hai điểm có cần thông tin bao quanh của hình vẽ?

[Thử chọn bản](FILL_CHOICE_RESULTS.md) cho thấy lấy trung bình hai điểm P376 của sketch gốc và tô pixel trắng đạt 77,86 / 78,10. Các lần [tráo](FILL_LOCATION_RESULTS.md), [san phẳng](FILL_MEAN_RESULTS.md) và [giữ khoảng rỗng](FP_FILL_AUDIT_RESULTS.md) chủ yếu đánh giá một bản. [Chuyển thông tin photo](PHOTO_COMPLETION_RESULTS.md) không cứu nhóm FP mạnh và P376 trắng. Lần này chỉ thay bản sketch thứ hai, giữ cùng P376, cùng hai lượt CLIP. Khóa trước khi chạy.

## Giả thuyết

Những nơi nét hở nhưng bao quanh một vùng giấy trắng làm CLIP thiếu dấu hiệu đó là bề mặt vật thể. Nếu đúng thì lấy trung bình bản gốc và bản tô theo độ bao quanh phải hơn bản gốc và bản tô chỉ vùng kín tuyệt đối, hơn tô sát nét, đảo vị trí vùng tô và san đều với cùng lượng xám. Cả nhóm có nét hở lẫn toàn tập phải được kiểm tra. Nếu so với tô kín không có lợi thế ổn định, không nhận khả năng xử lý khe hở là đóng góp. Nếu đối chứng giữ lượng tô mỗi patch có điểm tương đương, chưa quy cho vị trí pixel bên trong patch.

## Cố định phép đo

- Dùng lại [độ bao quanh liên tục](patchstudy/enclosure.py) với [bình phương khoảng cách nguyên](patchstudy/fp_fill_check.py). Với pixel trắng hoàn toàn, đặt d là khoảng cách Euclid đến nét có mức xám dưới 128, b là giá trị lớn nhất của khoảng cách nhỏ nhất trên đường 8 liên thông ra mép. Đặt g=(1−b/d)/2. Giữ nguyên mọi pixel khác. Trung bình đều hai phân bố Q trên từ vựng P376 của sketch gốc và tô, chấm với một B photo.
- Các bản đối chứng đều trộn với bản gốc như trên. Tô kín tuyệt đối g=1/2 khi b=0. Giữ cùng đa tập xám trên pixel trắng nhưng ưu tiên sát nét, xoay trường 180 độ, tráo trong từng patch 32 hoặc trên cả ảnh. Hai đối chứng san phẳng giữ tổng xám trong mỗi patch hoặc cả ảnh. Thêm bản lật ngang và bản tô đơn. Dùng cùng bản photo. Tất cả xếp hạng độc lập với truy vấn và ảnh khác.
- Báo mAP, P@K, trắng top 200, hạng ảnh đúng đầu và nhóm lỗi theo [định nghĩa cũ](DIRECT_GAP_RESULTS.md). Tách riêng những sketch mà hơn một nửa lượng xám nằm ngoài miền kín tuyệt đối. Dùng tỷ lệ 1/2 từ định nghĩa đa số, không chọn ngưỡng theo AP. Tách hậu kiểm nhóm có lượng tô bằng 0 và nhóm còn lại. Nếu có khác biệt, đo thêm tỷ lệ thay đổi trên các cặp ảnh đúng sai, tránh suy diễn nhận ra đối tượng từ tương quan một lớp.
- FP cosine, P376 và cấu hình tham chiếu hai bản từ [fill_choice](patchstudy/fill_choice.py). Giữ ảnh trùng, phá hòa và bootstrap ghép lớp 10.000 lượt seed 42. Kiểm tra KD-SBIR trên hai split. Từ pixel, đọc lại cặp đơn, thêm, bớt, nhân đôi, đảo cả batch, chèn photo đứng đầu. Sai số tuyệt đối dưới 0,0002. Không dùng TU-Berlin. Không coi trung bình hai bản hay thuật toán tô kín là đủ mới.
