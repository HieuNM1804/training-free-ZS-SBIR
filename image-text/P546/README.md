# P546 · Chuyển lựa chọn giữa các sketch cùng từ đầu

Giữ nguyên giao 32 từ của ba sketch, loại tên đúng của cả hai lớp. Chọn bằng AP ở một nửa gallery, tính AP ở nửa kia, đảo chiều rồi lấy trung bình theo sketch neo. Đây là chẩn đoán có nhãn với 115 / 145 neo, không dùng để suy luận. Cùng lớp phải khác ảnh nguồn. 10.000 mẫu bootstrap theo lớp neo, seed 42, giữ đối tác cố định. Cột same dùng AP của đường đọc, wordSame dùng AP của một từ để chọn. Hai cách đều chấm đường đọc của cùng sketch neo. P545 chỉ có cách chọn thứ nhất. P546 kiểm tra bổ sung cách chọn thứ hai. Không kết luận hiệu quả trên lớp mới.

|Split|Đại lượng|Số neo|Điểm|CI dưới|CI trên|
|---|---|---:|---:|---:|---:|
|1|wordSame|115|80.147|61.37|91.146|
|1|wordOther|115|70.026|49.878|81.827|
|1|same-wordSame|115|0.513|-0.121|1.708|
|1|other-wordOther|115|-2.262|-4.419|-0.208|
|1|interaction|115|2.774|0.906|4.996|
|1|uniform|115|74.005|54.189|85.82|
|1|self|115|82.083|64.555|92.255|
|1|same|115|80.659|62.768|91.3|
|1|other|115|67.764|48.752|79.002|
|1|DD|115|80.186|61.698|90.985|
|1|same-uniform|115|6.654|3.644|12.152|
|1|same-other|115|12.895|7.401|19.808|
|1|self-same|115|1.424|0.462|2.77|
|1|same-DD|115|0.474|-3.832|5.214|
|2|wordSame|145|78.613|63.624|88.774|
|2|wordOther|145|49.043|35.927|61.953|
|2|same-wordSame|145|0.242|-1.633|2.684|
|2|other-wordOther|145|0.441|-2.852|2.938|
|2|interaction|145|-0.199|-3.24|3.873|
|2|uniform|145|65.451|50.889|74.821|
|2|self|145|82.813|69.349|90.926|
|2|same|145|78.855|64.687|88.146|
|2|other|145|49.484|36.456|61.779|
|2|DD|145|73.053|60.652|80.999|
|2|same-uniform|145|13.404|8.1|18.435|
|2|same-other|145|29.371|15.247|45.81|
|2|self-same|145|3.958|1.562|7.38|
|2|same-DD|145|5.802|-1.246|13.121|

Chạy `report.py` với P291 và P540. P546 dùng thêm P302 và P545. Xem `transfer.csv`.