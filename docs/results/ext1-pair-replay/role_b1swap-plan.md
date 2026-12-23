# MVP thay tọa độ theo tên bằng thông tin khi hoán đổi hai tên

22/12/2026 · `research/b1-swap-information` · Nền `4922e206` · Chỉ Sketchy Ext‑1 phát triển. [Phân rã phí AP](role_b1risk.md) cho thấy các đảo hạng khi cả ba ảnh ưu tiên đúng ở một cặp tên đại diện chiếm 17,374 điểm mất của B1 và 10,679 ở W₀. Trong nhóm chỉ các tên khác đủ lật dấu, [chỉ báo tên đứng đầu tích](role_b1witness.txt) vừa đủ để gây đảo, vừa cần để đảo còn xảy ra, ở 28,77% và 56,78% phí. Không có nhãn nhận diện cặp đại diện lúc suy luận. Giả thuyết cần kiểm tra là biểu diễn trực tiếp các quyết định tương đối tin cậy của từng ảnh sẽ bảo toàn thông tin về cạnh tranh giữa các tên, kể cả khi một tên riêng lẻ có đáp ứng lớn.

## Cơ chế duy nhất

Cùng 601 tên sẵn có. Với ảnh x dùng logit ℓ của CLIP gốc theo câu đúng miền và p=softmax(ℓ), như W₀. Với mọi i<j, đặt τᵢⱼ là đổi vị trí hai xác suất. Mã ảnh là dạng chuẩn hóa độ dài của h.

$$h_{ij}=\operatorname{sgn}(\ell_i-\ell_j)\sqrt{D_{KL}(p\|τ_{ij}p)}=\operatorname{sgn}(\ell_i-\ell_j)\sqrt{(p_i-p_j)(\ell_i-\ell_j)}.$$

So sánh bằng một cosine. Không cần tạo ảnh, thay đổi văn bản, gọi lại mô hình hoặc hoán vị thật. Từng ảnh tính riêng. Không có siêu tham số mới. Bình phương tọa độ là lượng thông tin mất khi tráo cách giải thích hai tên dưới cùng một mô hình. Tổng bình phương bằng n∑pᵢℓᵢ−∑ℓᵢ với n=601. Nếu p đều, h=0. Dùng tạm thời 180.300 số float32 cho mỗi ảnh khi tính trực tiếp. Tổng chi phí nếu lưu toàn bộ hai phía khoảng 22,56 GB, cần chia lô để chạy T4.

[Weighted Kendall của Jiao và Vert](https://proceedings.mlr.press/v80/jiao18a.html) đã mã hóa dấu thứ tự có trọng số. Ở đây, hai ảnh cùng thứ tự có thể có đặc trưng rất khác vì giá trị hoán đổi phụ thuộc trực tiếp vào cả xác suất và logit. Phần thử riêng là dùng căn lượng thông tin khi tráo hai biến cố để mã hóa một ảnh CLIP rồi kiểm tra đóng góp riêng cho truy hồi. Chưa bảo đảm tính mới. [HodgeRank](https://arxiv.org/abs/0811.1067) cho phép kiểm tra tính rút gọn thành một giá trị mỗi tên. Không nhận phép chiếu hay phân kỳ KL là đóng góp.

## Kiểm chứng có thể bác bỏ

So W₀, B1 gốc, B1 × W₀ và z với ghi chú số tên khác nhau. Trên đồ thị đầy đủ, xem h đã chia chuẩn là ma trận phản đối xứng. Tính uᵢ=∑ⱼhᵢⱼ/√n, không chuẩn hóa u lần nữa. Tích u của hai ảnh bằng đúng tích phần chiếu trực giao lên họ hiệu hai thế vô hướng. Tỷ lệ còn lại là 1−‖u‖². Hiệu điểm với mã đầy đủ chính là đóng góp không viết được thành chênh lệch từng tên. Dùng thêm đối chứng hoán đổi theo khoảng cách Hellinger. Mã đó bằng cosine của √p sau trừ trung bình, vì mỗi tọa độ chỉ là hiệu hai căn. Nếu dùng trực tiếp pᵢ−pⱼ khi không chuẩn hóa, tích hai mã bằng n pᵀr−1, giữ nguyên thứ hạng W₀ trong số thực.

Giữ đủ 14.179 sketch và 17.100 photo có bản trùng, chính xác evaluator và ảnh gốc. Kiểm thử công thức trên tensor giả, kiểm tra đẳng thức phép chiếu và chuẩn trên dữ liệu thật. Chỉ giữ hướng nếu đạt 76,168 mAP@all trở lên, hơn B1 ≥4 và vượt B1 × W₀ qua CI95. Để nhận cơ chế cần hơn đối chứng phép chiếu và Hellinger với khoảng dương ở cả @all và @200. Bootstrap ghép 25 lớp 5.000 lần seed 42, gallery cố định. Không dò nhiệt độ, không thêm nhánh. Rủi ro lớn là nhiều phép so với các từ xác suất thấp có thể lặp lại ưu tiên của một tên và làm mã gần như rút về một vector 601 số.
