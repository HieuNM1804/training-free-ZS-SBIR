# Khi biên cosine trung bình tăng nhưng mAP giảm

Thí nghiệm bộ nhớ đã bị loại. Đo riêng cơ chế mất AP trên cùng 14.179 truy vấn và 17.100 photo giữ nguyên thứ tự. Giữ cách chọn mục bộ nhớ top-1 của ứng viên giống nhau ở cả hai cách xếp hạng, gồm cả fixed-prefix. Đối tượng phân tích là mức giảm AP. Không dùng top-1 làm điểm số. Kế hoạch này đứng sau kết quả [đo biên](selection-subsets.csv), trước khi đo các hạng mất AP chi tiết.

**Một cách chia theo cặp.** Với mỗi cặp photo sai đứng trước photo đúng ở hạng r, phân bổ chi phí $1/(P r)$ như quy tắc cũ. Chia thành bốn ô theo việc ảnh sai và ảnh đúng có chọn cùng mục với sketch hay không. Mỗi ô có số cặp đủ điều kiện, số cặp bị đảo, tổng chi phí AP. Đo thay đổi giữa hai danh sách. So sánh riêng tổng chi phí của ảnh đúng khác mục và tổng chi phí của ảnh sai cùng mục. Hai tổng có phần giao, không được cộng cho nhau. Báo riêng tỷ lệ đảo trên mọi cặp đúng–sai để phân biệt thay đổi phổ biến với biến động gần đầu danh sách.

**Một cách chia theo mức thu hồi.** Với ảnh đúng thứ j trên P, phân bổ $1/P$ lần tỷ lệ sai ở trước nó. Đo ở bốn khoảng bằng nhau của j/P. Các khoảng được định trước và bao trùm mọi photo đúng. Phần đầu là nơi lỗi ảnh hưởng đến những ảnh đúng dễ tìm nhất trong từng danh sách. Đây không phải so sánh cùng một tập photo khi chuyển từ danh sách này sang danh sách khác.

**Một cách chia theo chiều thay đổi.** Lấy số photo sai trước cùng photo đúng p ở hai danh sách. Đặt r là hạng và j là số photo đúng tới đó. Thay đổi mất AP của p là $(j_0/r_0-j_1/r_1)/P$. Tách chính xác theo chênh số photo sai và số photo đúng đứng trước bằng khai triển đối xứng hai biến. Nếu b là số sai ở trước, đóng góp từ thay đổi b là $(b_1-b_0)(j_0+j_1)/(2 P r_0r_1)$ và từ thay đổi j là $(j_0-j_1)(b_0+b_1)/(2P r_0r_1)$. Đây là một đồng nhất thức trên hạng, không phải sự can thiệp độc lập vào từng photo.

Tổng từng cách chia phải khớp mất AP hoặc mức thay đổi của từng truy vấn. Giữ cả trường hợp đồng điểm theo evaluator và bootstrap theo cụm lớp, 5.000 lượt, seed 42, gallery cố định. Số liệu mô tả, không gán nhân quả.
