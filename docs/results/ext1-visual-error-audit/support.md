# Cùng cosine, tín hiệu trên sketch được phân bố khác nhau

**Điều có thể dùng để đặt giả thuyết.** Khi giữ nguyên sketch và khớp cosine, photo đúng thường được **ít** ô hiệu dụng ủng hộ hơn photo sai. Hướng này ngược dự đoán ban đầu. Khi giữ nguyên photo và thay sketch, khác biệt về số ô chưa rõ. Trong [phép thử thứ 13](bilinear-results.md), lớp có sự tập trung ở phía sketch mạnh hơn thường được lợi hơn khi thay tổng bằng moment bậc hai riêng phía này. [Xem biểu đồ theo lớp](support.html).

## 1. Khớp điểm trước khi so

Với mỗi ảnh cố định, giữ nguyên cả 49 thông điệp của đầu đọc cuối. Chiếu từng thông điệp lên vector của đối tác. [Công thức và giả thuyết ban đầu](support-protocol.md) kế thừa cách tách các phần đóng góp theo vị trí của [Gandelsman và cộng sự, ICLR 2024](https://yossigandelsman.github.io/clip_decomposition/). Trên toàn bộ 14.179 × 17.100 cặp, sai số cực đại khi cộng 49 phần so với cosine gốc dưới 0,0000015. Các patch đã tương tác qua nhiều block của ViT. Một vị trí mang tín hiệu của cả ngữ cảnh.

Với từng đối tác đúng lớp, lấy hai đối tác sai lớp liền kề trên và dưới theo cosine, mỗi bên cách tối đa 0,001. So với giá trị nội suy ở đúng mức cosine khi tính trung bình. Khi tính tỷ lệ thắng, so riêng với từng bên, chia đều trọng số và tính hòa là nửa lần thắng. Mỗi ảnh cố định có trọng số đều trong lớp, mỗi lớp có trọng số bằng nhau. Khoảng đồng thời 95% trên tỷ lệ thắng dùng 50.000 bootstrap cụm lớp, Bonferroni cho bốn phép thử, seed 42.

| Ảnh giữ nguyên | Đại lượng và hướng dự đoán cho đối tác đúng | Đúng | Sai nội suy | Thắng theo dự đoán [95%] |
|---|---|---:|---:|---:|
| Sketch | Nhiều ô ủng hộ hiệu dụng hơn | 8,459 | 9,241 | **39,33% [32,76, 45,66]** |
| Sketch | Tổng độ lớn phần âm thấp hơn | 0,003491 | 0,001808 | **38,26% [32,59, 44,31]** |
| Photo | Nhiều ô ủng hộ hiệu dụng hơn | 12,003 | 12,163 | 49,71% [45,82, 54,16] |
| Photo | Tổng độ lớn phần âm thấp hơn | 0,006228 | 0,004695 | 45,30% [42,73, 47,79] |

Cả hai tín hiệu ở phía sketch qua ngưỡng độ lớn 5 điểm phần trăm theo **chiều ngược**. Chênh lệch còn cùng dấu khi thu hẹp dung sai còn 0,0001, khi chỉ yêu cầu đủ đối tác ở hai phía, và khi cân bằng ảnh nguồn. Với photo cố định, tín hiệu phần âm dưới ngưỡng độ lớn và độ tập trung đổi dấu khi thu hẹp dung sai. Không kết luận hai phía khác nhau về ý nghĩa thống kê chỉ dựa vào hai khoảng riêng.

Tất cả ảnh đều có trường hợp ghép được ở mức 0,001. Trong 9.710.045 cặp đúng lớp, 4.570.801 cặp có đối chứng phía sketch (47,07%), 4.081.349 cặp có đối chứng phía photo (42,03%). Phạm vi suy luận là các cặp ghép được. Toàn bộ gallery, cả hàng trùng, vẫn hiện diện khi xếp hạng. Xem [độ phủ](support-coverage.csv), [đối chứng và độ nhạy](support.csv) và [từng lớp](support-classes.csv).

## 2. Tín hiệu có bám theo nét riêng của bản vẽ?

Với mỗi sketch, lấy chênh lệch đúng trừ sai nội suy cho từng ô. Ô có nét là ô có tổng sai phân pixel dương. Lấy trung bình từng nguồn rồi từng lớp. Trong 14.179 sketch, tổng chênh lệch có dấu trên 49 ô sai khác 0 tối đa 0,000000204. Giá trị trung bình trên các ô có nét là +0,003857 và trên các ô phẳng là −0,003857. Khoảng 97,5% mức tăng tổng bình phương nằm trên ô có nét, tương ứng 0,001439 trên 0,001476. Đây là tỷ số hai trung bình của chênh lệch, không phải xác suất.

Ảnh hưởng có thể đến từ bố cục thường gặp của vật thể. Vì vậy, trừ tỷ lệ diện tích khỏi từng mask rồi so trực tiếp vị trí nét bản vẽ với trung bình vị trí nét của các bản khác cùng ảnh nguồn. Có 14.178 sketch thuộc 2.499 nguồn đủ đối chứng. Đây là bước thống kê sau khi tính toàn bộ cặp. Không đọc sketch khác để tạo biểu diễn.

| Đúng vị trí nét trừ vị trí ở bản khác cùng nguồn | Chênh lệch | Khoảng đồng thời 95% |
|---|---:|---:|
| Tổng có dấu | −0,000388 | [−0,001363, +0,000545] |
| Độ lớn phần âm | +0,000066 | [+0,000011, +0,000126] |
| Tổng bình phương | +0,000129 | [+0,000016, +0,000252] |

Tổng có dấu chưa phân biệt được vị trí riêng. Hai hiệu còn lại nhỏ nhưng giữ dấu khi tính trung bình theo truy vấn. Bằng chứng này ủng hộ kiểm tra moment bậc hai ở sketch. Nó chưa xác định nguyên nhân của từng lỗi hay vị trí vật thể trên photo. Xem [quy trình](support-ink-protocol.md) và [đối chiếu nhiều mask](support-ink.csv).

## 3. Các cặp gần bằng điểm có đủ giải thích mức tăng mAP?

Nếu chỉ cho phép đảo các cặp đúng và sai cách nhau tối đa 0,001 cosine, [cận trên khi biết nhãn](support-bound-protocol.md) là **69,342 mAP**. Tăng tối đa +0,183 từ 69,159. Với dung sai 0,0001 chỉ tăng tối đa +0,018. Điều này đúng ngay cả khi bỏ điều kiện cần hai đối tác và cho mọi quyết định có lợi nhất theo nhãn. Không đưa nhãn vào phương pháp hay xếp hạng thử nghiệm. [Cận và khoảng ghép cặp](support-bound.csv) tính theo từng truy vấn. Chênh lệch thực nghiệm 70,330 trừ cận 69,342 là +0,988, với khoảng theo lớp [−0,354, +2,332]. Đẳng thức về cận cho chính Ext‑1 không bảo đảm mức vượt cận trên lớp mới.

## 4. Kiểm tra trên hai nhóm nguồn khác nhau

[Phân tích giải thích](support-link-protocol.md) được đặt sau khi biết điểm trung bình và trước khi xem chênh lệch theo lớp. Đo tỷ lệ thắng theo chiều ngược ở 50 nguồn của mỗi lớp rồi đối chiếu mức tăng AP ở 50 nguồn còn lại. Đảo hai nửa và lấy trung bình hệ số Spearman. Mỗi nguồn một trọng số. Khoảng đồng thời 95% dùng 50.000 lần lấy mẫu lại 25 lớp, tính lại hạng trong mỗi mẫu và điều chỉnh cho hai chỉ tiêu.

| Dấu hiệu khi gặp photo đúng | A → B | B → A | Trung bình [95%] |
|---|---:|---:|---:|
| Ít ô ủng hộ hiệu dụng hơn | 0,850 | 0,885 | **0,868 [0,660, 0,942]** |
| Nhiều đóng góp trái dấu hơn | 0,576 | 0,682 | 0,629 [0,259, 0,834] |

Mối liên hệ giữa các lớp đáng giữ để nghiên cứu. Điểm yếu còn lại là chưa biết một sketch đứng riêng có cho biết **khi nào** nhiều vùng yếu cùng mang thông tin quan trọng hay không. Không dùng lớp, số liệu đối chứng hoặc mẫu khác để chọn thuật toán lúc truy hồi. Cả hai nửa dùng cùng gallery và cùng lớp của tập phát triển.

[Biểu đồ tương tác](support.html) · [Dữ liệu từng lớp](support-class-gain.csv) · [Hai hệ số](support-link.csv) · [Mã phân tích](../../../experiments/ext1_visual_error_audit/support_link.py) · [Tái lập](reproduce-bilinear.md)
