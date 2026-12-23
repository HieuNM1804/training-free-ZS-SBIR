# Vị trí của phép gộp bậc hai ảnh hưởng tới truy hồi sketch → photo

**Loại ứng viên chính ở 70,330 mAP.** Mức tăng +1,171 điểm so với fixed-prefix zero-data có khoảng 95% [−0,149, +2,504]. Bản đối chứng giữ chuẩn hóa căn bậc hai có dấu của B-CNN đạt **71,183**. Cả hai đều không đạt 71,39. Không nâng một đối chứng lên thành ứng viên sau khi đọc kết quả, không thêm nhánh hoặc dò số mũ.

## Điểm mới cần kiểm chứng

[Lin và cộng sự, ICCV 2015](https://www.cv-foundation.org/openaccess/content_iccv_2015/html/Lin_Bilinear_CNN_Models_ICCV_2015_paper.html) đã mô tả cách lấy tích ngoài của đặc trưng tại từng vị trí rồi cộng. [Gandelsman và cộng sự, ICLR 2024](https://yossigandelsman.github.io/clip_decomposition/) đã tách thông điệp của CLIP theo patch và head. [FILIP](https://arxiv.org/abs/2111.07783) còn cho thấy cách lấy điểm khớp lớn nhất theo token trong huấn luyện ảnh–ngôn ngữ. Phép gộp bậc hai, biểu diễn cục bộ và tương tác theo token đều đã có tiền lệ.

Phần riêng cho SBIR là lựa chọn **miền nào cần giữ các đóng góp theo vị trí** và cách kiểm chứng lựa chọn đó. [Ở cùng độ giống](support.md), photo đúng và sai có cách phân bố đóng góp khác nhau trên cùng sketch. Dấu hiệu này yếu hơn khi đảo chiều. Do đó, với sketch, giữ các tích ngoài tại 49 vị trí. Với photo, cộng thông điệp trước rồi tính tích ngoài một lần. [Kế hoạch khóa trước](bilinear-protocol.md) ghi rõ đại số và ngưỡng. Không dùng TTA, tên lớp, text, ảnh seen, gradient hay thống kê gallery. Khoảng cách so với ảnh đúng và sai chỉ được phân tích sau khi chấm.

Với $c_i$ là đóng góp của vị trí i trên sketch vào cosine với một photo, tích ngoài toàn ảnh ở cả hai phía cho $(\sum_i c_i)^2$. Ứng viên chính thay bằng $\sum_i c_i^2$ chia một hằng số chỉ phụ thuộc sketch. Thay đổi loại bỏ các tích chéo giữa vị trí. Cùng một tổng 0,4, nếu hai ô đóng góp 0,2 và 0,2 thì tổng bình phương là 0,08. Nếu một ô đóng góp 0,4 và ô kia bằng 0 thì giá trị là 0,16. Bản căn có dấu biến đổi từng phần tử ma trận trước khi chuẩn hóa nên không còn đồng nhất thức này.

## Kết quả trên cùng toàn bộ Ext‑1

| Quy tắc | mAP | P@100 | Ảnh nguồn trong top 10 (%) |
|---|---:|---:|---:|
| Fixed-prefix zero-data | 69,159 | 76,854 | 3,759 |
| Tích ngoài toàn ảnh hai phía, tương đương bình phương cosine | 69,155 | 76,854 | 3,759 |
| Moment cục bộ chỉ trên photo | 67,408 | 75,924 | 3,794 |
| Moment cục bộ hai phía | 68,006 | 75,182 | 3,428 |
| **Ứng viên chính, moment cục bộ chỉ trên sketch** | **70,330** | **76,784** | **3,315** |
| Phép gộp và chuẩn hóa B-CNN hai phía | 69,549 | 76,060 | 3,498 |
| Đối chứng B-CNN chỉ gộp cục bộ ở sketch | **71,183** | **77,616** | **3,167** |

Dùng 14.179 sketch, 17.100 photo kể cả bản trùng. Tái lập công thức mô tả B-CNN trên đầu vào thông điệp CLIP của cùng baseline. Không huấn luyện bộ phân loại hay tuyên bố đã tái lập điểm số từ tác vụ gốc. Đối chứng căn có dấu áp dụng chuẩn hóa cho cả hai phía, kể cả tích ngoài toàn ảnh ở phía photo. Ảnh nguồn top 10 đo khả năng tìm lại photo dùng để vẽ, tách riêng khỏi mAP theo lớp.

| Chênh lệch mAP ghép cặp theo 25 lớp | Δ | Khoảng 95% |
|---|---:|---:|
| Ứng viên trừ moment cục bộ hai phía | +2,325 | [+1,389, +3,299] |
| Ứng viên trừ chỉ trên photo | +2,922 | [+1,314, +4,448] |
| Ứng viên trừ bản bình phương cosine | +1,175 | [−0,146, +2,509] |
| Ứng viên trừ mốc lịch sử dùng ảnh seen | +0,941 | [−1,599, +3,701] |
| Ứng viên trừ B1 đã sửa | +1,527 | [−3,001, +6,750] |
| B-CNN chỉ gộp cục bộ ở sketch trừ B-CNN hai phía | +1,634 | [+0,790, +2,515] |
| Đối chứng căn có dấu trên sketch trừ ứng viên | +0,853 | [+0,422, +1,244] |
| Đối chứng căn có dấu trên sketch trừ zero-data | +2,024 | [+0,558, +3,514] |
| Đối chứng căn có dấu trên sketch trừ mốc lịch sử | +1,794 | [−0,547, +4,313] |
| Đối chứng căn có dấu trên sketch trừ B1 đã sửa | +2,381 | [−2,226, +7,674] |

Các khoảng mô tả dùng 5.000 lần bootstrap, seed 42. Ba hàng cuối được bổ sung để diễn giải sau khi thấy điểm đối chứng. Không hiệu chỉnh các khoảng này cho tìm kiếm qua nhiều phép thử. Mốc lịch sử 69,389 từng dùng 4.096 photo seen. B1 đạt 68,803. Chỉ dùng hai mốc sau khi xếp hạng. Không suy ra điểm của hệ kết hợp hoặc kết quả chuyển tập.

## Điều còn đứng vững sau đối chứng

- **Hướng áp dụng có giá trị.** Khi giữ nguyên chuẩn hóa, bất đối xứng đều tốt hơn áp dụng đối xứng trong hai phép so sánh. Kiểm tra trên 25 lớp cho thấy ứng viên tăng AP ở 18 lớp. Butterfly tăng 8,391 nhưng ray giảm 8,133. [Tương quan tách nguồn](support.html) là 0,868 cho độ tập trung. Đây là phát hiện trên tập phát triển. Chưa đủ để tuyên bố cơ chế tối ưu cho mọi sketch.
- **Cải thiện theo lớp có đánh đổi.** Tỷ lệ tìm đúng ảnh nguồn trong top 10 giảm. Phép gộp bậc hai có thể cho đóng góp âm mạnh tác dụng tương tự đóng góp dương. Nó cũng mất tương tác giữa các phần nét. Hiện chưa tách được hai lời giải thích cho những lớp giảm.
- **Tính mới có giới hạn.** Có bằng chứng rằng một thay đổi nhỏ có tác dụng riêng trong SBIR và liên hệ với kiểu lỗi đo trước. Chưa chứng minh lựa chọn bất đối xứng là chưa từng có tiền lệ hay đã đạt yêu cầu một bài A*. Câu hỏi kế tiếp là liệu có thể phân biệt một nét đặc trưng với quan hệ giữa nhiều nét chỉ từ thông tin của một sketch, trước khi có điểm hoặc nhãn đối tác.

## Chi phí và kiểm chứng

Ảnh photo của ứng viên lưu 512 số. Sketch có thể lưu 49 × 512 số và một chuẩn. Tính 49 tích vô hướng thay cho một ở từng cặp. So với tính tích Frobenius trực tiếp cho các trường hợp kiểm tra, sai số lớn nhất dưới 0,00000066. Trong cùng tiến trình GPU T4, bước tính điểm và evaluator mất 28,25 giây cho ứng viên và 23,01 giây cho fixed, sau khi tạo thông điệp. Đây là một lần đo, không bao gồm backbone hoặc khởi tạo. Kiểm tra B-CNN hai phía tốn nhiều bộ nhớ hơn vì lưu tam giác trên của ma trận đối xứng. Đỉnh cấp phát của tiến trình đối chứng khoảng 11,55 GiB, tiến trình ứng viên và phép đảo chiều khoảng 3,40 GiB.

[Điểm](bilinear.csv) · [Các khoảng ghép cặp](bilinear-contrasts.csv) · [Mã](../../../experiments/ext1_visual_error_audit/mvp/bilinear.py) · [Kết quả 13 ứng viên](candidates-13.csv) · [Tái lập](reproduce-bilinear.md)
