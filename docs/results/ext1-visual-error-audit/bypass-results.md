# Attention 11 làm thay đổi tác dụng của MLP tiếp theo

**Loại ứng viên 16.** Bỏ attention 11 nhưng vẫn chạy MLP 11 ở cả sketch và photo đạt **69,147 mAP**. Chênh lệch với fixed-prefix đủ block là −0,012 [−1,254, +1,281]. Mức tăng khi chỉ bỏ ở photo chưa đủ tin cậy sau điều chỉnh nhiều so sánh và vẫn dưới 71,39. Không chọn lại đối chứng và không thử thêm các mức residual.

## Câu hỏi có thể kiểm chứng

[Đo qua các trạng thái](individual.md) cho thấy sau attention 11, độ lệch thứ tự theo lớp tăng còn biên nhận dạng giảm. Quan sát tại điểm dừng này chưa đo được thông tin mà MLP phía sau cần. [Kế hoạch](bypass-protocol.md) dùng một phép bỏ nhánh residual tại vị trí đã xác định. [Stochastic Depth](https://arxiv.org/abs/1603.09382) và [nghiên cứu tách nhánh attention và MLP](https://arxiv.org/abs/2406.15786) đã có ý tưởng bỏ qua thành phần mạng. Đóng góp có thể kiểm chứng ở đây là phân biệt ảnh hưởng ngay sau attention với ảnh hưởng sau toàn block trong bài toán sketch → photo. Không tuyên bố phép bỏ nhánh là mới.

## 1. Bốn trạng thái từ cùng đầu vào block 11

| Attention | MLP | mAP | P@100 | Tìm đúng nguồn trong top 10 (%) |
|---|---|---:|---:|---:|
| Bỏ | Bỏ | 66,865 | 77,664 | 4,979 |
| Giữ | Bỏ | 61,899 | 74,200 | 4,330 |
| **Bỏ** | **Giữ** | **69,147** | **76,764** | **4,084** |
| Giữ | Giữ | 69,159 | 76,854 | 3,759 |

Khi chưa chạy MLP, bỏ attention làm tăng +4,966 điểm [3,133, 7,139]. Nếu giữ MLP, hiệu ứng chỉ còn −0,012 điểm. MLP đi sau attention làm tăng +7,260 [4,529, 9,989], trong khi MLP nhận thẳng đầu vào block 11 tăng +2,282 [−0,350, +4,667]. Tương tác hai nhánh theo công thức $Y_{11}-Y_{10}-Y_{01}+Y_{00}$ là **+4,978 [2,731, 7,502]** điểm mAP.

Tương tác này đo trên đầu ra retrieval. Nó phù hợp với khả năng MLP khai thác thông tin attention vừa tạo ra. Do có chuẩn hóa, cosine, xếp hạng và tính AP sau encoder, chưa thể quy toàn bộ tương tác cho riêng phép biến đổi phi tuyến của MLP. Đọc ở trạng thái trung gian rồi lấy mức tăng +4,966 làm dự đoán cho kết quả cuối sẽ dẫn tới kết luận sai.

## 2. Tách phía can thiệp

| Phía bỏ attention, vẫn giữ MLP | mAP | P@100 | Nguồn top 10 (%) | Δ mAP so với đủ block [95%] |
|---|---:|---:|---:|---:|
| Sketch | 67,880 | 75,417 | 3,251 | −1,279 [−2,505, −0,210] |
| Photo | 70,159 | 77,722 | 4,380 | +1,000 [+0,099, +1,977] |
| Cả hai | 69,147 | 76,764 | 4,084 | −0,012 [−1,254, +1,281] |

Các khoảng trên dùng 5.000 bootstrap ghép 25 lớp, seed 42, theo kế hoạch. Tương tác giữa hai miền trên mAP là +0,267 [−0,330, +0,993]. So với mốc lịch sử dùng ảnh seen 69,389 và B1 đã sửa 68,803, chênh lệch của ứng viên lần lượt là −0,242 [−3,723, +3,319] và +0,344 [−3,515, +5,128].

**Kiểm tra bổ sung sau khi biết điểm.** Chỉ bỏ ở photo tăng ở 16/25 lớp, chỉ bỏ ở sketch tăng ở 8/25 lớp. Chênh giữa hai cách là +2,279 điểm [0,353, 4,680] sau Bonferroni cho bốn so sánh với 50.000 mẫu bootstrap. Tuy nhiên, khi xét riêng photo so với đủ block, khoảng đồng thời là [−0,131, +2,297]. Bằng chứng mạnh hơn nằm ở sự khác biệt theo phía can thiệp. Chưa xác nhận bỏ attention ở photo có lợi đồng nhất.

## 3. Tính toàn vẹn và giới hạn

Toàn bộ thí nghiệm dùng 14.179 sketch và 17.100 photo trên Ext‑1, giữ nguyên cả ảnh trùng. Dùng CLIP ViT-B/32 đóng băng, mỗi ảnh đi qua cùng 10 block đầu rồi lấy từng đầu ra phục vụ đối chứng. Khi dùng ứng viên, mỗi patch đi thẳng vào MLP 11 với residual. Không dùng ảnh khác, text, thống kê gallery hay trọng số học. Ba trạng thái đã có sẵn tái tạo toàn bộ đặc trưng đúng từng giá trị. Đã kiểm tra trùng từng truy vấn về AP, P@100, thứ tự và số ảnh hòa với ảnh nguồn, điểm nguồn. Chỉ số từ các tầng và phân tích nhãn được dùng ở giai đoạn nghiên cứu, không dùng để chọn phương pháp theo ảnh lúc suy luận.

[Điểm](bypass.csv) · [Tương tác và khoảng](bypass-contrasts.csv) · [Đối chiếu bổ sung](bypass-domains.csv) · [Từng lớp](bypass-classes.csv) · [Mã](../../../experiments/ext1_visual_error_audit/mvp/bypass.py) · [Tái lập](reproduce-bypass.md) · [16 ứng viên](candidates-16.csv)
