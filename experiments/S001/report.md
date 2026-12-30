# S001 · Màu sắc, nhóm nét và khả năng phân biệt ảnh sai

**Kết luận.** Giảm màu làm hai tâm đặc trưng gần nhau hơn, nhưng chưa giúp phân biệt ảnh đúng tốt hơn một cách ổn định. Loại hướng bỏ màu và cách cộng điểm ghép nhóm nét với ô ảnh đang thử. Chưa có đóng góp đạt +5 điểm trên cả hai split.

## 1. Vì sao thử ảnh xám?

Xét giả thuyết có thể kiểm tra trực tiếp. Nếu thông tin màu gây nhầm lẫn, bỏ màu ở photo trong khi giữ nguyên sketch, danh sách ảnh, FP và evaluator sẽ giúp ảnh đúng vượt ảnh sai. Chuyển mỗi pixel RGB thành 0,299 R + 0,587 G + 0,114 B rồi lặp trên ba kênh. Không sửa tệp gốc. Phép biến đổi giữ vị trí pixel và phần lớn độ sáng, có thể làm mất biên chỉ phân biệt bằng màu. Nó không cô lập được toàn bộ khác biệt về hình dáng, chất liệu hoặc nền.

| Sketchy | Số sketch / photo | mAP@all RGB → xám | Δ và khoảng 95% | mAP@200 RGB → xám | Δ và khoảng 95% |
|---|---:|---:|---:|---:|---:|
| Ext-1 | 14.179 / 17.100 | **69,16 → 66,28** | −2,88 [−3,92, −1,87] | 77,42 → 77,47 | +0,05 [−0,92, +1,06] |
| Ext-2 | 12.694 / 12.552 | 56,29 → 55,36 | −0,94 [−2,70, +0,80] | **64,69 → 65,70** | +1,01 [−0,83, +3,46] |

In đậm chỉ số chính của mỗi split. Hai cột dùng cùng thứ hạng trong mỗi điều kiện. AP@200 lấy trung bình precision tại những vị trí đúng trong 200 ảnh đầu, bằng 0 nếu không có ảnh đúng. Kết quả không mô tả phần sau của bảng xếp hạng. [Đối chiếu hai cách cắt](cutoffs.csv) · [Theo lớp](cutoff_per_class.csv)

Khoảng cách Euclid giữa trung bình các embedding đã chuẩn hóa giảm 0,300 → 0,286 và 0,332 → 0,313. Chỉ số này không đo được thứ tự ảnh của từng truy vấn. Giảm kết cấu bằng lọc giữ biên cho Δ −0,15 / −0,04. Làm mờ dần màu về trung bình CLIP trên 24/49 ô giống các góc ảnh nhất cho −0,56 / +0,08. Đây chỉ là ước lượng vùng nền. Các đối chứng vùng bù, rìa ảnh, xoay mặt nạ và trung bình hai embedding nằm trong [bảng kết quả](results.csv).

## 2. Điều gì xảy ra với ảnh sai?

Ở mỗi sketch, so điểm trung bình của các photo đúng lớp khác nguồn với điểm trung bình của 20 photo sai cao nhất. Nếu theo dõi đúng 20 ảnh sai cũ, chênh lệch cosine tăng +0,0251 / +0,0266 khi bỏ màu. Khi chọn lại 20 ảnh sai đứng đầu trên chính bảng xếp hạng mới, chênh lệch lại giảm −0,0181 / −0,0094. Ảnh đúng tăng điểm nhưng các ảnh sai cạnh tranh mới tăng nhiều hơn. Chọn đối thủ bằng FP có thiên lệch chọn mẫu, nên báo cả hai cách và dùng mAP làm tiêu chí chính.

Có 57,3% / 52,4% vị trí trong tập 20 ảnh sai được thay bằng ảnh khác. Trong số ảnh mới, 82,8% / 87,3% thuộc lớp sai đã xuất hiện trong 20 ảnh cũ. Kỳ vọng nếu lấy ngẫu nhiên trong các ảnh sai còn lại là 19,2% / 19,3%, còn nếu lấy hạng 21–200 của riêng các ảnh sai là 87,2% / 89,6%. Sự lặp lại lớp phù hợp với cấu trúc thứ hạng đã có. [Đối chứng](replacement.csv)

Khi bỏ ảnh nguồn khỏi gallery cho cả hai loại truy vấn, sketch đạt 69,13 / 64,64 và photo nguồn đạt 89,03 / 92,35. Trong 689 / 330 lượt sketch không có ảnh đúng ở top 100 / 200, photo nguồn đạt precision ít nhất 50% trong 676 / 315 lượt. Đối chứng này dùng thông tin nguồn sau khi chấm điểm, bao gồm cả khác biệt về nội dung và cách vẽ. [Kết quả](source.csv)

## 3. Người vẽ giữ lại điều gì?

Xóa đúng 1/8 lượng mực ở tám vị trí neo theo đường nối pixel, so với xóa rải rác và xóa theo khoảng cách Euclid cùng lượng mực. Đây là nhóm điểm raster, không có thứ tự bút thật. Với 300 / 252 sketch lấy 12 mỗi lớp, seed 42, cộng hiệu trung bình giữa bản xóa rải rác và bản xóa theo nét làm mAP đổi −0,18 / +0,72. Trong các cặp ảnh đúng khác nguồn và sai gần bằng điểm FP (sai khác tối đa 0,002), tỷ lệ đúng tăng từ khoảng 50% lên 58,64% / 60,61%. Đối chứng vùng tròn cũng đạt 59,52% / 61,36%. Cặp có thể dùng chung ảnh sai, lấy trung bình theo sketch. [Thống kê](near_ties.csv)

## 4. Ghép nét và vùng ảnh

Lấy 32 sketch mỗi lớp với seed 43, loại các ảnh nguồn đã dùng ở lượt 12 sketch mỗi lớp trong từng split. Mẫu này vẫn thuộc các lớp đã phân tích. Giữ nguyên toàn bộ gallery. Tách ảnh nguồn không bảo đảm hai split độc lập với nhau.

| Phép thử trên cùng mẫu | Ext-1, 800 sketch | Ext-2, 672 sketch |
|---|---:|---:|
| FP | 70,37 | 65,41 |
| QprojSR đã lưu từ V114 | 71,76 | 67,38 |
| Trọng số theo mật độ mực | 71,28 | 67,01 |
| Trọng số cố định | 71,22 | 67,00 |
| Xóa vùng cục bộ cùng lượng mực | 71,35 | 67,13 |
| Cộng độ lớn biến thiên trên sketch | 71,42 | 67,10 |
| Ghép biến thiên nét với ô photo | 68,03 | 64,05 |
| Dịch vòng chiều đặc trưng của ô photo | 69,47 | 64,42 |

Mật độ mực chỉ thêm 0,056 và 0,009 điểm so với trọng số cố định. Khi cả 10 cấu hình V114 có AP dưới 50, nó đưa 5/171 và 9/176 lượt qua ngưỡng 50. Mật độ mực phụ thuộc cả độ dày nét, kích thước và chi tiết. Chưa có bằng chứng cho phép dùng đại lượng này để suy ra mức trừu tượng của người vẽ.

Trên mỗi photo, che lần lượt tám ô và tám mặt nạ phân tán tuần hoàn cùng diện tích. Lấy chênh lệch embedding của hai kiểu che. Trên sketch, lấy chênh lệch giữa xóa rải rác và xóa theo nét. Chiếu mỗi chênh lệch vuông góc với embedding gốc của ảnh đó rồi chuẩn hóa. Cho từng nhóm nét chọn ô có tích vô hướng cao nhất, lấy trung bình và cộng vào FP. Chỉ dùng một sketch và một photo khi chấm cặp. Thay đổi so với FP là −2,35 [−2,97, −1,78] và −1,36 [−2,83, +0,03]. Một ô hình chữ nhật có thể cắt qua nhiều bộ phận. Kết quả loại thiết kế này, chưa loại giả thuyết về bộ phận có nghĩa.

Mỗi cấu hình ghép dùng 17 lượt mã hóa mỗi phía. Khi tính cả đối chứng, bộ thử chia sẻ 33 lượt/sketch và 17 lượt/photo. Mã hóa 16 biến thể photo mất khoảng 918 / 739 giây. Chấm đồng thời các cấu hình ghép từ đặc trưng đã lưu mất 5,49 / 3,62 giây, chưa tính evaluator. Hai T4 chạy song song, có tiến trình đối chứng chạy xen kẽ. [Chi phí](cost.csv) · [So sánh ghép theo lớp](effects.csv) · [Đảo thứ tự trong top 200 FP](top200.csv)

## 5. Phạm vi và độ bất định

Mọi giá trị là điểm phần trăm, ngoại trừ cosine và khoảng cách. Phân vị 95% lấy từ 10.000 lượt bootstrap ghép theo lớp với seed 42, giữ nguyên các sketch của mỗi lớp được chọn. Không điều chỉnh nhiều phép thử. Chỉ các can thiệp photo và đối chứng nguồn chạy trên toàn bộ truy vấn. Hai lượt xóa nét là thăm dò trên tập từng được xem, dùng toàn bộ ảnh ứng viên. Không huấn luyện, không dùng text, nhãn hay quan hệ giữa photo để tính điểm. Nhãn dùng để lấy mẫu và đánh giá. Ảnh nguồn chỉ dùng để tách mẫu và chẩn đoán.

Việc che vùng có tiền lệ trong [RISE](https://arxiv.org/abs/1806.07421). Phép lấy cực đại theo từng phần truy vấn rồi cộng có tiền lệ trong [ColBERT](https://arxiv.org/abs/2004.12832). Ở đây, đầu vào của phép ghép là chênh lệch khi che cục bộ và che phân tán. Hai đối chiếu này chưa đủ để khẳng định tính mới. Câu hỏi tiếp theo là liệu nét giúp phân biệt hai lớp dễ nhầm có chuyển được tín hiệu sang các photo cùng lớp khác nguồn. Cần kiểm tra cả đối thủ mới lọt vào sau mỗi can thiệp.
