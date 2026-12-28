# P268 · Bằng chứng đồng vị trí qua tỷ số hai tổng mũ

Khóa 27/12 trước chạy. Trong 305 truy vấn Ext-2 trượt tên, P267 có 34 trường hợp chỉ tìm thấy tên khi đọc đúng vị trí và 3 chỉ khi lệch. Không trường hợp nào quay lại top 5 sau gộp. Thử kiểm tra tín hiệu chỉ tồn tại nhờ các head đọc cùng vị trí. Phía sketch đặt Z_w(V) = tổng theo i của exp(90 cos(read(m + V_i − mean(V)),t_w)). Cập nhật logit ở cấp từ bằng log Z_w(V) − log Z_w(SV) với S dịch vòng 4h cho từng head h như P267. Mẫu số giữ tập value của từng head và phá liên hệ vị trí. Đây là một phép hiệu chỉnh trước softmax, một embedding và dot gốc. Chỉ MVP dùng dịch cố định, không coi đó là kỳ vọng chính xác. Không thay ảnh, beta, gallery, photo hay từ điển. So đảo chiều, chỉ lấy tử, mẫu, hoán vị định danh từ của chênh. Dự đoán tăng trên nhóm miss và tăng cặp sửa trừ cặp phá, thay đổi tên tốt hơn tráo. Bác nếu dưới +2 Ext1 hoặc +1,5 Ext2, CI lớp không dương hoặc không thắng tráo và tử. P200 gộp sau softmax, P245 bỏ vị trí, P267 gộp trước text. CALIP dùng attention hai chiều và ComCLIP dùng ảnh con. Chưa xác lập novelty.

## Kết quả trên mẫu phát triển

40 sketch mỗi lớp. Ext-1 dùng mAP toàn tập và P@100. Ext-2 dùng mAP@200 và P@200. Bootstrap 10.000 lượt theo lớp. Các dòng best chọn bằng nhãn sau truy hồi và chỉ là cận chẩn đoán.

| Split | Đọc | mAP | Δ | CI 95% |
|---|---|---:|---:|---:|
| 2 | CLIP | 34.949 | -37.993 | [-45.968, -29.284] |
| 2 | Route | 72.941 | +0.000 | [+0.000, +0.000] |
| 2 | ratio | 72.469 | -0.472 | [-1.407, +0.385] |
| 2 | reverse | 72.178 | -0.763 | [-1.632, +0.032] |
| 2 | joint | 73.832 | +0.890 | [-0.060, +1.884] |
| 2 | shift | 73.781 | +0.840 | [+0.062, +1.667] |
| 2 | sham | 72.775 | -0.167 | [-1.171, +0.964] |

Bảng tạm, còn thiếu một split.

Bảng chi tiết gồm [ceiling.csv](ceiling.csv), [class_ap.csv](class_ap.csv), [paired.csv](paired.csv), [runtime.csv](runtime.csv), [scores.csv](scores.csv).
