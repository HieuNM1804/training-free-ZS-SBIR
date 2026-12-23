# Giữ độ lớn của attention gốc khi sửa mâu thuẫn về thứ tự vị trí

18/12/2026 · research/ordered-spatial-projection tại e04f01ef40504c31c564b8cfdf6853175ac83488 · Tesla T4 · Ext‑1 phát triển. [Ở cùng logit](route_transfer.md), phần chọn vị trí của truy vấn cố định mang thêm tín hiệu về tên đối tượng so với truy vấn CLS hiện tại. [Tương tác miền](route_asymmetry.md) gợi ý chênh lớn hơn ở phía photo. [Khi hai tên đầu bị đảo](route_reversal.txt), độ thiên về tên thứ nhất ở miền đối diện trung bình âm ở cả hai chiều. Tuy nhiên, chỉ san bằng hai tọa độ đầu của sketch có trần +0,306 mAP. Thí nghiệm sau can thiệp vào phép ghi từ patch trong CLIP, không chỉnh điểm hai từ hay hai ảnh.

## Một cơ chế kiểm chứng được

Gọi a là attention gốc của một head từ CLS đến 49 patch ở block 12, tổng bằng 1 trừ khối lượng truyền từ CLS sang chính nó. Gọi f là logit của truy vấn từ CLS khởi đầu trước block 1 khi áp dụng lên cùng các key ở block 12. Thay a bằng nghiệm duy nhất

$$ \hat a = \arg\min_b \|b-a\|_2^2 \quad \text{với } b_i\ge b_j\ \text{nếu } f_i\ge f_j.$$

Mọi khối bị vi phạm thứ tự được thay bằng mức trung bình tương ứng của **a**. Giữ nguyên tổng trọng số mỗi head, cạnh tự chú ý, value, residual, MLP và projection. Nếu thứ tự đã phù hợp thì giữ nguyên toàn bộ. Chỉ dùng thứ tự f nên mọi đổi thang tăng nghiêm ngặt của f đều không ảnh hưởng. Dùng lại [mã hóa z](refine_measure.md) sau khi thay đầu ra CLS. Không thêm nhánh retrieval nào. Giả thuyết là sự phụ thuộc của truy vấn vào ảnh làm sai một phần phân bố vị trí ở lượt đọc cuối, trong khi độ lớn của phân bố này có giá trị. Nếu thay trực tiếp bằng phân bố fixed-prefix cũng đạt ngang hoặc tốt hơn, không được nhận phần chiếu này là đóng góp mới.

[CLIP, ICML 2021](https://proceedings.mlr.press/v139/radford21a.html) cho hai encoder. [Su, NeurIPS 2021](https://proceedings.neurips.cc/paper_files/paper/2021/hash/eaf76caaba574ebf8e825f321c14ba29-Abstract.html) dùng phép hồi quy đẳng điệu để hiệu chỉnh các giá trị nhờ một thứ tự do bên khác cung cấp. [Johnson và cộng sự, ICLR 2023](https://arxiv.org/pdf/2210.01883#page=19) cung cấp phân bố chia căn prior trong z. Chỉ điều chỉnh phép chiếu thứ tự ở mức kết nối spatial bên trong cùng head và kiểm tra lý do dùng CLS chưa đọc ảnh. Không giả định thứ tự cố định luôn đúng. Kết quả lý thuyết về người cung cấp thứ tự biết đáp án không áp dụng nguyên vẹn vào CLIP.

## Đối chứng khóa trước

Cùng đầu đọc z và đầu vào RGB chuẩn ViT-B/32. Mỗi ảnh một lần đi qua 11 block đầu và chỉ cần một đường ở block cuối khi truy hồi. Các điều kiện khác được tính riêng để so sánh. N là bản gốc tái lập từ checkpoint, P là phép chiếu, F thay trực tiếp bằng softmax truy vấn cố định, U chia đều. Tất cả giữ α tự đọc của từng head gốc. Đối chiếu P trên cả hai miền với N, F, U và với thay riêng sketch hoặc riêng photo. Tính trung bình hai thứ tự thay để tách hiệu ứng theo miền, không chọn biến thể theo điểm. Kiểm tra P không kém phương án chỉ thay một miền trước khi coi việc thay cả hai là tiến bộ. Không có ảnh seen, thống kê gallery khi trích xuất, ảnh xám, biên ảnh, TTA, lọc ảnh, xóa trùng, huấn luyện, hay hiệu chỉnh lại điểm.

MVP là P cả hai miền. Chỉ giữ nếu đạt ít nhất 75, vượt B1 × W0 trên Ext‑1 ít nhất 1,5 và vượt B1 ít nhất 4 điểm. Bắt buộc hơn trực tiếp z 78,014 qua CI95 ghép dương, đồng thời hơn F và U qua CI dương để chứng minh phần riêng. Kiểm tra tái lập N từng truy vấn, mAP@all, P@100, cận hòa điểm, tổng trọng số, điều kiện tối ưu, không dùng tham số mới. Bootstrap 25 cụm lớp, trọng số truy vấn, seed 42, 5.000 mẫu, gallery giữ nguyên. Nếu trượt thì bỏ, không sửa bằng nội suy hoặc thêm nhánh.
