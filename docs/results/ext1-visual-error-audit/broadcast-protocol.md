# Lệch do thông tin chung hay phần riêng từng patch?

Đặt sau [thử nghiệm đường dẫn](paths-results.md), trước khi tách từng nguồn trong thông điệp. Đây là chẩn đoán trên Ext‑1, không chọn lại ứng viên 17 và không thay ngưỡng loại bằng kết quả của các đối chứng. Chỉ phân tích đường trực tiếp của block 11. Giữ đầu vào MLP như mạng gốc. Mỗi ảnh độc lập, giữ nguyên mọi chỉ số.

[GCNet](https://arxiv.org/abs/1904.11492) phát hiện ngữ cảnh có thể gần giống nhau ở nhiều vị trí. [Phân rã tần số trong ViT](https://arxiv.org/abs/2203.05962) tách trung bình không gian và độ lệch. [TraceCLIP](https://arxiv.org/abs/2607.26107) dùng đối chứng thay cập nhật MLP bằng trung bình khi nghiên cứu định vị. Câu hỏi ở đây là liệu các patch nhận một thông điệp chung từ ít nguồn, và việc ưu tiên những nguồn đó có làm hỏng thứ hạng ở photo. [ResCLIP](https://arxiv.org/abs/2411.15851) điều chỉnh attention để dự đoán dày đặc. Ở đây không đưa attention từ tầng khác vào.

## Ba phần có tổng bằng thông điệp gốc

Với mỗi head, xét 49 hàng attention của các patch đích trên toàn bộ 50 nguồn gồm cả CLS. Gọi p là trung bình hàng theo đích và u là phân bố đều trên nguồn. W nối các head rồi chiếu ra, b là bias sau chiếu. Giá trị V giữ bias gốc. Viết $A_i$ cho attention ở vị trí i sau chiếu.

$$
U=W(uV)+b,\qquad G=W((p-u)V),\qquad R_i=W((a_i-p)V)\\
A_i=U+G+R_i,\qquad \sum_{i=1}^{49}R_i=0\\
T_i(S)=X_i+M_i(X+A)+\sum_{J\in S}J_i,\quad S\subseteq\{U,G,R\}.
$$

- U chứa phần đọc đều từ đủ nguồn và bias. G là thay đổi do một số nguồn được tập trung đọc ở nhiều vị trí. R là phần còn lại thay đổi theo vị trí nhận. G khác U và cũng khác phần đọc đều ở block 12 đã thử trước đây.
- Tính tỷ lệ năng lượng của thông điệp chung bằng $49\|U+G\|^2/\sum_i\|A_i\|^2$. Đo số nguồn hiệu dụng $1/\sum_j p_j^2$, khối lượng CLS và tỷ lệ phần đều trong tích vô hướng với trung bình. U và G có thể triệt nhau, không giả sử hai phần trực giao. Ghi nhận cực đại và trung bình theo head của độ tập trung. Không gán ngữ nghĩa nền hay vật thể cho các nguồn chỉ từ attention.
- Cố định đối tác ở mô hình gốc, chấm đủ tám tập con ở mỗi miền. Mã nhị phân theo thứ tự U, G, R. 000 và 111 phải khớp bản ghi 01 và 11 trước đó. Tính Shapley cho AP theo cả sáu thứ tự, đủ ba đóng góp và tổng đúng theo từng sketch. So cả ba hiệu sketch trừ photo. Khoảng đồng thời Bonferroni 95% cho chín phép so sánh mAP bằng 50.000 bootstrap ghép cặp theo 25 lớp, seed 42. Các chỉ số khác chỉ để mô tả. Mọi hiệu đo khi đổi từng miền độc lập.
- Giả thuyết chính là phần G gây tác hại riêng cho photo. Chỉ coi là có bằng chứng khi khoảng phía photo hoàn toàn âm và khoảng chênh sketch trừ photo hoàn toàn dương. Lúc đó mới có căn cứ cân nhắc cân bằng khối lượng nguồn như [Sinkformers](https://proceedings.mlr.press/v151/sander22a.html). Nếu bác bỏ thì không phát triển hướng đó. Nếu phần chung chiếm nhiều năng lượng nhưng không có tác hại rõ, không dùng độ lớn để chọn phần cần bỏ. Không chọn cấu hình có AP cao nhất trong tám tập con làm phương pháp.
