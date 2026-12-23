# Dữ liệu đi từ CLS đến patch làm được gì khi lớp cuối đọc lại?

22/12/2026 · `research/cls-conditional-contrast` nền `4922e206` · Chẩn đoán trên Sketchy Ext‑1 · CLIP ViT‑B/32 khóa · T4. [Thử nghiệm trước](role_return.txt) bác bỏ dự báo CLS đọc lại vị trí vừa nhận nó nhiều hơn kỳ vọng hoán vị. Hủy phương pháp ngắt đường quay. Mặt khác tại cặp block cuối, bỏ đường này làm dịch chuyển CLS ở photo 0,295 và sketch 0,191. Trong 2.193 cặp cùng nguồn và số ô lặp, bản vẽ dịch chuyển nhiều lại có AP của z cao hơn 6,009 điểm. Cần phân biệt việc CLS mang thông tin cần thiết với trường hợp ảnh vốn dễ nhận dạng chỉ tình cờ thay đổi nhiều.

## Một phép phân rã không phụ thuộc gốc của value

Phép phân rã nghiên cứu **chính đường truyền cuối cùng có thể đi từ CLS qua patch rồi về đầu ra**, 11→12. Đây là cặp cuối đã chỉ định trong phân tích trước. Không chọn tầng để làm phương pháp hay thay z. [Ma và cộng sự](https://arxiv.org/html/2611.40443v1) chặn attention của patch tới CLS. [Fesser và cộng sự](https://arxiv.org/abs/2606.08105) phân biệt token nhận attention để ngừng cập nhật và để phát thông tin toàn cục. [Gandelsman và cộng sự](https://arxiv.org/abs/2310.05916) phân tích đóng góp attention trong CLIP. Chẩn đoán này dùng một phép chiếu có nghiệm duy nhất để tách **trong từng ảnh, từng head** hai ảnh hưởng cùng hiện diện, không cần phân loại head, không cần giả định vector 0 là không có nội dung.

Gọi bᵢ là khối lượng từ patch i dành cho CLS, c là value của CLS và uᵢ là trung bình value patch theo attention chỉ giữa các patch. Khi bỏ CLS khỏi danh sách nguồn phát của patch, đầu ra là uᵢ. Khi giữ thì chênh là dᵢ=bᵢ(c−uᵢ). Phép chiếu bình phương tối thiểu của toàn ma trận d lên dạng bᵢv có nghiệm

$$
m=\frac{\sum_i b_i^2 u_i}{\sum_i b_i^2},\quad B_i=b_i(c-m),\quad L_i=b_i(m-u_i),\quad d=B+L .
$$

Nếu b bằng 0, cả hai hạng bằng 0. B đưa cùng một hướng tương phản giữa CLS và tâm thông điệp patch vào từng vị trí, với biên độ khác nhau. L kéo từng thông điệp patch về tâm m theo b, không cần nội dung c. B và L trực giao theo tích Frobenius trước projection đầu ra. Không tuyên bố trực giao sau projection, residual hoặc MLP. Cộng cùng một vector vào mọi value trong một head không thay đổi B và L.

## Phép thử cơ chế

Từ cùng trạng thái ở block 11, giữ nguyên CLS và mọi bước sau, đo đủ bốn trạng thái của thông điệp patch u, u+B, u+L, u+B+L. Tính lại MLP và block 12. Dùng z với đúng từ, prompt, prior và scale đã khóa. Tất cả nhánh là điều kiện đối chứng, mỗi lần dùng một descriptor duy nhất, không gộp kết quả. Chỉ đổi một miền trong một lần đánh giá để kiểm tra riêng hai vai trò. Không chọn cấu hình bất đối xứng từ bảng. Tái lập nguyên bản cả mAP@all, P@100, mAP@200, P@200 trên 14.179 sketch và 17.100 photo nguyên vẹn. Kiểm tra thêm AP mỗi sketch và sai số chặn trực tiếp.

Dự báo chính là phát hướng chung B đóng góp vào nhận dạng theo lớp ở sketch nhiều hơn L. Hiệu tác dụng trung bình hai thứ tự đưa từng phần trở lại chính là AP(u+B)−AP(u+L). Đòi khoảng 95% dương ở @all và @200 và tác dụng trung bình của B dương ở cả hai. Dùng cùng phép so ở photo làm đối chứng miền, báo tương tác hai phần. Kiểm tra phụ là AP(z gốc) trừ AP(u) ở những cặp có chuyển động CLS khác nhau. Chỉ xem độ dịch chuyển là chỉ dấu ích lợi nếu phân biệt được mức giảm AP do can thiệp, có CI dương sau ghép cặp cùng nguồn và số ô lặp. Bootstrap 25 lớp với 5.000 mẫu seed 42, giữ gallery cố định. Nếu không đủ bằng chứng, bác bỏ giả thuyết tương ứng. Không tạo hệ số, không đổi tầng và không dùng đối chứng thắng sát nút làm phương pháp.
