# Dấu của tương quan giữa CLS và patch xuất hiện ở đâu?

Đặt sau khi thấy [độ khớp âm với trung bình 50 token](canvas.md) và trước khi đo từng phép biến đổi. Nhánh research/cls-patch-sign-origin. Chỉ dùng Ext‑1. Chẩn đoán CLIP ViT‑B/32 đóng băng, không thay đổi đặc trưng truy hồi hoặc xếp hạng.

[Marouani và cộng sự, ICLR 2026](https://arxiv.org/abs/2602.08626) đo cosine giữa CLS và patch của một ảnh qua các bước xử lý và cho thấy LayerNorm có thể làm giảm độ tương tự. [SegEarth-OV, CVPR 2025](https://arxiv.org/abs/2410.01768) trừ một phần CLS khỏi các patch trong phân đoạn. Không suy từ hai tiền lệ này rằng phép trừ sẽ giúp SBIR. Ở đây kiểm tra phần biến thiên **giữa các lớp qua hai miền và qua hai nửa tách nguồn**. Phải tách nó khỏi hướng trung bình chung của mọi ảnh và khỏi chính token CLS của phía đối tác.

## Năm phép đo tại cùng một block

Giữ nguyên đầu vào X của block 11 và làm đúng thứ tự của mạng. Đo CLS riêng và trung bình 49 patch riêng sau từng biến đổi. Không đi qua softmax khi định nghĩa các đại lượng này.

$$
X,\quad D=(X-\mu)/\sqrt{\sigma^2+\epsilon},\quad H=\gamma D+\beta,\quad V=W_vH+b_v,\quad T=W_o V+b_o.
$$

Đo thêm cosine chưa trừ trung bình trên cùng ảnh, lấy trung bình 49 cosine giữa CLS và từng patch. Chỉ dùng mô tả, không lấy so trực tiếp trị số của cosine này với r. Ở T, tái lập phép đo trước bằng cách dựng lại trung bình 50 token từ hai nhóm. Kiểm tra cả trạng thái CLS và patch tái tạo đúng đầu đọc cũ.

Áp dụng cùng hệ số r của [giao thức ô phẳng](canvas-protocol.md). Truy vấn gồm mọi sketch hoặc các photo nguồn, lấy đều theo nguồn rồi theo lớp. Đối tác là trung bình 50 nguồn khác cùng lớp ở nửa đối diện. Có bốn kiểu so gồm CLS với patch, patch với patch, CLS với CLS và patch với CLS. Chấm cả hai chiều sketch → photo và photo → sketch để kiểm tra sự phụ thuộc vào cách chuẩn hóa phương sai truy vấn cá thể. Cả hai chiều này là phép đo biểu diễn, không phải bài toán truy hồi bổ sung.

## Điều kiện giải thích

Các kiểm định chính gồm r của CLS với patch ở năm trạng thái nhân hai chiều, bốn thay đổi liên tiếp nhân hai chiều, cùng r của CLS với CLS và r của patch với patch ở trạng thái T nhân hai chiều. Tổng 22 khoảng Bonferroni đồng thời 95%, 50.000 bootstrap theo lớp ghép cặp, seed 42. Các tổ hợp còn lại là mô tả.

Chỉ gọi là đổi dấu tại một phép biến đổi khi trước đó khoảng nằm hoàn toàn phía dương, sau đó hoàn toàn phía âm và khoảng của thay đổi nằm hoàn toàn phía âm. Nếu dấu âm đã có ở X thì không quy nguồn gốc ban đầu cho block 11. Nếu r của hai loại token cùng loại đều dương còn CLS với patch âm ở cuối, coi đây là dấu hiệu phân vai có thông tin về lớp. Không gán cơ chế nhân quả lên AP chỉ từ tương quan và không thử đảo dấu bằng cách chọn kết quả lớn nhất.
