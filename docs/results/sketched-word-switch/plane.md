# Giữ nguyên điểm từ mà đảo được vùng nổi bật

[Phép đo đầu tiên](README.md) cho thấy thông tin vị trí vẫn còn sau khi loại phần đóng góp theo độ lớn từng patch. Để tách thông tin vị trí khỏi thông tin quyết định ở cấp toàn ảnh, thí nghiệm thứ hai giữ nguyên cả hai đầu ra của CLIP và thay hướng của phần bằng chứng không bị hai đầu ra đó ràng buộc.

## Xoay theo hướng nào?

Với **từng photo riêng**, hai đầu mút u₀, u₁ đều có độ dài 1. u₀ không có thông điệp patch cuối vào CLS, u₁ là đầu ra thật. Đặt d theo u₁ − u₀ và m theo u₁ + u₀, chuẩn hóa cả hai và loại sai số chiếu chéo. Chúng tạo cơ sở trực chuẩn của một mặt phẳng P trong 512 chiều. Giữ nguyên hình chiếu lên P rồi đảo dấu 510 tọa độ còn lại. Đây là phép xoay nửa vòng trên từng cặp chiều trong không gian bù, kết quả không phụ thuộc cách ghép cặp.

```text
R(x) = 2[(x · d)d + (x · m)m] − x
R(u₀) = u₀             R(u₁) = u₁
R(δᵢ) · R(δⱼ) = δᵢ · δⱼ
```

Cùng phép xoay tác động lên 49 đóng góp δᵢ trong một photo. Không xoay sketch, không đưa photo về phía ảnh đích. Đây là đối chứng đại số trên phân rã, không khẳng định có ảnh RGB tạo ra trạng thái đã xoay. Mọi logit từ điển của cả hai đầu mút giữ nguyên. Tổng đóng góp vẫn bằng u₁ − u₀ trong sai số làm tròn. Vì độ lớn của từng δᵢ không đổi, bản đồ phân bổ theo độ lớn cũng cố định.

Gọi E là ma trận có hàng Eᵢ = δᵢ − pᵢΣⱼδⱼ, trong đó pᵢ tỷ lệ với độ dài δᵢ. Gọi w = 100(tₐ − tᵦ) là hướng đối chiếu hai từ. Bản đồ e = Ew từ thí nghiệm trước phân thành

```text
e∥ = (Ed)(d · w) + (Em)(m · w)
e⊥ = e − e∥
e sau xoay = e∥ − e⊥
```

Hai hệ số d · w và m · w có thể tính lại từ hai đầu mút và hai biên logit. Bản thân Ed và Em vẫn cần các patch. Không thể dựng lại bản đồ từ mỗi logit toàn ảnh. Do d · w dương ở nhóm đổi từ, bản đồ theo thành phần d sau khi chuẩn hóa bằng bản đồ Ed không cần từ. Hai vector trực giao trong không gian 512 chiều vẫn có thể sinh ra hai bản đồ cùng nổi bật ở một số ô trên lưới 7 × 7.

[On Identifiability in Transformers, mục 3](https://arxiv.org/pdf/1908.04211) nghiên cứu những thay đổi trọng số attention mà đầu ra không nhận biết. Bài đó sử dụng điều kiện về độ dài chuỗi và chiều head. Ở CLIP ViT-B/32, 50 token ít hơn 64 chiều mỗi head, nên không dùng điều kiện đó để kết luận. Ở đây độ tự do đến từ việc cố định hai vector ở không gian **đầu ra**, hoàn toàn không đổi attention. [Đối chứng phản chiếu trước đây](../layernorm-fiber/README.md) lại can thiệp vào đầu vào MLP để thay đổi dự đoán. Thí nghiệm này giữ cố định dự đoán trước và sau thông điệp.

## Hai đại lượng có thể cho kết luận khác nhau

Trên các photo đổi từ, cột đầu là mức khớp giữa cùng photo với bản vẽ thật trừ bản vẽ khác nguồn trong lớp. Đây là phép đo cộng tính trước chuẩn hóa. Cột hai chấm cosine giữa bản đồ tương phản sketch và bản đồ photo đã trừ trung bình, chuẩn hóa L2 từng ảnh. Chọn đúng nguồn khi so với từng photo còn lại trong lớp, hòa được nửa điểm. Ở cột cuối, xếp toàn gallery và đếm nguồn trong 10 vị trí đầu. Để tính hai cột cuối, mọi photo đều là ứng viên, kể cả photo không đổi từ. Chỉ chia nhóm theo nguồn sau khi chấm. Mỗi ô là Ext-1 / Ext-2.

| Bản đồ | Khớp nguồn trừ đối chứng | Thắng trong lớp (%) | Nguồn top 10 toàn gallery |
|---|---:|---:|---:|
| e đầy đủ | +1,224 / +1,275 | 64,45 / 66,93 | 93 / 120 |
| e∥ | +0,315 / +0,335 | 67,92 / 67,30 | 100 / 102 |
| e⊥ | +0,909 / +0,941 | 61,64 / 64,29 | 98 / 125 |
| e sau xoay | −0,594 / −0,606 | 43,99 / 41,37 | 45 / 50 |
| Ed, không dùng từ | +0,0367 / +0,0397 | 66,93 / 66,29 | 99 / 96 |

Ed không có hệ số logit nên chỉ các cột xếp hạng có cùng đơn vị để đối chiếu. **Hai dự đoán đầu đạt.** Thành phần ngoài mặt phẳng đóng góp 74,27% / 73,74% vào lợi thế khớp vị trí của e. Hiệu của nó trừ nửa lợi thế ban đầu là +0,297 [0,165, 0,432] / +0,303 [0,195, 0,417]. Đảo dấu thành phần đó làm đảo dấu lợi thế dù mọi điểm từ toàn ảnh, độ lớn và tích vô hướng giữa các đóng góp đều không đổi.

**Dự đoán thứ ba không đạt.** Bản đồ thật vượt bản đồ xoay 20,45 / 25,56 điểm phần trăm tỷ lệ thắng trong lớp, nhưng so với riêng mặt phẳng lại là −3,47 [−7,18, −0,13] / −0,36 [−4,55, 3,98]. Trên toàn bộ sketch, bản đồ e cho 174 / 195 lượt trúng nguồn ở top 10. Ed cho 208 / 216. [Bản đồ chi tiết trực tiếp ở hai miền](../paired-patch-support/README.md) từng đạt 363 / 403. Không thể suy từ phần đóng góp lớn của e⊥ trên cùng photo rằng nó cải thiện thứ hạng khi có nhiều ứng viên.

Cần xét liệu phần ngoài mặt phẳng vẫn chủ yếu đánh dấu **cùng vị trí** như các bản đồ không dùng từ. [Phép thử tiếp theo](spatial.md) cố định thêm các phép đọc không gian và đổi cặp từ giữa các nguồn.

## Tái lập

Cùng dữ liệu, cách lấy mẫu lại theo lớp và cách giữ ảnh trùng như [thí nghiệm chính](README.md). Sai lệch lớn nhất của các tích vô hướng giữa patch dưới 10⁻¹⁵ và của logit đầu mút dưới 2 × 10⁻¹³. Sai số tổng vector sau phản chiếu dưới 0,0000005. Đối chứng tính bằng float64 sau khi lấy lựa chọn từ gốc ở float32. Đã đối chiếu từng cặp từ và từng hiệu ưu tiên với lượt trước.

[Mã hình học](../../../tf_sbir/word_switch_plane.py) · [Dự đoán](../../../experiments/sketched_word_switch/plane.py) · [Ext-1](results/plane-sketchy_1.json) · [Ext-2](results/plane-sketchy_2.json)

```powershell
python -m pytest tests/test_word_switch_plane.py -q
python -m experiments.sketched_word_switch.verify_plane
```
