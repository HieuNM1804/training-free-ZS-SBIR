# Vì sao đóng góp lớn của block 11 biến mất khi tắt riêng nó?

Ở [phép phân rã đầu ra](../word-role-trajectory/README.md), hai lần ghi attention và MLP của block 11 đóng góp 2,472 / 2,301 logit vào chênh lệch giữa hai miền. Khi chỉ tắt thông điệp patch tới CLS ở block này rồi tính lại các bước phía sau, mức thay đổi còn **0,079 / 0,122**. Khi tắt cả thông điệp ở block 12, tác dụng của việc bật lại block 11 tăng lên 2,149 / 2,178. Độ nhạy của đầu ra với một đường truyền phụ thuộc vào đường còn lại.

## Can thiệp

Dùng cùng CLIP ViT-B/32, cùng một ảnh gốc. Từ sau block 10 xét hai lần CLS đọc patch. Ở mỗi lần, giữ nguyên bias và phần tự chú ý của CLS tại đầu vào của lần đó. Có ba phương án cho đóng góp không gồm bias của 49 patch.

- **Tắt** đặt tổng có trọng số bằng 0. Các patch vẫn tham gia tính mẫu số softmax của attention.
- **Đều** lấy trung bình value của patch nhân với tổng attention CLS dành cho patch, riêng từng head.
- **Gốc** giữ nguyên attention và value.

Cập nhật các token song song nên thay riêng đầu ra attention của CLS ở block 11 giữ nguyên các patch đưa vào block 12. CLS sau MLP 11 đi tiếp vào block 12, do đó attention cuối và MLP cuối đều được tính lại. Chín tổ hợp dùng chung trạng thái đến block 10. Không đổi pixel. Sai số tối đa khi giữ cả hai lần đọc gốc là 0,00000228 so với CLIP. [Phép tính](../../../tf_sbir/successive_patch_writes.py) và [kiểm thử bằng cách tính riêng từng tổ hợp](../../../tests/test_successive_patch_writes.py).

Giữ nguyên các nhóm có vai trò từ trái ngược, ghép theo cùng từ và log odds như nghiên cứu trên. Dùng ca gây trượt làm gốc. Đo chênh lệch logit của nhóm cần giữ trừ nhóm gây trượt. Chỉ lấy các vật thể khác cùng lớp. Đại lượng D là chênh lệch này trên photo trừ chênh lệch trên sketch, với cùng prompt drawing ở hai vế. Mỗi ô dưới là D trên Ext-1 / Ext-2.

| Block 11 ↓ và block 12 → | Tắt | Đều | Gốc |
|---|---:|---:|---:|
| Tắt | 0,533 / 0,650 | 2,743 / 4,375 | 3,060 / 5,166 |
| Đều | 1,982 / 2,044 | 3,091 / 4,626 | 3,248 / 5,324 |
| Gốc | 2,682 / 2,828 | 3,194 / 4,793 | 3,139 / 5,288 |

## Phần không cộng được

Ký hiệu D₁₁ là cả hai thông điệp gốc, D₀₀ là cả hai tắt. Tính H = D₁₀ + D₀₁ − D₀₀ − D₁₁. Số dương cho biết tác dụng của block 11 mạnh hơn khi thiếu tín hiệu patch ở block 12. Cũng có thể diễn đạt đối xứng khi đổi thứ tự hai block. Đây là âm của tương tác thường dùng trong thiết kế hai nhân tố. Bộ kiểm tra in tương tác theo dấu thông thường.

| Nơi đo H | Ext-1 | Ext-2 |
|---|---:|---:|
| Sketch khác vật thể cùng lớp | 1,351 | 1,209 |
| Photo khác vật thể cùng lớp | 3,421 | 3,265 |
| Hiệu photo trừ sketch | 2,071 [1,560, 2,784] | 2,055 [1,211, 2,809] |
| Cùng hiệu, lấy đọc đều thay cho tắt | 0,212 [0,069, 0,439] | 0,203 [−0,028, 0,410] |
| Cùng hiệu, chuyển sang prompt photo | 1,996 | 1,947 |
| Cùng hiệu, ghép trên nhánh B1 nhân trùng từ CLS | 1,969 | 2,089 |

Đổi prompt vẫn cho kết quả tương tự. Giữ lại trung bình value làm giảm phần tương tác. Trong điều kiện này, khác biệt giữa hai miền phụ thuộc mạnh vào việc **có truyền nội dung từ các patch**. Riêng ở sketch ban đầu sau ghép, H của hai vai trò chỉ chênh −0,053 / 0,009. Một cơ chế nhắm sửa xác suất từ của sketch dựa trực tiếp vào H sẽ cần thêm chứng cứ.

Phép tắt chỉ chặn thông điệp từ patch tới CLS, trong khi phép cộng trước đó tính cả thành phần tự chú ý và MLP. H không cho biết phần nào do attention chủ động thay đổi, phần nào là hiệu ứng toán học từ mẫu số chuẩn hóa. [The Hydra Effect](https://arxiv.org/abs/2307.15771) và [Explorations of Self-Repair in Language Models](https://proceedings.mlr.press/v235/rushing24a.html) đã khảo sát bù trừ sau can thiệp trong mô hình ngôn ngữ. [Sufficient Before Necessary](https://arxiv.org/abs/2612.08358) kiểm tra đường truyền thị giác qua can thiệp trong mô hình thị giác–ngôn ngữ. Ở đây câu hỏi là hiệu ứng đổi theo miền của cùng CLIP trên từ có tác động tới thứ hạng. Việc đo H riêng chưa chứng minh một giải pháp cải thiện mAP.

[Mã chạy](../../../experiments/successive_patch_writes/study.py) · [Ext-1](results/writes-sketchy_1.json) · [Ext-2](results/writes-sketchy_2.json). Hai T4, seed 42, không huấn luyện, không gradient, không thêm ảnh. Chạy trên toàn bộ 14.179 / 12.694 sketch và 17.100 / 12.552 photo kể cả dòng trùng. Phân nhóm sau chấm có dùng nhãn. Khoảng 95% lấy mẫu lại 5.000 lần theo từ của 370 / 269 truy vấn ghép được, 20 / 15 từ, chưa hiệu chỉnh cho nhiều phép thử hoặc tương quan giữa các từ. Kết quả thăm dò, không chấm TU.

```powershell
python -m experiments.successive_patch_writes.verify
python -m pytest tests/test_successive_patch_writes.py -q
```
