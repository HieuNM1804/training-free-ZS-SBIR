# Những lần sửa đúng thứ tự nào còn tác dụng sau khi nhân trùng từ?

[Thử nghiệm chặn thông điệp patch trước](../early-write-ablation/README.md) tăng mAP ảnh–ảnh nhiều hơn mAP kết hợp. [Tách tác động của từng hệ số](../query-domain-intervention/README.md) cho thấy phần lớn mức giảm lợi ích biên liên quan tới hệ số W đo trùng từ. Hai khả năng có hệ quả khác nhau. Nếu W khiến cả hai phương pháp cùng sai thì thông tin hình học hữu ích đang bị lấn át. Nếu W làm cả hai cùng đúng thì phương pháp cũ vốn đã có một con đường khác sửa lỗi.

## Mọi cặp đúng–sai trên hai pilot

Với mỗi sketch, xét từng cặp gồm một photo đúng lớp và một photo sai lớp. Điểm G₀ dùng thông điệp cuối gốc, G₁ dùng thông điệp cuối khi chặn lần đọc trước. Cả hai dùng cùng cách chiếu, B1, trung bình hai cosine và hệ số hiệp phương sai. Ở mỗi cặp, so thứ tự theo G₀, G₁, G₀W, G₁W và W. Mỗi phép so có ba trạng thái gồm thua, hòa và thắng. Lưu đủ 243 ô cho mỗi truy vấn. Không lấy mẫu các cặp. Chuẩn hóa theo số cặp trong từng truy vấn rồi lấy trung bình đều theo sketch. Các tỷ lệ có điều kiện dưới đây là tỷ số giữa các khối lượng đã lấy trung bình.

Trong số các cặp mà G₀ xếp sai và G₁ xếp đúng nghiêm ngặt, bảng cho biết điều gì xảy ra sau khi nhân W vào cả hai.

| Sau khi nhân trùng từ | Ext-1 | Ext-2 |
|---|---:|---:|
| Cả hai đúng | 67,02% | 64,83% |
| Cả hai sai | 14,85% | 17,17% |
| Chỉ phương pháp mới đúng | 18,06% | 17,88% |
| Chỉ phương pháp cũ đúng | 0,07% | 0,12% |
| Có ít nhất một lần hòa | <0,01% | <0,01% |

Cơ hội cải thiện giảm chủ yếu vì cả hai đã cùng đúng. Khi cả hai photo có điểm hình học dương ở cả hai đầu, phép nhân với cùng một tỷ số W chỉ có thể giữ lần sửa hoặc làm hai đầu giống nhau. Đảo ngược hoàn toàn vẫn có thể xảy ra khi có điểm hình học âm.

## Tách chính xác phần giảm

Gọi T là tỷ lệ photo đúng thắng một photo sai, mỗi lần hòa tính nửa điểm. Lợi ích biên ban đầu là Δ = T(G₁) − T(G₀), sau khi dùng W là Δ′ = T(G₁W) − T(G₀W). Bảng dưới dùng cả cặp sửa đúng và cặp đổi thành sai. Đơn vị là điểm phần trăm của T.

| Thành phần | Ext-1 | Ext-2 |
|---|---:|---:|
| Δ | +0,2160 | +0,3166 |
| Δ′ | +0,0770 | +0,1398 |
| Hai đầu cùng đúng sau W | −0,1864 | −0,2279 |
| Hai đầu cùng sai sau W | +0,0033 | −0,0340 |
| Trước W cùng thứ tự, chỉ khác nhau sau W | +0,0446 | +0,0861 |
| Đổi chiều của lần sửa hoặc lần làm hỏng | −0,0004 | −0,0010 |
| Có hòa trong bốn thứ tự | <0,0001 | <0,0001 |
| Tổng Δ′ − Δ | −0,1390 [−0,2634, −0,0243] | −0,1768 [−0,2950, −0,0676] |

Đây là phân rã của **xác suất đúng trên một cặp**, không phải đẳng thức về mAP. Cặp có thứ tự không đổi ở cả hai cấu hình đóng góp 0. Hàng có hòa tính tách khỏi bốn hàng còn lại. Từng số đếm biên được đối chiếu bằng tìm kiếm nhị phân trên điểm đã sắp ở lớp sai.

## Đối chứng vùng đầu và nhánh thị giác

Giữ riêng K photo sai có điểm G₀W cao nhất với mỗi truy vấn, K = 100 / 200. Điều kiện chọn này dùng nhãn và ưu tiên các ca khó của phương pháp cũ. Nó không áp dụng trong thuật toán. Trong nhóm đã sửa theo G, 77,79% / 69,07% trở thành cùng đúng, 18,77% / 26,23% cùng sai và chỉ 3,44% / 4,69% còn khác biệt đúng theo hướng cũ. Trên toàn bộ nhóm cặp ở vùng đầu, Δ giảm từ +2,017 / +1,184 còn +0,337 / +0,398.

Khi chỉ dùng cosine thị giác thay G trên mọi cặp, trong nhóm sửa đúng có 58,49% / 58,79% trở thành cùng đúng sau W. Lợi ích biên T giảm từ +0,369 / +0,663 còn +0,139 / +0,320. Tỷ lệ trùng hiệu quả cao chưa chứng minh hai nguồn biểu diễn cùng thông tin.

[Phép đếm](../../../tf_sbir/lexical_visual_crossings.py) · [Mã chạy](../../../experiments/lexical_visual_crossings/study.py) · [Ext-1](results/crossings-sketchy_1.json) · [Ext-2](results/crossings-sketchy_2.json). Dùng 800 / 672 sketch cố định với 17.100 / 12.552 dòng photo gồm mọi bản sao, tổng 8.977.334.528 / 4.786.397.632 cặp. Số cặp lớn không làm tăng số lớp độc lập. Khoảng 95% lấy mẫu lại theo lớp 5.000 lần với seed 42, chưa điều chỉnh cho thăm dò. Dùng trực tiếp điểm float32 trước bước chuẩn hóa của bộ chấm. Không thay bất kỳ kết quả chính thức nào. Không chấm TU. Hai Tesla T4, CLIP ViT-B/32 cố định, không gradient.

```powershell
python -m experiments.lexical_visual_crossings.verify
python -m pytest tests/test_lexical_visual_crossings.py -q
```
