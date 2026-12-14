# Bỏ cạnh tự chú ý của CLS đã đủ chưa?

[Mục 5.2 của Is CLIP Cross-Eyed?](https://arxiv.org/html/2604.05971v1) đã đặt trọng số CLS tự chú ý ở block cuối bằng 0 rồi chia các trọng số patch còn lại cho tổng của chúng. Nhóm tác giả nghiên cứu trường hợp vật thể lệch khỏi tâm, dùng WhatsUp và GRID. Đây là tiền lệ trực tiếp cho phép phân bổ lại attention (AR). Thí nghiệm dưới đây áp dụng chính phép can thiệp ở từng head trên OpenAI ViT-B/32. Dữ liệu, tác vụ và thước đo là của Sketchy.

## Thiết kế đối chứng

So sánh hai đầu ra. CLS giữ đường residual, mọi bias, MLP 12 và phép chiếu của CLIP. Thông điệp patch dùng tổng value của patch đã chiếu, trừ trung bình theo chiều đặc trưng, nhân gain của ln_post rồi chiếu sang 512 chiều như trong [đầu đọc cố định](../static-patch-read/README.md). Hai đầu ra được chuẩn hóa L2. Mỗi hàng dùng một cosine trực tiếp, không mốc, không text. Không sử dụng nhãn hoặc thống kê ảnh test để thay đổi biểu diễn.

Với query gốc giữ nguyên CLS sau block 11. Với query cố định dùng CLS đầu vào đã cộng vị trí và qua ln_pre, sau đó dùng LayerNorm đầu block 12 và phép chiếu Q. Mọi key và value vẫn lấy từ luồng gốc. Đặc biệt, khi chưa áp dụng AR, key và value của chính CLS vẫn lấy từ đầu vào block 12. Thay query không thay đường residual.

| Biểu diễn | Query | AR | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 | Số trúng mẫu top 10 |
|---|---|---|---:|---:|---:|
| CLS | Gốc | Không | 30,161 / 41,414 | 36,176 / 33,657 | 151 / 117 |
| CLS | Gốc | Có | 48,085 / 65,113 | 56,022 / 51,005 | 423 / 299 |
| CLS | Cố định | Không | 51,558 / 61,939 | 50,326 / 47,275 | 368 / 285 |
| CLS | Cố định | Có | 59,186 / 73,293 | 63,045 / 58,961 | 515 / 408 |
| Thông điệp patch | Gốc | Không | 62,623 / 73,172 | 62,154 / 58,271 | 508 / 380 |
| Thông điệp patch | Gốc | Có | 63,739 / 74,504 | 62,153 / 58,374 | 519 / 381 |
| Thông điệp patch | Cố định | Không | 69,070 / 76,175 | 63,597 / 60,458 | 497 / 469 |
| Thông điệp patch | Cố định | Có | 69,159 / 76,854 | 64,692 / 61,531 | 533 / 490 |

## Đọc riêng đóng góp của query

| Chênh lệch mAP có ghép cặp | Ext-1 | Ext-2 |
|---|---:|---:|
| AR đơn thuần ở CLS gốc | +17,924 [15,161, 20,668] | +19,846 [16,590, 22,971] |
| Đổi query sau AR ở CLS | +11,101 [8,485, 13,829] | +7,023 [4,630, 9,823] |
| AR đơn thuần trên thông điệp patch gốc | +1,116 [−0,308, 2,691] | −0,002 [−1,114, 1,004] |
| Đổi query sau AR trên thông điệp patch | +5,420 [2,959, 7,995] | +2,539 [0,077, 5,544] |

Giữ AR, đổi query ở CLS làm mAP tăng tại 24/25 và 19/21 lớp. Khi chưa áp dụng AR, đổi query đã giúp tăng 21,397 / 14,149 điểm. Tương tác hai bước trên CLS là −10,295 [−13,386, −7,362] / −7,126 [−10,937, −3,159]. Vì vậy không thể cộng hai lợi ích riêng. Với đầu ra chỉ dùng thông điệp patch, AR không loại thêm value CLS nào khỏi tổng. Tác động còn lại là điều chỉnh khối lượng tương đối của các head.

Các mức tăng lớn ở đây thuộc về so khớp **ảnh–ảnh**. Mức tăng của bản đầy đủ sau khi thêm B1 được đo riêng. Khi dùng chuẩn hóa mốc, mức tăng sau AR do riêng query là 3,057 / 2,503 điểm ảnh–ảnh và 0,480 / 0,279 điểm kết hợp. Không suy rộng chênh lệch +11,101 / +7,023 sang hệ thống đầy đủ.

[Mã can thiệp](../../../tf_sbir/cls_redistribution_control.py) · [Chấm](../../../experiments/cls_redistribution_control/study.py) · [Ext-1](results/ar-sketchy_1.json) · [Ext-2](results/ar-sketchy_2.json). Kaggle T4, seed 42, đủ 14.179 / 12.694 sketch và 17.100 / 12.552 photo gồm mọi ảnh trùng. Khoảng 95% lấy mẫu lại theo lớp 5.000 lần, chưa hiệu chỉnh nhiều phép thử. Bốn đầu ra CLS đối chiếu bằng torch.nn.MultiheadAttention, gồm trường hợp chỉ đưa 49 patch vào bảng key và value. Không chọn lại cấu hình TU.

```powershell
python -m experiments.cls_redistribution_control.verify
python -m pytest tests/test_cls_redistribution_control.py -q
```
