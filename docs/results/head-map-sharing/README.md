# Lợi ích nằm ở vùng chung hay vùng riêng của các head?

Ở mỗi head h, trừ trung bình 49 logit trước softmax của một ảnh để được Lₕ. Viết Lₕ = C + Dₕ với C là trung bình qua 12 head. Đầu đọc chung dùng softmax(C) cho tất cả head. Đầu đọc riêng dùng softmax(Dₕ). Phép thử giữ nguyên toàn bộ value, thứ tự không gian và phép chiếu. Mỗi ảnh có C và D riêng. Không tính trung bình qua gallery.

Thử cùng một bộ patch với hai cách tạo query. Cách gốc dùng CLS ngay trước block 12. Cách cố định dùng CLS đầu vào trước block 1 rồi áp dụng LayerNorm và phép tạo query của block 12. Trong cả hai, tổng trọng số dành cho patch có thể phụ thuộc vào cạnh tự chú ý của CLS. Các hàng giữa bỏ cạnh này, do đó tổng bằng 1 ở mọi head.

| Cách phân trọng số | Gốc Ext-1 / Ext-2 | Cố định Ext-1 / Ext-2 |
|---|---:|---:|
| Có cạnh tự chú ý | 65,682 / 65,822 | 69,069 / 67,811 |
| Mỗi head phân bổ đủ 1 cho patch | 66,835 / 66,080 | 69,718 / 68,455 |
| Chỉ C | 67,659 / 65,578 | 70,384 / 68,318 |
| Chỉ Dₕ | 48,226 / 49,706 | 53,250 / 53,775 |
| Dời bản đồ của head h sang head h + 6 theo modulo 12 | 66,287 / 65,633 | 69,539 / 68,130 |
| Giữ C, thay Dₕ của cách kia vào | 67,650 / 66,895 | 69,816 / 68,608 |
| Chung xác suất trung bình sau softmax | 67,660 / 65,724 | 70,198 / 68,286 |
| Chung softmax(C), trả lại tổng trọng số từng head | 66,633 / 65,058 | 69,493 / 67,635 |

Đơn vị mAP ảnh–ảnh sau chuẩn hóa theo 4.096 mốc seen. Ext-1 dùng AP@all, Ext-2 dùng AP@200. Dữ liệu lưu kèm cả cosine trực tiếp trước chuẩn hóa theo mốc.

## So sánh thay C trước và sau khi thay D

Khi bỏ cạnh tự chú ý, có bốn điều kiện giao nhau giữa C và D của hai cách. Lấy trung bình hai thứ tự thay đổi, kiểm tra tổng bằng chênh lệch AP trên từng truy vấn.

| Mức tăng mAP từ query gốc sang cố định | Ext-1 | Ext-2 |
|---|---:|---:|
| Do C | +2,525 [1,652, 3,397] | +2,044 [0,421, 3,702] |
| Do D | +0,359 [−0,921, 1,586] | +0,331 [−0,921, 2,186] |
| Tổng | +2,884 [1,299, 4,451] | +2,375 [−0,161, 5,566] |

Bỏ C làm giảm 16,468 / 14,679 điểm với query cố định. Chỉ giữ C làm thay đổi +0,665 / −0,137. Tráo bản đồ giữa các head làm thay đổi −0,180 / −0,324. Cả hai khoảng 95% khi tráo đều chứa 0. So sánh này có thể cùng thay đổi độ tập trung của softmax. Ưu tiên phép thay chéo C và D để đo mức tăng.

Khi dùng cosine trực tiếp, C đóng góp +3,048 / +2,120 điểm, D đóng góp +2,457 / +0,483. Phần riêng từng head còn đáng kể trên Ext-1 theo cách đo này. Không có cơ sở gộp các phép chiếu value của các head hoặc bỏ chúng ở phần khác của CLIP.

## So sánh hai miền

Tỷ trọng chung bằng tổng ‖C‖² chia tổng trung bình ‖Lₕ‖² qua các ảnh. Thành phần chéo bằng 0 do D trung bình bằng 0. Kết quả là tỷ trọng tín hiệu trước softmax, không phải phần trăm mAP.

| Miền | Tỷ trọng C gốc | Tỷ trọng C cố định | Cosine C gốc với C cố định |
|---|---:|---:|---:|
| Sketch | 81,20% / 80,79% | 84,53% / 84,09% | 0,955 / 0,957 |
| Photo | 66,36% / 66,16% | 75,80% / 76,03% | 0,925 / 0,921 |

Ở photo, phần chung tăng nhiều hơn khi tránh dùng CLS cuối. Vẫn chưa chứng minh chính việc tăng tỷ trọng gây tăng mAP. Một tín hiệu khác cần kiểm tra là tương quan giữa C của query cố định với độ dài của key ghép 12 head theo vị trí. Trung bình tương quan theo từng ảnh là −0,919 / −0,921 trên sketch và −0,925 / −0,920 trên photo. Độ dài key phụ thuộc gốc tọa độ. [AttentionViz](https://arxiv.org/abs/2305.03210) đã chỉ ra dịch chuyển đồng thời các key giữ nguyên softmax. Vì vậy tương quan cao chưa giải thích được cơ chế.

[Ext-1](results/heads-sketchy_1.json) · [Ext-2](results/heads-sketchy_2.json) · [Mã tách bản đồ](../../../tf_sbir/head_map_sharing.py) · [Đo retrieval](../../../experiments/head_map_sharing/study.py). Pilot chẩn đoán 800 / 672 sketch, đủ 17.100 / 12.552 photo gồm toàn bộ bản trùng, seed 42, Kaggle T4, CLIP ViT-B/32 đóng băng. Khoảng 95% lấy mẫu lại theo lớp 5.000 lần, chưa điều chỉnh nhiều phép thử. Không chọn lại cấu hình dựa vào các hàng này.

```powershell
python -m experiments.head_map_sharing.verify
python -m pytest tests/test_head_map_sharing.py -q
```
