# Độ dài của key có giải thích được cách CLIP chọn vị trí?

[Thí nghiệm chia sẻ bản đồ](../head-map-sharing/README.md) cho thấy logit cao thường đi kèm với key ngắn. Ta kiểm tra cách giải thích này bằng một phép đổi gốc tọa độ giữ nguyên phân bố attention và bằng cách can thiệp vào từng thành phần của key.

## Đổi dấu tương quan mà vẫn giữ cùng trọng số

Ghép 12 head thành một vector. Với q cố định cho một ảnh, kᵢ là key của patch i và μ là trung bình của 49 key patch trong chính ảnh này. Bản đồ chung trước softmax sau khi trừ trung bình có biểu thức Cᵢ = q·(kᵢ − μ) / (12√64). Dời đồng thời mọi key đi một vector bất kỳ không đổi C. Đây là tính bất biến được [AttentionViz](https://arxiv.org/abs/2305.03210) dùng để trực quan hóa. Trong SBIR, có thể dùng nó để bác bỏ việc gán vai trò đặc biệt cho độ dài key tại một gốc tọa độ cụ thể.

Bảng dưới dùng query từ CLS đầu vào cho mọi ảnh. Tính tương quan Pearson trên 49 vị trí trong từng ảnh rồi lấy trung bình.

| Độ dài so với C | Sketch Ext-1 / Ext-2 | Photo Ext-1 / Ext-2 |
|---|---:|---:|
| ‖kᵢ‖ | −0,919 / −0,921 | −0,925 / −0,920 |
| ‖kᵢ − μ‖ | +0,687 / +0,684 | +0,558 / +0,560 |
| ‖kᵢ − 2μ‖ | +0,933 / +0,935 | +0,867 / +0,855 |

Sai lệch trọng số lớn nhất sau khi dịch 2μ dưới 0,0000003 ở cả hai query, trên toàn bộ mốc, pilot và gallery. Một quan hệ âm giữa độ dài key và attention trong hệ tọa độ gốc không đủ để kết luận key ngắn là nguyên nhân.

## Tách từng phép biến đổi trước softmax

Mỗi hàng dùng cùng value gốc và cùng một bản đồ qua các head. Hàng có ký hiệu † đặt lại độ lệch chuẩn của logit theo C trên từng ảnh. Đây là đối chứng có biết độ lớn tín hiệu gốc. Các phép thay bằng chuẩn chung giữ nguyên hướng riêng từng key, bằng hướng chung giữ độ dài riêng từng key. Đặt d = key CLS − μ. Trục d không phụ thuộc phép dời gốc đồng thời ở CLS và các patch.

| Cách tạo bản đồ | Query gốc Ext-1 / Ext-2 | Query cố định Ext-1 / Ext-2 |
|---|---:|---:|
| C | 67,659 / 65,578 | 70,384 / 68,318 |
| Chiếu q lên μ | 69,009 / 67,617 | 69,580 / 68,135 |
| Chỉ giữ phần vuông góc với μ | 31,245 / 30,299 | 46,279 / 45,680 |
| Đặt độ dài key bằng độ dài trung bình | 65,288 / 63,333 | 69,627 / 67,728 |
| Đặt hướng key bằng hướng μ | 58,419 / 58,224 | 59,713 / 59,682 |
| −‖kᵢ‖ † | 65,235 / 63,805 | 66,712 / 64,902 |
| −‖kᵢ − μ‖ † | 12,728 / 15,533 | 9,764 / 13,966 |
| −‖kᵢ − 2μ‖ † | 12,379 / 14,926 | 9,466 / 12,581 |
| d·(kᵢ − μ) † | 68,440 / 67,446 | 68,726 / 67,970 |
| Chiếu q lên d | 67,919 / 66,759 | 67,758 / 66,824 |
| Chỉ giữ phần vuông góc với d | 39,607 / 37,608 | 58,719 / 58,219 |

**Điểm cần phân biệt.** Khi dùng query cố định, đặt mọi độ dài bằng nhau chỉ làm giảm 0,757 / 0,591 điểm. Đặt mọi hướng bằng nhau làm giảm 10,671 / 8,636 điểm. Khi giữ các key gốc, chiếu query lên μ giúp query cuối của mạng thêm 1,350 [0,641, 2,069] / 2,039 [0,976, 3,214] điểm nhưng lại làm query cố định giảm 0,804 / 0,184 điểm. Các kết quả dựa trên μ phụ thuộc hệ tọa độ có sẵn trong checkpoint.

Trục d cho một đối chứng độc lập với cách đặt gốc. Gỡ phần chiếu lên d khỏi query cố định làm mất 11,665 / 10,099 điểm. Tín hiệu theo hướng quan hệ giữa CLS và patch vẫn quan trọng. Chưa xác định trục này biểu diễn hình dạng, vùng vật thể hay tương phản nền. Các can thiệp không trực giao về tác động lên AP, nên không cộng các độ giảm.

[Ext-1](results/origin-sketchy_1.json) · [Ext-2](results/origin-sketchy_2.json) · [Mã đối chứng](../../../tf_sbir/key_origin_controls.py) · [Chấm](../../../experiments/key_origin_controls/study.py). Hai T4 Kaggle, CLIP ViT-B/32 đóng băng, seed 42. mAP ảnh–ảnh với chuẩn hóa 4.096 mốc seen, 800 / 672 sketch, đủ 17.100 / 12.552 photo và các bản trùng. Khoảng 95% lấy mẫu lại theo lớp 5.000 lần. Các hàng chỉ dùng để kiểm tra cơ chế.

```powershell
python -m experiments.key_origin_controls.verify
python -m pytest tests/test_key_origin_controls.py -q
```
