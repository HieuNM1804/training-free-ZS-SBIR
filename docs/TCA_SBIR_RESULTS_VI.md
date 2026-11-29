# TCA độc lập từng sketch: prior art novelty thấp, kết quả âm

Không chọn TCA làm method chính. Pilot chạy hoàn toàn trên Kaggle offline hai T4, CLIP ViT-B/32 đóng băng, không gradient hoặc training. Mỗi split dùng 768 sketch theo seed 42 với toàn gallery. Không chấm TU-Berlin.

| Cấu hình FP32 | Ext-1 mAP / P@100 | Ext-2 mAP@200 / P@200 |
|---|---:|---:|
| Semantic Dot từ cache | 76,46 / 78,41 | 71,63 / 69,61 |
| Native FP32 | 76,46 / 78,42 | 71,62 / 69,60 |
| TCA, tỷ lệ 0,1 | 75,53 / 77,54 | 70,79 / 68,72 |
| TCA, tỷ lệ 0,2 | 71,98 / 73,45 | 67,28 / 65,74 |
| EViT, tỷ lệ 0,1 | 76,16 / 78,20 | 71,52 / 69,37 |
| EViT, tỷ lệ 0,2 | 76,05 / 78,10 | 71,14 / 68,96 |

TCA tỷ lệ 0,1 giảm 0,93/0,84 điểm so với semantic; tỷ lệ 0,2 giảm 4,47/4,35. Tráo điểm chọn token giảm mạnh hơn. Điều này cho thấy cách chọn có thông tin, nhưng không chứng minh chọn token giúp vượt semantic. EViT và TCA giữ số token khác nhau nên không diễn giải chênh lệch giữa chúng thành lợi ích riêng của coreset ở cùng chi phí.

## Tái hiện và khác biệt

Tách phần condensation của [TCA, ICCV 2025](https://github.com/Jo-wang/TCA) tại block 3/6/9, không dùng CLS cache từ các sketch trước, không TDA logit memory. Tâm đầu tiên của greedy coreset được cố định thay vì dùng RNG phụ thuộc thứ tự batch. Từ điển và gallery của Semantic Dot giữ nguyên. Đây là bản thích nghi có novelty thấp, cần phát triển thêm; không phải tái lập toàn bộ pipeline TCA.

## Vấn đề số học đã xử lý

Lượt FP16 không qua kiểm tra batch: lựa chọn rời rạc khuếch đại sai số làm tròn. Không nới ngưỡng để cho qua. Chạy lại cùng mẫu và cấu hình bằng FP32, tắt TF32; forward native khớp chính xác trong phép kiểm tra. Kiểm tra tám ảnh cho sai khác giữa batch và từng ảnh dưới 4,6e-7 ở FP32. Verifier cuối kiểm tra riêng hai ảnh với ngưỡng 1e-5 và đạt. Các phép đo này chỉ kiểm tra các mẫu được nêu, không chứng minh số học bất biến tuyệt đối trên mọi ảnh.

SHA-256 tham số trước/sau inference trùng nhau; tất cả tham số requires_grad=False, grad=None. Đã đối chiếu 14 điều kiện FP32 với AP/precision/delta từng truy vấn. Dữ liệu FP16 được giữ riêng, không dùng làm bảng kết luận.

[Protocol](TCA_SBIR_PROTOCOL.md) · [Mã](../research/tca_sbir/pilot.py) · [Kiểm chứng](results/tca-independent-sbir/remote-snapshot/verification.json) · [Audit precision](results/tca-independent-sbir/remote-snapshot/precision-audit.json). Archive SHA-256: `8c69a7d3f924e5ed09b31c86e57d86db7e496b79d3e9b6f23a6dedaf13fd5352`.

Mục tiêu method mới tăng 4–5 mAP vẫn chưa đạt. Dừng mở rộng dò tỷ lệ/layer cho hướng này; giữ làm đối chứng âm. WaffleCLIP-SBIR trước đó vẫn chỉ là baseline prior art hữu ích, không phải contribution mới.
