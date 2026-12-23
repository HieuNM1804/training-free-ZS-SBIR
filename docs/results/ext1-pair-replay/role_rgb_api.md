# Kiểm tra truy hồi độc lập từ ảnh RGB

18/12/2026 · Sketchy Ext‑1 phát triển · e04f01ef · research/patch-tangent-readout · Tesla T4. [Kế hoạch](role_rgb_api-plan.md) · [Mã suy luận](../../../experiments/ext1_pair_replay/rgb_inference.py) · [Kết quả](role_rgb_api.txt) · [Từng truy vấn](role_rgb_api.npz)

```python
from experiments.ext1_pair_replay.rgb_inference import FrozenRGB, pixels
model = FrozenRGB(checkpoint, method='R')
query = model(pixels(sketch_path), 'sketch')
photo = model(pixels(photo_path), 'photo')
score = query @ photo
```

Dùng `method='z'` để chạy riêng phương án sử dụng từ. Ảnh RGB cùng resize bilinear 224 và chuẩn hóa GPU như baseline. Không dùng ảnh xám, biên, ảnh seen, TTA, phân bố gallery, ID nguồn hay kết hợp hai điểm. [Kiểm tra pixel và CLS](role_rgb_exact.md).

| Phương án | mAP | P@100 | Truy vấn khác AP so với bản lưu |
|---|---:|---:|---:|
| R từ 49 patch |72,525704|78,077721|0 / 14.179|
| z từ CLS và text |78,013773|80,176035|28 / 14.179|

P@100 khớp từng truy vấn. [Đối chứng số học](role_rgb_batch-plan.md) giữ CLS và text cố định, chỉ đổi số hàng khi chiếu qua text. [Kết quả](role_rgb_batch.txt) khớp từng AP của đường RGB khi dùng 64 và bản cũ khi dùng 512. Sai lệch mAP tuyệt đối 1,23 × 10⁻⁸ điểm. Thử một ảnh đơn mỗi miền so với lô đầu cho sai lệch đặc trưng tối đa 3,20 × 10⁻⁶. Đảo lô đầu cho sai lệch tối đa 5,97 × 10⁻⁸. Không gộp các lượt kiểm tra.

[Phân biệt ảnh nguồn](role_preference.md) và [phân rã AP](role_anova.md) là hai tiêu chí khác nhau. Kết quả chỉ trên tập phát triển. Không suy ra tính mới hoặc khả năng tổng quát từ tái lập.
