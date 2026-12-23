# Từ nào làm thay đổi tác dụng MLP?

18/12/2026 · research/patch-mlp-secant · e04f01ef · T4 · Ext‑1 phát triển · [Lý do](role_bridge.md) · [Kế hoạch](role_link-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_link.py) · [CPU](../../../experiments/ext1_pair_replay/role_link_report.py) · [Dữ liệu](role_link.npz) · [Bảng đầy đủ](role_link.txt)

Dùng cùng 33.121 từ, μ và CLS chuẩn ở cả hai miền. L là khai triển tuyến tính của z tại logits bằng 0. Chữ đầu là sketch. Chữ sau là photo. Trước và sau chỉ MLP cuối. CLIP khóa trọng số, ảnh RGB không đổi, không bỏ ảnh trùng. Bootstrap ghép 25 lớp 5.000 lượt seed 42.

| Cấu hình | mAP trước | Sau | Δ mAP và CI95 | Thắng nguồn sau (%) |
|---|---:|---:|---:|---:|
| LL |40,419|41,720|+1,301 [−2,267, 4,759]|56,283|
| LZ |67,375|69,872|+2,496 [−1,473, 6,459]|53,457|
| ZL |65,491|68,686|+3,195 [0,340, 6,215]|57,061|
| ZZ |73,711|78,014|+4,303 [1,666, 7,298]|54,926|

Phép đọc tuyến tính đã đổi hiệu ứng MLP so với cosine +7,537 [3,168, 12,259], nhưng không xác nhận riêng LL tăng. ZL tăng, bác bỏ yêu cầu cả hai phía phải phi tuyến. Sau MLP đổi ZL sang ZZ tăng 9,328 [6,464, 12,336] mAP, mất 2,135 [1,219, 3,165] điểm phần trăm phân biệt nguồn. Chỉ số cuối cân đều nguồn và dùng thứ tự topk của evaluator khi hòa. Điểm L có biên độ nhỏ, dễ hòa hơn. [Đối chứng thang đo và phân rã](role_jensen.txt).
