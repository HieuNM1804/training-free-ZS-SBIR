# Trước khi đọc qua từ, CLS ghép đúng bao nhiêu trên lỗi hai chiều?

18/12/2026 · research/within-source-tradeoff · 4922e206 · T4 · Ext‑1 phát triển. [Kế hoạch](role_quadpath-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_quadpath.py) · [CPU](../../../experiments/ext1_pair_replay/role_quadpath_report.py) · [Dữ liệu](role_quadpath.npz) · [Số liệu](role_quadpath.txt)

Rút có hoàn lại 131.072 cặp theo phần đóng góp vào cận 2,782 điểm. Cả hai sketch được chọn để đều xếp sai nghiêm theo z. Đối chứng thay bằng sketch rút đều cùng lớp, giữ nguyên hai photo. Chấm ghép theo dấu của tổng điểm đúng trừ tổng điểm chéo. Đây là ghép theo lớp, không đòi hỏi photo là ảnh nguồn.

| Cách đọc | Nhóm lỗi % | Cùng photo rút đều % |
|---|---:|---:|
| Cosine CLS |38,364|93,732|
| Hiệp phương sai logits theo prior |37,926|92,089|
| Chỉ phi tuyến ở sketch |21,308|94,513|
| Chỉ phi tuyến ở photo |20,100|95,689|
| Log điểm z |0 do cách chọn|96,495|

Phần ghép đúng ở CLS chiếm 1,067 điểm trong cận và 0,924–1,077 khi bỏ từng lớp. Hiệu tác dụng mất dấu đúng giữa sketch và photo là −1,208 điểm phần trăm, dao động −2,832 đến +0,272. Cả hai giả thuyết đều không đạt. Sai số tối đa giữa log điểm trực tiếp và khai triển log tổng mũ 0,000128. Không suy ra CLS mất thông tin, không quy toàn bộ lỗi cho từ hay xem 1,067 là mức tăng mAP.
