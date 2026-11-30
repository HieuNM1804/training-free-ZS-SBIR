# PerceptionCLIP: đối chứng đã kiểm chứng, chưa đủ để phát triển

Đây là adaptation **novelty thấp** của [PerceptionCLIP, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/8e5b9dc3ff7172ff7689f932047e7852-Abstract-Conference.html), không phải contribution mới. Dùng công thức ClassAttr/ClassFreeAttr từ mã tác giả, 16 tổ hợp background/perspective và mọi synonym của ImageNet template. T=3 cố định trước khi chấm. Không cộng lại điểm baseline.

Pilot 768 query mỗi split, toàn bộ gallery 17.100/12.552 ảnh, CLIP B/32 và từ điển 601 từ. Cùng path IDs với pilot DualPrompt sau khi phục hồi Kaggle; không so với pilot cũ khác thứ tự cache. Toàn bộ encoding, suy luận và metric chạy trên Kaggle offline hai T4. Không gradient, training hoặc cập nhật tham số.

| Phương án | Ext-1 mAP | Δ | Ext-2 mAP@200 | Δ |
|---|---:|---:|---:|---:|
| Semantic baseline | 74,054 | — | 74,645 | — |
| ClassAttr, chính | 74,181 | +0,127 | 75,529 | +0,885 |
| ClassFreeAttr | 74,183 | +0,129 | 75,567 | +0,922 |
| Trung bình đều context | 74,344 | +0,290 | 75,507 | +0,862 |
| Hoán vị context posterior | 74,462 | +0,408 | 75,483 | +0,838 |

Sai số chuẩn paired theo query của mức tăng chính là 0,240/0,456 điểm; đây không phải độ bất định giữa các class. ClassAttr không cho lợi ích riêng nhất quán so với trung bình đều hoặc hoán vị posterior. Entropy context sketch/photo là 2,725/2,690 và 2,714/2,680, gần cực đại log(16)=2,773. Trong cấu hình đã thử, bước suy ra context có ít thông tin phân biệt.

Không đạt mục tiêu +4–5 điểm và chưa có bằng chứng đủ mạnh để phát triển cơ chế này. Dừng pilot, không mở sweep nhiệt độ, ghép thêm thành phần hoặc chấm TU-Berlin. Kết luận chỉ áp dụng cho adaptation/context pool này, không phủ định toàn bộ PerceptionCLIP.

Kiểm chứng độc lập: công thức phép chia tổng của tác giả và phiên bản logsumexp khớp dưới 4,95e-8; rank/AP và precision của mọi hàng được tính lại với sai lệch tối đa 1,79e-7/5,97e-8. Hash nguồn, text bank, path IDs khớp; hash tham số CLIP trước/sau giống nhau. File `seconds` gồm thời gian chờ text bank, không dùng làm độ trễ suy luận thuần.

[Protocol](PERCEPTION_SBIR_PROTOCOL.md), [verification](results/perception-context/remote-snapshot/verification.json), [nguồn pilot](../research/perception/pilot.py). Archive chứa code, metadata và AP từng query; text bank lớn có thể tái tạo từ code và checkpoint sẵn có. SHA-256 archive: `be73e409e19836d726a4701bb6b5c99ab1e9be8caf946f92f3371e901ddc0cde`.
