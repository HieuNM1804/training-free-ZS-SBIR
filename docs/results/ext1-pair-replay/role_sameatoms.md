# Giữ nguyên bộ vector text phía photo

23/12/2026 · `research/last-affine-factors` tại `4922e206` · hai Tesla T4 · Ext‑1 phát triển. [Thiết kế](role_sameatoms-plan.md) · [Bảng](role_sameatoms.txt) · [CPU](../../../experiments/ext1_pair_replay/role_sameatoms_report.py) · [GPU 0](../../../experiments/ext1_pair_replay/role_bsameatoms.py) · [GPU 1](../../../experiments/ext1_pair_replay/role_nsameatoms.py) · [Sketch B1](role_bsameatoms.npz) · [Sketch W₀](role_nsameatoms.npz)

Trong [bảng trước](role_crossbeta.md), đổi đầu đọc photo thay cả cơ sở T và hàm đọc. Lần này giữ nguyên T chuẩn của W₀, chỉ thay pᵀTg bằng pᵀsoftmax(100Tg). Bảng trung gian dùng để phân tích. Các hàng tuyến tính ở đây không phải B1.

| Sketch | β photo | Tuyến tính trên T | Softmax trên T |
|---|---|---:|---:|
| B1 | bỏ |26,944|64,058|
| B1 | gốc |31,753|71,810|
| W₀ | bỏ |47,410|67,530|
| W₀ | gốc |52,200|74,587|

Tách tương tác với β theo đường đi cố định. Đổi cơ sở B1 sang T trong khi giữ tuyến tính đóng góp +4,448 [2,041, 6,842] và +4,675 [2,502, 6,919]. Sau đó thêm softmax đóng góp +2,944 [−0,564, 6,488] và +2,268 [−1,327, 5,894]. Chưa xác nhận phần tương tác riêng của softmax qua bootstrap 25 lớp. Bản thân điểm softmax vẫn cao hơn tuyến tính trên T. Không quy toàn bộ hiệu kép cho phi tuyến và không cộng hiệu kép vào gain.
