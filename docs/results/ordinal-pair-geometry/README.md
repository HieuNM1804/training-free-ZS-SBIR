# Tách góc và hướng có giữ nguyên khi mọi quyết định xếp hạng giữ nguyên?

[Thí nghiệm góc trên embedding CLIP](../paired-angle-factors/README.md) cho thấy hai sketch tự chọn đúng hai ảnh thường xuyên hơn khi góc giữa chúng lớn hơn. Nhưng một bảng xếp hạng có nhiều cách biểu diễn bằng vector. Có thể kiểm tra xem phát biểu nào còn đứng vững sau khi đổi hệ tọa độ mà không đổi lựa chọn của từng sketch.

## Bốn cách nhìn cùng quyết định

1. Dùng hai embedding đơn vị và hai photo từ thí nghiệm trước.
2. Lấy vector gồm điểm của mỗi sketch trên mọi photo, trừ trung bình của dòng rồi chuẩn hóa L2. Photo được biểu diễn bằng vector đơn vị theo trục vị trí của nó trong vector điểm.
3. Thay các điểm bằng hạng tăng dần, hòa lấy hạng trung bình, rồi chuẩn hóa như ở bước 2. Tích vô hướng hai truy vấn lúc này là tương quan hạng Spearman của hai bảng điểm. Mọi phép biến đổi tăng nghiêm ngặt trong từng dòng giữ nguyên hạng.
4. Khi xét cặp cùng lớp, lặp phần 3 trên những photo cùng lớp. Đây là chẩn đoán có nhãn. Mọi photo cùng lớp, gồm cả các bản trùng, đều có tọa độ riêng. Điểm retrieval chính thức vẫn được tính trên toàn bộ gallery.

Các vector ở bước 2–4 chỉ tạo sau khi đã chấm ảnh. Không dùng phân bố gallery làm đầu vào thuật toán. [Representational Similarity Analysis](https://www.mrc-cbu.cam.ac.uk/wp-content/uploads/www/sites/3/2013/01/kriegeskorte_RSA_frontiersSN2008.pdf) đã dùng so sánh theo hạng khi quan hệ có thể phi tuyến. Tại đây giữ các quyết định thật và so phần đóng góp của một phép can thiệp giả định. Phép ghép một đối một có thể đổi sau khi biến đổi riêng từng dòng, nên chỉ kiểm tra bất biến của các lựa chọn độc lập.

## Phần đóng góp của góc mở

Mỗi ô là đóng góp vào thay đổi tỷ lệ cả hai chọn đúng, tính theo điểm phần trăm Ext-1 / Ext-2. Các hàng dùng đủ 8.029.420 / 7.693.378 cặp có thứ tự từ hai nguồn khác nhau trong cùng lớp. Các số về B1 × W chỉ dùng B1 mạnh và trùng từ CLS gốc.

| Biểu diễn | CLS gốc → patch cố định sau AR | Đổi query CLS sau AR | Đổi query patch sau AR | B1 → B1 × W |
|---|---:|---:|---:|---:|
| Embedding | +12,353 / +13,263 | +1,336 / +1,589 | +0,964 / +1,206 | Không đo |
| Điểm trừ trung bình | +9,833 / +8,833 | +1,136 / +1,443 | −0,242 / −0,572 | +0,320 / +2,370 |
| Hạng toàn gallery | +16,107 / +13,667 | +2,719 / +2,830 | +2,189 / −0,425 | +1,997 / +1,258 |
| Hạng trong lớp | +11,402 / +13,186 | +2,398 / +2,637 | +1,745 / +1,564 | −1,177 / −0,974 |
| **Tổng góc và hướng** | **+12,801 / +14,832** | **+2,734 / +3,040** | **+2,193 / +1,987** | **−2,935 / −3,237** |

Thay toàn bộ CLS gốc bằng thông điệp patch cố định cho hiệu ứng góc dương ở cả bốn cách biểu diễn. Trên hạng trong lớp, khoảng 95% là [9,536, 13,305] / [10,857, 15,329]. Phần hướng khi ấy là +1,399 / +1,646 điểm. Trên hạng toàn gallery ở Ext-1, riêng phần góc lớn hơn tổng vì phần hướng là −3,306 điểm. Không có một tỷ lệ phần trăm cố định có thể quy cho góc trong mọi không gian.

Khi chỉ đổi query patch sau AR, phần góc tính trên điểm trừ trung bình đổi dấu so với embedding, cả hai khoảng trong không gian điểm đều chứa 0. Quan sát này giới hạn cách diễn giải phần đóng góp nhỏ của đầu đọc mới. Không thể suy ra từ góc mở rằng query cố định đã học thêm chi tiết vật thể.

Khi nhân thêm W, nửa góc trung bình của hai bảng hạng tăng từ 23,56° lên 25,90° ở Ext-1 và từ 24,12° lên 25,68° ở Ext-2. Nếu chỉ xét hạng trong lớp, nửa góc giảm từ 24,07° xuống 22,59° và từ 25,24° xuống 24,32°. Trong cả ba cách đo cho W, **phần hướng đều âm**, còn đóng góp của góc không giữ dấu. Hai thứ hạng toàn cục khác nhau hơn chưa chắc giúp phân biệt ảnh nguồn.

## Đối chiếu

[Mã chẩn đoán](../../../tf_sbir/ordinal_pair_geometry.py) · [Thí nghiệm](../../../experiments/ordinal_pair_geometry/study.py) · [Ext-1](results/ordinal-sketchy_1.json) · [Ext-2](results/ordinal-sketchy_2.json). Hai T4, seed 42, 5.000 lần lấy mẫu lại theo lớp, khoảng chưa hiệu chỉnh. Kiểm tra ở từng lớp rằng số cặp cùng đúng, cùng sai, chọn cùng ảnh và số lượt chọn đúng đơn lẻ không đổi. Chỉ một đối chứng phụ W → B1 × W thiếu trục góc cho 6 cặp có thứ tự khi dùng hạng nội lớp ở Ext-2. Các cặp này vẫn có quyết định quan sát được. Chỉ bỏ khỏi phần đổi góc không xác định của đối chứng phụ đó.

```powershell
python -m experiments.ordinal_pair_geometry.verify
python -m pytest tests/test_ordinal_pair_geometry.py -q
```
