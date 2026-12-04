# CLIP nhận ra vật thể nào và một sketch cung cấp thêm bao nhiêu thông tin sau bước chuyển sang text?

Trên 512 sketch mỗi split, hai phép đo cho thấy cosine thị giác CLIP giữ được chi tiết riêng của vật thể, còn một phần thông tin dùng để nhận ra lớp đã được query text của chính sketch đó sử dụng.

## Nhận ra vật thể bên trong cùng một lớp

Lấy hai sketch của hai vật thể cùng lớp và hai ảnh mẫu gốc. So tổng điểm khi ghép đúng với tổng điểm khi ghép chéo. Độ dễ nhận ra chung của mỗi ảnh và mỗi sketch được triệt tiêu trong hiệu số. Trên Sketchy-Ext-1 và Ext-2, cosine sketch–RGB gốc ghép đúng **71.29 / 73.05%**, query text baseline ghép đúng **62.50 / 67.58%**. Trong các trường hợp text ghép sai hoặc hòa, cosine gốc ghép đúng **46.88 / 52.41%**. TU-Berlin không cung cấp cặp sketch và ảnh mẫu tương ứng cho phép thử này. [Giao thức và prior art](../../../experiments/visual_instance_evidence/protocol.md) · [Kiểm chứng](validation.json)

## Tìm một ảnh khác cùng lớp khi điểm text bằng nhau

Với sketch A, ghép mỗi RGB đúng lớp với hai RGB sai lớp có điểm text gần nhất ở hai phía. Text vì thế thắng đúng 50%. Hai cột đầu cho biết tỷ lệ thắng của cosine thị giác khi dùng sketch A hoặc một sketch B khác cùng lớp trong lúc giữ text A. Ba cột cuối cho biết chênh lệch B − A tính bằng điểm phần trăm khi đổi sketch cung cấp query text. Mỗi phép so dùng cùng các ảnh cho A và B. Toàn bộ ảnh mẫu của các bên và bản trùng embedding được loại khỏi các bộ ba. [Cách dựng cặp](../../../experiments/visual_instance_evidence/instance_crossover.py)

| Benchmark | Cosine dùng sketch A | Cosine dùng sketch B cùng lớp | B − A khi giữ text A | B − A khi giữ text B | B − A khi giữ text khác lớp |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sketchy-Ext-1 | 54.70 | 61.42 | +6.72 | -6.81 | +0.17 |
| Sketchy-Ext-2 | 56.04 | 62.08 | +6.04 | -5.89 | -0.05 |
| TU-Berlin-Ext | 56.30 | 60.89 | +4.59 | -4.60 | -0.00 |

Khi đổi vai A/B, lợi thế thuộc về sketch cùng lớp **khác** sketch đã cung cấp query text. Lợi thế trung bình hai chiều là **6.76 / 5.96 / 4.60 điểm**, với khoảng tin cậy bootstrap 95% theo lớp lần lượt **[5.09, 8.69] / [4.63, 7.47] / [3.57, 5.64]**. Dùng query text của một sketch khác lớp chọn bằng hash, chênh lệch giữa A và B gần 0. Điều này phù hợp với việc hai nhánh của cùng một sketch chia sẻ bằng chứng nhận diện lớp. Lợi thế của B phụ thuộc việc biết B đúng lớp và chỉ phục vụ phân tích. [Đối chứng đổi chiều](../../../experiments/visual_instance_evidence/reversed_protocol.md) · [Kiểm chứng](reverse-validation.json)

Trong phép ghép sketch khác lớp theo cosine text, độ chênh trung bình ban đầu là **0.113 / 0.059 / 0.130**. Khi chỉ tính các cặp có độ chênh tối đa 0,01, còn **267 / 297 / 213** sketch. So sketch cùng lớp với sketch sai lớp trên đúng phần mẫu này, lợi thế là **19.49 / 14.59 / 16.68 điểm**. Các split đã được khảo sát. Tất cả số liệu ở đây là độ chính xác ghép cặp hoặc tỷ lệ thắng có điều kiện, không dùng trong bảng mAP inductive.

[Bằng chứng từng sketch](evidence.zip) · [Bằng chứng đổi vai](reverse-evidence.zip)
