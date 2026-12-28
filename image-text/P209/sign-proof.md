# P209 · Hai cấu hình dấu bị loại trừ trong số học chính xác

Với e là vector đều đơn vị, viết q = a e + s u, trong đó u trực giao e, s > 0. Trừ hai photo được v. Sau khi chia biên cosine cho s, ta có biên cùng dấu bằng (a/s)〈e,v〉+〈u,v〉. Ký hiệu B,R,D,S là biên sau chia ở bốn cấu hình gốc, thay riêng (a,s), thay riêng u, thay cả hai. Từng bộ ba thỏa B+S=R+D. B và S cùng dương thì R và D không thể cùng âm, và ngược lại. Suy ra không có kiểu 1001 hay 0110 khi bốn biên đều nghiêm ngặt. Vì thế X trong four-lock.md bằng 0 theo mô hình lý tưởng.

Khi s bằng 0, phép chia không xác định. Với float32 và KD, làm tròn và thứ tự hòa có thể đổi dấu theo thứ tự xếp hạng. Không đặt X bằng 0 khi chấm. Dùng hiệu và các cận từ sáu chuyển hạng trong four-test.py. 200.000 bộ ba mô phỏng kiểm tra đẳng thức và khôi phục số mẫu ở 4 chiều khác nhau, không phải bằng chứng hiệu quả trên Sketchy.
