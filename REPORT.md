# Báo cáo Day 18

Mã số: 2A202603204
Link fork GitHub: https://github.com/twilightzone2914/K5-L2-DAY18-MaiQuangKhai-2A202603204-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Kaggle, GPU T4 x2 (`device: 0`)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả sau khi rà từng ảnh bằng `offline/label_test.html` và `offline/label_train.html` rồi chạy `python scripts/lab.py labels`:

- Tập `test_real` (24 ảnh): còn **103 `car`, 32 `person`** · so với nhãn gán sẵn YOLO26x: **giữ nguyên 132, chỉnh 3, thêm 0, xóa 8**.
- Tập `real_train` (30 ảnh): còn **133 `car`, 11 `person`** · so với nhãn gán sẵn YOLO26x: **giữ nguyên 137, chỉnh 6, thêm 1, xóa 34**.

Tập `real_train` mất cân bằng lớp rất rõ (`133 car` so với chỉ `11 person`), nên nếu chỉ train trên ảnh thật model sẽ thiếu dữ liệu học lớp `person`. Các lỗi phổ biến của nhãn gán sẵn YOLO26x gồm: gán thừa các vật thể ở rất xa nhỏ hơn ngưỡng 12×12 pixel, gán nhầm người đi xe đạp/xe máy hoặc vật phản chiếu, và vẽ khung hơi rộng ở các xe đậu nối đuôi bị che khuất một phần. Ví dụ, ở ảnh `r028` và `r032` (tập test) cùng `r058` và `r060` (tập train), cần xóa các box xe quá nhỏ/nhiễu ở phía xa và thu gọn lại khung bám sát phần nhìn thấy. Trường hợp khó quyết định nhất là các xe bị che khuất mạnh phía sau hàng xe đậu sát lề đường hoặc bị cắt một phần ở mép ảnh (như trên `r028` và `r058`): phải phóng to kiểm tra kích thước phần nhìn thấy có đạt tối thiểu 12×12 pixel hay không để quyết định giữ hay xóa theo đúng quy tắc.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 60.8

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 52.5 | 59.8 | 45.2 | 86.5 |
| synth_only | 34.7 | 39.8 | 29.6 | 95.5 |

Model `synth_only` đạt tới **95.5 AP50** trên `test_synth` nhưng tụt xuống chỉ còn **34.7 AP50** trên `test_real`, tạo ra **domain gap 60.8 điểm AP50** với Recall trên ảnh thật chỉ đạt 25.9% (trong khi Precision là 83.3%). Điều này cho thấy model học từ CARLA rất thận trọng nhưng bỏ sót gần 3/4 số vật thể ngoài đời thực. Quan sát `results/synth_only_misses.jpg`, ở ảnh `r028` model bỏ sót gần như toàn bộ người đi bộ đứng trong vùng bóng râm ngược sáng, chiếc bán tải trắng bị cắt một phần ở mép phải và dãy xe đậu phía xa; tương tự ở `r020` và `r019`, các xe van/bán tải trong bóng cây và người đi bộ nhỏ trên vỉa hè đều bị bỏ sót (khung đỏ). Nguyên nhân chính đến từ khác biệt rõ rệt giữa hai miền dữ liệu: ảnh thật (Udacity) có ánh sáng trời nhiều mây, bóng cây gắt, chói/phản chiếu kính lái và nhiều xe đậu chồng lấp ở khoảng cách xa, còn ảnh mô phỏng CARLA có bề mặt 3D sạch, độ tương phản nhân tạo và một nửa số ảnh (224/448) là cảnh đêm hoặc mưa/sương mù không khớp với tập ảnh thật ban ngày.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Các thử nghiệm được chạy tuần tự (seed `0`), thay đổi từng yếu tố chính để đo tác động riêng:

1. **`thu1` (`30+200+0`, 400 bước, imgsz 480, freeze 10):** *Giả thuyết:* trộn thêm 200 ảnh synthetic không lọc vào `real_only` sẽ bổ sung thêm mẫu `person` và `car`. *Kết quả:* AP50 thật tăng từ 52.5 lên **55.2** (+2.7), `car` tăng mạnh (59.8 → 66.2), nhưng `person` giảm nhẹ (45.2 → 44.1) và AP50 synth đạt 99.8 do ảnh mô phỏng chiếm tới 87% tập train và chứa nhiều ảnh đêm/mưa/sương mù. *Quyết định:* giảm số lượng synth và lọc bỏ điều kiện thời tiết lệch miền.
2. **`thu2` (`30+100+0`, lọc `night=0, rain=0, fog=0`):** *Giả thuyết:* giảm từ 200 xuống 100 ảnh synthetic và chỉ lấy ảnh ban ngày trời quang (trong tổng số 112 ảnh thỏa điều kiện ở `data/synth.csv`) sẽ thu hẹp domain gap. *Kết quả:* AP50 thật tăng vọt lên **60.8** (+8.3 so với `real_only`, +5.6 so với `thu1`), đặc biệt `person` tăng từ 44.1 lên **54.0**. *Quyết định:* giữ bộ 100 ảnh synth ban ngày sạch này và tăng lặp ảnh thật để cân bằng tỷ lệ.
3. **`thu3` (`90+100+0`, tăng `real: 1 → 3`, chưa augmentation):** *Giả thuyết:* lặp ảnh thật 3 lần (90 thật vs 100 synth) sẽ giúp model không bị lệch về CARLA. *Kết quả:* AP50 thật giảm xuống **54.4** (−6.4 so với `thu2`), Precision giảm từ 83.1 xuống 77.2. Nguyên nhân là lặp lại đúng 30 ảnh thật nguyên bản mà không biến đổi khiến model học thuộc (overfit) vào 30 khung hình thật. *Quyết định:* giữ tỷ lệ cân bằng 90+100 nhưng bổ sung augmentation đơn giản để phá vỡ việc học thuộc.
4. **`thu4` (`90+100+0`, augmentation đơn giản online: `fliplr=0.5`, `hsv_h=0.015`, `hsv_s=0.5`, `hsv_v=0.4`, `translate=0.1`, `scale=0.5`):** *Giả thuyết:* biến đổi màu sắc, lật ngang, dịch chuyển và thu phóng vừa phải sẽ giúp 90 lượt ảnh thật đa dạng hơn và tăng khả năng tổng quát hóa sang ảnh test thật. *Kết quả:* AP50 thật đạt mức cao nhất **68.6** (**+16.1** so với `real_only`), `car` đạt **68.5**, `person` tăng vọt lên **68.7**, Recall đạt 58.5% và Precision 84.0%. Kiểm tra `results/thu4_batch.jpg`, các vật thể trên cả ảnh thật (`r052`, `r057`, `r060`, `r061`) và ảnh synth (`m068`, `m072`, `train-s-03-0029`) đều rõ nét, khung nhãn bám sát vật thể và không bị méo hay cắt mất nhãn. *Quyết định:* giữ cấu hình `thu4` làm nền để thử thêm augmentation nâng cao.
5. **`thu5` (`90+100+100`, thêm augmentation nâng cao: `mosaic=1.0` và `offline` `copies=1, apply_to="synth", style="fda", paste_person=2, paste_car=2`):** *Giả thuyết:* dùng Fourier Domain Adaptation (FDA) mượn phổ màu từ `real_train` kết hợp dán thêm người/xe cỡ nhỏ và `mosaic` sẽ tiếp tục kéo giảm domain gap. *Kết quả:* AP50 thật giảm từ 68.6 xuống **65.2** (−3.4 so với `thu4`, vẫn +12.7 so với `real_only`). Soát ảnh `results/thu5_augmented.jpg` thấy rõ hai vấn đề: phép biến đổi `fda` tạo ra các vệt loang màu xanh lam và vàng bất thường trên thân xe buýt CARLA và mặt đường (hàng giữa và hàng dưới bên phải), đồng thời phép dán vật thể đôi lúc đặt hai chiếc xe chồng sát nhau với viền mờ trước bánh xe buýt (hàng trên bên phải), cộng thêm 100 bản sao synth khiến tỷ lệ lệch lại về phía synthetic (90 thật vs 200 synth). *Quyết định:* thử mở khóa backbone và tăng độ phân giải để xem có tận dụng được dữ liệu phong phú hơn ở `thu5` không.
6. **`thu6` (`90+100+100`, `imgsz=640`, `freeze=0`, `iterations=800`):** *Giả thuyết:* tăng kích thước ảnh lên 640, train toàn bộ backbone (`freeze=0`) và tăng lên 800 bước sẽ cải thiện phát hiện vật thể nhỏ ở xa. *Kết quả:* AP50 thật giảm còn **62.6** (`person` tụt từ 65.1 xuống 56.7, Precision giảm còn 72.9%). Việc mở khóa toàn bộ backbone trên tập chỉ có 30 ảnh thật duy nhất làm mất đặc trưng tổng quát đã pretrain và dễ overfit vào nhiễu từ ảnh synth/FDA.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 52.5 | 59.8 | 45.2 | 51.9 | 76.1 | 86.5 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 34.7 | 39.8 | 29.6 | 25.9 | 83.3 | 95.5 |
| thu4 | 90+100+0 | 400 | 480 | 10 | 68.6 | 68.5 | 68.7 | 58.5 | 84.0 | 100.0 |
| thu5 | 90+100+100 | 400 | 480 | 10 | 65.2 | 65.3 | 65.1 | 50.4 | 78.2 | 100.0 |
| thu6 | 90+100+100 | 800 | 640 | 0 | 62.6 | 68.4 | 56.7 | 57.8 | 72.9 | 99.2 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 60.8 | 67.6 | 54.0 | 54.8 | 83.1 | 99.5 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 55.2 | 66.2 | 44.1 | 51.1 | 84.1 | 99.8 |
| thu3 | 90+100+0 | 400 | 480 | 10 | 54.4 | 65.2 | 43.5 | 52.6 | 77.2 | 99.7 |

**Cấu hình được chọn: `thu4`** (30 ảnh thật lặp 3 lần + 100 ảnh synthetic ban ngày trời quang `night=0, rain=0, fog=0`, kết hợp augmentation đơn giản `fliplr`, `hsv_h/s/v`, `translate`, `scale`, `imgsz=480`, `freeze=10`, `400` bước). Cấu hình này đạt **68.6 AP50** trên tập `test_real`, cải thiện **+16.1 điểm AP50** so với baseline `real_only` (`52.5`), trong đó `car` tăng +8.7 điểm (59.8 → 68.5) và `person` tăng mạnh +23.5 điểm (45.2 → 68.7). Quan sát `results/thu4_misses.jpg`, so với `synth_only_misses.jpg`, model đã phát hiện được hầu hết các xe cỡ vừa/lớn và người đi bộ rõ trên `r028`, `r020`, `r019`, chủ yếu chỉ còn sót các vật thể rất nhỏ ở sâu phía xa hoặc trong bóng tối đậm.

**Giới hạn của bằng chứng:** Mọi lượt so sánh và quyết định chọn `thu4` đều dựa trên cùng một tập **24 ảnh `test_real`** (chỉ có 103 `car` và 32 `person`) với một seed duy nhất (`seed=0`). Khi thử nhiều cấu hình liên tiếp trên cùng tập kiểm thử nhỏ như vậy, điểm AP50 có phương sai lớn (chỉ cần tìm thêm hoặc bỏ sót 1–2 `person` đã làm lệch vài điểm AP50) và tồn tại nguy cơ **selection bias** (chọn cấu hình hợp ngẫu nhiên với 24 ảnh này hơn là tổng quát tốt nhất). Do đó, mức cải thiện thực tế trên tập chấm riêng của Coach có thể khác so với con số +16.1 điểm đo được ở đây, và nên kiểm chứng thêm qua nhiều seed khác nhau nếu có thêm thời gian.
