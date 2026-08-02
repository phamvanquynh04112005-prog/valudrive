# GIẢI THÍCH MÔ HÌNH CNN 1D + LSTM TRONG VALUDRIVE AI

Tài liệu này tập trung giải thích mô hình AI đang được sử dụng trong dự án dự đoán
giá xe ô tô cũ ValuDrive AI. Nội dung được viết theo hướng có thể dùng để đọc,
thuyết trình và trả lời phản biện.

## 1. Bài toán mà mô hình giải quyết

Đầu vào của hệ thống là thông tin một chiếc xe, gồm:

1. Hãng xe.
2. Dòng xe.
3. Năm sản xuất.
4. Số kilomet đã đi.
5. Nhiên liệu.
6. Hộp số.
7. Tình trạng xe.
8. Số chủ sở hữu.
9. Xuất xứ.
10. Màu xe.
11. Giá gốc tham chiếu.
12. Tuổi xe được tính từ năm sản xuất.
13. Số kilomet trung bình mỗi năm.

Mô hình không dự đoán trực tiếp một con số giá độc lập. Đại lượng mà mô hình học là:

```text
tỷ lệ giá trị còn lại = giá bán xe cũ / giá gốc tham chiếu
```

Sau khi dự đoán được tỷ lệ này, hệ thống tính giá cuối cùng:

```text
giá dự đoán = tỷ lệ giá trị còn lại × giá gốc tham chiếu
```

Ví dụ, nếu giá gốc tham chiếu là 800 triệu đồng và model dự đoán xe còn 62% giá
trị thì giá dự đoán là `800 × 0,62 = 496 triệu đồng`.

Việc học tỷ lệ thay vì học giá tuyệt đối giúp model mô tả quy luật khấu hao chung
giữa nhiều phân khúc. Một xe phổ thông và một xe cao cấp có thể khác xa về giá,
nhưng vẫn có thể chia sẻ một số quy luật giảm giá theo tuổi, quãng đường và tình trạng.

## 2. Vì sao dự án kết hợp CNN và LSTM?

CNN và LSTM nhận cùng một chuỗi dữ liệu nhưng quan sát chuỗi theo hai cách khác nhau:

- **CNN 1D** tìm các mẫu biến đổi cục bộ giữa những giai đoạn gần nhau. Nó phù hợp để
  nhận ra một tổ hợp như tuổi xe tăng, kilomet tăng và tỷ lệ sử dụng thay đổi trong
  hai mốc liên tiếp.
- **LSTM** đọc chuỗi theo đúng thứ tự và duy trì bộ nhớ. Nó phù hợp để tổng hợp toàn
  bộ diễn biến từ đầu đến cuối vòng đời xe.
- **Trạng thái hiện tại** được đưa thẳng vào nhánh cuối để model không làm mất những
  thông tin chính xác của chiếc xe tại thời điểm cần định giá.

CNN trả lời gần với câu hỏi: **“Trong từng đoạn ngắn có mẫu khấu hao nào nổi bật?”**

LSTM trả lời gần với câu hỏi: **“Sau toàn bộ quá trình sử dụng, thông tin nào cần được
ghi nhớ để định giá?”**

Hai cách nhìn này bổ sung cho nhau, sau đó được tầng Dense tổng hợp để tạo kết quả.

## 3. Hình thức dữ liệu đưa vào model

### 3.1 Mã hóa và chuẩn hóa

Các thuộc tính dạng chữ như hãng xe, dòng xe, nhiên liệu, hộp số, tình trạng, xuất xứ
và màu xe được chuyển thành mã số bằng `LabelEncoder` đã học trong lúc huấn luyện.
Các mã số này không mang nghĩa lớn hơn hay nhỏ hơn về mặt giá; chúng chỉ là cách để
mạng neural tiếp nhận dữ liệu phân loại.

Toàn bộ đặc trưng sau đó được chuẩn hóa bằng `StandardScaler` đã fit trên tập train:

```text
x_chuẩn_hóa = (x - trung_bình_tập_train) / độ_lệch_chuẩn_tập_train
```

Model vì thế không bị một đặc trưng có con số rất lớn, như kilomet, lấn át các đặc
trưng có thang nhỏ hơn, như số chủ sở hữu.

### 3.2 Từ một chiếc xe thành chuỗi sáu mốc

CNN 1D và LSTM cần dữ liệu dạng chuỗi. Dự án biến 13 đặc trưng cơ sở của chiếc xe
thành sáu trạng thái tương ứng `0%, 20%, 40%, 60%, 80%, 100%` vòng đời quan sát.

Ở từng mốc, hệ thống thay đổi các đặc trưng có tính tích lũy:

```text
km_tại_mốc       = km_hiện_tại × tiến_độ
tuổi_tại_mốc     = tuổi_hiện_tại × tiến_độ
số_chủ_tại_mốc   = 1 + (số_chủ_hiện_tại - 1) × tiến_độ
km_mỗi_năm       = km_tại_mốc / (tuổi_tại_mốc + 1)
```

Tiến độ vòng đời được thêm thành đặc trưng thứ 14. Đầu vào cuối cùng của một xe có
hình dạng:

```text
(6 bước thời gian, 14 đặc trưng mỗi bước)
```

Điểm cần trình bày chính xác: dataset chứa từng bản ghi xe tại một thời điểm, không
phải sáu lần đo thật của cùng một chiếc xe. Sáu mốc trên là chuỗi vòng đời được xây
dựng có quy tắc từ trạng thái hiện tại. Đây là một dạng bổ sung cấu trúc thời gian để
CNN và LSTM có thể học quy luật khấu hao, nhưng không nên gọi đó là lịch sử bảo dưỡng
thực tế của từng xe.

## 4. CNN là gì và hoạt động thế nào trong dự án?

### 4.1 Khái niệm CNN

CNN là viết tắt của **Convolutional Neural Network**, tức mạng neural tích chập. CNN
thường được biết đến trong xử lý ảnh, nhưng phép tích chập cũng dùng được cho chuỗi.
Trong dự án này CNN không xử lý ảnh xe. Đây là **CNN 1D**, tích chập dọc theo sáu mốc
vòng đời.

Một filter CNN có thể hiểu là một bộ dò mẫu. Trong lúc huấn luyện, filter tự điều
chỉnh trọng số để phản ứng với những tổ hợp dữ liệu hữu ích cho việc giảm sai số giá.

Ví dụ, một filter có thể phản ứng mạnh với tổ hợp:

- Xe còn mới nhưng kilomet tăng nhanh.
- Tuổi xe tăng trong khi kilomet mỗi năm thấp.
- Giá gốc cao đi kèm nhiều chủ sở hữu và quãng đường lớn.
- Một số dòng xe giữ giá tốt dù tuổi xe tăng.

Đây chỉ là ví dụ diễn giải. Filter không được lập trình sẵn với các tên trên; ý nghĩa
của nó được hình thành từ trọng số học được.

### 4.2 Phép tích chập trong model

Một activation CNN có thể biểu diễn đơn giản:

```text
z(t, k) = ReLU(b(k) + tổng W(i, j, k) × x(t+i, j))
```

Trong đó:

- `t`: mốc vòng đời đang xét.
- `k`: filter đang xét.
- `i`: vị trí trong kernel gồm hai mốc gần nhau.
- `j`: một trong 14 đặc trưng.
- `W` và `b`: trọng số, độ lệch model học được.
- `ReLU`: giữ giá trị dương và đưa giá trị âm về 0.

Kernel size bằng 2 nên mỗi filter quan sát các cặp mốc liền kề. Filter được dùng lặp
lại trên toàn chuỗi, nhờ đó cùng một kiểu biến đổi có thể được phát hiện ở nhiều giai
đoạn khác nhau.

### 4.3 Kiến trúc nhánh CNN thực tế

```text
Đầu vào (6, 14)
       |
GaussianNoise 0,02 chỉ khi train
       |
Conv1D: 64 filter, kernel 2, ReLU, padding same
       |
BatchNormalization
       |
Conv1D: 32 filter, kernel 2, ReLU, padding same
       |
GlobalAveragePooling1D
       |
Vector CNN gồm 32 số
```

- Tầng Conv1D thứ nhất tạo tensor `(6, 64)`.
- Batch Normalization ổn định phân phối activation trong quá trình train.
- Tầng Conv1D thứ hai tạo tensor `(6, 32)`.
- Global Average Pooling lấy trung bình từng filter qua sáu mốc, biến `(6, 32)` thành
  32 đặc trưng tổng hợp.

Đóng góp của CNN là đưa vào tầng quyết định một bản tóm tắt về các mẫu biến đổi cục
bộ mà model tìm thấy. CNN không tự tạo giá cuối cùng.

## 5. LSTM là gì và hoạt động thế nào trong dự án?

### 5.1 Khái niệm LSTM

LSTM là viết tắt của **Long Short-Term Memory**, một biến thể của RNN. RNN thông thường
dễ quên thông tin ở xa khi chuỗi dài. LSTM bổ sung trạng thái bộ nhớ và các cổng điều
khiển để quyết định thông tin nào cần giữ, thông tin nào cần quên và thông tin nào cần
đưa ra trạng thái ẩn.

LSTM đọc lần lượt sáu vector 14 chiều từ mốc 0% đến 100%. Sau mỗi bước, nó cập nhật:

- `c(t)`: trạng thái ô nhớ, dùng để lưu thông tin tích lũy.
- `h(t)`: trạng thái ẩn, dùng để biểu diễn thông tin model đang đưa sang bước tiếp theo.

### 5.2 Bốn phép tính chính của LSTM

```text
f(t) = sigmoid(Wf × [h(t-1), x(t)] + bf)       cổng quên
i(t) = sigmoid(Wi × [h(t-1), x(t)] + bi)       cổng ghi
g(t) = tanh(Wg × [h(t-1), x(t)] + bg)          thông tin ứng viên
c(t) = f(t) × c(t-1) + i(t) × g(t)             bộ nhớ mới
o(t) = sigmoid(Wo × [h(t-1), x(t)] + bo)       cổng đầu ra
h(t) = o(t) × tanh(c(t))                        trạng thái ẩn mới
```

Ý nghĩa trực quan:

- Cổng quên giảm ảnh hưởng của thông tin không còn hữu ích.
- Cổng ghi chọn thông tin mới cần bổ sung.
- Trạng thái ô nhớ tích lũy thông tin xuyên suốt chuỗi.
- Cổng đầu ra chọn phần bộ nhớ được biểu diễn thành trạng thái ẩn.

Ví dụ, model có thể học rằng tuổi xe và tổng kilomet cần được duy trì ảnh hưởng qua
nhiều mốc, trong khi một biến động nhỏ ở một mốc không nhất thiết phải được giữ nguyên
đến cuối chuỗi.

### 5.3 Kiến trúc nhánh LSTM thực tế

Nhánh LSTM của dự án có 48 memory unit và dropout đầu vào bằng 0,1:

```text
Đầu vào (6, 14)
       |
LSTM 48 unit, đọc tuần tự 6 bước
       |
Trạng thái ẩn cuối cùng gồm 48 số
```

Trong dự đoán chính, model lấy trạng thái ẩn sau mốc 100% làm vector tóm tắt lịch sử.
Đóng góp của LSTM là cung cấp 48 giá trị biểu diễn sự phụ thuộc theo thứ tự và thông
tin tích lũy của vòng đời xe.

## 6. CNN và LSTM được kết hợp để tạo giá như thế nào?

Ngoài hai nhánh neural, model lấy trực tiếp trạng thái xe ở mốc cuối gồm 14 đặc trưng.
Ba phần được nối lại:

```text
CNN: 32 số + LSTM: 48 số + trạng thái hiện tại: 14 số = vector 94 chiều
```

Luồng đầy đủ của model:

```text
                         +-> Conv1D 64 -> Conv1D 32 -> GAP -> 32 số --+
Đầu vào (6, 14) ---------+                                              |
                         +-> LSTM 48 ----------------------> 48 số -----+-> Ghép 94 số
                         |                                              |        |
                         +-> Lấy mốc hiện tại ------------> 14 số ------+     Dense 64
                                                                                 |
                                                                            Dropout 0,15
                                                                                 |
                                                                              Dense 32
                                                                                 |
                                                                  1 tỷ lệ giá trị còn lại
                                                                                 |
                                                               Nhân với giá gốc tham chiếu
                                                                                 |
                                                                        Giá xe dự đoán
```

Tầng Dense 64 học cách phối hợp các đặc trưng. Sau đó Dropout giúp hạn chế phụ thuộc
quá mức vào một số neuron, Dense 32 tiếp tục suy luận và tầng cuối trả về một giá trị.

Một ô heatmap đậm không tự tạo ra giá. Activation chỉ trở thành đầu vào cho các tầng
sau. Tại tầng Dense, mỗi activation được nhân với một trọng số đã học; trọng số có thể
dương hoặc âm. Vì vậy cùng một activation mạnh có thể góp phần tăng hoặc giảm kết quả
tùy trọng số và các đặc trưng khác đi kèm.

## 7. Quy trình AI từ dữ liệu đến kết quả

### 7.1 Quy trình huấn luyện

1. Đọc và kiểm tra `cars_dataset.csv`.
2. Loại dòng thiếu, sai kiểu, giá không hợp lệ và dòng trùng.
3. Mã hóa bảy thuộc tính phân loại.
4. Tính tuổi xe và kilomet trung bình mỗi năm.
5. Tạo chuỗi sáu mốc, mỗi mốc 14 đặc trưng.
6. Chia dữ liệu thành 80% train, 10% validation và 10% test với seed 42.
7. Chỉ fit bộ chuẩn hóa trên tập train để tránh rò rỉ dữ liệu.
8. Huấn luyện CNN và LSTM đồng thời bằng optimizer Adam, learning rate `0,001`.
9. Dùng Huber loss để giảm ảnh hưởng quá mức của các mẫu có sai số rất lớn.
10. `ReduceLROnPlateau` giảm learning rate khi validation loss chững lại.
11. `EarlyStopping` dừng nếu validation loss không cải thiện sau tám epoch và khôi
    phục bộ trọng số tốt nhất.
12. Đánh giá trên tập test chưa dùng để cập nhật trọng số.
13. Lưu model, encoder, scaler và metrics để Django sử dụng.

### 7.2 Kết quả lần huấn luyện hiện tại

| Thông tin | Giá trị |
|---|---:|
| Tổng mẫu hợp lệ | 17.096 |
| Tập train | 13.676 |
| Tập validation | 1.710 |
| Tập test | 1.710 |
| Số epoch thực tế | 74/80 |
| Tổng tham số | 26.529 |
| MAE | 24,85 triệu VNĐ |
| MAPE | 7,81% |
| R² | 99,65% |

- MAE 24,85 triệu nghĩa là sai lệch tuyệt đối trung bình trên tập test khoảng 24,85
  triệu đồng.
- MAPE 7,81% nghĩa là sai số tuyệt đối trung bình theo tỷ lệ khoảng 7,81%.
- R² 99,65% cho biết model giải thích phần lớn biến thiên giá trong chính tập dữ liệu
  kiểm thử này.

Các chỉ số trên không phải cam kết độ chính xác cho mọi xe ngoài thị trường. Kết quả
thực tế còn phụ thuộc độ đại diện, thời điểm thu thập và chất lượng dataset. Nếu dữ
liệu có quy luật giá được tạo quá đều, R² có thể rất cao nhưng khả năng tổng quát hóa
trên tin rao thực tế vẫn cần được kiểm chứng bằng dữ liệu mới.

### 7.3 Quy trình dự đoán trên website

1. Người dùng chọn xe và nhập thông tin.
2. Backend kiểm tra năm, kilomet và tự hiệu chỉnh nhiên liệu/hộp số theo dòng xe.
3. Hãng, dòng xe và các giá trị phân loại được mã hóa bằng encoder đã lưu.
4. Hệ thống tìm giá gốc trung vị của đúng hãng và dòng xe trong dataset.
5. Hệ thống tính tuổi xe, kilomet mỗi năm và tạo tensor `(1, 6, 14)`.
6. Tensor được chuẩn hóa bằng scaler của tập train.
7. Model CNN + LSTM thực hiện forward pass và trả về tỷ lệ giá trị còn lại đã chuẩn hóa.
8. Backend inverse-transform tỷ lệ, giới hạn vào khoảng `0,05` đến `1,20`, sau đó
   nhân với giá gốc.
9. Kết quả được trả về giao diện và lưu lịch sử nếu người dùng đã đăng nhập.

## 8. Độ tin cậy được tính như thế nào?

Ứng dụng dùng Monte Carlo Dropout để ước lượng độ bất định:

1. Nhân cùng một đầu vào thành 20 bản sao.
2. Chạy model với Dropout đang hoạt động.
3. Vì một số neuron bị tắt ngẫu nhiên ở mỗi lượt, 20 giá dự đoán có dao động nhỏ.
4. Độ lệch chuẩn của các giá là phần bất định do model.
5. Hệ thống kết hợp độ lệch chuẩn đó với MAE trên tập test.
6. Bất định càng lớn so với giá dự đoán thì phần trăm tin cậy càng thấp.

```text
bất_định = căn_bậc_hai(độ_lệch_chuẩn_MC² + MAE_test²)
độ_tin_cậy = (1 - bất_định / giá_dự_đoán) × 100
```

Kết quả được giới hạn từ 0% đến 99%. Đây là chỉ báo kỹ thuật được xây dựng từ độ dao
động model và sai số test, không phải xác suất thống kê rằng giá chắc chắn đúng.

## 9. Cách đọc heatmap CNN trên trang Mô hình AI

### 9.1 Hàng và cột biểu thị gì?

- Sáu hàng tương ứng sáu mốc `0%, 20%, 40%, 60%, 80%, 100%` vòng đời.
- Các cột `F...` là filter của tầng Conv1D thứ hai.
- Tầng CNN có 32 filter, nhưng trang chỉ hiển thị 16 filter nổi bật nhất để dễ quan sát.
- Filter được chọn theo activation tuyệt đối trung bình qua sáu mốc.

### 9.2 Màu cyan biểu thị gì?

CNN dùng ReLU nên activation của tầng hiển thị không âm:

- Cyan rất nhạt: filter phản ứng yếu hoặc gần như không phát hiện mẫu đã học.
- Cyan đậm: tổ hợp dữ liệu tại mốc đó khớp mạnh hơn với mẫu mà filter đã học.
- Ô càng đậm nghĩa là đầu ra filter càng lớn tương đối trong lần dự đoán đang xem.

Kích hoạt mạnh có tác dụng đưa một tín hiệu lớn hơn vào `GlobalAveragePooling1D`, từ
đó làm thay đổi một trong 32 số của vector CNN. Vector này đi tiếp vào tầng Dense và
đóng góp cho tỷ lệ giá trị còn lại.

Không được kết luận “cyan đậm là giá tăng” hoặc “cyan đậm là giá giảm”. Cyan chỉ thể
hiện độ mạnh phát hiện mẫu. Hướng tác động đến giá còn phụ thuộc trọng số Dense và tất
cả tín hiệu CNN, LSTM, trạng thái hiện tại được xét cùng lúc.

## 10. Cách đọc heatmap LSTM

### 10.1 Hàng và cột biểu thị gì?

- Sáu hàng là sáu mốc được LSTM đọc theo thứ tự.
- Các cột `U...` là memory unit của LSTM.
- Model có 48 unit, giao diện chọn 16 unit có độ lớn activation trung bình cao nhất.
- Giá trị trên heatmap là trạng thái ẩn `h(t)`, không phải giá xe, cổng LSTM hay trạng
  thái ô nhớ `c(t)`.

### 10.2 Màu cam và cyan biểu thị gì?

- Cam: trạng thái ẩn có giá trị dương.
- Cyan: trạng thái ẩn có giá trị âm.
- Màu càng đậm: trị tuyệt đối của trạng thái càng lớn, tức unit đang biểu diễn tín
  hiệu mạnh hơn.
- Màu càng nhạt: trạng thái gần 0, unit đóng góp ít tín hiệu hơn ở mốc đó.

Dấu dương và âm là hai hướng trong không gian biểu diễn mà mạng đã học. Chúng không
tương đương trực tiếp với tăng giá và giảm giá. Ví dụ, một unit âm vẫn có thể góp phần
tăng output nếu trọng số nối nó tới tầng Dense cũng âm.

Thay đổi màu qua các hàng cho thấy bộ nhớ được cập nhật khi tuổi, kilomet, số chủ và
tiến độ vòng đời thay đổi. Một cột duy trì màu đậm qua nhiều mốc có thể đang giữ một
tín hiệu xuyên suốt; một cột đổi dấu cho thấy cách biểu diễn của unit thay đổi sau khi
nhận thêm dữ liệu. Đây là cách diễn giải activation, không phải bằng chứng nhân quả về
một thuộc tính cụ thể nếu chưa thực hiện thêm phân tích giải thích model.

## 11. Những chi tiết màu sắc cần biết khi thuyết trình

Màu trên cả hai heatmap được chuẩn hóa theo activation lớn nhất của chính lần dự đoán
đang xem. Vì vậy:

- Có thể so sánh tương đối các ô trong cùng một heatmap.
- Không nên dùng độ đậm để so sánh tuyệt đối giữa hai chiếc xe khác nhau.
- Hàng hiện tại được hiển thị rõ nhất; hàng đã đi qua bị giảm độ đậm và hàng chưa đi
  tới bị làm mờ hơn để tạo hiệu ứng tiến trình.
- Đường nhỏ phía trên heatmap biểu diễn độ lớn activation trung bình của các filter
  hoặc unit ở từng mốc, không phải đường giá dự đoán.

Khi bấm chạy mô hình, backend đã thực hiện suy luận và trả toàn bộ activation. Hoạt
ảnh 14 giây trên giao diện lần lượt làm nổi bật sáu hàng để người xem theo dõi dễ hơn.
Nó không phải thời gian model đang train và cũng không có nghĩa model thật sự cần 14
giây để dự đoán.

## 12. Mỗi thành phần đóng góp gì cho kết quả?

| Thành phần | Đóng góp |
|---|---|
| LabelEncoder | Chuyển dữ liệu chữ thành dạng số model có thể nhận |
| StandardScaler | Đưa các đặc trưng về thang đo phù hợp |
| Chuỗi sáu mốc | Bổ sung cấu trúc vòng đời cho một bản ghi xe |
| CNN 1D | Phát hiện mẫu biến đổi cục bộ giữa các mốc gần nhau |
| LSTM | Tổng hợp phụ thuộc theo thứ tự và thông tin tích lũy |
| Trạng thái hiện tại | Giữ lại chính xác 14 đặc trưng ở mốc cuối |
| Dense | Kết hợp 94 đặc trưng và suy luận tỷ lệ giá còn lại |
| Giá gốc tham chiếu | Chuyển tỷ lệ dự đoán thành giá tiền |
| Monte Carlo Dropout | Ước lượng độ dao động và độ tin cậy |

Không có một mô hình nào tự quyết định toàn bộ giá. Kết quả là sự kết hợp giữa dữ liệu
đầu vào, đặc trưng được xây dựng, CNN, LSTM, các tầng Dense và giá gốc tham chiếu.

## 13. Hình thức triển khai trong source code

| Tệp | Vai trò |
|---|---|
| `predictor/train_model.py` | Đọc dataset, tiền xử lý, xây dựng, train và đánh giá model |
| `predictor/neural_features.py` | Tạo chuỗi sáu mốc và chuẩn hóa chuỗi |
| `predictor/car_cnn_lstm.keras` | Kiến trúc và trọng số model đã huấn luyện |
| `predictor/encoders.pkl` | Bộ mã hóa các thuộc tính phân loại |
| `predictor/neural_preprocessor.pkl` | Feature scaler, target scaler và metadata đầu vào |
| `predictor/model_metrics.json` | Chỉ số đánh giá lần train hiện tại |
| `predictor/views.py` | Nạp model, dự đoán, tính độ tin cậy và cung cấp activation |
| `templates/predictor/model_visualization.html` | Cấu trúc trang trực quan hóa dành cho admin |
| `static/predictor/model_visualization.js` | Vẽ heatmap CNN/LSTM và điều khiển tiến trình |

Lệnh huấn luyện lại model:

```powershell
python predictor/train_model.py
```

Lệnh chạy website:

```powershell
python manage.py runserver
```

Khi Django khởi động, model và các bộ tiền xử lý được nạp một lần vào bộ nhớ. Mỗi yêu
cầu dự đoán sử dụng lại các đối tượng này, không train lại model.

## 14. Cách trình bày ngắn gọn trước giảng viên

> Hệ thống của em dùng mô hình kết hợp CNN 1D và LSTM trên dữ liệu có cấu trúc. Từ 13
> đặc trưng của xe, hệ thống tạo chuỗi sáu mốc vòng đời và thêm tiến độ thành đặc trưng
> thứ 14. CNN 1D dùng kernel hai bước để tìm các mẫu biến đổi cục bộ, còn LSTM 48 unit
> ghi nhớ diễn biến theo thứ tự. Nhánh CNN tạo 32 đặc trưng, LSTM tạo 48 đặc trưng và
> trạng thái hiện tại có 14 đặc trưng. Ba phần được ghép thành vector 94 chiều rồi đi
> qua các tầng Dense để dự đoán tỷ lệ giá trị còn lại. Tỷ lệ này nhân với giá gốc tham
> chiếu để tạo giá xe. Heatmap chỉ cho biết độ mạnh và hướng của activation bên trong
> model, không trực tiếp nói một ô riêng lẻ làm giá tăng hay giảm.

## 15. Giới hạn cần thừa nhận

1. Sáu mốc là chuỗi được nội suy từ một bản ghi hiện tại, chưa phải lịch sử thật của
   cùng một xe.
2. LabelEncoder biến danh mục thành số nguyên; embedding có thể là hướng nâng cấp tốt
   hơn khi dữ liệu lớn và nhiều dòng xe mới.
3. Giá gốc lấy theo trung vị hãng và dòng xe, chưa xét đầy đủ phiên bản động cơ, option
   hoặc khu vực bán.
4. Heatmap activation giúp quan sát model nhưng không chứng minh quan hệ nhân quả.
5. Chỉ số test phản ánh dataset hiện tại, không đảm bảo giữ nguyên khi thị trường hoặc
   phân phối dữ liệu thay đổi.
6. Muốn triển khai thực tế cần cập nhật dữ liệu thị trường định kỳ, kiểm tra dữ liệu
   ngoài mẫu và theo dõi sai số sau triển khai.

Việc nêu rõ các giới hạn không làm giảm giá trị dự án. Nó cho thấy mô hình đã được áp
dụng đúng phạm vi và có hướng phát triển rõ ràng.

## 16. Các chức năng mở rộng sử dụng kết quả AI

Model CNN + LSTM vẫn là model định giá chính. Các chức năng mới sử dụng lại hàm dự
đoán chung, không huấn luyện lại model khi người dùng thao tác:

- **Marketplace:** người bán nhập thông số và ảnh xe. Backend tính lại giá AI, lưu
  giá gợi ý cùng độ tin cậy và so sánh với giá người bán đặt ra.
- **So sánh thị trường:** đặt giá AI cạnh giá trung bình của tin marketplace, ảnh
  chụp nguồn công khai trong 30 ngày và giá xe mới tham chiếu.
- **TCO:** gọi model cho trạng thái hiện tại và trạng thái giả định sau 3–5 năm để
  ước tính phần khấu hao; sau đó cộng nhiên liệu/điện và bảo dưỡng.
- **NLP review:** đây là model thứ hai, độc lập với CNN + LSTM. Pipeline TF-IDF +
  Logistic Regression phân loại nội dung đánh giá tích cực hoặc tiêu cực. Mức hài
  lòng của dòng xe là tỷ lệ review được NLP xếp tích cực.

NLP hiện được train trên 80 câu tiếng Việt có nhãn và đạt 75% accuracy trên holdout
20 câu. Chỉ số này chỉ dùng để mô tả phiên bản demo; cần corpus review thật lớn hơn
trước khi sử dụng cho quyết định kinh doanh.
