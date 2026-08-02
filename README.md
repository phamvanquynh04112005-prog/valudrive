# ValuDrive AI - Dự đoán giá xe ô tô cũ

ValuDrive AI là ứng dụng Django sử dụng mô hình học sâu lai **CNN 1D + LSTM** để
dự đoán giá bán xe ô tô cũ từ thông tin kỹ thuật và quá trình sử dụng xe.

## Kết quả hiện tại

Model được huấn luyện từ `predictor/cars_dataset.csv` gồm 17.096 mẫu:

| Tập dữ liệu | Số mẫu |
| --- | ---: |
| Train | 13.676 |
| Validation | 1.710 |
| Test | 1.710 |

| Chỉ số trên tập test | Kết quả |
| --- | ---: |
| MAE | 24,85 triệu VNĐ |
| MAPE | 7,81% |
| R² | 99,65% |
| Số epoch đã train | 74 |

- **MAE 24,85 triệu:** trung bình giá dự đoán lệch khoảng 24,85 triệu đồng.
- **MAPE 7,81%:** sai số tương đối trung bình khoảng 7,81%.
- **R² 99,65%:** model giải thích được 99,65% biến thiên giá trong tập test.

Dataset có một phần giá được chuẩn hóa hoặc ước lượng theo quy tắc. Vì vậy kết quả
với dữ liệu thị trường hoàn toàn mới có thể thấp hơn kết quả trên tập test.

## Vì sao chọn CNN và LSTM?

Trong các mô hình CNN, LSTM, RNN, Seq2Seq, NMT và YOLO, dự án áp dụng **CNN 1D**
và **LSTM**:

- CNN 1D tìm các mẫu biến đổi cục bộ giữa những giai đoạn liên tiếp trong vòng đời
  xe, ví dụ quan hệ giữa tuổi xe, số km, số chủ sở hữu và mức khấu hao.
- LSTM ghi nhớ thông tin theo thứ tự thời gian và học ảnh hưởng tích lũy của tuổi xe
  cùng quãng đường sử dụng.
- Kết quả của hai nhánh được ghép với trạng thái hiện tại của xe trước khi tính tỷ
  lệ giá trị còn lại.

Không sử dụng các mô hình còn lại vì:

| Mô hình | Lý do không sử dụng |
| --- | --- |
| RNN thường | LSTM đã thay thế vai trò này và ghi nhớ quan hệ dài hạn tốt hơn. |
| Seq2Seq | Dùng cho bài toán đầu vào chuỗi, đầu ra chuỗi; dự án chỉ cần một mức giá. |
| NMT | Là mô hình dịch máy, không liên quan đến dự đoán giá. |
| YOLO | Cần dataset ảnh được gắn nhãn; dữ liệu hiện tại không có ảnh hư hỏng xe. |

## Dữ liệu model sử dụng

Mỗi xe có 13 đặc trưng cơ sở:

1. Hãng xe và dòng xe.
2. Năm sản xuất.
3. Số km đã đi.
4. Nhiên liệu và hộp số.
5. Tình trạng xe.
6. Số chủ sở hữu.
7. Xuất xứ và màu xe.
8. Giá gốc.
9. Tuổi xe.
10. Số km trung bình mỗi năm.

Các trường dạng chữ được chuyển thành số bằng `LabelEncoder`. Tuổi xe và số km
trung bình mỗi năm được tính tự động, người dùng không phải nhập thêm.

## Cách tự bổ sung dữ liệu chuỗi

Dataset gốc chỉ chứa một trạng thái hiện tại của mỗi xe, trong khi LSTM cần dữ liệu
có thứ tự. Pipeline không tải hoặc bịa thêm giá bán bên ngoài mà tự dựng một chuỗi
vòng đời gồm 6 bước cho từng xe:

| Bước | Tiến độ vòng đời | Tuổi và số km |
| ---: | ---: | --- |
| 1 | 0% | Xe vừa xuất xưởng, tuổi và số km bằng 0 |
| 2 | 20% | 20% tuổi hiện tại và 20% số km hiện tại |
| 3 | 40% | 40% tuổi hiện tại và 40% số km hiện tại |
| 4 | 60% | 60% tuổi hiện tại và 60% số km hiện tại |
| 5 | 80% | 80% tuổi hiện tại và 80% số km hiện tại |
| 6 | 100% | Trạng thái xe do người dùng nhập |

Mỗi bước có 14 giá trị: 13 đặc trưng xe và một giá trị tiến độ từ 0 đến 1. Trong lúc
train, tầng `GaussianNoise` tạo nhiễu nhỏ trên dữ liệu đã chuẩn hóa. Đây là một hình
thức data augmentation giúp model ít phụ thuộc tuyệt đối vào từng mẫu và ổn định hơn
khi số km thực tế chênh lệch nhẹ.

Mã tạo chuỗi nằm trong `predictor/neural_features.py` và được dùng chung cho cả lúc
train lẫn lúc website dự đoán.

## Kiến trúc model

Đầu vào model có kích thước `(6, 14)`: 6 trạng thái vòng đời, mỗi trạng thái có 14
đặc trưng.

```text
Chuỗi vòng đời (6 x 14)
        |
        +--> Gaussian Noise
        |
        +--> Conv1D 64 filters --> BatchNorm --> Conv1D 32 filters --> Global Average
        |
        +--> LSTM 48 units
        |
        +--> Trạng thái hiện tại của xe
                         |
                         v
                  Concatenate (94)
                         |
                  Dense 64 + Dropout
                         |
                      Dense 32
                         |
               Tỷ lệ giá trị còn lại
```

Model có 26.529 tham số. `EarlyStopping` dừng quá trình train khi validation loss
không còn cải thiện và `ReduceLROnPlateau` giảm learning rate để tinh chỉnh model.

### Nhánh CNN 1D hoạt động chi tiết

CNN trong dự án không xử lý ảnh. Nó tích chập theo trục thời gian của chuỗi vòng đời
6 bước. Tại mỗi bước có 14 kênh đặc trưng, vì vậy tensor đầu vào có dạng `(6, 14)`.

1. `Conv1D` thứ nhất có 64 filter, kernel size bằng 2, padding `same` và hàm kích
   hoạt ReLU. Mỗi filter quan sát hai giai đoạn kề nhau và toàn bộ 14 đặc trưng để
   tìm một kiểu thay đổi cục bộ.
2. `BatchNormalization` chuẩn hóa activation, giúp gradient ổn định và quá trình
   train ít phụ thuộc vào thang giá trị.
3. `Conv1D` thứ hai có 32 filter, kernel size bằng 2. Output của tầng này có kích
   thước `(6, 32)` và là nguồn dữ liệu cho heatmap CNN.
4. `GlobalAveragePooling1D` lấy trung bình mỗi filter qua 6 bước, biến `(6, 32)`
   thành vector 32 giá trị đại diện cho các mẫu khấu hao CNN đã tìm thấy.

Một activation CNN có thể mô tả khái quát bằng:

```text
z(t,k) = ReLU(b(k) + tổng W(i,j,k) × x(t+i,j))
```

Trong đó:

- `t` là giai đoạn vòng đời đang xét.
- `k` là filter CNN.
- `i` chạy qua hai bước trong kernel.
- `j` chạy qua 14 đặc trưng.
- `W` và `b` là trọng số model học được.
- ReLU giữ giá trị dương và đưa giá trị âm về 0.

Ví dụ, một filter có thể kích hoạt mạnh khi tuổi xe tăng nhưng số km mỗi năm thấp;
filter khác có thể phản ứng với tổ hợp giá gốc cao, xe nhiều chủ và quãng đường lớn.
Ta không đặt tên trước cho filter. Ý nghĩa của chúng được hình thành từ dữ liệu và
trọng số học được.

### Nhánh LSTM hoạt động chi tiết

LSTM nhận cùng chuỗi `(6, 14)` nhưng xử lý lần lượt từ bước 0% đến bước 100%. Mỗi
bước cập nhật 48 memory unit. LSTM dùng các cổng để quyết định thông tin nào cần
giữ, thêm hoặc đưa ra:

```text
f(t) = sigmoid(Wf × [h(t-1), x(t)] + bf)       # cổng quên
i(t) = sigmoid(Wi × [h(t-1), x(t)] + bi)       # cổng ghi
g(t) = tanh(Wg × [h(t-1), x(t)] + bg)          # thông tin mới
c(t) = f(t) × c(t-1) + i(t) × g(t)             # bộ nhớ dài hạn
o(t) = sigmoid(Wo × [h(t-1), x(t)] + bo)        # cổng đầu ra
h(t) = o(t) × tanh(c(t))                        # trạng thái ẩn
```

- `x(t)` là 14 đặc trưng tại giai đoạn hiện tại.
- `h(t-1)` là trạng thái ẩn từ giai đoạn trước.
- `c(t-1)` là bộ nhớ dài hạn đã tích lũy.
- `f(t)` gần 0 nghĩa là quên nhiều, gần 1 nghĩa là giữ lại.
- `i(t)` quyết định lượng thông tin mới được ghi vào bộ nhớ.
- `h(t)` là thông tin LSTM chuyển cho bước sau và nhánh dự đoán.

Nhờ cơ chế này, ảnh hưởng của số km ở bước đầu có thể được giữ lại đến bước cuối,
thay vì bị mất dần như RNN thường. Model chính lấy `h(6)`, tức vector 48 giá trị ở
bước cuối. Trang trực quan dùng một lớp probe có cùng trọng số nhưng bật
`return_sequences=True` để quan sát cả `h(1)` đến `h(6)`.

### Hợp nhất CNN và LSTM

Ba nguồn thông tin được ghép lại:

```text
32 giá trị CNN + 48 giá trị LSTM + 14 đặc trưng trạng thái cuối = 94 giá trị
```

Vector 94 chiều đi qua `Dense(64, ReLU)`, `Dropout(0,15)`, `Dense(32, ReLU)` và
`Dense(1)`. Output cuối là tỷ lệ giá trị còn lại đã chuẩn hóa. `StandardScaler` đảo
chuẩn hóa output, tỷ lệ được giới hạn từ 5% đến 120%, rồi nhân với giá gốc.

## Model dự đoán giá như thế nào?

Model không dự đoán trực tiếp số tiền. Giá xe trong dataset dao động từ vài chục đến
hàng nghìn triệu đồng nên học trực tiếp gây sai số lớn. Model học:

```text
tỷ lệ giá trị còn lại = giá bán thực tế / giá gốc
```

Luồng dự đoán:

1. Django nhận thông tin xe từ form.
2. Các giá trị chữ được chuyển thành mã số giống lúc train.
3. Hệ thống tính tuổi xe và số km trung bình mỗi năm.
4. Hệ thống tạo chuỗi vòng đời 6 bước và chuẩn hóa bằng `StandardScaler`.
5. CNN nhận diện các mẫu khấu hao cục bộ.
6. LSTM tổng hợp tác động tích lũy trong toàn bộ vòng đời xe.
7. Tầng Dense trả về tỷ lệ giá trị còn lại.
8. Tỷ lệ được giới hạn trong khoảng hợp lý từ 5% đến 120%.
9. Giá cuối cùng được tính:

```text
giá dự đoán = tỷ lệ giá trị còn lại x giá gốc
```

Ví dụ model dự đoán một xe còn 54% giá trị và giá gốc là 700 triệu:

```text
0,54 x 700 = 378 triệu VNĐ
```

## Độ tin cậy

Khi dự đoán, hệ thống chạy model 20 lần với `Dropout` được bật. Nếu 20 kết quả gần
nhau thì model ổn định; nếu kết quả phân tán thì độ bất định cao. Độ tin cậy kết hợp:

- Độ lệch chuẩn của 20 lần dự đoán.
- MAE 24,85 triệu trên tập test.
- Mức giá dự đoán của xe.

Đây là chỉ số tham khảo về độ ổn định của model, không phải cam kết giá giao dịch.

## So sánh với Random Forest

Random Forest cũ đạt MAE 8,47 triệu và MAPE 2,65% trên cách chia test trước đó. Model
CNN + LSTM có sai số cao hơn nhưng đáp ứng mục tiêu nghiên cứu học sâu của đồ án,
có khả năng mô hình hóa quá trình khấu hao theo chuỗi và giải thích rõ vai trò của
CNN, LSTM. Website hiện chỉ sử dụng CNN + LSTM; Random Forest không còn nằm trong
luồng dự đoán.

## Phòng trực quan hóa mô hình dành cho admin

Tài khoản có quyền `is_staff` nhìn thấy mục **Mô hình AI** trên thanh điều hướng và
có thể truy cập:

```text
/model-visualization/
```

Trang này dùng dữ liệu activation thật của lần dự đoán hiện tại. Một vòng animation
mặc định kéo dài khoảng 14 giây. Có thể chọn tốc độ `0.5×`, `1×`, `2×`, tạm dừng,
chạy lại hoặc bấm trực tiếp vào một trong 6 mốc để giữ nguyên bước cần trình bày.

### Cách đọc mô hình 2D

Chế độ 2D có hai heatmap:

**Heatmap CNN:**

- Mỗi hàng là một giai đoạn vòng đời: 0%, 20%, 40%, 60%, 80% và 100%.
- Mỗi cột `F...` là một filter từ tầng `cnn_conv_2`.
- Backend có 32 filter nhưng chỉ chọn 16 filter có activation tuyệt đối trung bình
  lớn nhất để biểu đồ dễ quan sát.
- Ô xanh cyan càng đậm nghĩa là filter kích hoạt càng mạnh tại giai đoạn đó.
- Vì CNN dùng ReLU nên output ở heatmap này không âm.
- Đường phía trên là cường độ activation trung bình của 16 filter ở từng giai đoạn.

#### Ô CNN xanh cyan càng đậm thực sự có nghĩa là gì?

Một filter CNN có thể xem như một bộ dò mẫu đã học. Nó nhận hai giai đoạn vòng đời
kề nhau, nhân 14 đặc trưng với các trọng số rồi cộng bias. Nếu tổ hợp đầu vào giống
mẫu mà filter phản ứng, output sau ReLU lớn và ô có màu cyan đậm. Nếu không khớp,
output gần 0 và ô gần trắng.

Ví dụ mang tính minh họa:

- Filter `F12` có thể phản ứng mạnh với mẫu “tuổi tăng, số km tăng nhanh và xe có
  nhiều chủ”.
- Filter `F24` có thể phản ứng với mẫu “giá gốc cao nhưng số km mỗi năm thấp”.
- Tên filter không cho biết trước ý nghĩa. Muốn xác nhận chính xác phải phân tích
  trọng số hoặc dùng thêm phương pháp giải thích model.

Activation mạnh có tác dụng đến dự đoán theo đường đi sau:

```text
ô activation CNN
    -> trung bình qua 6 bước bằng Global Average Pooling
    -> vector CNN 32 chiều
    -> ghép với 48 giá trị LSTM và 14 đặc trưng hiện tại
    -> vector 94 chiều
    -> các tầng Dense
    -> tỷ lệ giá trị còn lại
    -> giá dự đoán
```

Nếu một filter kích hoạt mạnh, thành phần tương ứng trong vector CNN sẽ lớn hơn và
Dense sẽ “chú ý” nhiều hơn đến tín hiệu đó. Tuy nhiên tác động cuối còn phụ thuộc
trọng số Dense:

- Activation lớn nhân trọng số dương có thể đẩy neuron phía sau tăng.
- Activation lớn nhân trọng số âm có thể kéo neuron phía sau giảm.
- Trọng số gần 0 khiến activation mạnh nhưng ảnh hưởng cuối nhỏ.
- ReLU và các Dense tiếp theo tạo quan hệ phi tuyến nên không thể chỉ nhìn một ô để
  tính trực tiếp xe tăng hoặc giảm bao nhiêu triệu đồng.

Vì vậy câu nói đúng khi thuyết trình là: **“Ô cyan đậm cho biết CNN phát hiện mạnh
một mẫu khấu hao đã học tại giai đoạn này; tín hiệu đó được đưa vào mạng Dense để
tham gia dự đoán giá.”** Không nên nói: **“Ô đậm chắc chắn làm giá giảm.”**

**Heatmap LSTM:**

- Mỗi hàng vẫn là một giai đoạn vòng đời.
- Mỗi cột `U...` là một memory unit trong 48 unit của LSTM.
- Chỉ 16 unit có activation tuyệt đối trung bình lớn nhất được hiển thị.
- Màu cam là trạng thái ẩn dương, màu xanh là trạng thái ẩn âm.
- Màu đậm biểu thị độ lớn activation cao.
- Dương và âm là hướng tín hiệu trong không gian ẩn, không được kết luận trực tiếp
  là làm giá tăng hoặc giảm.

#### Màu cam và xanh của LSTM thực sự biểu thị điều gì?

Heatmap hiển thị trạng thái ẩn `h(t)` của LSTM, không phải giá, phần trăm khấu hao,
cổng quên hay bộ nhớ dài hạn `c(t)`. Do có hàm `tanh`, mỗi giá trị `h(t)` thường nằm
trong khoảng từ -1 đến 1:

- **Cam đậm:** trạng thái ẩn dương và có độ lớn cao.
- **Xanh đậm:** trạng thái ẩn âm và có độ lớn cao.
- **Màu nhạt/gần trắng:** trạng thái gần 0, unit ít biểu hiện ở bước đó.

Một memory unit là một chiều trong không gian biểu diễn nội bộ. Nó có thể ghi nhớ
một tổ hợp như tuổi xe, nhịp tăng số km, tình trạng và số chủ; không nhất thiết chỉ
đại diện cho một trường duy nhất.

Độ lớn `|h(t)|` cao nghĩa là thông tin mà unit đang biểu diễn xuất hiện rõ trong bộ
nhớ đầu ra tại bước đó. Dấu dương/âm cho biết hướng của biểu diễn so với mốc 0 của
unit, nhưng không có ý nghĩa cố định:

- Cam không mặc định là xe tốt hoặc giá tăng.
- Xanh không mặc định là xe xấu hoặc giá giảm.
- Một unit âm nhân với trọng số Dense âm vẫn có thể tạo đóng góp dương.
- Một unit dương nhân với trọng số Dense âm vẫn có thể tạo đóng góp âm.

Điều đáng quan sát nhất là sự thay đổi theo hàng:

- Unit đổi từ nhạt sang đậm: thông tin trở nên quan trọng hơn khi xe già đi.
- Unit giữ màu đậm qua nhiều bước: LSTM đang duy trì tín hiệu qua chuỗi.
- Unit đổi từ cam sang xanh hoặc ngược lại: trạng thái ẩn đổi hướng sau khi nhận
  thông tin mới.
- Unit mờ dần: cổng quên và cập nhật đã làm ảnh hưởng cũ giảm đi.

Ở bước cuối, model chính lấy toàn bộ 48 giá trị `h(6)`. Chúng đi vào vector hợp nhất
94 chiều và được Dense biến đổi thành tỷ lệ giá trị còn lại. Do đó câu nói phù hợp
khi thuyết trình là: **“Màu đậm thể hiện LSTM đang lưu hoặc biểu diễn mạnh một thông
tin; màu cam/xanh là dấu của trạng thái ẩn, còn tác động lên giá phải xét cùng trọng
số các tầng phía sau.”**

Viền đậm di chuyển chậm qua từng hàng cho biết model đang trình bày bước nào. Hàng
đã xử lý vẫn được giữ lại với độ sáng trung bình, hàng tương lai bị làm mờ. Đây là
cách đọc thuận lợi nhất khi cần so sánh chính xác activation giữa các filter/unit.

Phía dưới heatmap, trang hiển thị filter CNN và unit LSTM mạnh nhất của hàng đang
được chọn, giá trị activation, độ lớn tương đối và giải thích đường đi tới giá. Các
mốc 0–100% có thể bấm để tạm dừng đúng giai đoạn cần phân tích.

Backend tạo một model trung gian từ `cnn_conv_2` để đọc output CNN. Với LSTM,
backend sao chép đúng trọng số sang một lớp probe có `return_sequences=True`, nhờ
đó lấy được trạng thái ẩn tại cả 6 bước thay vì chỉ trạng thái cuối.

Hai endpoint trang và dữ liệu đều kiểm tra `request.user.is_staff`. Tài khoản thường
hoặc người chưa đăng nhập không thể đọc activation bằng cách gọi URL trực tiếp.

## Câu hỏi phản biện và câu trả lời gợi ý

### 1. Dataset chỉ có trạng thái hiện tại, chuỗi 6 bước là dữ liệu tự dựng. LSTM có thật sự học chuỗi thời gian không?

**Trả lời:** LSTM học một chuỗi vòng đời được tái tạo có thứ tự từ trạng thái hiện
tại, chứ chưa phải lịch sử giao dịch thực được đo tại 6 thời điểm. Tuổi, số km và số
chủ tăng dần theo tiến độ nên chuỗi có tính nhất quán, giúp model học quan hệ tích
lũy và đáp ứng mục tiêu nghiên cứu kiến trúc tuần tự. Tuy nhiên đây cũng là giới hạn
của đồ án. Muốn kết luận mạnh hơn cần thu thập lịch sử thật của cùng một xe qua nhiều
năm và so sánh với baseline không dùng LSTM.

### 2. Tại sao dùng CNN cho dữ liệu bảng, trong khi CNN thường dùng cho ảnh?

**Trả lời:** `Conv1D` không bắt buộc xử lý ảnh. Trong dự án, phép tích chập chạy theo
trục 6 giai đoạn vòng đời, còn 14 thuộc tính là các channel. Kernel size 2 so sánh
hai giai đoạn kề nhau để học mẫu biến đổi cục bộ. CNN không tích chập tùy tiện giữa
mã hãng và mã màu. Nó tích chập theo thời gian và dùng toàn bộ channel tại mỗi bước.

### 3. R² đạt 99,65% nhưng MAE vẫn là 24,85 triệu đồng. Hai số này có mâu thuẫn không?

**Trả lời:** Không. R² đo tỷ lệ biến thiên được giải thích trên toàn bộ dải giá. Giá
xe trải từ vài chục đến hơn 3.400 triệu nên model chỉ cần theo đúng xu hướng lớn đã
có thể đạt R² cao. MAE đo sai số tuyệt đối bằng triệu đồng nên nhạy với xe giá cao.
MAPE 7,81% bổ sung góc nhìn theo tỷ lệ. Khi báo cáo phải trình bày cả ba chỉ số,
không gọi R² đơn thuần là “độ chính xác”.

### 4. Random Forest cũ có MAE thấp hơn, tại sao vẫn thay bằng CNN + LSTM?

**Trả lời:** Nếu mục tiêu duy nhất là sai số thấp trên dataset hiện tại, Random
Forest là baseline tốt hơn. Dự án thay model để nghiên cứu CNN, LSTM, dữ liệu chuỗi,
activation và bất định theo yêu cầu môn học. Việc ghi lại kết quả Random Forest giúp
so sánh trung thực. Hướng hoàn thiện là dùng ensemble hoặc chỉ chọn model học sâu khi
nó vượt baseline trên cùng một cách chia train/test và dữ liệu thị trường độc lập.

### 5. Heatmap activation có chứng minh đặc trưng nào làm giá tăng hoặc giảm không?

**Trả lời:** Không. Activation cho biết neuron/filter phản ứng mạnh hay yếu, không
chứng minh quan hệ nhân quả và cũng không trực tiếp là feature importance. Dấu âm
của LSTM không đồng nghĩa giảm giá. Muốn giải thích đóng góp của từng input cần thêm
phương pháp như permutation importance, SHAP, Integrated Gradients hoặc thử loại bỏ
từng nhóm đặc trưng rồi đo mức thay đổi dự đoán.

## File model

- `predictor/car_cnn_lstm.keras`: model CNN + LSTM đã train.
- `predictor/neural_preprocessor.pkl`: bộ chuẩn hóa đầu vào và đầu ra.
- `predictor/encoders.pkl`: bộ mã hóa các thuộc tính dạng chữ.
- `predictor/model_metrics.json`: kết quả đánh giá lần train gần nhất.
- `predictor/train_model.py`: pipeline kiểm tra dữ liệu, train và đánh giá.
- `predictor/neural_features.py`: tạo chuỗi vòng đời dùng chung.

## Cài đặt và chạy

TensorFlow hiện chạy bằng CPU; không bắt buộc có GPU.

```bash
# 1. Cài thư viện
pip install -r requirements.txt

# 2. Cập nhật cơ sở dữ liệu
python manage.py migrate

# 3. Train lại CNN + LSTM
python predictor/train_model.py

# 4. Chạy website
python manage.py runserver
```

Truy cập `http://127.0.0.1:8000`.

## Chức năng website

- Dự đoán giá và độ tin cậy.
- Tự động chọn nhiên liệu, hộp số phù hợp với dòng xe.
- So sánh hai xe cùng giá AI, giá marketplace và giá xe mới tham chiếu.
- Đăng ký, đăng nhập và lưu lịch sử theo tài khoản.
- Trang tài khoản quản lý hồ sơ, dự đoán và tin đăng.
- Marketplace cho phép đăng ảnh xe, nhận giá AI gợi ý và liên hệ người bán.
- Review xe được phân loại tích cực/tiêu cực bằng NLP và tổng hợp mức hài lòng theo dòng xe.
- Ước tính Total Cost of Ownership trong 3 hoặc 5 năm.
- Hiển thị thống kê model và dữ liệu dự đoán.
- Quản trị dữ liệu bằng Django Admin.

## Dữ liệu giá thị trường

Trang so sánh ưu tiên các tin đang hoạt động trên ValuDrive Marketplace và các ảnh
chụp giá bên ngoài được lưu trong bảng `GiaThiTruong`. Giá được tổng hợp theo đúng
hãng, dòng xe và khoảng năm sản xuất ±2 năm. Mỗi kết quả kèm số lượng tin, khoảng
giá, nguồn và thời điểm cập nhật.

Lệnh crawler chỉ truy cập URL công khai khi `robots.txt` cho phép và đọc dữ liệu
`JSON-LD`; không hard-code API nội bộ của Chợ Tốt hoặc Bonbanh:

```bash
python manage.py crawl_market_prices \
  --source chotot \
  --url "URL_CONG_KHAI_DUOC_PHEP" \
  --brand Toyota \
  --model Vios \
  --year 2022
```

Có thể chạy lệnh theo lịch bằng Task Scheduler hoặc cron. Nếu nguồn dùng JavaScript,
đổi HTML hoặc không cho phép bot, command sẽ dừng và không tạo dữ liệu giả. Admin có
thể nhập ảnh chụp giá hợp lệ thủ công tại bảng `GiaThiTruong`.

## NLP đánh giá xe

- Dataset demo: `predictor/sentiment_dataset.csv`, gồm 80 câu tiếng Việt có nhãn.
- Pipeline: TF-IDF character n-gram `(2, 5)` + Logistic Regression.
- Script train: `python predictor/train_sentiment.py`.
- Artifact: `predictor/sentiment_model.pkl`.
- Holdout hiện tại: 20 câu, accuracy 75%. Đây là kết quả trên tập nhỏ phục vụ demo,
  không được diễn giải thành độ chính xác trên mọi review tiếng Việt.

## Total Cost of Ownership

TCO cộng ba thành phần: khấu hao dự kiến từ model, chi phí nhiên liệu/điện và bảo
dưỡng. Người dùng chọn 3 hoặc 5 năm, quãng đường mỗi năm và có thể sửa giá năng
lượng. Giao diện luôn hiển thị các giả định tiêu hao và tỷ lệ bảo dưỡng. Đây là ước
tính tham khảo, chưa bao gồm bảo hiểm, phí đường bộ, lãi vay và sửa chữa đột xuất.
