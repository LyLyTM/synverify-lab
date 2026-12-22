# synverify-lab — pre-decoding có kiểm chứng syndrome, commit-or-defer chính xác

Mô phỏng chính xác trên detector error model (DEM) nhỏ cơ chế của
**Syndrome-Verified Neural Pre-Decoding for Quantum Error Correction**
([arXiv:2612.34430](https://arxiv.org/abs/2612.34430), nộp 21/12/2026).
Chỉ đọc abstract nên đây là **tái dựng tường minh**, không phải tái lập
bài báo: mạng truyền thông điệp ~1,7×10⁵ tham số trên đồ thị con K-hop
quanh detector đã kích hoạt được thay bằng các proposer xác định kiểm
chứng được, còn quy tắc commit-or-defer (chỉ chốt ứng viên khi dư
syndrome trên toàn DEM bằng 0, còn lại chuyển backend cổ điển) giữ nguyên.

## Mô hình

- DEM vòng tự chế: 8 detector, 16 cơ chế lỗi — cạnh `(i, i+1)`, dây cung
  `(i, i+2)` với `i` chẵn (xác suất ×1,5), siêu cạnh `(i, i+1, i+3)` với
  `i` chẵn (×2). Cờ logic = cơ chế bắc qua vết cắt giữa detector 7 và 0.
  Census: đủ 256 syndrome, mỗi syndrome suy biến đúng 256 tập lỗi, lỗi
  logic không phát hiện nhẹ nhất trọng lượng 4, stabilizer nhẹ nhất 3.
- Ba proposer thay cho mạng nơ-ron, đều chỉ nhìn đồ thị con K-hop:
  `greedy` phủ detector còn dư theo chi phí/detector; `exact_local` tập
  lỗi trọng số nhỏ nhất trong đồ thị con; `marginal` làm tròn hậu nghiệm
  biên chính xác P(cơ chế bật | syndrome) tại ngưỡng θ (mạng lý tưởng hoá
  đã học đúng hậu nghiệm).
- Backend cho phần defer: giải mã hậu nghiệm tối ưu, hoặc trọng số nhỏ
  nhất (kiểu MWPM). Mọi tỉ lệ commit/LER là xác suất **chính xác dạng
  Fraction** qua DP trên (syndrome, lớp logic) — không Monte Carlo.

## Phát hiện chính (benchmark 8 bảng)

- **Proposer tốt + verify = backend gần như không bao giờ được gọi, mà
  LER vẫn bằng tối ưu tuyệt đối.** `marginal` K=1 commit 99,99% tại
  p=0,002, 99,83% tại p=0,01, 99,25% tại p=0,02, 94,76% tại p=0,05 và
  74,41% tại p=0,1 — LER bằng đúng LER hậu nghiệm tối ưu ở mọi p, và
  thấp hơn backend trọng số-nhỏ-nhất (p=0,05: 0,03588 so 0,03741). Đây là
  phiên bản chính xác của tuyên bố "loại 90,4–99,8% lời gọi backend" của
  abstract; ở đây backend defer là tối ưu nên CoD không thể thắng LER của
  nó, chỉ thắng backend dưới tối ưu kiểu MWPM nhờ suy biến (37/256
  syndrome tại p=0,05 có lớp logic trọng-số-nhỏ-nhất khác lớp hậu nghiệm,
  khối lượng xác suất 2,3%).
- **Dư syndrome bằng 0 không đảm bảo đúng lớp logic.** Proposer `greedy`
  bị siêu cạnh rẻ-phủ-nhiều dụ: commit 97,27% tại p=0,01 nhưng LER
  0,01269, gấp ~14 lần tối ưu 0,00092, và gần như toàn bộ là lỗi commit
  sai (0,01263) chứ không phải lỗi defer. Verify chỉ lọc ứng viên không
  nhất quán syndrome; ứng viên nhất quán nhưng sai lớp logic vẫn qua.
- **Ngưỡng tin cậy cứu proposer tệ theo kiểu vách đứng.** Chỉ commit khi
  trọng số ứng viên ≤ τ: tại p=0,01, τ=8 giữ commit 95,06% mà LER về
  đúng tối ưu; τ=12 LER nhích 0,00100; bỏ ngưỡng (τ=100) LER nhảy
  0,01269. Tại p=0,002, τ=8 commit 99,15% LER tối ưu. Vách nằm quanh
  trọng số của ứng viên 1–2 cơ chế: ứng viên nặng hơn gần như chắc chắn
  là đường vòng sai lớp logic của greedy.
- **Nghịch lý K cho proposer tệ, bão hoà K cho proposer tốt.** Greedy
  K=0 (ứng viên chỉ gồm cơ chế nằm trọn trong detector đã kích hoạt)
  LER 0,00094 tại p=0,01, tốt hơn hẳn K=1 (0,01269): đồ thị con rộng hơn
  cho greedy thêm đường tắt siêu cạnh sai. Ngược lại `marginal`/`exact_local`
  bão hoà ngay K=1 = K=2 = toàn đồ thị về commit lẫn LER, trong khi số
  ứng viên trung bình K=1 chỉ 2,95/16 cơ chế tại p=0,01 — chi phí theo
  thể tích syndrome hoạt động, đúng cơ chế abstract mô tả. K=0 làm
  marginal defer nhiều hơn (commit 99,00% so 99,83%).
- **Repair cục bộ tăng commit nhưng làm LER tệ đi.** Sửa ứng viên bằng
  cách lật ≤2 cơ chế để dư về 0: marginal p=0,05 commit 94,76% → 98,40%
  nhưng LER 0,03588 → 0,03838, tệ hơn cả backend MWPM; greedy repair
  commit 90,08% → 98,84% LER 0,10028 → 0,10767. Repair ép ứng viên qua
  cổng verify bằng đường rẻ nhất, và đường rẻ nhất thường sai lớp logic
  — phần defer lẽ ra được backend tối ưu cứu.
- **Không verify tệ hơn verify rõ rệt** (greedy p=0,05 LER 0,12396 so
  0,10028) nhưng verify một mình không đủ nếu proposer lệch hệ thống.
- **Lệch hiệu chuẩn chịu được rất xa rồi mới gãy.** Marginal giả định
  p=0,002 trong khi p thật 0,05 (lệch 25 lần) cho commit/LER không đổi;
  giả định p=0,2 thì commit sụp 94,76% → 59,35% nhưng LER vẫn bằng tối
  ưu — verify + defer biến lỗi hiệu chuẩn thành thêm lời gọi backend,
  không thành lỗi logic. Greedy cùng lệch đó LER nổ 0,10028 → 0,21375.
- **Siêu cạnh là nguồn khó.** Bỏ siêu cạnh: greedy LER 0,00253; bỏ dây
  cung giữ siêu cạnh: 0,01013; chỉ cạnh: syndrome gần như xác định lớp
  logic, LER tối ưu ~3,4×10⁻⁷. Tăng hệ số siêu cạnh ×1/2 → ×4 làm LER
  tối ưu tăng 0,00075 → 0,00125 và greedy tệ dần, marginal vẫn bằng tối ưu.
- **Mở rộng vòng:** m=6/8/10 (n=12/16/20) marginal commit 99,67% /
  99,83% / 99,95% tại p=0,01, LER luôn bằng tối ưu, ứng viên K=1 trung
  bình 1,84 / 2,95 / 3,15 cơ chế — commit tăng theo khoảng cách mã trong
  khi đồ thị con gần như không phình.

## Chạy

```bash
python3 -m unittest discover -s tests   # 19 test
python3 -m benchmarks.bench             # 8 bảng, ~30 giây
```

Thư viện chuẩn thuần, không phụ thuộc ngoài.

## Giới hạn

DEM vòng 8 detector tự chế, không phải DEM mức mạch của surface/BB/colour
code; proposer marginal dùng hậu nghiệm biên chính xác nên là trần lý
tưởng của mạng đã huấn luyện, không đo chi phí huấn luyện/lấy mẫu; backend
defer tối ưu hậu nghiệm mạnh hơn BP-OSD/Relay-BP/MWPM thật nên khoảng
"CoD thắng backend" ở đây chỉ hiện qua backend trọng-số-nhỏ-nhất. Số liệu
của bài báo gốc (giảm LER tối đa 48,5%, loại 90,4–99,8% lời gọi backend
tại p=0,002 trên 20 cấu hình) là số tác giả công bố, chưa tái lập.

## English summary

Exact small-DEM simulation of syndrome-verified commit-or-defer
pre-decoding (arXiv:2612.34430, abstract only). On a hand-built ring DEM
(8 detectors, 16 mechanisms) with Fraction-exact commit/logical-error
rates: an idealised posterior-marginal proposer commits 99.99%/99.83%/
94.76% of shots at p=0.002/0.01/0.05 with logical error rate exactly
equal to the posterior optimum, while a greedy proposer passes the
zero-residual check yet errs ~14x above optimum — verification filters
syndrome inconsistency, not wrong logical class. A candidate-weight
threshold rescues the greedy proposer at a sharp cliff, local repair
raises commit rate but worsens LER, and 25x miscalibration of the assumed
error rate costs backend calls, not logical errors.
