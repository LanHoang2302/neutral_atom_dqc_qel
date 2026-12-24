# Neutral Atom — DQC · aGPSR · QEL

Project Python tái triển khai độc lập dựa trên bài báo **Experimental differentiation and extremization with analog quantum circuits** (Philip et al., Pasqal, arXiv:2510.20713v1, 2025).

**Đây là mã mô phỏng tự viết, không phải code hoặc dữ liệu thực nghiệm chính thức của Pasqal.** Chạy trực tiếp bằng NumPy/SciPy, không cần máy lượng tử, tài khoản cloud, Pulser hoặc Qadence. Kết quả mặc định là kỳ vọng lý tưởng, không có shot noise, xung trơn EOM, multiplex hay hiệu chuẩn thiết bị. Các nguồn tham khảo ở cuối README.

## 1. Cài đặt và chạy

Giải nén ZIP rồi mở Terminal (macOS/Linux) trong thư mục dự án:

```bash
cd neutral_atom_dqc_qel
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

Windows PowerShell:

```powershell
cd neutral_atom_dqc_qel
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run.py
```

Python 3.10 trở lên. Đã chạy kiểm thử với Python 3.12 và phiên bản thư viện trong `requirements-tested.txt` (không bắt buộc cài đúng phiên bản đó). Các biểu đồ và số liệu có sẵn trong `results/`, vì vậy có thể xem ngay cả khi chưa cài Python.

Một số lệnh:

```bash
python run.py --mode paper
python run.py --mode extended
python run.py --output my_results
python -m unittest discover -s tests -v
```

Mỗi lần chạy ghi đè các file kết quả cùng tên trong thư mục output. Để tránh ghi đè kết quả có sẵn, dùng `--output my_results`.

## 2. Bài toán từ paper

Cho phương trình vi phân:

```text
df/dx = 63.1 - 857.7 z + 4503.2 z² - 11823.4 z³
        + 16477.2 z⁴ - 11615.9 z⁵ + 3253.3 z⁶
z = x/8; x ∈ (2,8); f(6.516)=0
```

- DQC: dùng mô hình lượng tử để xấp xỉ nghiệm f(x).
- aGPSR: tính đạo hàm theo **x**, dùng 4 kỳ vọng dịch tại x ± 0.90, x ± 2.47.
- QEL: cố định tham số đã học và tìm x tối tiểu hóa f(x).
- Không dùng nghiệm giải tích để huấn luyện; chỉ dùng để đánh giá.

8 điểm collocation DQC: 2.614, 3.328, 4.042, 4.757, 5.471, 6.185, 6.900, 7.614.

5 điểm bổ sung QEL: 4.519, 4.995, 5.233, 5.709, 5.947.

## 3. Luồng thuật toán

```text
x → Feature map bằng xung toàn cục (duration = x/Omega)
  → Inter-pulse delay
  → Ansatz bằng xung toàn cục (phase = theta)
  → Magnetization m(x) = <Z1 + Z2>
  → 4 shifted expectations → aGPSR → df_theta/dx
  → DQC: tối ưu loss đạo hàm + điều kiện biên
  → Cố định tham số
  → QEL: dùng 13 mẫu đạo hàm, nội suy zero-crossing,
    so sánh f(x) tại các ứng viên và hai đầu miền
```

Mô hình Hamiltonian (hbar=1):

```text
H = Omega/2 * [cos(phi)(X1+X2) - sin(phi)(Y1+Y2)]
    - delta/2 * (Z1+Z2) + (C6/r^6)*N1*N2
N = (I+Z)/2
G_FM = 2*H(phi=0, delta=0)/Omega
U_FM(x) = exp(-i*x*G_FM/2)
```

Omega=9 rad/us, r=8.7 um, C6=2*pi*138000 rad/us*um^6. V=C6/r^6≈1.99960 rad/us. Z nhận -1 tại ground và +1 tại Rydberg; thứ tự basis là gg, gr, rg, rr. Code mô phỏng toàn bộ vector trạng thái 4 chiều, không xấp xỉ tương tác thành các cổng số.

### aGPSR (phần cốt lõi)

Lấy 2 pseudo-gap gamma=[2,4] (lựa chọn của bản triển khai do paper thực nghiệm không công bố chúng; tương ứng các cụm gap quan trọng gần 1.9–2.1 và 4.03).
Với delta=[0.90,2.47], xây dựng M_ij=4*sin(delta_i*gamma_j/2), giải M^T w=gamma. Khi đó:

```text
F_i(x) = f(x + delta_i) - f(x - delta_i)
df/dx ≈ w^T F = 0.81027717*F_1 - 0.21649734*F_2
```

aGPSR **không phải finite difference**: trọng số dựa trên các gap phổ, không chia cho một độ dịch nhỏ. K=2 cần 2K=4 giá trị kỳ vọng. Đạo hàm exact của emulator được tính riêng để kiểm tra sai số, không được dùng cho loss training hay tìm cực tiểu QEL.

Vì x/Omega là thời lượng xung và độ dịch lớn nhất 2.47, chúng tôi chỉ đánh giá aGPSR trên x>=2.47. Toàn bộ 13 collocation points đáp ứng điều kiện này. Biểu đồ nghiệm f(x) vẫn bao phủ cả [2,8].

## 4. Hai chế độ — cần phân biệt khi báo cáo

### A. Paper-like baseline (--mode paper)

- Giữ số nguyên tử, r, Omega, ODE, các điểm x, 9 giá trị theta và 2 shifts theo bài báo.
- Dùng trực tiếp tổng magnetization.
- Duration ansatz 200 ns; inter-pulse delay 160 ns và detuning -10.5 rad/us được đọc gần đúng từ Figure 1c. Bỏ qua các hiệu ứng EOM và offset thực nghiệm.
- Chọn theta theo score sqrt(mean residual^2) + |f(6.516)|. Công thức chuẩn hóa/score là lựa chọn minh bạch của bản mô phỏng.
- QEL sử dụng nội suy tuyến tính nghiệm df/dx=0 trên 13 điểm, rồi đánh giá thêm các ứng viên và giới hạn miền; không cố định x=4.995 theo kết quả bài báo.
- Kết quả KHÔNG khớp tốt với Figure 3 do mô hình đơn giản hóa và thiếu cấu hình/hiệu chuẩn đầy đủ. Đây không phải reproduction chính xác.

### B. Extended (--mode extended)

Đây là mở rộng của bản tái triển khai, **không phải thuật toán/thực nghiệm nguyên gốc của tác giả**:
- Tối ưu đồng thời phase theta và thời gian xung ansatz (50–450 ns) bằng differential evolution.
- Dùng f_theta(x)=a*m_theta(x)+b thay vì chỉ dùng magnetization thô.
- Giải a bằng least squares cho residual đạo hàm trên 8 collocation points, đặt b=-a*m_theta(6.516) để thỏa mãn điều kiện biên chính xác.
- Vẫn dùng aGPSR (K=2) để tính đạo hàm.
- QEL dùng chung pipeline 13 điểm, chỉ tối ưu x sau DQC.
- Không nên so sánh công bằng hiệu năng/chi phí với thiết bị thực nghiệm: đây là tối ưu trên emulator lý tưởng với nhiều lần gọi hơn (số lần đánh giá hàm mục tiêu có trong summary.json).

## 5. Kết quả chạy thực tế

| Chỉ số | Paper-like (simulation) | Extended (simulation) |
|---|---:|---:|
| Theta (rad) | 5.580000 | 2.498515 |
| Differential RMSE (8 điểm) | 0.404186 | 0.061923 |
| Boundary absolute error | 0.712851 | 0 |
| Solution RMSE (601 điểm) | 0.421925 | 0.034921 |
| aGPSR derivative RMSE vs exact emulator | 0.013750 | 0.010589 |
| QEL x tối ưu | 3.281134 | 5.200475 |
| x tối ưu giải tích | 5.139680 | 5.139680 |
| Sai số tuyệt đối x | 1.858546 | 0.060796 |

Paper báo cáo x thực nghiệm=4.995, theta=2.79; giá trị này chỉ dùng để đối chiếu, không được đưa vào huấn luyện. Chế độ extended ra giá trị khác vì không phải phép lặp lại dữ liệu thực nghiệm. Seed mặc định=12; nghiệm optimizer có thể khác đôi chút giữa các phiên bản thư viện.

## 6. Cấu trúc dự án

- `problem.py`: ODE, boundary, collocation, nghiệm giải tích/benchmark.
- `model.py`: Neutral Atom Hamiltonian, feature map, ansatz, magnetization.
- `agpsr.py`: cách chọn pseudo-gap, tính trọng số, 4 shifted expectations.
- `experiment.py`: DQC training và QEL.
- `run.py`: chạy pipeline, ghi CSV/JSON, xuất hình.
- `tests/test_pipeline.py`: 4 unit tests, gồm kiểm tra chuẩn hóa state, aGPSR, nghiệm giải tích, pipeline.
- `results/extended.png`: biểu đồ nghiệm và đạo hàm của extended.
- `results/paper_like.png` và `paper_like_losses.png`: benchmark grid với 9 pha.
- `results/summary.json`: tham số, phổ gap, trọng số aGPSR, chỉ số hai chế độ.
- `results/*_solution.csv`, `*_derivatives.csv`, `*_qel_samples.csv`: dữ liệu để vẽ lại.
- `results/test_log.txt`: kết quả kiểm thử.

## 7. Nguồn

1. E. Philip et al., Experimental differentiation and extremization with analog quantum circuits: https://arxiv.org/abs/2510.20713 (Sec. 2–3 & Appendix A–B).
2. V. Abramavicius et al., Evaluation of derivatives using approximate generalized parameter shift rule: https://arxiv.org/abs/2505.18090 (Sec. 2).
3. Pasqal Qadence, hướng dẫn aGPSR/DQC: https://github.com/pasqal-io/qadence
4. Pasqal Pulser, SDK neutral-atom (tham khảo nếu muốn chuyển code sang backend hardware): https://github.com/pasqal-io/Pulser

Mã nguồn này được viết độc lập từ công thức được công bố, không sao chép code từ các repository. Đối với sử dụng thực tế/thương mại, kiểm tra quyền sở hữu trí tuệ liên quan đến DQC, QEL và aGPSR.
