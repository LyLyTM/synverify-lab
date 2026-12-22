"""Benchmark 8 bảng cho synverify-lab. Chạy: python3 -m benchmarks.bench"""
import time
from fractions import Fraction

from synverify.core import avg_local_size, census, evaluate, ring_dem


def row(label, st):
    print(f"{label:34s} commit={float(st['commit']):.5f} "
          f"LER={float(st['ler']):.6f} opt={float(st['ler_opt']):.6f} "
          f"mw={float(st['ler_mw']):.6f} commit_err={float(st['commit_err']):.6f}")


def main():
    dem = ring_dem()

    print("== 1. Census các biến thể DEM ==")
    for label, d in [("base (cạnh+dây+siêu)", dem),
                     ("không siêu cạnh", ring_dem(hypers=False)),
                     ("không dây cung", ring_dem(chords=False)),
                     ("chỉ cạnh", ring_dem(chords=False, hypers=False))]:
        print(label, census(d))

    print("\n== 2. Quét p: ba proposer (K=1, verify, backend tối ưu) ==")
    for p in [Fraction(1, 500), Fraction(1, 100), Fraction(1, 50),
              Fraction(1, 20), Fraction(1, 10)]:
        print(f"-- p={float(p)}")
        for prop in ("greedy", "exact_local", "marginal"):
            row(prop, evaluate(dem, p, proposer=prop, k=1))

    print("\n== 3. Quét K (p=0,01) ==")
    p = Fraction(1, 100)
    for prop in ("greedy", "exact_local", "marginal"):
        for k in (0, 1, 2, None):
            row(f"{prop} K={k}", evaluate(dem, p, proposer=prop, k=k))
    for k in (0, 1, 2, None):
        print(f"avg |ứng viên K-hop| K={k}: "
              f"{float(avg_local_size(dem, p, k)):.3f} / {dem.n}")

    print("\n== 4. Ngưỡng trọng số tau cho greedy (vách tin cậy) ==")
    for p in (Fraction(1, 500), Fraction(1, 100), Fraction(1, 20)):
        print(f"-- p={float(p)}")
        for tau in (0, 4, 6, 8, 10, 12, 100):
            row(f"greedy tau={tau}", evaluate(dem, p, tau=tau))

    print("\n== 5. Verify / không verify / repair (p=0,05) ==")
    p = Fraction(1, 20)
    row("greedy verify", evaluate(dem, p))
    row("greedy không verify", evaluate(dem, p, verify=False))
    row("greedy repair", evaluate(dem, p, repair=True))
    row("marginal verify", evaluate(dem, p, proposer="marginal"))
    row("marginal repair", evaluate(dem, p, proposer="marginal", repair=True))
    row("marginal theta=0,3 repair",
        evaluate(dem, p, proposer="marginal", theta=0.3, repair=True))

    print("\n== 6. Theta và lệch hiệu chuẩn p giả định (p thật=0,05) ==")
    for theta in (0.1, 0.3, 0.5, 0.7, 0.9):
        row(f"marginal theta={theta}",
            evaluate(dem, p, proposer="marginal", theta=theta))
    for ap in (Fraction(1, 500), Fraction(1, 100), Fraction(1, 20),
               Fraction(1, 5)):
        row(f"marginal p_giả={float(ap)}",
            evaluate(dem, p, proposer="marginal", assumed_p=ap))
        row(f"greedy p_giả={float(ap)}", evaluate(dem, p, assumed_p=ap))

    print("\n== 7. Hệ số siêu cạnh / biến thể DEM (p=0,01) ==")
    p = Fraction(1, 100)
    for label, d in [("siêu x1/2", ring_dem(hyper_factor=Fraction(1, 2))),
                     ("siêu x2 (base)", dem),
                     ("siêu x4", ring_dem(hyper_factor=Fraction(4))),
                     ("không siêu", ring_dem(hypers=False)),
                     ("không dây", ring_dem(chords=False)),
                     ("chỉ cạnh", ring_dem(chords=False, hypers=False))]:
        print(f"-- {label}")
        for prop in ("greedy", "marginal"):
            row(prop, evaluate(d, p, proposer=prop))

    print("\n== 8. Mở rộng vòng m=6/8/10 (p=0,01, K=1) ==")
    for m in (6, 8, 10):
        d = ring_dem(m=m)
        for prop in ("greedy", "marginal"):
            t0 = time.time()
            st = evaluate(d, p, proposer=prop, k=1)
            row(f"m={m} n={d.n} {prop} ({time.time()-t0:.2f}s)", st)
        print(f"   avg |ứng viên K=1| = "
              f"{float(avg_local_size(d, p, 1)):.3f} / {d.n}")


if __name__ == "__main__":
    main()
