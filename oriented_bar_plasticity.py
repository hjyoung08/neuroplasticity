# -*- coding: utf-8 -*-
"""
방향성 바 자극 기반 칼슘 가소성 학습
=====================================
입력층 : 196개 (14×14) Poisson 뉴런
출력층 : 100개 흥분성 LIF 뉴런
억제층 : 100개 억제성 LIF 뉴런

프로토콜 : 8방향 × 100샘플 = 800회 자극
목표     : 칼슘 가소성 + 측면억제 → 가중치 이중봉 분포
"""

import os
import numpy as np
from brian2 import *
import matplotlib.pyplot as plt

prefs.codegen.target = "numpy"
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 파라미터
# ============================================================
N_INPUT  = 196    # 입력층 (14×14)
N_OUTPUT = 100    # 출력층 (흥분성)
N_INHIB  = 100    # 억제층 (출력층과 동일)
GRID     = 14     # 격자 크기 (14×14=196)

CONN_DENSITY = 0.15   # 입력→출력 연결 밀도

DT        = 0.1 * ms
UPDATE_DT = 50  * ms
T_STIM    = 350 * ms  # 자극 지속 시간 / 샘플
T_GAP     = 50  * ms  # 자극 간 휴식 시간

# ── 방향성 바 자극 ───────────────────────────────────────
N_ORIENTATIONS = 8
N_SAMPLES      = 100
ORIENTATIONS   = np.linspace(0, 180, N_ORIENTATIONS, endpoint=False)  # 0°~157.5°
BAR_WIDTH      = 2.0    # 바 폭 (픽셀 단위)
NOISE_STD      = 0.25   # 샘플 간 노이즈 크기
HIGH_RATE      = 64 * Hz  # 바 픽셀 발화율
LOW_RATE       = 4  * Hz  # 배경 픽셀 발화율

# ── LIF 파라미터 ─────────────────────────────────────────
S           = 7.85e-9 * meter**2
Cm_specific = 0.75 * uF / cm**2
gL_specific = 1. / (30000 * ohm * cm**2)
CM = Cm_specific * S
GL = gL_specific * S

EL      = -75 * mV
VT      = -54 * mV
VRESET  = -65 * mV
TAU_REF = 2  * ms
E_SYN   = 0  * mV
E_INH   = -80 * mV   # 억제성 역전위 (GABA)
TAU_SYN = 5  * ms
TAU_INH = 10 * ms
I_BIAS  = 40 * pA    # ↓60→40 pA: 자발 발화 임계(≈55pA) 아래로 낮춤 (핵심 수정)

# ── 칼슘 가소성 ──────────────────────────────────────────
TAU_CA  = 20 * ms
TAU_X   = 50 * ms
CA_PRE  = 0.10
CA_POST = 0.20
THETA_D = 0.110
THETA_P = 0.25
GAMMA_D = 60.0
GAMMA_P = 200.0
ETA     = 0.0008

# ── 시냅스 전도도 ─────────────────────────────────────────
G_SCALE = 0.5 * nS   # 입력→출력 (가소성) | ↑0.3→0.5: I_BIAS 감소 보상
G_E2I   = 1.5 * nS   # 출력→억제 (고정)  | ↑0.5→1.5: 억제 뉴런 확실히 발화
G_I2E   = 2.0 * nS   # 억제→출력 (고정)  | ↑0.3→2.0: WTA 측면 억제 강화
W_INIT_MEAN = 0.5
W_INIT_STD  = 0.18
W_MIN = 0.0
W_MAX = 3.0

# ============================================================
# 방향성 바 패턴 생성
# ============================================================
def make_bar_pattern(angle_deg, size=GRID, bar_width=BAR_WIDTH,
                     noise_std=NOISE_STD, rng=None):
    """
    size×size 격자에 angle_deg 방향 바를 그린 뒤 노이즈를 더해 반환.
    반환: shape (size*size,) float 배열 (1=바, 0=배경)
    """
    angle_rad = np.radians(angle_deg)
    cx = cy = (size - 1) / 2.0
    cols, rows = np.meshgrid(np.arange(size), np.arange(size))
    # 바 중심선까지 수직 거리
    dist = np.abs((cols - cx) * np.sin(angle_rad) - (rows - cy) * np.cos(angle_rad))
    base = (dist <= bar_width / 2).astype(float)
    if noise_std > 0:
        noise = (rng if rng is not None else np.random).normal(0, noise_std, base.shape)
        base = base + noise
    return (base > 0.5).astype(float).flatten()


# ============================================================
# Omega(Ca) 가소성 함수
# ============================================================
def omega(ca):
    ca  = np.asarray(ca, dtype=float)
    out = np.zeros_like(ca)
    ltd = (ca >= THETA_D) & (ca < THETA_P)
    ltp = (ca >= THETA_P)
    out[ltd] = -GAMMA_D * (ca[ltd] - THETA_D)
    out[ltp] =  GAMMA_P * (ca[ltp] - THETA_P)
    return out


# ============================================================
# Brian2 네트워크
# ============================================================
start_scope()
defaultclock.dt = DT

# ── 입력층: 196개 Poisson (발화율은 루프에서 동적 변경) ──
input_rates = np.full(N_INPUT, float(LOW_RATE / Hz)) * Hz
pre = PoissonGroup(N_INPUT, rates=input_rates)

# ── 출력층: 100개 흥분성 LIF ──────────────────────────────
eqs_post = """
    dv/dt     = (gl*(EL_p-v) + g_syn*(Es_p-v) + g_inh*(Ei_p-v) + Ib) / Cm : volt (unless refractory)
    dg_syn/dt = -g_syn / ts_p : siemens
    dg_inh/dt = -g_inh / ti_p : siemens
    gl : siemens (constant, shared)
    Cm : farad  (constant, shared)
    Ib : amp    (constant, shared)
"""
post = NeuronGroup(
    N_OUTPUT, model=eqs_post,
    threshold="v > VT_p", reset="v = VR_p",
    refractory=TAU_REF, method="euler",
    namespace={"EL_p": EL, "VT_p": VT, "VR_p": VRESET,
               "Es_p": E_SYN, "Ei_p": E_INH,
               "ts_p": TAU_SYN, "ti_p": TAU_INH}
)
post.v = EL;  post.g_syn = 0*nS;  post.g_inh = 0*nS
post.gl = GL; post.Cm = CM;       post.Ib = I_BIAS

# ── 억제층: 100개 억제성 LIF ──────────────────────────────
eqs_inhib = """
    dv/dt     = (gl*(EL_i-v) + g_syn*(Es_i-v)) / Cm : volt (unless refractory)
    dg_syn/dt = -g_syn / ts_i : siemens
    gl : siemens (constant, shared)
    Cm : farad  (constant, shared)
"""
inhib = NeuronGroup(
    N_INHIB, model=eqs_inhib,
    threshold="v > VT_i", reset="v = VR_i",
    refractory=TAU_REF, method="euler",
    namespace={"EL_i": EL, "VT_i": VT, "VR_i": VRESET,
               "Es_i": E_SYN, "ts_i": TAU_SYN}
)
inhib.v = EL;  inhib.g_syn = 0*nS
inhib.gl = GL; inhib.Cm = CM

# ── 시냅스 1: 입력→출력  (칼슘 가소성, 밀도 15%) ──────────
syn_eqs = """
    w       : 1
    dca/dt  = -ca  / tc_s : 1 (clock-driven)
    dxtr/dt = -xtr / tx_s : 1 (clock-driven)
"""
syn = Synapses(
    pre, post,
    model=syn_eqs,
    on_pre="""
        g_syn_post += w * gs_s
        xtr        += 1.0
        ca         += cap_s
    """,
    on_post="ca += capo_s",
    method="euler",
    namespace={"tc_s": TAU_CA, "tx_s": TAU_X,
               "cap_s": CA_PRE, "capo_s": CA_POST, "gs_s": G_SCALE}
)
syn.connect(p=CONN_DENSITY)

rng_w = np.random.default_rng(42)
n_synapses = len(syn)
w_init_arr = np.clip(
    rng_w.normal(W_INIT_MEAN, W_INIT_STD, n_synapses),
    W_MIN + 0.01, W_MAX - 0.01
)
syn.w   = w_init_arr.copy()
syn.ca  = 0.0
syn.xtr = 0.0

# ── 시냅스 2: 출력→억제  (일대일, 고정) ──────────────────
syn_e2i = Synapses(post, inhib,
                   on_pre="g_syn_post += ge2i_s",
                   namespace={"ge2i_s": G_E2I})
syn_e2i.connect(j="i")

# ── 시냅스 3: 억제→출력  (측면억제, i≠j, 고정) ───────────
syn_i2e = Synapses(inhib, post,
                   on_pre="g_inh_post += gi2e_s",
                   namespace={"gi2e_s": G_I2E})
syn_i2e.connect("i != j")

# ── 가중치 업데이트 (입력→출력만) ────────────────────────
@network_operation(dt=UPDATE_DT)
def update_w():
    ca_v  = np.array(syn.ca[:])
    xtr_v = np.array(syn.xtr[:])
    w_v   = np.array(syn.w[:])
    syn.w = np.clip(w_v + ETA * omega(ca_v) * xtr_v, W_MIN, W_MAX)

net = Network(pre, post, inhib, syn, syn_e2i, syn_i2e, update_w)

# ============================================================
# 학습 루프: 8방향 × 100샘플
# ============================================================
N_TOTAL    = N_ORIENTATIONS * N_SAMPLES
SNAP_EVERY = 200   # N 샘플마다 가중치 스냅샷

_bg_rates = np.full(N_INPUT, float(LOW_RATE / Hz)) * Hz  # 배경 발화율 배열

print("=" * 70)
print(f"  [ 방향성 바 자극 학습 ]")
print(f"  입력: {N_INPUT}개  출력: {N_OUTPUT}개  억제: {N_INHIB}개")
print(f"  연결밀도 {CONN_DENSITY*100:.0f}%  실제 시냅스: {n_synapses:,}개")
print(f"  방향: {ORIENTATIONS}°")
print(f"  샘플/방향: {N_SAMPLES}개  총: {N_TOTAL}회")
print(f"  자극시간: {float(T_STIM/ms):.0f}ms  휴식: {float(T_GAP/ms):.0f}ms")
print("=" * 70)

w_snapshots = [("초기 (0샘플)", w_init_arr.copy())]
rng_stim = np.random.default_rng(0)

for i_orient, angle in enumerate(ORIENTATIONS):
    for i_sample in range(N_SAMPLES):
        total_sample = i_orient * N_SAMPLES + i_sample

        # ── 자극 패턴 → Poisson 발화율 설정 ──
        pattern = make_bar_pattern(angle, rng=rng_stim)
        stim_rates = np.where(
            pattern,
            float(HIGH_RATE / Hz), float(LOW_RATE / Hz)
        ) * Hz
        pre.rates = stim_rates

        # ── 자극 실행 ──
        net.run(T_STIM)

        # ── 자극 후 초기화 (Ca, 트레이스, 전도도, 막전위) ──
        syn.ca[:]       = 0.0
        syn.xtr[:]      = 0.0
        post.v[:]       = EL
        post.g_syn[:]   = 0 * nS
        post.g_inh[:]   = 0 * nS
        inhib.v[:]      = EL
        inhib.g_syn[:]  = 0 * nS

        # ── 휴식 구간 (배경 발화율) ──
        pre.rates = _bg_rates
        net.run(T_GAP)

        # ── 진행 출력 & 스냅샷 ──
        if (total_sample + 1) % SNAP_EVERY == 0:
            w_snap   = np.clip(np.array(syn.w[:]), W_MIN, W_MAX)
            pct_low  = (w_snap < 0.3).mean() * 100
            pct_high = (w_snap > W_MAX - 0.3).mean() * 100
            w_snapshots.append((f"{total_sample+1}샘플", w_snap.copy()))
            print(f"  [{total_sample+1:4d}/{N_TOTAL}]  "
                  f"각도={angle:6.1f}°  "
                  f"W_avg={w_snap.mean():.3f}  "
                  f"저(<0.3)={pct_low:.1f}%  "
                  f"고(>2.7)={pct_high:.1f}%")

# 최종
w_final = np.clip(np.array(syn.w[:]), W_MIN, W_MAX)
w_snapshots.append((f"{N_TOTAL}샘플 (최종)", w_final.copy()))

pct_low  = (w_final < 0.3).mean() * 100
pct_high = (w_final > W_MAX - 0.3).mean() * 100
bimodal_ok = (pct_low + pct_high) > 40

print("\n" + "=" * 70)
print("  [ 최종 가중치 분포 ]")
print("=" * 70)
print(f"  총 시냅스     : {n_synapses:,}개")
print(f"  평균 가중치   : {w_final.mean():.4f}")
print(f"  표준편차      : {w_final.std():.4f}")
print(f"  저가중치(<0.3): {pct_low:.1f}%")
print(f"  고가중치(>2.7): {pct_high:.1f}%")
print(f"  이중봉 판정   : {'[OK] 이중봉 분포 확인' if bimodal_ok else '[--] 분포 미형성 (파라미터 조정 필요)'}")
print("=" * 70)

# ============================================================
# 시각화
# ============================================================
syn_i_arr = np.array(syn.i[:])
syn_j_arr = np.array(syn.j[:])
snap_labels = [s[0] for s in w_snapshots]
pct_lows    = [(w < 0.3).mean() * 100        for _, w in w_snapshots]
pct_highs   = [(w > W_MAX - 0.3).mean() * 100 for _, w in w_snapshots]

# ── Fig 1: 학습 분석 (2×2) ────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("방향성 바 자극 칼슘 가소성 학습 결과", fontsize=14)

# (1,1) 가중치 분포 변화
ax = axes[0, 0]
cmap = plt.cm.viridis(np.linspace(0, 1, len(w_snapshots)))
for idx, (label, w_s) in enumerate(w_snapshots):
    ax.hist(w_s, bins=40, range=(W_MIN, W_MAX),
            alpha=0.5, color=cmap[idx], label=label, density=True)
ax.axvline(0.3,         color='r', linestyle=':', linewidth=1)
ax.axvline(W_MAX - 0.3, color='g', linestyle=':', linewidth=1)
ax.set_xlabel("가중치");  ax.set_ylabel("밀도")
ax.set_title("가중치 분포 변화 (스냅샷별)")
ax.legend(fontsize=7)

# (1,2) 최종 히스토그램 (이중봉 확인)
ax = axes[0, 1]
ax.hist(w_final, bins=60, range=(W_MIN, W_MAX),
        color='steelblue', edgecolor='k', linewidth=0.3, alpha=0.85)
ax.axvline(0.3,         color='r', linestyle='--', linewidth=1.5,
           label=f'저가중치 경계 0.3  ({pct_low:.1f}%)')
ax.axvline(W_MAX - 0.3, color='g', linestyle='--', linewidth=1.5,
           label=f'고가중치 경계 {W_MAX-0.3}  ({pct_high:.1f}%)')
ax.set_xlabel("가중치");  ax.set_ylabel("시냅스 수")
ax.set_title(f"최종 가중치 분포  {'→ 이중봉 O' if bimodal_ok else '→ 이중봉 X'}")
ax.legend(fontsize=9)

# (2,1) 이중봉 형성 과정
ax = axes[1, 0]
x = range(len(w_snapshots))
ax.plot(x, pct_lows,  'r-o', ms=4, label='저가중치 비율 (<0.3)')
ax.plot(x, pct_highs, 'g-o', ms=4, label='고가중치 비율 (>2.7)')
combined = [a + b for a, b in zip(pct_lows, pct_highs)]
ax.plot(x, combined,  'b--o', ms=4, label='합계')
ax.axhline(40, color='k', linestyle=':', linewidth=1, label='이중봉 기준 (40%)')
ax.set_xticks(range(len(w_snapshots)))
ax.set_xticklabels(snap_labels, rotation=30, fontsize=7, ha='right')
ax.set_ylabel("비율 (%)")
ax.set_ylim(0, 100)
ax.set_title("이중봉 분포 형성 과정")
ax.legend(fontsize=8)

# (2,2) 8방향 바 패턴 예시 (노이즈 없음)
ax = axes[1, 1]
gap = 1
canvas = np.zeros((GRID, GRID * N_ORIENTATIONS + gap * (N_ORIENTATIONS - 1)))
for k, ang in enumerate(ORIENTATIONS):
    pat = make_bar_pattern(ang, noise_std=0).reshape(GRID, GRID)
    start = k * (GRID + gap)
    canvas[:, start:start + GRID] = pat
ax.imshow(canvas, cmap='gray', interpolation='nearest')
ax.set_title("8방향 바 자극 패턴 (노이즈 없음)")
tick_centers = [k * (GRID + gap) + GRID // 2 for k in range(N_ORIENTATIONS)]
ax.set_xticks(tick_centers)
ax.set_xticklabels([f"{a:.0f}°" for a in ORIENTATIONS], fontsize=8)
ax.set_yticks([])

fig.tight_layout()
fig.savefig("oriented_bar_weights.png", dpi=150, bbox_inches='tight')
print("\n  가중치 분석 저장: oriented_bar_weights.png")

# ── Fig 2: 출력 뉴런 수용야 (20개) ───────────────────────
N_RF   = 20
N_COLS = 5
fig2, axes2 = plt.subplots(N_RF // N_COLS, N_COLS, figsize=(12, 8))
fig2.suptitle(f"출력 뉴런 수용야 (연결 가중치, 출력 0~{N_RF-1}번)", fontsize=12)

for j in range(N_RF):
    ax = axes2[j // N_COLS, j % N_COLS]
    mask = syn_j_arr == j
    rf = np.zeros(N_INPUT)
    rf[syn_i_arr[mask]] = w_final[mask]
    im = ax.imshow(rf.reshape(GRID, GRID),
                   vmin=W_MIN, vmax=W_MAX, cmap='hot', interpolation='nearest')
    n_conn = mask.sum()
    ax.set_title(f"출력 {j}  ({n_conn}개)", fontsize=7)
    ax.axis('off')

fig2.colorbar(im, ax=axes2.ravel().tolist(), fraction=0.015, pad=0.04,
              label="가중치")
fig2.tight_layout()
fig2.savefig("oriented_bar_receptive_fields.png", dpi=150, bbox_inches='tight')
print("  수용야 저장: oriented_bar_receptive_fields.png\n")

plt.close('all')

print("=" * 70)
ans = input("  이미지를 여시겠습니까?  [1] 가중치분포  [2] 수용야  [3] 둘 다  [Enter] 건너뜀 : ").strip()
if ans in ('1', '3'):
    os.startfile(os.path.abspath("oriented_bar_weights.png"))
if ans in ('2', '3'):
    os.startfile(os.path.abspath("oriented_bar_receptive_fields.png"))
print("완료.\n")
