import os
import time
import math
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from numba import njit, prange

# Фиксированная точка для 100% бит-в-бит совпадения с MMBasic на PicoCalc (RP2350 / OPTION COMPILE)
SCALE = 128

# Точные константы турнира SNG из poker_62MU5L.bas
START_STACK = 1000
TOTAL_CHIPS = 2000
HANDS_PER_LVL = 6
BLIND_LEVELS = (
    (10, 20),    # L1 (раздачи 1..6):   50.0 ББ при равных стеках
    (15, 30),    # L2 (раздачи 7..12):  33.3 ББ
    (25, 50),    # L3 (раздачи 13..18): 20.0 ББ
    (40, 80),    # L4 (раздачи 19..24): 12.5 ББ
    (60, 120),   # L5 (раздачи 25..30):  8.3 ББ
    (100, 200),  # L6 (раздачи 31..36):  5.0 ББ
    (150, 300),  # L7 (раздачи 37+):     3.3 ББ
)

# ==============================================================================
# ЧАСТЬ 1/20: БАЗОВЫЕ КВАНТОВАННЫЕ БЛОКИ (QAT) И УТИЛИТЫ
# ==============================================================================

def print_progress(stage, current, total, start_time, extra=""):
    pct = (current / max(1, total)) * 100.0
    bar_len = 24
    filled = int(round(bar_len * current / max(1, total)))
    bar = "█" * filled + "░" * (bar_len - filled)
    elapsed = time.time() - start_time
    eta = (elapsed / max(1, current)) * (total - current) if current > 0 else 0.0
    msg = f"\r  [{stage:<14}] |{bar}| {pct:5.1f}% ({current}/{total}) | {elapsed:4.1f}s (ETA {eta:4.1f}s) {extra}"
    print(msg, end="" if current < total else "\n", flush=True)


def ste_clamp(x, min_v, max_v):
    return (torch.clamp(x, min_v, max_v) - x).detach() + x


def leaky_unit_clamp(x, slope=0.05):
    """Forward строго [0, 1] как на PicoCalc, backward пропускает градиент 0.05 за границами."""
    y_hard = torch.clamp(x, 0.0, 1.0)
    y_soft = torch.where(x < 0.0, x * slope, torch.where(x > 1.0, 1.0 + (x - 1.0) * slope, x))
    return (y_hard - y_soft).detach() + y_soft


class QATLinear(nn.Module):
    """Линейный слой с ограничением диапазона под int8 PicoCalc (W*128 in [-127..127])."""
    def __init__(self, in_features, out_features, w_std=0.18, b_init=0.0):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)
        nn.init.normal_(self.fc.weight, mean=0.0, std=w_std)
        nn.init.constant_(self.fc.bias, b_init)

    def forward(self, x, is_output=False):
        w_q = ste_clamp(self.fc.weight, -127.0 / SCALE, 127.0 / SCALE)
        b_q = ste_clamp(self.fc.bias, -12.0, 12.0)
        z = F.linear(x, w_q, b_q)
        if is_output:
            return z
        return leaky_unit_clamp(z)
# ==============================================================================
# ЧАСТЬ 2/20: LIQUID CfC, PIECEWISE-KAN И FiLM МОДУЛЯЦИЯ
# ==============================================================================

class LiquidCfCCell_QAT(nn.Module):
    """Рекуррентная жидкая ячейка (Liquid CfC) с динамической постоянной времени tau."""
    def __init__(self, in_size, hid_size):
        super().__init__()
        self.hid_size = hid_size
        self.fc_in = QATLinear(in_size, hid_size, w_std=0.20, b_init=0.0)
        self.fc_rec = QATLinear(hid_size, hid_size, w_std=0.15, b_init=0.0)
        self.fc_tau = QATLinear(in_size, hid_size, w_std=0.18, b_init=0.0)

    def forward(self, x_t, h_prev):
        w_in = ste_clamp(self.fc_in.fc.weight, -127.0 / SCALE, 127.0 / SCALE)
        w_rec = ste_clamp(self.fc_rec.fc.weight, -127.0 / SCALE, 127.0 / SCALE)
        b_tot = self.fc_in.fc.bias + self.fc_rec.fc.bias

        z_g = F.linear(x_t, w_in) + F.linear(h_prev, w_rec) + b_tot
        cand = leaky_unit_clamp(z_g)

        w_tau = ste_clamp(self.fc_tau.fc.weight, -127.0 / SCALE, 127.0 / SCALE)
        z_t = F.linear(x_t, w_tau, self.fc_tau.fc.bias)
        tau = ste_clamp(z_t + 0.5, 16.0 / SCALE, 1.0)

        h_new = h_prev * (1.0 - tau) + cand * tau
        return h_new


class LiquidNet_QAT(nn.Module):
    def __init__(self, in_size, hid_size, out_size):
        super().__init__()
        self.hid_size = hid_size
        self.cell = LiquidCfCCell_QAT(in_size, hid_size)
        self.fc_out = QATLinear(hid_size, out_size, w_std=0.22, b_init=0.10)

    def forward(self, x_seq):
        B, T, _ = x_seq.shape
        h = torch.zeros(B, self.hid_size, device=x_seq.device, dtype=x_seq.dtype)
        outs = []
        for t in range(T):
            h = self.cell(x_seq[:, t, :], h)
            y = self.fc_out(h, is_output=False)
            outs.append(y.unsqueeze(1))
        return torch.cat(outs, dim=1)


ProfilerLiquid_QAT = LiquidNet_QAT
MemoryLiquid_QAT = LiquidNet_QAT
BrainLiquid_QAT = LiquidNet_QAT


class PiecewiseKAN_QAT(nn.Module):
    """Кусочно-линейный Input-KAN (9 узлов на вход) с быстрой интерполяцией."""
    def __init__(self, num_features, num_bins=8):
        super().__init__()
        self.num_features = num_features
        self.num_bins = num_bins
        init_knots = torch.linspace(0.05, 0.95, num_bins + 1).unsqueeze(0).repeat(num_features, 1)
        self.knots = nn.Parameter(init_knots)

    def forward(self, x):
        knots_q = ste_clamp(self.knots, 0.0, 1.0)
        x_clamped = torch.clamp(x, 0.0, 1.0)
        scaled = x_clamped * self.num_bins
        idx0 = torch.clamp(torch.floor(scaled).long(), 0, self.num_bins - 1)
        idx1 = idx0 + 1
        frac = scaled - idx0.float()

        k_exp = knots_q.unsqueeze(0).expand(x.shape[0], -1, -1)
        v0 = torch.gather(k_exp, 2, idx0.unsqueeze(-1)).squeeze(-1)
        v1 = torch.gather(k_exp, 2, idx1.unsqueeze(-1)).squeeze(-1)
        return v0 + (v1 - v0) * frac

    def smoothness_loss(self):
        d1 = self.knots[:, 1:] - self.knots[:, :-1]
        d2 = d1[:, 1:] - d1[:, :-1]
        return (d2 ** 2).mean()


def eval_kan_pico_int(x_int, knots_i):
    """Точный целочисленный аналог PiecewiseKAN_QAT для MMBasic (EvalKAN / EvalPfKAN)."""
    out = np.zeros(len(x_int), dtype=np.int64)
    for i in range(len(x_int)):
        v = int(np.clip(x_int[i], 0, SCALE))
        if v >= SCALE:
            out[i] = knots_i[i, 8]
        else:
            b = v >> 4
            rem = v & 15
            k0 = int(knots_i[i, b])
            k1 = int(knots_i[i, b + 1])
            out[i] = k0 + ((k1 - k0) * rem) // 16
    return out


class FiLMBlock_QAT(nn.Module):
    """Feature-wise Linear Modulation (модуляция тактики психологическим контекстом)."""
    def __init__(self, ctx_features, target_features):
        super().__init__()
        self.fc_gamma = QATLinear(ctx_features, target_features, w_std=0.12, b_init=0.65)

    def forward(self, h, x_ctx):
        w_q = ste_clamp(self.fc_gamma.fc.weight, -127.0 / SCALE, 127.0 / SCALE)
        zg = F.linear(x_ctx, w_q, self.fc_gamma.fc.bias)
        gamma = ste_clamp(zg, 0.0, 2.0)
        return leaky_unit_clamp(h * gamma)
# ==============================================================================
# ЧАСТЬ 3/20: 7-КАРТОЧНЫЙ ОЦЕНЩИК И КОМБИНАТОРИКА БОРДА (NUMBA + MMBASIC LUT)
# ==============================================================================

STRAIGHT_LUT = np.zeros(8192, dtype=np.int32)
for _msk in range(8192):
    _hi = 0
    if (_msk & 0b1000000001111) == 0b1000000001111:
        _hi = 5
    for _r in range(6, 15):
        if ((_msk >> (_r - 6)) & 31) == 31:
            _hi = _r
    STRAIGHT_LUT[_msk] = _hi

# Точная таблица 13x13 из MMBasic (PreflopData) для 100% совпадения pfScore52
PF_TABLE_MMBASIC = np.array([
    99, 92, 86, 80, 76, 66, 62, 58, 56, 52, 48, 45, 42,
    88, 96, 82, 75, 70, 60, 54, 50, 46, 42, 38, 35, 32,
    80, 76, 92, 72, 68, 58, 50, 44, 40, 36, 32, 29, 26,
    74, 68, 65, 88, 66, 58, 50, 42, 36, 32, 28, 25, 22,
    68, 62, 58, 56, 84, 58, 52, 45, 38, 30, 26, 23, 20,
    58, 50, 46, 46, 48, 78, 50, 44, 38, 30, 24, 20, 17,
    52, 42, 38, 36, 40, 38, 72, 46, 40, 34, 26, 20, 16,
    48, 38, 32, 30, 32, 32, 34, 66, 42, 36, 28, 22, 16,
    44, 34, 28, 24, 26, 24, 28, 30, 60, 38, 32, 24, 18,
    40, 30, 24, 20, 18, 18, 22, 24, 26, 55, 34, 26, 20,
    36, 26, 20, 16, 14, 12, 14, 16, 20, 22, 50, 28, 22,
    32, 22, 16, 14, 12, 10, 10, 12, 14, 16, 18, 46, 24,
    28, 18, 14, 12, 10,  8,  8,  8, 10, 12, 14, 16, 42
], dtype=np.int32).reshape((13, 13))

PF_SCORE_52 = np.zeros((52, 52), dtype=np.int32)
for _ti in range(52):
    for _tj in range(52):
        _idx1 = 12 - (_ti % 13)
        _idx2 = 12 - (_tj % 13)
        if _idx1 == _idx2:
            PF_SCORE_52[_ti, _tj] = PF_TABLE_MMBASIC[_idx1, _idx2]
        elif (_ti // 13) == (_tj // 13):
            PF_SCORE_52[_ti, _tj] = PF_TABLE_MMBASIC[min(_idx1, _idx2), max(_idx1, _idx2)]
        else:
            PF_SCORE_52[_ti, _tj] = PF_TABLE_MMBASIC[max(_idx1, _idx2), min(_idx1, _idx2)]


@njit(inline='always')
def eval_fast7_numba(c0, c1, b0, b1, b2, b3, b4):
    """Сверхбыстрый 7-карточный оценщик комбинаций (100% идентичен EvalFast7 в MMBasic)."""
    cards = (
        np.int32(c0), np.int32(c1),
        np.int32(b0), np.int32(b1), np.int32(b2), np.int32(b3), np.int32(b4)
    )
    r_cnt = np.zeros(15, dtype=np.int32)
    s_cnt = np.zeros(4, dtype=np.int32)
    s_msk = np.zeros(4, dtype=np.int32)
    r_msk = 0

    for i in range(7):
        c = cards[i]
        r = (c % 13) + 2
        s = c // 13
        rb = 1 << (c % 13)
        r_cnt[r] += 1
        s_cnt[s] += 1
        s_msk[s] |= rb
        r_msk |= rb

    fl_msk = 0
    for s in range(4):
        if s_cnt[s] >= 5:
            fl_msk = s_msk[s]
            break

    if fl_msk > 0:
        st_hi = STRAIGHT_LUT[fl_msk]
        if st_hi > 0:
            return 8000000 + st_hi * 1000
        k1 = k2 = k3 = k4 = k5 = 0
        for r in range(14, 1, -1):
            if (fl_msk & (1 << (r - 2))) != 0:
                if k1 == 0: k1 = r
                elif k2 == 0: k2 = r
                elif k3 == 0: k3 = r
                elif k4 == 0: k4 = r
                else: k5 = r; break
        return 5000000 + k1 * 50000 + k2 * 3000 + k3 * 200 + k4 * 14 + k5

    q_r = t1 = t2 = p1 = p2 = 0
    for r in range(14, 1, -1):
        cnt = r_cnt[r]
        if cnt == 4:
            q_r = r
        elif cnt == 3:
            if t1 == 0: t1 = r
            elif t2 == 0: t2 = r
        elif cnt == 2:
            if p1 == 0: p1 = r
            elif p2 == 0: p2 = r

    if q_r > 0:
        for r in range(14, 1, -1):
            if r != q_r and r_cnt[r] > 0:
                return 7000000 + q_r * 1000 + r

    if t1 > 0 and (t2 > 0 or p1 > 0):
        return 6000000 + t1 * 1000 + max(t2, p1)

    st_hi = STRAIGHT_LUT[r_msk]
    if st_hi > 0:
        return 4000000 + st_hi * 1000

    if t1 > 0:
        k1 = k2 = 0
        for r in range(14, 1, -1):
            if r != t1 and r_cnt[r] > 0:
                if k1 == 0: k1 = r
                else: k2 = r; break
        return 3000000 + t1 * 1000 + k1 * 20 + k2

    if p1 > 0 and p2 > 0:
        for r in range(14, 1, -1):
            if r != p1 and r != p2 and r_cnt[r] > 0:
                return 2000000 + p1 * 2000 + p2 * 100 + r

    if p1 > 0:
        k1 = k2 = k3 = 0
        for r in range(14, 1, -1):
            if r != p1 and r_cnt[r] > 0:
                if k1 == 0: k1 = r
                elif k2 == 0: k2 = r
                else: k3 = r; break
        return 1000000 + p1 * 5000 + k1 * 200 + k2 * 15 + k3

    k1 = k2 = k3 = k4 = k5 = 0
    for r in range(14, 1, -1):
        if r_cnt[r] > 0:
            if k1 == 0: k1 = r
            elif k2 == 0: k2 = r
            elif k3 == 0: k3 = r
            elif k4 == 0: k4 = r
            else: k5 = r; break
    return k1 * 50000 + k2 * 3000 + k3 * 200 + k4 * 14 + k5


@njit(inline='always')
def get_pf_score(c1, c2):
    """Возвращает нормализованный [0.08..0.99] префлоп-скор из точной таблицы MMBasic."""
    return PF_SCORE_52[c1, c2] / 100.0


@njit(inline='always')
def showdown_win_prob_v10(c1, c2, opp_range_min):
    pf_ai = get_pf_score(c1, c2)
    r1, s1 = c1 % 13, c1 // 13
    r2, s2 = c2 % 13, c2 // 13
    hi = max(r1, r2)
    lo = min(r1, r2)
    is_pair = (hi == lo)
    is_suited = (s1 == s2)
    gap = hi - lo

    avg_opp_pf = (opp_range_min + 0.99) * 0.5
    diff = pf_ai - avg_opp_pf
    win_p = 0.50 + diff * 0.68

    if is_pair:
        if opp_range_min < 0.55:
            win_p = max(win_p, 0.49 + (hi / 12.0) * 0.34)
        else:
            win_p = 0.24 + (hi / 12.0) * 0.56
    else:
        if hi >= 10 and lo <= 6 and opp_range_min > 0.35:
            win_p -= 0.08 * ((opp_range_min - 0.35) / 0.55)
        if is_suited and gap <= 2 and lo >= 4:
            win_p += 0.035
        if hi == 12 and lo <= 3 and is_suited and opp_range_min > 0.65:
            win_p = max(win_p, 0.32)

    return min(0.88, max(0.12, win_p))


@njit(inline='always')
def compute_board_features_numba(c0, c1, board, b_cnt):
    """Точный аналог CalcBoardWetness, CalcBlockerScore и расчета drawInt в MMBasic."""
    b_suit = np.zeros(4, dtype=np.int32)
    b_rank = np.zeros(15, dtype=np.int32)
    br_msk = 0
    top_brd_r = 0

    for i in range(b_cnt):
        c = board[i]
        r = (c % 13) + 2
        s = c // 13
        b_suit[s] += 1
        b_rank[r] += 1
        br_msk |= (1 << (c % 13))
        if r > top_brd_r:
            top_brd_r = r

    wet = 0
    if b_suit[0] >= 3 or b_suit[1] >= 3 or b_suit[2] >= 3 or b_suit[3] >= 3:
        wet += 58
    elif b_suit[0] == 2 or b_suit[1] == 2 or b_suit[2] == 2 or b_suit[3] == 2:
        wet += 26

    for r in range(2, 15):
        if b_rank[r] >= 2:
            wet += 32
            break

    for w in range(10):
        r_bit = (br_msk >> w) & 15
        k_run = (r_bit & 1) + ((r_bit >> 1) & 1) + ((r_bit >> 2) & 1) + ((r_bit >> 3) & 1)
        if k_run >= 3:
            wet += 38
            break
    wet_norm = min(128, wet) / 128.0

    blk = 0
    fl_suit = -1
    for s in range(4):
        if b_suit[s] >= 3:
            fl_suit = s
            break

    ai_cards = (np.int32(c0), np.int32(c1))
    if fl_suit >= 0:
        for c in ai_cards:
            if (c // 13) == fl_suit:
                r = (c % 13) + 2
                if r == 14: blk += 95
                elif r == 13: blk += 70
                elif r >= 11: blk += 42
                else: blk += 22

    full_msk = br_msk | (1 << (c0 % 13)) | (1 << (c1 % 13))
    full_msk_w = (full_msk << 1) | ((full_msk >> 12) & 1)
    for w in range(10):
        r_bit = (full_msk_w >> w) & 31
        k_run = (r_bit & 1) + ((r_bit >> 1) & 1) + ((r_bit >> 2) & 1) + ((r_bit >> 3) & 1) + ((r_bit >> 4) & 1)
        if k_run == 5 and STRAIGHT_LUT[br_msk] == 0:
            blk += 64
            break

    if ((c0 % 13) + 2) == top_brd_r or ((c1 % 13) + 2) == top_brd_r:
        blk += 28
    blk_norm = min(128, blk) / 128.0

    # Точное соответствие drawInt = 20 (флеш-дро) и +15 (стрит-дро) в MMBasic
    draw_int = 0
    if b_cnt < 5:
        d_suit = np.zeros(4, dtype=np.int32)
        for s in range(4):
            d_suit[s] = b_suit[s]
        d_suit[c0 // 13] += 1
        d_suit[c1 // 13] += 1
        if d_suit[0] == 4 or d_suit[1] == 4 or d_suit[2] == 4 or d_suit[3] == 4:
            draw_int = 20

        for w in range(10):
            r_bit = (full_msk_w >> w) & 31
            k_run = (r_bit & 1) + ((r_bit >> 1) & 1) + ((r_bit >> 2) & 1) + ((r_bit >> 3) & 1) + ((r_bit >> 4) & 1)
            if k_run == 4:
                draw_int += 15
                break

    return wet_norm, blk_norm, draw_int / 128.0
# ==============================================================================
# ЧАСТЬ 4/20: РЕШАТЕЛЬ РАВНОВЕСИЯ НЭША (PUSH / FOLD) ДЛЯ ПОЗДНИХ УРОВНЕЙ SNG
# ==============================================================================

# 169 канонических стартовых рук (индекс 0..168) и их комбинаторные веса (6, 4, 12)
HAND_WEIGHTS_169 = np.zeros(169, dtype=np.float32)
HAND_PF_169 = np.zeros(169, dtype=np.float32)
CANONICAL_PAIR_52 = np.zeros((169, 2), dtype=np.int32)

for _r1 in range(13):
    for _r2 in range(13):
        _idx = _r1 * 13 + _r2
        HAND_PF_169[_idx] = PF_TABLE_MMBASIC[_r1, _r2] / 100.0
        _c1 = 12 - _r1
        _c2 = 12 - _r2
        if _r1 == _r2:
            HAND_WEIGHTS_169[_idx] = 6.0
            CANONICAL_PAIR_52[_idx, 0] = _c1
            CANONICAL_PAIR_52[_idx, 1] = _c2 + 13
        elif _r1 < _r2:  # suited
            HAND_WEIGHTS_169[_idx] = 4.0
            CANONICAL_PAIR_52[_idx, 0] = _c1
            CANONICAL_PAIR_52[_idx, 1] = _c2
        else:            # offsuit
            HAND_WEIGHTS_169[_idx] = 12.0
            CANONICAL_PAIR_52[_idx, 0] = _c1
            CANONICAL_PAIR_52[_idx, 1] = _c2 + 13


@njit(parallel=True)
def build_equity_matrix_169():
    """Матрица эквити 169x169 для быстрого расчета равновесия Нэша Push/Fold."""
    eq_mat = np.zeros((169, 169), dtype=np.float32)
    for i in prange(169):
        c1, c2 = CANONICAL_PAIR_52[i, 0], CANONICAL_PAIR_52[i, 1]
        for j in range(169):
            if i == j:
                eq_mat[i, j] = 0.50
            else:
                opp_pf = HAND_PF_169[j]
                # Точечная оценка эквити руки i против конкретной руки j
                p_base = showdown_win_prob_v10(c1, c2, max(0.08, opp_pf - 0.05))
                diff_pf = HAND_PF_169[i] - opp_pf
                eq_ij = 0.50 + diff_pf * 0.85
                eq_mat[i, j] = min(0.92, max(0.08, 0.5 * p_base + 0.5 * eq_ij))
    return eq_mat


@njit
def solve_nash_push_fold(eq_mat, max_bb=14, iters=300):
    """
    Вычисляет вероятности Push (на SB/BTN) и Call (на BB) по равновесию Нэша
    для эффективных стеков от 1 до max_bb больших блайндов.
    """
    push_table = np.zeros((max_bb + 1, 169), dtype=np.float32)
    call_table = np.zeros((max_bb + 1, 169), dtype=np.float32)

    for bb in range(1, max_bb + 1):
        s = float(bb)
        push_freq = np.full(169, 0.5, dtype=np.float32)
        call_freq = np.full(169, 0.3, dtype=np.float32)

        for it in range(iters):
            lr = 1.0 / (1.0 + it * 0.08)

            # 1. Оптимизация стратегии BB (Call против диапазона Push)
            tot_push_w = 0.0
            for i in range(169):
                tot_push_w += push_freq[i] * HAND_WEIGHTS_169[i]
            tot_push_w = max(1e-4, tot_push_w)

            for j in range(169):
                win_vs_range = 0.0
                for i in range(169):
                    w = push_freq[i] * HAND_WEIGHTS_169[i]
                    if w > 0.0:
                        win_vs_range += w * eq_mat[j, i]
                win_vs_range /= tot_push_w

                # EV_fold(BB) = -1.0 BB; EV_call(BB) = 2*s * win - s
                ev_call = (2.0 * s) * win_vs_range - s
                target_c = 1.0 if ev_call > -1.0 else 0.0
                call_freq[j] = call_freq[j] * (1.0 - lr) + target_c * lr

            # 2. Оптимизация стратегии SB/BTN (Push против диапазона Call)
            tot_all_w = 1326.0
            tot_call_w = 0.0
            for j in range(169):
                tot_call_w += call_freq[j] * HAND_WEIGHTS_169[j]

            fe = 1.0 - (tot_call_w / tot_all_w)
            tot_call_w_safe = max(1e-4, tot_call_w)

            for i in range(169):
                win_when_called = 0.0
                for j in range(169):
                    w = call_freq[j] * HAND_WEIGHTS_169[j]
                    if w > 0.0:
                        win_when_called += w * eq_mat[i, j]
                win_when_called /= tot_call_w_safe

                # EV_fold(SB) = -0.5 BB; EV_push(SB) = fe * 1.0 + (1 - fe) * (2*s * win - s)
                ev_called = (2.0 * s) * win_when_called - s
                ev_push = fe * 1.0 + (1.0 - fe) * ev_called
                target_p = 1.0 if ev_push > -0.5 else 0.0
                push_freq[i] = push_freq[i] * (1.0 - lr) + target_p * lr

        push_table[bb] = push_freq
        call_table[bb] = call_freq

    return push_table, call_table


def verify_nash_tables(push_tab, call_tab):
    """4 математических юнит-теста таблиц равновесия Нэша Push/Fold."""
    # Индекс AA = 0, индекс 72o = 7 * 13 + 12 = 103 (7 в строке 7, 2 в столбце 12 -> 72o)
    idx_aa = 0
    idx_72o = 12 * 13 + 7  # r1=12 (двойка), r2=7 (семерка), r1 > r2 -> offsuit 72o

    # 1. AA пушится и коллируется в 100% случаев на любой глубине (2..12 ББ)
    for bb in (2, 5, 8, 12):
        assert push_tab[bb, idx_aa] > 0.95, f"ТЕСТ НЭША 1: AA не пушится на {bb} ББ"
        assert call_tab[bb, idx_aa] > 0.95, f"ТЕСТ НЭША 1Б: AA не коллирует на {bb} ББ"

    # 2. 72o никогда не коллирует олл-ин на 6+ ББ
    assert call_tab[6, idx_72o] < 0.05, f"ТЕСТ НЭША 2: 72o коллирует пуш на 6 ББ ({call_tab[6, idx_72o]:.2f})"

    # 3. Монотонность диапазонов: на 3 ББ пушим шире, чем на 12 ББ
    avg_push_3bb = np.sum(push_tab[3] * HAND_WEIGHTS_169) / 1326.0
    avg_push_12bb = np.sum(push_tab[12] * HAND_WEIGHTS_169) / 1326.0
    assert avg_push_3bb > avg_push_12bb + 0.15, (
        f"ТЕСТ НЭША 3: Диапазон пуша не сужается с ростом стека ({avg_push_3bb:.2f} vs {avg_push_12bb:.2f})"
    )

    # 4. Диапазон колла всегда уже диапазона пуша (на 8 ББ)
    avg_call_8bb = np.sum(call_tab[8] * HAND_WEIGHTS_169) / 1326.0
    avg_push_8bb = np.sum(push_tab[8] * HAND_WEIGHTS_169) / 1326.0
    assert avg_push_8bb > avg_call_8bb + 0.12, (
        f"ТЕСТ НЭША 4: Диапазон колла шире пуша на 8 ББ ({avg_call_8bb:.2f} vs {avg_push_8bb:.2f})"
    )


EQ_MAT_169 = build_equity_matrix_169()
NASH_PUSH_TAB, NASH_CALL_TAB = solve_nash_push_fold(EQ_MAT_169, max_bb=14, iters=300)
verify_nash_tables(NASH_PUSH_TAB, NASH_CALL_TAB)


@njit(inline='always')
def get_nash_probs(c1, c2, bb_left):
    """Возвращает (nash_push_prob, nash_call_prob) для заданных карт и стека в ББ."""
    if bb_left > 14.0:
        return -1.0, -1.0
    bb_idx = min(14, max(1, int(round(bb_left))))
    idx1 = 12 - (c1 % 13)
    idx2 = 12 - (c2 % 13)
    if idx1 == idx2:
        h_idx = idx1 * 13 + idx2
    elif (c1 // 13) == (c2 // 13):
        h_idx = min(idx1, idx2) * 13 + max(idx1, idx2)
    else:
        h_idx = max(idx1, idx2) * 13 + min(idx1, idx2)
    return NASH_PUSH_TAB[bb_idx, h_idx], NASH_CALL_TAB[bb_idx, h_idx]
# ==============================================================================
# ЧАСТЬ 5/20: ГЕНЕРАТОР ДАННЫХ ДЛЯ ПСИХОЛОГА V10 (10 ВХОДОВ, 8 АРХЕТИПОВ, ШОУДАУН)
# ==============================================================================

@njit(parallel=True)
def generate_profiler_sequences_v10(num_seqs, seq_len=28):
    # 10 входов: [act_type, bet_to_pot, street, is_aggr, vpip_b, pfr_b, fold_b, bayes_unc, surprise, sd_strength]
    X_seq = np.zeros((num_seqs, seq_len, 10), dtype=np.float32)
    Y_seq = np.zeros((num_seqs, seq_len, 4), dtype=np.float32)

    for s in prange(num_seqs):
        np.random.seed(10007 + s * 7919)

        arch = s % 8
        if arch == 0:      # 0. Скала (Nit)
            t_true, b_true, f_true = np.random.uniform(0.76, 0.92), np.random.uniform(0.05, 0.16), np.random.uniform(0.72, 0.90)
        elif arch == 1:    # 1. Маньяк (LAG / Maniac)
            t_true, b_true, f_true = np.random.uniform(0.12, 0.28), np.random.uniform(0.68, 0.92), np.random.uniform(0.14, 0.32)
        elif arch == 2:    # 2. Автоответчик (Calling Station)
            t_true, b_true, f_true = np.random.uniform(0.20, 0.38), np.random.uniform(0.08, 0.22), np.random.uniform(0.08, 0.20)
        elif arch == 3:    # 3. ТАГ (Solid TAG)
            t_true, b_true, f_true = np.random.uniform(0.55, 0.72), np.random.uniform(0.32, 0.52), np.random.uniform(0.45, 0.62)
        elif arch == 4:    # 4. Блеф-машина на постфлопе
            t_true, b_true, f_true = np.random.uniform(0.42, 0.62), np.random.uniform(0.68, 0.92), np.random.uniform(0.48, 0.68)
        elif arch == 5:    # 5. Овербет-спамер / Пуш-эксплойтер
            t_true, b_true, f_true = np.random.uniform(0.35, 0.55), np.random.uniform(0.78, 0.96), np.random.uniform(0.55, 0.78)
        elif arch == 6:    # 6. Турнирный хамелеон (меняет стиль в середине матча)
            t_true, b_true, f_true = np.random.uniform(0.70, 0.88), np.random.uniform(0.10, 0.25), np.random.uniform(0.65, 0.82)
        else:              # 7. Хитрый слоуплеер (Траппер: играет пассивно, вскрывает натсы)
            t_true, b_true, f_true = np.random.uniform(0.68, 0.85), np.random.uniform(0.10, 0.22), np.random.uniform(0.35, 0.52)

        switch_step = np.random.randint(12, 18) if arch == 6 else 999

        vpip_num, vpip_den = 1.5, 3.0
        pfr_num, pfr_den = 0.8, 3.0
        fold_num, fold_den = 1.5, 3.0
        hand_was_aggr = False
        hand_folded = False

        for t in range(seq_len):
            if t == switch_step:
                t_true = 1.0 - t_true
                b_true = min(0.92, max(0.08, 1.0 - b_true))
                f_true = min(0.88, max(0.12, 1.0 - f_true))

            step_in_hand = t % 4
            if step_in_hand == 0:
                hand_was_aggr = False
                hand_folded = False

            is_showdown = (step_in_hand == 3 and not hand_folded and np.random.random() < 0.55)

            if is_showdown:
                act_type = 0.50
                bet_to_pot = 0.0
                street = 1.0
                is_aggr = 0.0

                if hand_was_aggr:
                    if np.random.random() < b_true:
                        sd_str = np.random.uniform(0.06, 0.24)
                        b_true = min(0.95, b_true + 0.14)
                    else:
                        sd_str = np.random.uniform(0.65, 0.96)
                        b_true = max(0.05, b_true - 0.08)
                else:
                    if arch == 7 or t_true > 0.65:
                        sd_str = np.random.uniform(0.72, 0.98)
                        t_true = min(0.95, t_true + 0.15)
                    else:
                        sd_str = np.random.uniform(0.18, 0.50)
                        t_true = max(0.10, t_true - 0.08)

                if hand_was_aggr and sd_str < 0.25:
                    surprise = abs(1.0 - (pfr_num / pfr_den)) * 0.75
                elif (not hand_was_aggr) and sd_str > 0.75:
                    surprise = abs(1.0 - (vpip_num / vpip_den)) * 0.65
                else:
                    surprise = 0.10
            else:
                sd_str = 0.0
                street = step_in_hand / 3.0
                is_preflop = (step_in_hand == 0)

                has_bet = True if (is_preflop or np.random.random() < 0.75) else False
                pot_odds = np.random.uniform(0.12, 0.48) if has_bet else 0.0

                r = np.random.random()
                size_factor = (0.75 + pot_odds * 1.1) if has_bet else 0.0
                fold_prob = min(0.92, f_true * size_factor * (0.90 if is_preflop else 1.05))
                aggr_prob = (1.0 - t_true) * 0.45 + b_true * 0.55

                if has_bet and r < fold_prob * 0.75:
                    act_type = 0.0
                    bet_rel = 0.0
                    bet_to_pot = 0.0
                    is_aggr = 0.0
                    hand_folded = True
                elif r < (fold_prob * 0.75 if has_bet else 0.0) + (1.0 - aggr_prob) * 0.65:
                    if has_bet:
                        act_type = 0.40
                        bet_rel = np.random.uniform(0.10, 0.45)
                        # 100% соответствие btpInt = call_val / (pot + call_val) из MMBasic
                        bet_to_pot = bet_rel / (1.0 + bet_rel)
                        is_aggr = 0.0
                    else:
                        act_type = 0.25
                        bet_rel = 0.0
                        bet_to_pot = 0.0
                        is_aggr = 0.0
                else:
                    if arch == 5 and not is_preflop:
                        act_type = 1.0
                        bet_rel = np.random.uniform(1.35, 2.50)
                    else:
                        act_type = 1.0 if (np.random.random() < b_true * 0.30 and street > 0.5) else 0.75
                        bet_rel = np.random.uniform(0.45, 1.25) if act_type < 0.9 else np.random.uniform(1.2, 2.5)
                    # 100% соответствие btpInt = add_val / (pot + add_val) из MMBasic
                    bet_to_pot = bet_rel / (1.0 + bet_rel)
                    is_aggr = 1.0
                    hand_was_aggr = True

                if vpip_den > 12.0:
                    vpip_num *= 0.875; vpip_den *= 0.875
                if pfr_den > 12.0:
                    pfr_num *= 0.875; pfr_den *= 0.875
                if fold_den > 12.0:
                    fold_num *= 0.875; fold_den *= 0.875

                if is_preflop:
                    vpip_den += 1.0
                    if act_type > 0.1:
                        vpip_num += 1.0
                    pfr_den += 1.0
                    if is_aggr > 0.5:
                        pfr_num += 1.0

                if has_bet:
                    faced_int = int(round(pot_odds * SCALE))
                    if act_type < 0.1:
                        w_obs = min(176, max(80, 192 - faced_int)) / float(SCALE)
                        fold_den += w_obs
                        fold_num += w_obs
                    else:
                        w_call = min(176, max(80, 64 + faced_int)) / float(SCALE)
                        fold_den += w_call

                expected_aggr = 0.5 * (vpip_num / vpip_den) + 0.5 * (pfr_num / pfr_den)
                if act_type < 0.1:
                    surprise = abs(1.0 - (fold_num / fold_den))
                elif is_aggr > 0.5:
                    size_shock = 0.25 if bet_rel > 1.3 else 0.0
                    surprise = abs(1.0 - expected_aggr) + size_shock
                else:
                    surprise = abs(0.5 - (vpip_num / vpip_den)) * 0.5

            vpip_b = vpip_num / vpip_den
            pfr_b = pfr_num / pfr_den
            fold_b = fold_num / fold_den

            total_obs = (vpip_den - 3.0) + (fold_den - 3.0)
            if total_obs < 0.0:
                total_obs = 0.0
            bayes_unc = 3.0 / (total_obs + 3.0)

            X_seq[s, t, 0] = act_type
            X_seq[s, t, 1] = min(1.0, bet_to_pot)
            X_seq[s, t, 2] = street
            X_seq[s, t, 3] = is_aggr
            X_seq[s, t, 4] = vpip_b
            X_seq[s, t, 5] = pfr_b
            X_seq[s, t, 6] = fold_b
            X_seq[s, t, 7] = bayes_unc
            X_seq[s, t, 8] = min(1.0, surprise)
            X_seq[s, t, 9] = sd_str

            w_obs_t = 1.0 - bayes_unc
            Y_seq[s, t, 0] = t_true * w_obs_t + 0.50 * bayes_unc
            Y_seq[s, t, 1] = b_true * w_obs_t + 0.35 * bayes_unc
            Y_seq[s, t, 2] = f_true * w_obs_t + 0.45 * bayes_unc
            Y_seq[s, t, 3] = min(0.95, bayes_unc + max(0.0, surprise - 0.55) * 0.45)

    return X_seq, Y_seq
# ==============================================================================
# ЧАСТЬ 6/20: ОБУЧЕНИЕ И ТЕСТИРОВАНИЕ ПСИХОЛОГА V10 (10->20->4)
# ==============================================================================

def _eval_liquid_seq_pico_int(x_seq, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out):
    """Точный целочисленный аналог Liquid CfC в MMBasic (UpdateProfiler / UpdateMemory / UpdateBrain)."""
    h = np.zeros(w_rec.shape[0], dtype=np.int64)
    outs = []
    for t in range(len(x_seq)):
        x_i = np.round(x_seq[t] * SCALE).astype(np.int64)
        z_g = (x_i @ w_in + h @ w_rec + b_gate) // SCALE
        cand = np.clip(z_g, 0, SCALE)
        z_t = (x_i @ w_tau + b_tau) // SCALE
        tau = np.clip(z_t + (SCALE // 2), 16, SCALE)
        h = (h * (SCALE - tau) + cand * tau) // SCALE
        y = np.clip((h @ w_out + b_out) // SCALE, 0, SCALE)
        outs.append(y / float(SCALE))
    return np.array(outs)


def train_profiler(num_seqs=28000, seq_len=28, epochs=42, batch_size=256, lr=0.005):
    print("\n[1/7] Обучение Сети №1: Байесовский Психолог V10 (ProfilerLiquid_QAT 10->20->4)...")
    t0 = time.time()
    generate_profiler_sequences_v10(8, 10)
    X, Y = generate_profiler_sequences_v10(num_seqs, seq_len)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = int(num_seqs * 0.9)
    train_loader = DataLoader(TensorDataset(torch.from_numpy(X[:split]), torch.from_numpy(Y[:split])), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X[split:]), torch.from_numpy(Y[split:])), batch_size=batch_size * 2, shuffle=False)

    torch.manual_seed(101)
    np.random.seed(101)
    model = ProfilerLiquid_QAT(in_size=10, hid_size=20, out_size=4).to(device)
    with torch.no_grad():
        model.fc_out.fc.bias.fill_(0.10)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)
    criterion = nn.SmoothL1Loss(beta=0.06)

    best_loss = 999.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            B, T, _ = bx.shape
            h = torch.zeros(B, model.hid_size, device=device, dtype=bx.dtype)
            raw_outs = []
            for t in range(T):
                h = model.cell(bx[:, t, :], h)
                raw_outs.append(model.fc_out(h, is_output=True).unsqueeze(1))
            raw_pred = torch.cat(raw_outs, dim=1)
            pred = torch.clamp(raw_pred, 0.0, 1.0)

            std_pen = torch.relu(0.14 - pred.std(dim=(0, 1)).mean()) * 0.25
            loss = criterion(raw_pred, by) + std_pen
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        v_loss = 0.0; steps = 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                v_loss += criterion(model(bx), by).item()
                steps += 1
        avg_v = v_loss / max(1, steps)
        if avg_v < best_loss:
            best_loss = avg_v
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print_progress("Психолог V10", epoch, epochs, t0, f"Val Loss: {avg_v:.4f}")

    model.load_state_dict(best_state)
    model.cpu().eval()

    w_in = np.round(model.cell.fc_in.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    w_rec = np.round(model.cell.fc_rec.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b_gate = np.round((model.cell.fc_in.fc.bias.detach().numpy() + model.cell.fc_rec.fc.bias.detach().numpy()) * (SCALE * SCALE)).astype(np.int32)
    w_tau = np.round(model.cell.fc_tau.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b_tau = np.round(model.cell.fc_tau.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)
    w_out = np.round(model.fc_out.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b_out = np.round(model.fc_out.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)

    # --- 8 ЮНИТ-ТЕСТОВ ПСИХОЛОГА V10 (В ЦЕЛОЧИСЛЕННОЙ АРИФМЕТИКЕ PICOCALC) ---
    maniac_seq = np.tile(np.array([0.85, 0.55, 0.50, 1.0, 0.85, 0.75, 0.18, 0.15, 0.20, 0.0], dtype=np.float32), (24, 1))
    nit_seq = np.tile(np.array([0.00, 0.00, 0.20, 0.0, 0.18, 0.12, 0.82, 0.15, 0.15, 0.0], dtype=np.float32), (24, 1))
    station_seq = np.tile(np.array([0.40, 0.20, 0.40, 0.0, 0.75, 0.14, 0.12, 0.15, 0.15, 0.0], dtype=np.float32), (24, 1))
    out_m = _eval_liquid_seq_pico_int(maniac_seq, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    out_n = _eval_liquid_seq_pico_int(nit_seq, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    out_s = _eval_liquid_seq_pico_int(station_seq, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]

    assert out_m[1] > out_n[1] + 0.28, f"ТЕСТ ПСИХОЛОГА 1 ПРОВАЛЕН ({out_m[1]:.2f} vs {out_n[1]:.2f})"
    assert out_n[0] > out_m[0] + 0.28, f"ТЕСТ ПСИХОЛОГА 2 ПРОВАЛЕН ({out_n[0]:.2f} vs {out_m[0]:.2f})"
    assert out_n[2] > out_s[2] + 0.28, f"ТЕСТ ПСИХОЛОГА 3 ПРОВАЛЕН ({out_n[2]:.2f} vs {out_s[2]:.2f})"

    first_hand = np.array([[0.75, 0.40, 0.00, 1.0, 0.55, 0.33, 0.50, 0.88, 0.60, 0.0]], dtype=np.float32)
    out_1st = _eval_liquid_seq_pico_int(first_hand, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[0]
    assert out_1st[3] > 0.50, f"ТЕСТ ПСИХОЛОГА 4 ПРОВАЛЕН ({out_1st[3]:.2f})"

    aggr_base = np.tile(np.array([0.75, 0.45, 0.50, 1.0, 0.50, 0.45, 0.45, 0.20, 0.25, 0.0], dtype=np.float32), (6, 1))
    sd_bluff_seq = np.vstack([aggr_base, np.array([[0.50, 0.0, 1.0, 0.0, 0.50, 0.45, 0.45, 0.18, 0.65, 0.10]], dtype=np.float32)])
    sd_nuts_seq = np.vstack([aggr_base, np.array([[0.50, 0.0, 1.0, 0.0, 0.50, 0.45, 0.45, 0.18, 0.10, 0.92]], dtype=np.float32)])
    out_sd_b = _eval_liquid_seq_pico_int(sd_bluff_seq, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    out_sd_n = _eval_liquid_seq_pico_int(sd_nuts_seq, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    assert out_sd_b[1] > out_sd_n[1] + 0.06, f"ТЕСТ ПСИХОЛОГА 5 ПРОВАЛЕН ({out_sd_b[1]:.2f} vs {out_sd_n[1]:.2f})"

    pas_base = np.tile(np.array([0.40, 0.20, 0.50, 0.0, 0.45, 0.15, 0.40, 0.20, 0.15, 0.0], dtype=np.float32), (6, 1))
    sd_trap_seq = np.vstack([pas_base, np.array([[0.50, 0.0, 1.0, 0.0, 0.42, 0.15, 0.40, 0.18, 0.55, 0.94]], dtype=np.float32)])
    sd_weak_seq = np.vstack([pas_base, np.array([[0.50, 0.0, 1.0, 0.0, 0.48, 0.15, 0.40, 0.18, 0.10, 0.25]], dtype=np.float32)])
    out_trap = _eval_liquid_seq_pico_int(sd_trap_seq, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    out_weak = _eval_liquid_seq_pico_int(sd_weak_seq, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    assert out_trap[0] > out_weak[0] + 0.05, f"ТЕСТ ПСИХОЛОГА 6 ПРОВАЛЕН ({out_trap[0]:.2f} vs {out_weak[0]:.2f})"

    # Тест 7: Овербет-спамер (btp = 0.67 -> ставка 2x банка в MMBasic)
    overbet_seq = np.tile(np.array([1.00, 0.67, 0.66, 1.0, 0.55, 0.48, 0.62, 0.15, 0.45, 0.0], dtype=np.float32), (16, 1))
    tag_seq = np.tile(np.array([0.75, 0.35, 0.33, 1.0, 0.38, 0.32, 0.55, 0.15, 0.15, 0.0], dtype=np.float32), (16, 1))
    out_ob = _eval_liquid_seq_pico_int(overbet_seq, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    out_tag = _eval_liquid_seq_pico_int(tag_seq, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    assert out_ob[1] > out_tag[1] + 0.15, f"ТЕСТ ПСИХОЛОГА 7 ПРОВАЛЕН: не распознал овербет-спамера ({out_ob[1]:.2f} vs {out_tag[1]:.2f})"

    # Тест 8: Хамелеон (12 шагов Скала -> 12 шагов Маньяк)
    chameleon_seq = np.vstack([nit_seq[:12], maniac_seq[:12]])
    out_cham_mid = _eval_liquid_seq_pico_int(chameleon_seq[:12], w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    out_cham_end = _eval_liquid_seq_pico_int(chameleon_seq, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    assert out_cham_end[1] > out_cham_mid[1] + 0.25, f"ТЕСТ ПСИХОЛОГА 8 ПРОВАЛЕН: не адаптировался к смене стиля ({out_cham_end[1]:.2f} vs {out_cham_mid[1]:.2f})"

    print(f"      Тесты Психолога V10 (8/8) ОК: Маньяк({out_m[1]:.2f}), Скала({out_n[0]:.2f}), Overbet({out_ob[1]:.2f}), Chameleon({out_cham_mid[1]:.2f}->{out_cham_end[1]:.2f})")
    return (w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out), model
# ==============================================================================
# ЧАСТЬ 7/20: СЕТЬ №2 — ЖИДКИЙ ГИППОКАМП / ПАМЯТЬ V10 (12->20->4)
# ==============================================================================

@njit(parallel=True)
def generate_memory_sequences_v10(num_seqs, seq_len=32):
    X_seq = np.zeros((num_seqs, seq_len, 12), dtype=np.float32)
    Y_seq = np.zeros((num_seqs, seq_len, 4), dtype=np.float32)

    for s in prange(num_seqs):
        np.random.seed(20013 + s * 6151)
        pressure = 0.15
        initiative = 0.50
        cred = 0.80
        self_img = 0.50
        prev_wet = 0.20

        mode = s % 3

        for t in range(seq_len):
            is_new_hand = (t % 4 == 0)
            if is_new_hand:
                pressure = 0.15
                initiative = 0.50
                cred = min(0.90, cred + 0.08)
                prev_wet = np.random.uniform(0.08, 0.30)

            actor = 1.0 if ((s + t) % 2 == 0) else 0.0
            r_act = np.random.random()
            if mode == 0:
                act_type = 0.33 if r_act < 0.80 else 0.70
            elif mode == 1:
                act_type = 0.75 if r_act < 0.65 else (1.0 if r_act < 0.85 else 0.33)
            else:
                if r_act < 0.20: act_type = 0.0
                elif r_act < 0.55: act_type = 0.33
                elif r_act < 0.85: act_type = 0.75
                else: act_type = 1.0

            bet_sz = np.random.uniform(0.45, 2.0) if act_type > 0.5 else np.random.uniform(0.0, 0.15)
            street = (t % 4) / 3.0
            wetness = prev_wet if is_new_hand else min(0.95, prev_wet + np.random.uniform(0.0, 0.35))
            wet_delta = max(0.0, wetness - prev_wet)
            prev_wet = wetness

            pot_norm = min(1.0, 0.12 + (t % 4) * 0.20 + bet_sz * 0.22)
            raises_norm = min(1.0, (t % 4) * 0.25) if act_type > 0.5 else 0.0
            in_pos = 1.0 if (s % 2 == 0) else 0.0
            showdown_bluff = 1.0 if (t % 4 == 3 and act_type > 0.5 and np.random.random() < 0.45) else 0.0
            showdown_nuts = 1.0 if (t % 4 == 3 and act_type > 0.5 and showdown_bluff == 0.0 and np.random.random() < 0.45) else 0.0

            if act_type > 0.5:
                pressure = min(0.96, pressure + 0.24 + bet_sz * 0.15)
                if actor > 0.5:
                    initiative = min(0.95, initiative + 0.28)
                    self_img = min(0.96, self_img + 0.05 + (0.06 if bet_sz > 1.0 else 0.0))
                    if showdown_bluff > 0.5:
                        self_img = min(0.96, self_img + 0.38)
                    elif showdown_nuts > 0.5:
                        self_img = max(0.08, self_img - 0.38)
                else:
                    if initiative > 0.65 and street > 0.1:
                        cred = max(0.12, cred - 0.22)
                    initiative = max(0.05, initiative - 0.30)
                    if bet_sz > 1.15 and wetness < 0.38:
                        cred = max(0.10, cred - 0.30)
                    if showdown_bluff > 0.5:
                        cred = max(0.08, cred - 0.42)
                    elif showdown_nuts > 0.5:
                        cred = min(0.95, cred + 0.25)
            else:
                pressure = max(0.08, pressure * 0.72)
                initiative = 0.50 + (initiative - 0.50) * 0.85
                if actor > 0.5:
                    self_img = max(0.12, self_img - 0.03)
                else:
                    self_img = 0.50 + (self_img - 0.50) * 0.985

            X_seq[s, t, 0] = actor; X_seq[s, t, 1] = act_type; X_seq[s, t, 2] = min(2.0, bet_sz) / 2.0
            X_seq[s, t, 3] = street; X_seq[s, t, 4] = wetness; X_seq[s, t, 5] = pot_norm
            X_seq[s, t, 6] = raises_norm; X_seq[s, t, 7] = in_pos; X_seq[s, t, 8] = 1.0 if is_new_hand else 0.0
            X_seq[s, t, 9] = showdown_bluff; X_seq[s, t, 10] = showdown_nuts; X_seq[s, t, 11] = wet_delta

            Y_seq[s, t, 0] = pressure
            Y_seq[s, t, 1] = initiative
            Y_seq[s, t, 2] = cred
            Y_seq[s, t, 3] = self_img

    return X_seq, Y_seq


def train_memory(num_seqs=20000, seq_len=32, epochs=38, batch_size=256, lr=0.005):
    print("\n[2/7] Обучение Сети №2: Жидкий Гиппокамп / Память V10 (MemoryLiquid_QAT 12->20->4)...")
    t0 = time.time()
    generate_memory_sequences_v10(8, 10)
    X, Y = generate_memory_sequences_v10(num_seqs, seq_len)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = int(num_seqs * 0.9)
    train_loader = DataLoader(TensorDataset(torch.from_numpy(X[:split]), torch.from_numpy(Y[:split])), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X[split:]), torch.from_numpy(Y[split:])), batch_size=batch_size * 2, shuffle=False)

    torch.manual_seed(102)
    np.random.seed(102)
    model = MemoryLiquid_QAT(in_size=12, hid_size=20, out_size=4).to(device)
    with torch.no_grad():
        model.fc_out.fc.bias.fill_(0.05)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)
    criterion = nn.MSELoss()

    best_loss = 999.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            out_weights = torch.tensor([1.5, 1.5, 1.4, 2.5], device=device).view(1, 1, 4)
            loss_mse = (((pred - by) ** 2) * out_weights).mean()
            std_pen = torch.relu(0.12 - pred.std(dim=(0, 1)).min()) * 0.30
            loss = loss_mse + std_pen
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        v_loss = 0.0; steps = 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                v_loss += criterion(model(bx), by).item()
                steps += 1
        avg_v = v_loss / max(1, steps)
        if avg_v < best_loss:
            best_loss = avg_v
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print_progress("Гиппокамп V10", epoch, epochs, t0, f"Val Loss: {avg_v:.4f}")

    model.load_state_dict(best_state)
    model.cpu().eval()

    w_in = np.round(model.cell.fc_in.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    w_rec = np.round(model.cell.fc_rec.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b_gate = np.round((model.cell.fc_in.fc.bias.detach().numpy() + model.cell.fc_rec.fc.bias.detach().numpy()) * (SCALE * SCALE)).astype(np.int32)
    w_tau = np.round(model.cell.fc_tau.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b_tau = np.round(model.cell.fc_tau.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)
    w_out = np.round(model.fc_out.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b_out = np.round(model.fc_out.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)

    # --- 5 ЮНИТ-ТЕСТОВ ГИППОКАМПА V10 ---
    agg_bot = np.tile(np.array([1.0, 0.80, 0.60, 0.50, 0.40, 0.65, 0.50, 1.0, 0.0, 0.0, 0.0, 0.10], dtype=np.float32), (8, 1))
    pas_bot = np.tile(np.array([0.0, 0.33, 0.00, 0.50, 0.25, 0.15, 0.00, 1.0, 0.0, 0.0, 0.0, 0.00], dtype=np.float32), (8, 1))
    opp_agg = np.tile(np.array([0.0, 0.80, 0.60, 0.50, 0.40, 0.65, 0.50, 1.0, 0.0, 0.0, 0.0, 0.10], dtype=np.float32), (8, 1))
    m_agg = _eval_liquid_seq_pico_int(agg_bot, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    m_pas = _eval_liquid_seq_pico_int(pas_bot, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    m_opp = _eval_liquid_seq_pico_int(opp_agg, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]

    assert m_agg[0] > m_pas[0] + 0.25, f"ТЕСТ ПАМЯТИ 1 ПРОВАЛЕН ({m_agg[0]:.2f} vs {m_pas[0]:.2f})"
    assert m_agg[1] > m_opp[1] + 0.25, f"ТЕСТ ПАМЯТИ 2 ПРОВАЛЕН ({m_agg[1]:.2f} vs {m_opp[1]:.2f})"

    opp_sd_bluff = opp_agg.copy()
    opp_sd_bluff[-1, 3] = 1.0; opp_sd_bluff[-1, 9] = 1.0
    opp_sd_nuts = opp_agg.copy()
    opp_sd_nuts[-1, 3] = 1.0; opp_sd_nuts[-1, 10] = 1.0
    m_sd_b = _eval_liquid_seq_pico_int(opp_sd_bluff, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    m_sd_n = _eval_liquid_seq_pico_int(opp_sd_nuts, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    assert m_sd_n[2] > m_sd_b[2] + 0.12, f"ТЕСТ ПАМЯТИ 3 ПРОВАЛЕН ({m_sd_b[2]:.2f} vs {m_sd_n[2]:.2f})"

    # Тест 4: Собственный имидж бота (self_img) после вскрытия блефа vs натсов бота
    bot_sd_bluff = agg_bot.copy()
    bot_sd_bluff[-1, 3] = 1.0; bot_sd_bluff[-1, 9] = 1.0
    bot_sd_nuts = agg_bot.copy()
    bot_sd_nuts[-1, 3] = 1.0; bot_sd_nuts[-1, 10] = 1.0
    m_b_img = _eval_liquid_seq_pico_int(bot_sd_bluff, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    m_n_img = _eval_liquid_seq_pico_int(bot_sd_nuts, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    assert m_b_img[3] > m_n_img[3] + 0.08, f"ТЕСТ ПАМЯТИ 4 ПРОВАЛЕН: имидж бота не обновился ({m_b_img[3]:.2f} vs {m_n_img[3]:.2f})"

    # Тест 5: Сброс давления (pressure) при начале новой раздачи (is_new_hand = 1.0)
    new_hand_seq = np.vstack([agg_bot, np.array([[0.0, 0.33, 0.0, 0.0, 0.15, 0.12, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]], dtype=np.float32)])
    m_nh = _eval_liquid_seq_pico_int(new_hand_seq, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    assert m_agg[0] > m_nh[0] + 0.15, f"ТЕСТ ПАМЯТИ 5 ПРОВАЛЕН: давление не спало в новой раздаче ({m_agg[0]:.2f} vs {m_nh[0]:.2f})"

    print(f"      Тесты Гиппокампа V10 (5/5) ОК: Pressure({m_agg[0]:.2f}->{m_nh[0]:.2f}), Init({m_agg[1]:.2f}>{m_opp[1]:.2f}), SelfImg({m_b_img[3]:.2f}>{m_n_img[3]:.2f})")
    return (w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out), model
# ==============================================================================
# ЧАСТЬ 8/20: СЕТЬ №3 — АРБИТР / ЖИДКОЕ СОЗНАНИЕ V10 (18->28->6)
# ==============================================================================

@njit(parallel=True)
def generate_brain_sequences_v10(num_seqs, seq_len=24):
    X_seq = np.zeros((num_seqs, seq_len, 18), dtype=np.float32)
    Y_seq = np.zeros((num_seqs, seq_len, 6), dtype=np.float32)

    for s in prange(num_seqs):
        np.random.seed(30011 + s * 4327)
        chameleon = (s % 4 == 0)
        switch_t = np.random.randint(8, 15) if chameleon else 999

        tight = np.random.uniform(0.15, 0.85)
        bluff = np.random.uniform(0.15, 0.85)
        fold_p = np.random.uniform(0.15, 0.85)
        pressure = np.random.uniform(0.15, 0.80)
        init = np.random.uniform(0.20, 0.85)
        cred = np.random.uniform(0.30, 0.90)
        self_img = np.random.uniform(0.25, 0.85)

        for t in range(seq_len):
            bayes_unc = 3.0 / (t * 1.5 + 3.0)
            style_shock = 0.0
            mem_shock = 0.0

            if t == switch_t:
                tight = 1.0 - tight
                bluff = 1.0 - bluff
                style_shock = np.random.uniform(0.55, 0.90)
                bayes_unc = min(0.85, bayes_unc + 0.45)

            if np.random.random() < 0.14:
                mem_shock = np.random.uniform(0.45, 0.88)
                cred = max(0.12, cred - 0.35)
            else:
                cred = min(0.92, cred + 0.03)

            bb_left = np.random.uniform(0.12, 1.0)
            pot_odds = np.random.uniform(0.0, 0.58)
            street = (t % 4) / 3.0
            momentum = np.random.uniform(-0.85, 0.85)

            X_seq[s, t, 0] = tight; X_seq[s, t, 1] = bluff; X_seq[s, t, 2] = fold_p; X_seq[s, t, 3] = bayes_unc
            X_seq[s, t, 4] = pressure; X_seq[s, t, 5] = init; X_seq[s, t, 6] = cred; X_seq[s, t, 7] = self_img
            X_seq[s, t, 8] = bb_left; X_seq[s, t, 9] = pot_odds; X_seq[s, t, 10] = street; X_seq[s, t, 11] = momentum
            X_seq[s, t, 12] = style_shock; X_seq[s, t, 13] = mem_shock
            X_seq[s, t, 14] = style_shock * 0.8; X_seq[s, t, 15] = style_shock * 0.7
            X_seq[s, t, 16] = mem_shock * 0.8; X_seq[s, t, 17] = mem_shock * 0.9

            trust_prof = max(0.12, min(0.95, (1.0 - bayes_unc) * (1.0 - style_shock * 0.75)))
            trust_mem = max(0.12, min(0.95, 0.86 - mem_shock * 0.68))
            deception = max(0.08, min(0.92, bluff * trust_prof * 0.65 + (1.0 - self_img) * 0.30))
            rng_tight = max(0.12, min(0.92, tight * trust_prof * 0.75 + (1.0 - trust_prof) * 0.25))

            turbo_push_pressure = max(0.0, (0.40 - bb_left) * 0.65)
            commit = max(0.15, min(0.95, (1.0 - bb_left) * 0.52 + pressure * 0.32 + turbo_push_pressure))

            safe_gate = bb_left if momentum > -0.15 else 0.0
            curiosity = bayes_unc * 0.38 * safe_gate
            exploit = fold_p * trust_prof * 0.50 + (1.0 - init) * 0.25
            probe_drive = max(0.05, min(0.90, curiosity + exploit))

            Y_seq[s, t, 0] = trust_prof
            Y_seq[s, t, 1] = trust_mem
            Y_seq[s, t, 2] = deception
            Y_seq[s, t, 3] = rng_tight
            Y_seq[s, t, 4] = commit
            Y_seq[s, t, 5] = probe_drive

    return X_seq, Y_seq


def train_brain(num_seqs=20000, seq_len=24, epochs=36, batch_size=256, lr=0.006):
    print("\n[3/7] Обучение Сети №3: Арбитр / Жидкое Сознание V10 (BrainLiquid_QAT 18->28->6)...")
    t0 = time.time()
    generate_brain_sequences_v10(8, 10)
    X, Y = generate_brain_sequences_v10(num_seqs, seq_len)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = int(num_seqs * 0.9)
    train_loader = DataLoader(TensorDataset(torch.from_numpy(X[:split]), torch.from_numpy(Y[:split])), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X[split:]), torch.from_numpy(Y[split:])), batch_size=batch_size * 2, shuffle=False)

    torch.manual_seed(103)
    np.random.seed(103)
    model = BrainLiquid_QAT(in_size=18, hid_size=28, out_size=6).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)
    criterion = nn.SmoothL1Loss(beta=0.08)

    best_loss = 999.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            std_pen = torch.relu(0.08 - pred.std(dim=(0, 1)).mean()) * 0.20
            loss = criterion(pred, by) + std_pen
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        v_loss = 0.0; steps = 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                v_loss += criterion(model(bx), by).item()
                steps += 1
        avg_v = v_loss / max(1, steps)
        if avg_v < best_loss:
            best_loss = avg_v
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print_progress("Арбитр V10", epoch, epochs, t0, f"Val Loss: {avg_v:.4f}")

    model.load_state_dict(best_state)
    model.cpu().eval()

    w_in = np.round(model.cell.fc_in.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    w_rec = np.round(model.cell.fc_rec.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b_gate = np.round((model.cell.fc_in.fc.bias.detach().numpy() + model.cell.fc_rec.fc.bias.detach().numpy()) * (SCALE * SCALE)).astype(np.int32)
    w_tau = np.round(model.cell.fc_tau.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b_tau = np.round(model.cell.fc_tau.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)
    w_out = np.round(model.fc_out.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b_out = np.round(model.fc_out.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)

    # --- 6 ЮНИТ-ТЕСТОВ АРБИТРА V10 ---
    calm_seq = np.tile(np.array([0.75, 0.20, 0.65, 0.12, 0.30, 0.40, 0.85, 0.50, 0.70, 0.20, 0.33, 0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), (10, 1))
    shock_seq = calm_seq.copy()
    shock_seq[-1, 3] = 0.85; shock_seq[-1, 12] = 0.85; shock_seq[-1, 14] = 0.70
    out_calm = _eval_liquid_seq_pico_int(calm_seq, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    out_shock = _eval_liquid_seq_pico_int(shock_seq, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]

    assert out_calm[0] > out_shock[0] + 0.20, f"ТЕСТ АРБИТРА 1 ПРОВАЛЕН ({out_calm[0]:.2f} vs {out_shock[0]:.2f})"

    short_stack = calm_seq.copy()
    short_stack[-1, 8] = 0.12; short_stack[-1, 4] = 0.85
    out_ss = _eval_liquid_seq_pico_int(short_stack, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    assert out_ss[4] > out_calm[4] + 0.15, f"ТЕСТ АРБИТРА 2 ПРОВАЛЕН ({out_ss[4]:.2f} vs {out_calm[4]:.2f})"

    unk_deep = np.tile(np.array([0.50, 0.35, 0.45, 0.90, 0.25, 0.50, 0.80, 0.50, 0.95, 0.15, 0.33, 0.15, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), (6, 1))
    unk_tilted = unk_deep.copy()
    unk_tilted[:, 8] = 0.20; unk_tilted[:, 11] = -0.60
    out_ud = _eval_liquid_seq_pico_int(unk_deep, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    out_ut = _eval_liquid_seq_pico_int(unk_tilted, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    assert out_ud[5] > out_ut[5] + 0.05, f"ТЕСТ АРБИТРА 3 ПРОВАЛЕН ({out_ud[5]:.2f} vs {out_ut[5]:.2f})"


    assert out_shock[5] > 0.30, f"ТЕСТ АРБИТРА 4 ПРОВАЛЕН ({out_shock[5]:.2f})"

    # Тест 5: Шок памяти (mem_shock) снижает доверие к памяти раздачи (trust_mem)
    mem_shock_seq = calm_seq.copy()
    mem_shock_seq[-1, 13] = 0.85; mem_shock_seq[-1, 16] = 0.68; mem_shock_seq[-1, 17] = 0.76
    out_mshock = _eval_liquid_seq_pico_int(mem_shock_seq, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    assert out_calm[1] > out_mshock[1] + 0.20, f"ТЕСТ АРБИТРА 5 ПРОВАЛЕН: trust_mem не упал ({out_calm[1]:.2f} vs {out_mshock[1]:.2f})"

    # Тест 6: Эксплойт-драйв против проверенного нита-фолдера vs автоответчика
    nit_fold_seq = np.tile(np.array([0.85, 0.15, 0.85, 0.12, 0.25, 0.25, 0.85, 0.50, 0.80, 0.15, 0.33, 0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), (8, 1))
    station_call_seq = np.tile(np.array([0.25, 0.15, 0.12, 0.12, 0.25, 0.80, 0.85, 0.50, 0.80, 0.15, 0.33, 0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), (8, 1))
    out_nf = _eval_liquid_seq_pico_int(nit_fold_seq, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    out_sc = _eval_liquid_seq_pico_int(station_call_seq, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    assert out_nf[5] > out_sc[5] + 0.20, f"ТЕСТ АРБИТРА 6 ПРОВАЛЕН: probe_drive не выше против фолдера ({out_nf[5]:.2f} vs {out_sc[5]:.2f})"

    print(f"      Тесты Арбитра V10 (6/6) ОК: Доверие({out_calm[0]:.2f}>{out_shock[0]:.2f}), MemTrust({out_calm[1]:.2f}>{out_mshock[1]:.2f}), Exploit({out_nf[5]:.2f}>{out_sc[5]:.2f})")
    return (w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out), model
# ==============================================================================
# ЧАСТЬ 9А/20: ГЕНЕРАТОР ПРЕФЛОПА V10 + NASH PUSH/FOLD (РАСЧЕТ EV)
# ==============================================================================

@njit(parallel=True)
def generate_preflop_batch_v10(num_samples, seed_offset):
    X_out = np.zeros((num_samples, 17), dtype=np.float32)
    Y_out = np.zeros((num_samples, 4), dtype=np.float32)

    for idx in prange(num_samples):
        np.random.seed(seed_offset + idx * 1301)

        c1 = np.random.randint(0, 52)
        c2 = np.random.randint(0, 51)
        if c2 >= c1:
            c2 += 1
        r1, s1 = c1 % 13, c1 // 13
        r2, s2 = c2 % 13, c2 // 13
        hi = max(r1, r2)
        lo = min(r1, r2)
        is_pair_ai = (r1 == r2)
        is_suited_ai = (s1 == s2)
        has_blocker = (r1 >= 11 or r2 >= 11)
        is_wheel_ace_suited = (hi == 12 and lo <= 3 and is_suited_ai)
        pf_eq = get_pf_score(c1, c2)

        dealer = 1.0 if (idx & 1) == 0 else 0.0
        # Точное распределение 7 уровней блайндов турнира SNG (1000 vs 1000)
        r_lvl = np.random.random()
        if r_lvl < 0.22: bb_val = 20.0
        elif r_lvl < 0.44: bb_val = 30.0
        elif r_lvl < 0.66: bb_val = 50.0
        elif r_lvl < 0.80: bb_val = 80.0
        elif r_lvl < 0.90: bb_val = 120.0
        elif r_lvl < 0.96: bb_val = 200.0
        else: bb_val = 300.0

        ai_chips = 200.0 + np.random.random() * 1600.0
        p_chips = float(TOTAL_CHIPS) - ai_chips
        eff_chips = min(ai_chips, p_chips)
        bb_left = eff_chips / bb_val

        momentum = np.random.uniform(-1.0, 1.0)
        self_img = np.random.uniform(0.15, 0.95)

        tight = np.random.uniform(0.10, 0.92)
        bluff = np.random.uniform(0.10, 0.90)
        fold_p = np.random.uniform(0.10, 0.90)
        uncertainty = np.random.uniform(0.08, 0.95)

        trust_prof = np.random.uniform(0.15, 0.95)
        trust_mem = np.random.uniform(0.15, 0.95)
        deception = np.random.uniform(0.08, 0.92)
        rng_tight = np.random.uniform(0.12, 0.90)
        commit = np.random.uniform(0.12, 0.92)
        probe_drive = np.random.uniform(0.05, 0.92)

        r_sc = np.random.random()
        if r_sc < 0.28 and dealer == 1.0:
            scen = 0
        elif r_sc < 0.42 and dealer == 0.0:
            scen = 1
        elif r_sc < 0.78:
            scen = 2
        elif r_sc < 0.93:
            scen = 3
        else:
            scen = 4

        if scen == 0 and dealer == 1.0:
            pot = 1.5; to_call = min(bb_left, 0.5); raises = 0
            opp_range_min = 0.08
        elif scen == 1 and dealer == 0.0:
            pot = 2.0; to_call = 0.0; raises = 0
            opp_range_min = 0.12 + tight * 0.24 * trust_prof
        elif scen == 2:
            open_sz = min(bb_left + 0.5, np.random.uniform(2.2, 3.0))
            pot = 1.0 + open_sz
            to_call = min(bb_left, open_sz - (0.5 if dealer == 1.0 else 1.0))
            raises = 1
            opp_range_min = 0.18 + (tight * 0.36 - bluff * 0.16) * trust_prof + rng_tight * 0.12
        elif scen == 3:
            three_bet = min(bb_left + 2.0, np.random.uniform(6.0, 11.5))
            pot = 2.5 + three_bet
            to_call = min(bb_left, three_bet - 2.5)
            raises = 2
            opp_range_min = 0.38 + (tight * 0.34 - bluff * 0.18) * trust_prof + rng_tight * 0.18
        else:
            four_bet = min(bb_left + 6.0, np.random.uniform(13.0, 21.0))
            pot = 7.5 + four_bet
            to_call = min(bb_left, four_bet - 7.5)
            raises = 3
            opp_range_min = 0.54 + (tight * 0.28 - bluff * 0.20) * trust_prof + rng_tight * 0.15

        opp_range_min = min(0.90, max(0.08, opp_range_min))
        pot_odds = to_call / (pot + to_call) if (pot + to_call) > 0.0 else 0.0

        win_eq = showdown_win_prob_v10(c1, c2, opp_range_min)
        if dealer == 1.0:
            win_eq = min(0.92, win_eq + 0.025)

        nash_push_p, nash_call_p = get_nash_probs(c1, c2, bb_left)

        # 0. FOLD
        ev_fold = 0.0

        # 1. CALL / CHECK
        trap_call_bonus = 0.0
        if raises <= 2 and pf_eq >= 0.90 and bb_left >= 14.0:
            trap_call_bonus = (deception * 0.55 + bluff * trust_prof * 0.45) * 0.85

        eqr = 0.85 + (0.05 if dealer == 1.0 else -0.07) - bluff * 0.12 * trust_prof
        if raises == 0 and to_call > 0.0:
            if dealer == 1.0 and bb_left > 14.0 and pf_eq >= 0.34:
                eqr -= 0.04
            else:
                eqr -= 0.14
        if dealer == 0.0 and raises == 1 and pot_odds < 0.28 and pf_eq > 0.36:
            eqr += 0.09

        set_mining_bonus = 0.30 if (is_pair_ai and 0.50 <= pf_eq <= 0.76 and bb_left >= 14.0 and raises <= 1) else 0.0
        implied_bonus = max(0.0, (pf_eq - 0.66) * (1.0 - fold_p * trust_prof) * 0.45) + set_mining_bonus
        ev_call = (pot + to_call) * (win_eq * eqr) - to_call + implied_bonus + trap_call_bonus

        if bb_left < 7.0 and to_call > 0.0 and pf_eq < 0.68:
            ev_call -= 0.25
        if raises >= 2 and pf_eq < 0.45:
            ev_call -= 1.20
        if raises == 1 and pf_eq < 0.34 and dealer == 0.0:
            ev_call -= 0.85
        if bb_left >= 10.0 and raises <= 1 and (0.34 <= pf_eq <= 0.86):
            bb_defend_bonus = 0.82 if (dealer == 0.0 and raises == 1 and pot_odds <= 0.36) else 0.55
            ev_call += bb_defend_bonus

        # Калибровка кола пуша по Нэшу при коротком стеке (<= 12 ББ)
        if nash_call_p >= 0.0 and bb_left <= 12.0 and to_call >= bb_left * 0.70:
            nash_call_shift = (nash_call_p - 0.5) * 1.65
            opp_style_shift = (bluff - tight) * trust_prof * 0.45
            ev_call += nash_call_shift + opp_style_shift
        # 2. STD RAISE
        std_add = min(bb_left, max(to_call + 1.5, pot * 0.85))
        rem_stack_ratio = (bb_left - std_add) / max(1.0, bb_left)

        if bb_left <= to_call + 1.5 or bb_left < 7.5 or (bb_left < 9.5 and raises >= 1):
            ev_std_raise = -99.0
        elif raises >= 2 and pf_eq < 0.52 and not has_blocker:
            ev_std_raise = -6.50 if pf_eq < 0.35 else -3.50
        elif raises == 1 and pf_eq < 0.38 and not has_blocker:
            ev_std_raise = -2.80
        else:
            base_fe = 0.68 if raises == 0 else (0.50 if raises == 1 else 0.30)
            img_fe_mod = max(0.0, (self_img - 0.5) * 0.35)
            fe_std = (fold_p * (base_fe - opp_range_min * 0.35) + tight * 0.22 - bluff * 0.10) * trust_prof + 0.25 * (1.0 - trust_prof) - img_fe_mod
            if raises >= 2:
                fe_std *= 0.40
            fe_std = min(0.84, max(0.05, fe_std))

            called_range_min = min(0.94, opp_range_min + 0.14 - img_fe_mod * 0.20)
            win_when_called = showdown_win_prob_v10(c1, c2, called_range_min)
            deception_bluff = deception * max(0.0, 0.55 - pf_eq) * 0.55 if (raises == 0 and self_img < 0.65) else 0.0

            blocker_3bet = 0.0
            if raises == 1 and has_blocker and (0.50 <= pf_eq <= 0.72) and (tight * trust_prof > 0.56) and bb_left > 16.0:
                blocker_3bet = 0.36 * fold_p

            playable_probe = (0.40 <= pf_eq <= 0.78) and (raises == 0) and (bb_left > 11.0)
            pos_probe_mult = 1.0 if dealer == 1.0 else 0.45
            probe_bonus = probe_drive * 1.15 * pos_probe_mult if playable_probe else 0.0

            commit_tax = 0.0
            if rem_stack_ratio < 0.45 and bb_left <= 18.0:
                commit_tax = (0.45 - rem_stack_ratio) * 1.45

            induce_bonus = 0.45 if (raises >= 2 and pf_eq >= 0.94 and bluff * trust_prof > 0.62 and bb_left > 16.0) else 0.0

            initiative_bonus = (0.18 if dealer == 1.0 else 0.22) + commit * 0.12
            ev_when_called = (pot + std_add * 2.0) * win_when_called - std_add + initiative_bonus
            ev_std_raise = fe_std * pot + (1.0 - fe_std) * ev_when_called + deception_bluff + probe_bonus + blocker_3bet + induce_bonus - commit_tax
            if raises >= 2 and pf_eq < 0.65:
                ev_std_raise -= 1.80

        # 3. ALL-IN (PUSH / RE-SHOVE)
        if bb_left <= to_call + 0.15:
            ev_allin = -99.0
        elif raises >= 2 and pf_eq < 0.48 and not is_wheel_ace_suited:
            ev_allin = -4.50
        else:
            push_amt = bb_left
            if bb_left <= 10.5:
                stack_pressure = 1.08
                call_allin_min = min(0.88, max(0.32, 0.38 + (tight * 0.22 + fold_p * 0.12) * trust_prof + rng_tight * 0.08 - (0.10 if bb_left < 7.5 else 0.0)))
                max_fe = 0.84
            else:
                depth_ratio = min(1.0, (bb_left - 10.5) / 14.5)
                stack_pressure = 0.92 if bb_left <= 16.5 else max(0.45, 0.82 - (bb_left - 16.5) * 0.025)
                call_allin_min = min(0.92, 0.48 + depth_ratio * 0.34 + tight * 0.10 * trust_prof)
                max_fe = 0.74 if bb_left <= 16.5 else 0.62

            fe_push = ((fold_p * 0.52 + tight * 0.26 - opp_range_min * 0.28) * trust_prof + 0.18 * (1.0 - trust_prof)) * stack_pressure
            if raises >= 2:
                fe_push *= 0.58
            fe_push = min(max_fe, max(0.05, fe_push))

            win_allin = showdown_win_prob_v10(c1, c2, call_allin_min)

            polar_ace_bluff = 0.0
            if is_wheel_ace_suited and raises >= 1 and (12.0 <= bb_left <= 20.0) and (fold_p * trust_prof > 0.54):
                polar_ace_bluff = 0.40 * (fold_p - 0.45) * 2.0

            commitment_push_bonus = 0.25 if (rem_stack_ratio < 0.45 and bb_left <= 15.0 and pf_eq >= 0.65) else 0.0
            premium_jam_bonus = 0.55 if (raises >= 2 and pf_eq >= 0.86 and bb_left <= 24.0) else 0.0

            overbet_jam_tax = 0.0
            if bb_left > 11.5 and pf_eq < 0.85:
                overbet_jam_tax = (bb_left - 11.5) * 0.48
                if raises == 0:
                    overbet_jam_tax += 1.85

            commit_bonus = (commit - 0.5) * 0.30 if bb_left <= 11.5 else 0.0
            ev_called_allin = (pot + push_amt * 2.0) * win_allin - push_amt + commit_bonus
            ev_allin = fe_push * pot + (1.0 - fe_push) * ev_called_allin + polar_ace_bluff + commitment_push_bonus + premium_jam_bonus - overbet_jam_tax

            # Интеграция равновесия Нэша для Open-Push (на SB/BTN) и Re-Shove (на BB) при стеке <= 13 ББ
            if nash_push_p >= 0.0 and bb_left <= 13.0 and raises <= 1:
                nash_weight = min(1.0, (13.5 - bb_left) / 6.0)
                nash_push_shift = (nash_push_p - 0.48) * 1.45 * nash_weight
                exploit_push = (fold_p - 0.5) * trust_prof * 0.40 * nash_weight
                ev_allin += nash_push_shift + exploit_push

        if momentum < -0.45 and bb_left < 9.5 and pf_eq > 0.52:
            ev_allin += 0.20

        X_out[idx, 0] = pf_eq; X_out[idx, 1] = dealer; X_out[idx, 2] = min(bb_left, 25.0) / 25.0
        X_out[idx, 3] = pot_odds; X_out[idx, 4] = min(float(raises), 3.0) / 3.0; X_out[idx, 5] = momentum
        X_out[idx, 6] = self_img; X_out[idx, 7] = tight; X_out[idx, 8] = bluff
        X_out[idx, 9] = fold_p; X_out[idx, 10] = uncertainty; X_out[idx, 11] = trust_prof
        X_out[idx, 12] = trust_mem; X_out[idx, 13] = deception; X_out[idx, 14] = rng_tight
        X_out[idx, 15] = commit; X_out[idx, 16] = probe_drive

        Y_out[idx, 0] = ev_fold; Y_out[idx, 1] = ev_call; Y_out[idx, 2] = ev_std_raise; Y_out[idx, 3] = ev_allin

    return X_out, Y_out

class PreflopTeacher_FP32(nn.Module):
    def __init__(self, in_features=17, h1=256, h2=128, out_actions=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, h1),
            nn.GELU(),
            nn.Linear(h1, h2),
            nn.GELU(),
            nn.Linear(h2, out_actions)
        )

    def forward(self, x):
        return self.net(x)

class PreflopFiLMNet_QAT(nn.Module):
    def __init__(self, kan_f=4, tact_f=10, ctx_f=11, h1_size=48, h2_size=24, out_actions=4):
        super().__init__()
        self.kan_f = kan_f
        self.tact_f = tact_f
        self.kan = PiecewiseKAN_QAT(kan_f, num_bins=8)
        self.fc_tact1 = QATLinear(tact_f, h1_size, w_std=0.20, b_init=0.20)
        self.film = FiLMBlock_QAT(ctx_f, h1_size)
        self.fc_tact2 = QATLinear(h1_size, h2_size, w_std=0.18, b_init=0.25)
        self.fc_out = QATLinear(h2_size, out_actions, w_std=0.16, b_init=0.0)

    def forward(self, x):
        x_kan_in = torch.stack([x[:, 0], x[:, 2], x[:, 3], x[:, 4]], dim=1)
        x_kan_out = self.kan(x_kan_in)
        x_tact = torch.stack([
            x_kan_out[:, 0], x[:, 1], x_kan_out[:, 1], x_kan_out[:, 2], x_kan_out[:, 3], x[:, 5],
            x[:, 9], x[:, 13], x[:, 15], x[:, 16]
        ], dim=1)
        h1 = self.fc_tact1(x_tact, is_output=False)
        h1_mod = self.film(h1, x[:, 6:])
        h2 = self.fc_tact2(h1_mod, is_output=False)
        return self.fc_out(h2, is_output=True)

def _eval_preflop_pico_int(x_vec, knots_i, wt1, bt1, wf, bf, wt2, bt2, wo, bo):
    """Точный целочисленный аналог PreflopFiLMNet_QAT для MMBasic (DecideAIAction)."""
    x_int = np.round(x_vec * SCALE).astype(np.int64)
    k_in = np.array([x_int[0], x_int[2], x_int[3], x_int[4]], dtype=np.int64)
    k_out = eval_kan_pico_int(k_in, knots_i)
    x_tact = np.array([
        k_out[0], x_int[1], k_out[1], k_out[2], k_out[3], x_int[5],
        x_int[9], x_int[13], x_int[15], x_int[16]
    ], dtype=np.int64)
    x_ctx = x_int[6:]

    z1 = (x_tact @ wt1 + bt1) // SCALE
    h1 = np.clip(z1, 0, SCALE)

    zg = (x_ctx @ wf + bf) // SCALE
    gamma = np.clip(zg, 0, SCALE * 2)

    h1_mod = np.clip((h1 * gamma) // SCALE, 0, SCALE)

    z2 = (h1_mod @ wt2 + bt2) // SCALE
    h2 = np.clip(z2, 0, SCALE)

    q_vals_scaled = h2 @ wo + bo
    return q_vals_scaled / float(SCALE * SCALE)
# ==============================================================================
# ЧАСТЬ 10/20: ВЕРИФИКАЦИЯ И ОБУЧЕНИЕ ПРЕФЛОП-УЧИТЕЛЯ V10 (10 ТЕСТОВ)
# ==============================================================================

def verify_preflop_teacher(teacher, device):
    """10 строгих покерных и турнирных тестов для FP32 Префлоп-Учителя."""
    teacher.eval()
    with torch.no_grad():
        def ask(vec):
            x = torch.from_numpy(np.array(vec, dtype=np.float32)).unsqueeze(0).to(device)
            return teacher(x)[0].cpu().numpy()

        # 1. AA на баттоне против 3-бета -> агрессия (StdRaise или All-In)
        q_aa = ask([0.98, 1.0, 0.80, 0.35, 0.66, 0.10, 0.50, 0.50, 0.40, 0.50, 0.20, 0.85, 0.85, 0.30, 0.50, 0.70, 0.40])
        assert np.argmax(q_aa) in (2, 3), f"ТЕСТ ПФ-УЧИТЕЛЯ 1: не ставит с AA (Q={q_aa})"

        # 2. Мусор 72o на ББ против 3-бета -> строго Fold (0)
        q_72 = ask([0.14, 0.0, 0.80, 0.42, 0.66, -0.20, 0.50, 0.70, 0.20, 0.60, 0.20, 0.85, 0.85, 0.20, 0.70, 0.30, 0.20])
        assert np.argmax(q_72) == 0, f"ТЕСТ ПФ-УЧИТЕЛЯ 2: не фолдит 72o (Q={q_72})"

        # 3. Короткий стек 6.5 ББ (L5 60/120) с KQo -> All-In (3)
        q_p6 = ask([0.72, 1.0, 0.26, 0.25, 0.00, 0.00, 0.50, 0.60, 0.30, 0.65, 0.25, 0.80, 0.80, 0.30, 0.50, 0.82, 0.40])
        assert np.argmax(q_p6) == 3, f"ТЕСТ ПФ-УЧИТЕЛЯ 3: не пушит 6.5 ББ с KQo (Q={q_p6})"

        # 4. 4-бет пуш 18 ББ с QQ -> All-In (3)
        q_qq = ask([0.92, 1.0, 0.72, 0.38, 0.66, 0.05, 0.45, 0.52, 0.40, 0.55, 0.20, 0.85, 0.85, 0.30, 0.50, 0.78, 0.35])
        assert np.argmax(q_qq) == 3, f"ТЕСТ ПФ-УЧИТЕЛЯ 4: не 4-бет пушит QQ (Q={q_qq})"

        # 5. Запрет олл-ина в глубоком стеке (25+ ББ, L1 10/20) со слабым тузом A5o
        q_a5 = ask([0.56, 1.0, 1.00, 0.25, 0.00, 0.00, 0.50, 0.50, 0.45, 0.58, 0.90, 0.15, 0.80, 0.30, 0.50, 0.50, 0.65])
        assert np.argmax(q_a5) != 3, f"ТЕСТ ПФ-УЧИТЕЛЯ 5: пушит 25+ ББ со слабым тузом (Q={q_a5})"

        # 6. Анти-маньяк: мусор 94o в 16 ББ против рейза -> Fold (0)
        q_94 = ask([0.22, 0.0, 0.64, 0.32, 0.33, 0.00, 0.50, 0.50, 0.40, 0.55, 0.30, 0.80, 0.80, 0.30, 0.50, 0.50, 0.40])
        assert np.argmax(q_94) == 0, f"ТЕСТ ПФ-УЧИТЕЛЯ 6: не фолдит 94o на рейз (Q={q_94})"

        # 7. Эксплойт пуша (9 ББ): против фолдящей Скалы EV олл-ина выше, чем против Автоответчика
        q_push_nit = ask([0.48, 1.0, 0.36, 0.25, 0.00, 0.00, 0.50, 0.85, 0.12, 0.85, 0.15, 0.88, 0.85, 0.20, 0.80, 0.75, 0.30])
        q_push_stn = ask([0.48, 1.0, 0.36, 0.25, 0.00, 0.00, 0.50, 0.25, 0.15, 0.15, 0.15, 0.88, 0.85, 0.20, 0.25, 0.75, 0.30])
        assert q_push_nit[3] > q_push_stn[3] + 0.35, f"ТЕСТ ПФ-УЧИТЕЛЯ 7: нет адаптации пуша под фолд-эквити ({q_push_nit[3]:.2f} vs {q_push_stn[3]:.2f})"

        # 8. Уровень 7 (150/300): стек 4 ББ (bb_left=0.16), A9s на ББ против агрессии -> Call или Re-Push (1, 3)
        q_call_4bb = ask([0.68, 0.0, 0.16, 0.43, 0.33, 0.00, 0.50, 0.50, 0.50, 0.50, 0.20, 0.85, 0.85, 0.30, 0.50, 0.88, 0.20])
        assert np.argmax(q_call_4bb) in (1, 3), f"ТЕСТ ПФ-УЧИТЕЛЯ 8: не защищает 4 ББ с A9s (Q={q_call_4bb})"

        # 9. Позиционная осведомленность: на баттоне (dealer=1) стил с K7s выше по EV, чем без позиции
        q_btn = ask([0.52, 1.0, 0.80, 0.25, 0.00, 0.00, 0.50, 0.55, 0.35, 0.55, 0.20, 0.85, 0.85, 0.35, 0.50, 0.45, 0.55])
        q_oop = ask([0.52, 0.0, 0.80, 0.00, 0.00, 0.00, 0.50, 0.55, 0.35, 0.55, 0.20, 0.85, 0.85, 0.35, 0.50, 0.45, 0.55])
        assert np.argmax(q_btn) == 2 and q_btn[2] > q_oop[2] + 0.04, f"ТЕСТ ПФ-УЧИТЕЛЯ 9: не ценит позицию баттона ({q_btn[2]:.2f} vs {q_oop[2]:.2f})"

        # 10. Ловушка (Слоуплей) с AA в глубоком стеке против маньяка vs нита
        q_aa_trap = ask([0.99, 1.0, 1.00, 0.28, 0.33, 0.10, 0.35, 0.20, 0.85, 0.25, 0.15, 0.90, 0.85, 0.85, 0.25, 0.60, 0.30])
        q_aa_nit  = ask([0.99, 1.0, 1.00, 0.28, 0.33, 0.10, 0.50, 0.85, 0.10, 0.80, 0.15, 0.90, 0.85, 0.15, 0.80, 0.60, 0.30])
        assert q_aa_trap[1] > q_aa_nit[1] + 0.15, f"ТЕСТ ПФ-УЧИТЕЛЯ 10: не использует слоуплей с AA против маньяка ({q_aa_trap[1]:.2f} vs {q_aa_nit[1]:.2f})"

def train_preflop(total_samples=550000, teacher_epochs=22, epochs=46, batch_size=2048, lr=0.0045, rl_teacher=None):
    tag = "V10-RL" if rl_teacher is not None else "V10-Nash"
    print(f"\n[Префлоп {tag}] Обучение/дистилляция (Учитель 256->128 -> QAT 48->24->4)...")

    t0 = time.time()
    generate_preflop_batch_v10(16, 42)
    X, Y = generate_preflop_batch_v10(total_samples, 77713)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    perm = np.random.permutation(len(X))
    X, Y = X[perm], Y[perm]
    split = int(len(X) * 0.9)

    train_loader = DataLoader(TensorDataset(torch.from_numpy(X[:split]), torch.from_numpy(Y[:split])), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X[split:]), torch.from_numpy(Y[split:])), batch_size=batch_size * 2, shuffle=False)

    criterion = nn.SmoothL1Loss(beta=0.15)
    ce_criterion = nn.CrossEntropyLoss()

    if rl_teacher is not None:
        teacher = rl_teacher.to(device)
        best_t_acc = 99.0
    else:
        torch.manual_seed(104)
        np.random.seed(104)
        teacher = PreflopTeacher_FP32(17, 256, 128, 4).to(device)
        t_opt = torch.optim.AdamW(teacher.parameters(), lr=0.003, weight_decay=1e-4)
        t_sched = torch.optim.lr_scheduler.CosineAnnealingLR(t_opt, T_max=teacher_epochs, eta_min=1e-4)

        best_t_acc = 0.0
        best_t_state = None
        for ep in range(1, teacher_epochs + 1):
            teacher.train()
            for bx, by in train_loader:
                bx, by = bx.to(device), by.to(device)
                valid_mask = (by > -50.0).float()
                target_safe = torch.clamp(torch.where(by > -50.0, by, torch.full_like(by, -12.0)), -12.0, 6.0)
                t_opt.zero_grad()
                pred = teacher(bx)
                loss_q = (criterion(pred, target_safe) * valid_mask).sum() / valid_mask.sum()
                pred_m = torch.where(by > -50.0, pred, torch.full_like(pred, -50.0))
                loss_ce = ce_criterion(pred_m, by.argmax(dim=1))
                loss = 0.55 * loss_q + 0.45 * loss_ce
                loss.backward()
                t_opt.step()
            t_sched.step()

            teacher.eval()
            corr = 0; tot = 0
            with torch.no_grad():
                for bx, by in val_loader:
                    bx, by = bx.to(device), by.to(device)
                    pred = teacher(bx)
                    pred_m = torch.where(by > -50.0, pred, torch.full_like(pred, -999.0))
                    corr += (pred_m.argmax(dim=1) == by.argmax(dim=1)).sum().item()
                    tot += len(bx)
            t_acc = (corr / tot) * 100.0
            if t_acc > best_t_acc:
                best_t_acc = t_acc
                best_t_state = {k: v.cpu().clone() for k, v in teacher.state_dict().items()}
            print_progress("ПФ-Учитель", ep, teacher_epochs, t0, f"Точность: {t_acc:.2f}%")
        teacher.load_state_dict(best_t_state)

    verify_preflop_teacher(teacher, device)
    print(f"      [OK] Тесты Префлоп-Учителя ({tag}) 10/10 пройдены!")
# ==============================================================================
# ЧАСТЬ 11/20: ДИСТИЛЛЯЦИЯ ПРЕФЛОП-УЧИТЕЛЯ В QAT И ПРОВЕРКА БАЛАНСА
# ==============================================================================

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    t1 = time.time()
    model = PreflopFiLMNet_QAT(kan_f=4, tact_f=10, ctx_f=11, h1_size=48, h2_size=24, out_actions=4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)
    kl_loss_fn = nn.KLDivLoss(reduction='batchmean')
    T_distill = 2.0

    best_acc = 0.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            valid_mask = (by > -50.0).float()
            target_safe = torch.clamp(torch.where(by > -50.0, by, torch.full_like(by, -12.0)), -12.0, 6.0)

            with torch.no_grad():
                t_logits = teacher(bx)
                t_logits_masked = torch.where(by > -50.0, t_logits, torch.full_like(t_logits, -50.0))
                t_probs = torch.softmax(t_logits_masked / T_distill, dim=1)
                teacher_best = t_logits_masked.argmax(dim=1)

            optimizer.zero_grad()
            pred = model(bx)
            loss_q = (criterion(pred, target_safe) * valid_mask).sum() / valid_mask.sum()
            pred_masked = torch.where(by > -50.0, pred, torch.full_like(pred, -50.0))
            loss_ce = ce_criterion(pred_masked, teacher_best if rl_teacher is not None else by.argmax(dim=1))

            s_log_probs = torch.log_softmax(pred_masked / T_distill, dim=1)
            loss_kd = kl_loss_fn(s_log_probs, t_probs) * (T_distill * T_distill)

            min_act_std = pred[:, 1:].std(dim=0).min()
            collapse_pen = torch.relu(0.26 - min_act_std) * 0.45
            logit_reg = (pred_masked * valid_mask).pow(2).mean() * 0.008
            kan_reg = model.kan.smoothness_loss() * 0.10

            if rl_teacher is not None:
                loss = 0.60 * loss_kd + 0.25 * loss_ce + 0.15 * loss_q + collapse_pen + logit_reg + kan_reg
            else:
                loss = 0.72 * loss_kd + 0.28 * loss_ce + collapse_pen + logit_reg + kan_reg
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        correct = 0; total = 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                pred = model(bx)
                pred_m = torch.where(by > -50.0, pred, torch.full_like(pred, -999.0))
                t_m = torch.where(by > -50.0, teacher(bx), torch.full_like(pred, -999.0))
                target_cls = t_m.argmax(dim=1) if rl_teacher is not None else by.argmax(dim=1)
                correct += (pred_m.argmax(dim=1) == target_cls).sum().item()
                total += len(bx)
        acc = (correct / total) * 100.0
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print_progress(f"ПФ-QAT {tag}", epoch, epochs, t1, f"Точность: {acc:.2f}%")

    model.load_state_dict(best_state)
    model.cpu().eval()

    knots_pf = np.clip(np.round(model.kan.knots.detach().numpy() * SCALE), 0, SCALE).astype(np.int32)
    wt1 = np.round(model.fc_tact1.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    bt1 = np.round(model.fc_tact1.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)
    wf = np.round(model.film.fc_gamma.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    bf = np.round(model.film.fc_gamma.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)
    wt2 = np.round(model.fc_tact2.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    bt2 = np.round(model.fc_tact2.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)
    wo = np.round(model.fc_out.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    bo = np.round(model.fc_out.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)

    # --- 5 ПРОВЕРОК INT8-СТУДЕНТА ДЛЯ PICOCALC ---
    aces_vec = np.array([0.98, 1.0, 0.80, 0.35, 0.66, 0.10, 0.50, 0.50, 0.40, 0.50, 0.20, 0.85, 0.85, 0.30, 0.50, 0.70, 0.40], dtype=np.float32)
    assert np.argmax(_eval_preflop_pico_int(aces_vec, knots_pf, wt1, bt1, wf, bf, wt2, bt2, wo, bo)) in (2, 3), "INT8 ПФ-ТЕСТ 1: AA не ставит"

    trash_vec = np.array([0.14, 0.0, 0.80, 0.42, 0.66, -0.20, 0.50, 0.70, 0.20, 0.60, 0.20, 0.85, 0.85, 0.20, 0.70, 0.30, 0.20], dtype=np.float32)
    assert np.argmax(_eval_preflop_pico_int(trash_vec, knots_pf, wt1, bt1, wf, bf, wt2, bt2, wo, bo)) == 0, "INT8 ПФ-ТЕСТ 2: 72o не фолдит"

    push_6bb = np.array([0.72, 1.0, 0.26, 0.25, 0.00, 0.00, 0.50, 0.60, 0.30, 0.65, 0.25, 0.80, 0.80, 0.30, 0.50, 0.82, 0.40], dtype=np.float32)
    assert np.argmax(_eval_preflop_pico_int(push_6bb, knots_pf, wt1, bt1, wf, bf, wt2, bt2, wo, bo)) == 3, "INT8 ПФ-ТЕСТ 3: нет пуша 6.5 ББ с KQo"

    call_4bb = np.array([0.68, 0.0, 0.16, 0.43, 0.33, 0.00, 0.50, 0.50, 0.50, 0.50, 0.20, 0.85, 0.85, 0.30, 0.50, 0.88, 0.20], dtype=np.float32)
    assert np.argmax(_eval_preflop_pico_int(call_4bb, knots_pf, wt1, bt1, wf, bf, wt2, bt2, wo, bo)) in (1, 3), "INT8 ПФ-ТЕСТ 4: не защищает 4 ББ с A9s"

    pf_val_preds = np.array([_eval_preflop_pico_int(row, knots_pf, wt1, bt1, wf, bf, wt2, bt2, wo, bo) for row in X[split:split+3000]])
    pf_chosen = np.argmax(pf_val_preds, axis=1)
    pf_dist = [np.mean(pf_chosen == i) * 100.0 for i in range(4)]
    print(f"      Баланс ПФ-QAT ({tag}): Fold={pf_dist[0]:.1f}%, Call={pf_dist[1]:.1f}%, StdRaise={pf_dist[2]:.1f}%, All-In={pf_dist[3]:.1f}%")
    min_fold_req = 14.0 if rl_teacher is not None else 18.0
    assert 4.0 <= pf_dist[3] <= 26.0, f"ТЕСТ БАЛАНСА ПФ ({tag}) ПРОВАЛЕН: Доля олл-инов {pf_dist[3]:.1f}% вышла за рамки (4..26%)!"
    assert pf_dist[0] >= min_fold_req, f"ТЕСТ БАЛАНСА ПФ ({tag}) ПРОВАЛЕН: Слишком мало фолдов ({pf_dist[0]:.1f}% < {min_fold_req:.1f}%)!"
    assert pf_dist[1] <= 25.0, f"ТЕСТ БАЛАНСА ПФ ({tag}) ПРОВАЛЕН: Слишком много пассивных коллов ({pf_dist[1]:.1f}% > 25.0%)!"

    return (knots_pf, wt1, bt1, wf, bf, wt2, bt2, wo, bo), teacher.cpu()
# ==============================================================================
# ЧАСТЬ 12/20: ПОСТФЛОП-УЧИТЕЛЬ V10 (MDF, ЗАЩИТА ОТ ОВЕРБЕТОВ И ПОЛЯРИЗАЦИЯ)
# ==============================================================================

@njit(inline='always')
def calc_postflop_evs_v10(eq, draw_pot, blocker_score, wetness, pot_odds, spr, street_norm,
                          pf_aggr, raises_norm, momentum, dealer,
                          tight, bluff, fold_p, uncertainty,
                          pressure, initiative, story_cred, self_img,
                          trust_prof, trust_mem, deception, rng_tight, commit, probe_drive):
    oop_eqr_tax = 0.05 if (dealer < 0.5 and draw_pot < 0.08 and 0.32 < eq < 0.68) else 0.0
    eff_eq = min(0.98, max(0.02, eq - oop_eqr_tax + draw_pot * 0.22 * (1.0 - street_norm * 0.55)))
    to_call_pot = pot_odds / max(1e-4, 1.0 - pot_odds) if pot_odds > 0.0 else 0.0
    cur_pot = 1.0 + to_call_pot

    eff_tight = tight * trust_prof + 0.50 * (1.0 - trust_prof)
    eff_bluff = bluff * trust_prof + 0.45 * (1.0 - trust_prof)
    eff_fold = fold_p * trust_prof + 0.45 * (1.0 - trust_prof)

    eff_init = initiative * trust_mem + 0.50 * (1.0 - trust_mem)
    eff_cred = story_cred * trust_mem + 0.70 * (1.0 - trust_mem)

    mom_fe_shift = momentum * 0.05
    mom_catch_shift = -momentum * 0.06
    is_sd_value = (0.38 <= eq <= 0.68) and (draw_pot < 0.05)

    mdf = 1.0 / (1.0 + to_call_pot) if to_call_pot > 0.0 else 1.0
    is_overbet_faced = (to_call_pot >= 1.15)
    is_donk_faced = (to_call_pot > 0.0 and pf_aggr > 0.5 and raises_norm <= 0.35 and street_norm < 0.7)

    # 0. FOLD
    ev_fold = 0.0

    # 1. CHECK / CALL
    pos_bonus = 0.05 if dealer > 0.5 else -0.04
    if to_call_pot <= 0.001:
        trap_bonus = deception * max(0.0, eq - 0.78) * 0.35 * (1.0 - max(0.0, self_img - 0.5))
        protect_need = min(1.0, max(0.0, (eq - 0.25) * 1.6))
        free_card_tax = (0.08 + wetness * 0.14) * (1.0 - street_norm * 0.45) * protect_need
        river_sd_bonus = 0.16 if (street_norm > 0.85 and is_sd_value) else 0.0
        free_check_floor = 0.06 if eq < 0.35 else 0.0
        ev_call = free_check_floor + eq * (0.82 + pos_bonus) + trap_bonus + river_sd_bonus - free_card_tax
    else:
        blocker_catch = blocker_score * 0.11 if street_norm > 0.8 else blocker_score * 0.05
        cred_penalty = max(0.0, 0.62 - eff_cred) * (0.72 if eff_bluff > 0.45 else -0.22)
        catch_gate = min(1.0, max(0.0, (eq - 0.24) * 5.0))
        bluff_catch_boost = (eff_bluff * (0.12 if street_norm > 0.8 else 0.05) + cred_penalty + mom_catch_shift + blocker_catch) * catch_gate

        mdf_anti_exploit = 0.0
        if is_overbet_faced:
            top_percentile_req = 1.0 - max(0.28, mdf)
            if (eq + blocker_score * 0.22) >= top_percentile_req and eff_bluff > 0.48:
                mdf_anti_exploit = 0.14 * (eff_bluff - 0.45) * 2.0 + blocker_score * 0.08
            elif eq < 0.42 and draw_pot < 0.11:
                mdf_anti_exploit = -0.18

        donk_defend = 0.08 if (is_donk_faced and to_call_pot < 0.55 and (eq > 0.45 or draw_pot > 0.10)) else 0.0

        if trust_prof < 0.35 and eq < 0.60 and not is_overbet_faced:
            bluff_catch_boost -= 0.10

        adj_eq = min(0.96, max(0.04, eff_eq + bluff_catch_boost + mdf_anti_exploit + donk_defend + pos_bonus * 0.5))
        implied = draw_pot * (1.0 - eff_fold * 0.7) * min(spr, 0.85) * 0.72 * (1.0 - street_norm * 0.5) if street_norm < 0.85 else 0.0
        ev_call = cur_pot * adj_eq - to_call_pot + implied

    # 2. BET SMALL / MIN-RAISE
    bet_small = min(spr * 10.0, max(to_call_pot * 2.0, 0.45))
    if bet_small <= to_call_pot + 0.05:
        ev_bet_small = -3.5
    else:
        cbet_boost = 0.11 if (pf_aggr > 0.5 and street_norm < 0.4) else (eff_init - 0.5) * 0.14
        img_fe_drop = max(0.0, (self_img - 0.55) * 0.45)
        fe_small = eff_fold * (0.56 - wetness * 0.10) + cbet_boost - raises_norm * 0.24 - img_fe_drop + pos_bonus + mom_fe_shift
        if to_call_pot > 0.0:
            fe_small *= 0.68
        fe_small = min(0.80, max(0.05, fe_small))

        pen_small = (0.35 + eff_tight * 0.30 + rng_tight * 0.25) * (1.0 - img_fe_drop)
        called_eq_small = max(0.04, eff_eq ** (1.0 + pen_small))

        value_extract = max(0.0, eq - 0.55) * (1.0 - eff_fold + img_fe_drop * 0.5) * 0.48
        barrel_brake = max(0.0, (pressure - 0.60) * 0.40)
        pot_ctrl_bonus = 0.14 if (wetness > 0.58 and eff_tight < 0.45 and 0.55 <= eq <= 0.78 and raises_norm == 0.0) else 0.0
        xraise_maniac_tax = max(0.0, (eff_bluff - 0.60) * 0.45) if (to_call_pot == 0.0 and 0.35 <= eq <= 0.68) else 0.0

        has_equity_or_block = (draw_pot >= 0.10) or (blocker_score >= 0.45)
        semibluff_bonus = max(0.0, (draw_pot * 0.42 + blocker_score * 0.14 + deception * 0.10 * max(0.0, 0.45 - eq) - barrel_brake - img_fe_drop * 0.35)) if (street_norm < 0.8 and has_equity_or_block) else 0.0

        probe_bonus = 0.0
        if to_call_pot == 0.0 and raises_norm == 0.0 and street_norm < 0.7 and wetness < 0.48:
            probe_bonus = probe_drive * 0.36 * (1.0 - barrel_brake)

        ev_called_small = (1.0 + bet_small * 2.0) * called_eq_small - bet_small + value_extract + semibluff_bonus - xraise_maniac_tax
        ev_bet_small = max(-3.5, fe_small * cur_pot + (1.0 - fe_small) * ev_called_small + probe_bonus + pot_ctrl_bonus)
        if street_norm > 0.8:
            if eq < 0.28 and blocker_score < 0.45:
                ev_bet_small -= 0.38
            elif is_sd_value:
                ev_bet_small -= 0.22
        else:
            if eq < 0.32 and not has_equity_or_block:
                ev_bet_small -= 0.16

    # 3. BET BIG / OVERBET / ALL-IN
    bet_big = min(spr * 10.0, max(to_call_pot * 3.1, 1.05))
    if spr * 10.0 < to_call_pot + 0.15:
        ev_bet_big = -99.0
    else:
        img_fe_drop = max(0.0, (self_img - 0.55) * 0.45)
        blocker_fe_boost = blocker_score * 0.11 * wetness
        fe_big = eff_fold * (0.62 - wetness * 0.08) + eff_tight * 0.14 + blocker_fe_boost - raises_norm * 0.22 - img_fe_drop + pos_bonus + mom_fe_shift
        if to_call_pot > 0.0:
            fe_big *= 0.75
            if is_overbet_faced and eff_fold > 0.55 and eff_bluff > 0.65:
                fe_big += 0.16
        fe_big = min(0.86, max(0.05, fe_big))

        thin_overbet_tax = (0.75 if street_norm > 0.8 else 0.45) if (eq < 0.76 and draw_pot < 0.11 and spr > 0.25) else 0.0

        pen_big = (0.78 + eff_tight * 0.40 + rng_tight * 0.35 + thin_overbet_tax) * (1.0 - img_fe_drop)
        called_eq_big = max(0.03, eff_eq ** (1.0 + pen_big))

        protect_bonus = (0.12 + wetness * 0.35) * max(0.0, eq - 0.65)
        low_spr_jam_bonus = 0.28 if (spr <= 0.18 and (eq > 0.58 or draw_pot >= 0.15)) else 0.0
        img_value_trap = max(0.0, (self_img - 0.55)) * max(0.0, eq - 0.70) * 0.85
        commit_boost = (commit - 0.5) * 0.28 * max(0.0, eq - 0.52)
        xraise_risk_pen = 0.20 if (wetness > 0.62 and eff_tight < 0.42 and 0.55 <= eq <= 0.78 and raises_norm == 0.0 and spr > 0.30) else 0.0

        river_bluff = 0.0
        if street_norm > 0.8:
            if eq < 0.28:
                if blocker_score >= 0.55 and eff_fold > 0.52 and pressure < 0.70 and img_fe_drop < 0.15:
                    river_bluff = (0.28 + blocker_score * 0.36) * (0.5 + deception * 0.5)
                elif blocker_score < 0.45:
                    river_bluff = -0.40
            elif is_sd_value:
                river_bluff = -0.32
        else:
            if eq < 0.24 and draw_pot < 0.10 and blocker_score < 0.45:
                river_bluff = -0.24

        river_thin_pen = 0.48 if (street_norm > 0.8 and 0.35 <= eq < 0.78 and spr > 0.25) else 0.0
        ev_called_big = (1.0 + bet_big * 2.0) * called_eq_big - bet_big + protect_bonus + commit_boost + img_value_trap + low_spr_jam_bonus - xraise_risk_pen
        ev_bet_big = max(-4.5, fe_big * cur_pot + (1.0 - fe_big) * ev_called_big + river_bluff - river_thin_pen)

    if momentum < -0.5 and eq < 0.28 and street_norm > 0.8 and blocker_score < 0.55:
        ev_bet_big -= 0.15

    return ev_fold, ev_call, ev_bet_small, ev_bet_big
# ==============================================================================
# ЧАСТЬ 13/20: ГЕНЕРАТОР ПОСТФЛОПА V10 И АРХИТЕКТУРА УЧИТЕЛЯ / QAT-СТУДЕНТА
# ==============================================================================

@njit(parallel=True)
def generate_postflop_batch_v10(num_samples, seed_offset):
    X_out = np.zeros((num_samples, 25), dtype=np.float32)
    Y_out = np.zeros((num_samples, 4), dtype=np.float32)

    for idx in prange(num_samples):
        np.random.seed(seed_offset + idx * 1777)

        deck = np.arange(52, dtype=np.int32)
        for i in range(7):
            j = np.random.randint(i, 52)
            tmp = deck[i]; deck[i] = deck[j]; deck[j] = tmp

        c0, c1 = deck[0], deck[1]
        board = deck[2:7]

        street_idx = idx % 3
        b_cnt = 3 + street_idx
        street_norm = 0.33 if street_idx == 0 else (0.66 if street_idx == 1 else 1.00)

        wetness, blocker_score, draw_pot = compute_board_features_numba(c0, c1, board, b_cnt)

        wins = 0.0
        mc_sims = 24
        for sim in range(mc_sims):
            p0_idx = np.random.randint(7, 52)
            p1_idx = np.random.randint(7, 51)
            if p1_idx >= p0_idx:
                p1_idx += 1
            p0, p1 = deck[p0_idx], deck[p1_idx]

            b3 = board[3]
            b4 = board[4]
            if b_cnt == 3:
                r3 = np.random.randint(7, 52)
                while r3 == p0_idx or r3 == p1_idx:
                    r3 = (r3 + 1) if r3 < 51 else 7
                r4 = np.random.randint(7, 52)
                while r4 == p0_idx or r4 == p1_idx or r4 == r3:
                    r4 = (r4 + 1) if r4 < 51 else 7
                b3 = deck[r3]; b4 = deck[r4]
            elif b_cnt == 4:
                r4 = np.random.randint(7, 52)
                while r4 == p0_idx or r4 == p1_idx:
                    r4 = (r4 + 1) if r4 < 51 else 7
                b4 = deck[r4]

            sc_ai = eval_fast7_numba(c0, c1, board[0], board[1], board[2], b3, b4)
            sc_op = eval_fast7_numba(p0, p1, board[0], board[1], board[2], b3, b4)
            if sc_ai > sc_op:
                wins += 1.0
            elif sc_ai == sc_op:
                wins += 0.5
        eq = wins / float(mc_sims)

        # Точное распределение 7 уровней блайндов турнира SNG (1000 vs 1000)
        r_lvl = np.random.random()
        if r_lvl < 0.22: bb_val = 20.0
        elif r_lvl < 0.44: bb_val = 30.0
        elif r_lvl < 0.66: bb_val = 50.0
        elif r_lvl < 0.80: bb_val = 80.0
        elif r_lvl < 0.90: bb_val = 120.0
        elif r_lvl < 0.96: bb_val = 200.0
        else: bb_val = 300.0
        eff_bb = (200.0 + np.random.random() * 1600.0) / bb_val

        r_act = np.random.random()
        if r_act < 0.48:
            pot_odds = 0.0; raises = 0
        elif r_act < 0.84:
            bet_rel = np.random.uniform(0.25, 2.20)
            pot_odds = bet_rel / (1.0 + 2.0 * bet_rel)
            raises = 1
        else:
            bet_rel = np.random.uniform(0.75, 2.50)
            pot_odds = bet_rel / (1.0 + 2.0 * bet_rel)
            raises = 2

        pot_bb = 4.5 + raises * 5.0 + np.random.uniform(0.0, 4.0)
        spr = min(1.0, max(0.05, (eff_bb / pot_bb) / 10.0))

        pf_aggr = 1.0 if (np.random.random() < 0.55) else 0.0
        raises_norm = min(1.0, raises / 3.0)
        momentum = np.random.uniform(-1.0, 1.0)
        dealer = 1.0 if (idx & 1) == 0 else 0.0

        tight = np.random.uniform(0.10, 0.92)
        bluff = np.random.uniform(0.10, 0.90)
        fold_p = np.random.uniform(0.10, 0.90)
        uncertainty = np.random.uniform(0.08, 0.95)

        pressure = np.random.uniform(0.10, 0.95)
        initiative = np.random.uniform(0.10, 0.95)
        story_cred = np.random.uniform(0.15, 0.95)
        self_img = np.random.uniform(0.15, 0.95)

        trust_prof = np.random.uniform(0.15, 0.95)
        trust_mem = np.random.uniform(0.15, 0.95)
        deception = np.random.uniform(0.08, 0.92)
        rng_tight = np.random.uniform(0.12, 0.90)
        commit = np.random.uniform(0.12, 0.92)
        probe_drive = np.random.uniform(0.05, 0.92)

        ev0, ev1, ev2, ev3 = calc_postflop_evs_v10(
            eq, draw_pot, blocker_score, wetness, pot_odds, spr, street_norm,
            pf_aggr, raises_norm, momentum, dealer,
            tight, bluff, fold_p, uncertainty,
            pressure, initiative, story_cred, self_img,
            trust_prof, trust_mem, deception, rng_tight, commit, probe_drive
        )

        X_out[idx, 0] = eq; X_out[idx, 1] = blocker_score; X_out[idx, 2] = wetness
        X_out[idx, 3] = pot_odds; X_out[idx, 4] = spr
        X_out[idx, 5] = draw_pot; X_out[idx, 6] = street_norm; X_out[idx, 7] = pf_aggr
        X_out[idx, 8] = raises_norm; X_out[idx, 9] = momentum; X_out[idx, 10] = dealer

        X_out[idx, 11] = tight; X_out[idx, 12] = bluff; X_out[idx, 13] = fold_p; X_out[idx, 14] = uncertainty
        X_out[idx, 15] = pressure; X_out[idx, 16] = initiative; X_out[idx, 17] = story_cred; X_out[idx, 18] = self_img
        X_out[idx, 19] = trust_prof; X_out[idx, 20] = trust_mem; X_out[idx, 21] = deception
        X_out[idx, 22] = rng_tight; X_out[idx, 23] = commit; X_out[idx, 24] = probe_drive

        Y_out[idx, 0] = ev0; Y_out[idx, 1] = ev1; Y_out[idx, 2] = ev2; Y_out[idx, 3] = ev3

    return X_out, Y_out

class PostflopTeacher_FP32(nn.Module):
    def __init__(self, in_features=25, h1=256, h2=128, out_actions=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, h1),
            nn.GELU(),
            nn.Linear(h1, h2),
            nn.GELU(),
            nn.Linear(h2, out_actions)
        )

    def forward(self, x):
        return self.net(x)

class PostflopKANFiLMNet_QAT(nn.Module):
    def __init__(self, kan_f=5, tact_f=16, ctx_f=14, h1_size=48, h2_size=24, out_actions=4):
        super().__init__()
        self.kan_f = kan_f
        self.tact_f = tact_f
        self.kan = PiecewiseKAN_QAT(kan_f, num_bins=8)
        self.fc_tact1 = QATLinear(tact_f, h1_size, w_std=0.18, b_init=0.25)
        self.film = FiLMBlock_QAT(ctx_f, h1_size)
        self.fc_tact2 = QATLinear(h1_size, h2_size, w_std=0.18, b_init=0.25)
        self.fc_out = QATLinear(h2_size, out_actions, w_std=0.15, b_init=0.0)

    def forward(self, x):
        x_kan_raw = x[:, :self.kan_f]
        x_tact_rest = x[:, self.kan_f:11]
        x_direct_ctx = torch.stack([x[:, 12], x[:, 13], x[:, 17], x[:, 21], x[:, 24]], dim=1)
        x_ctx = x[:, 11:]

        x_kan_mapped = self.kan(x_kan_raw)
        x_tact = torch.cat([x_kan_mapped, x_tact_rest, x_direct_ctx], dim=-1)

        h1 = self.fc_tact1(x_tact, is_output=False)
        h1_mod = self.film(h1, x_ctx)
        h2 = self.fc_tact2(h1_mod, is_output=False)
        return self.fc_out(h2, is_output=True)

def _eval_postflop_pico_int(x_vec, knots_i, wt1, bt1, wf, bf, wt2, bt2, wo, bo):
    """Точный целочисленный аналог PostflopKANFiLMNet_QAT для MMBasic (DecideAIAction)."""
    x_int = np.round(x_vec * SCALE).astype(np.int64)
    x_kan_mapped = eval_kan_pico_int(x_int[:5], knots_i)
    x_direct_ctx = np.array([x_int[12], x_int[13], x_int[17], x_int[21], x_int[24]], dtype=np.int64)
    x_tact = np.concatenate([x_kan_mapped, x_int[5:11], x_direct_ctx])
    x_ctx = x_int[11:]

    z1 = (x_tact @ wt1 + bt1) // SCALE
    h1 = np.clip(z1, 0, SCALE)

    zg = (x_ctx @ wf + bf) // SCALE
    gamma = np.clip(zg, 0, SCALE * 2)

    h1_mod = np.clip((h1 * gamma) // SCALE, 0, SCALE)

    z2 = (h1_mod @ wt2 + bt2) // SCALE
    h2 = np.clip(z2, 0, SCALE)

    q_vals_scaled = h2 @ wo + bo
    return q_vals_scaled / float(SCALE * SCALE)
# ==============================================================================
# ЧАСТЬ 14/20: ВЕРИФИКАЦИЯ И ОБУЧЕНИЕ ПОСТФЛОП-УЧИТЕЛЯ V10 (10 ТЕСТОВ)
# ==============================================================================

def verify_postflop_teacher(teacher, device):
    """10 строгих покерных тестов для FP32 Постфлоп-Учителя."""
    teacher.eval()
    with torch.no_grad():
        def ask(vec):
            x = torch.from_numpy(np.array(vec, dtype=np.float32)).unsqueeze(0).to(device)
            return teacher(x)[0].cpu().numpy()

        # 1. Контбет с топ-парой -> BetSmall или BetBig (2, 3)
        q_cb = ask([0.68, 0.20, 0.15, 0.00, 0.70, 0.00, 0.33, 1.00, 0.00, 0.00, 1.00,
                    0.50, 0.50, 0.50, 0.25, 0.30, 0.80, 0.85, 0.50, 0.85, 0.85, 0.50, 0.50, 0.60, 0.20])
        assert np.argmax(q_cb) in (2, 3), f"ТЕСТ ПОСТ-УЧИТЕЛЯ 1: не ставит контбет (Q={q_cb})"

        # 2. Мусор на ривере без блокеров -> не блефует (0 или 1), а с блокером блеф сильнее
        tr = [0.10, 0.05, 0.75, 0.00, 0.60, 0.00, 1.00, 1.00, 0.00, 0.00, 1.00,
              0.65, 0.25, 0.72, 0.15, 0.35, 0.75, 0.80, 0.45, 0.85, 0.85, 0.75, 0.55, 0.50, 0.10]
        bl = list(tr); bl[1] = 0.88
        q_tr, q_bl = ask(tr), ask(bl)
        assert np.argmax(q_tr) in (0, 1), f"ТЕСТ ПОСТ-УЧИТЕЛЯ 2: блефует мусором без блокеров (Q={q_tr})"
        assert q_bl[3] > q_tr[3] + 0.10, f"ТЕСТ ПОСТ-УЧИТЕЛЯ 2Б: блокер не усилил блеф ({q_bl[3]:.2f} vs {q_tr[3]:.2f})"

        # 3. Воздух на мокром флопе без позиции -> Check (0 или 1)
        q_wfa = ask([0.12, 0.05, 0.80, 0.00, 0.75, 0.00, 0.33, 0.00, 0.00, 0.00, 0.00,
                     0.30, 0.40, 0.30, 0.20, 0.30, 0.50, 0.85, 0.50, 0.85, 0.85, 0.35, 0.50, 0.50, 0.05])
        assert np.argmax(q_wfa) in (0, 1), f"ТЕСТ ПОСТ-УЧИТЕЛЯ 3: ставит с воздухом в мокрый борд (Q={q_wfa})"

        # 4. Средняя пара на ривере -> Check (1) ради шоудаун-велью
        q_mp = ask([0.52, 0.15, 0.40, 0.00, 0.65, 0.00, 1.00, 1.00, 0.00, 0.00, 1.00,
                    0.55, 0.35, 0.50, 0.20, 0.40, 0.65, 0.80, 0.50, 0.85, 0.85, 0.40, 0.55, 0.50, 0.15])
        assert np.argmax(q_mp) == 1, f"ТЕСТ ПОСТ-УЧИТЕЛЯ 4: не чекает среднюю пару на ривере (Q={q_mp})"

        # 5. Флеш-дро на флопе -> не фолдит (1, 2, 3)
        q_fd = ask([0.35, 0.30, 0.55, 0.25, 0.85, 0.16, 0.33, 0.00, 0.33, 0.00, 1.00,
                    0.45, 0.40, 0.35, 0.25, 0.45, 0.35, 0.85, 0.50, 0.85, 0.85, 0.45, 0.45, 0.55, 0.20])
        assert np.argmax(q_fd) in (1, 2, 3), f"ТЕСТ ПОСТ-УЧИТЕЛЯ 5: выкидывает сильное флеш-дро (Q={q_fd})"

        # 6. Защита по MDF против овербет-спамера с блокером -> не фолдит
        q_ob = ask([0.64, 0.78, 0.60, 0.42, 0.50, 0.00, 1.00, 0.00, 0.33, 0.00, 1.00,
                    0.42, 0.85, 0.60, 0.15, 0.80, 0.20, 0.30, 0.50, 0.88, 0.85, 0.55, 0.45, 0.65, 0.20])
        assert np.argmax(q_ob) in (1, 2, 3), f"ТЕСТ ПОСТ-УЧИТЕЛЯ 6: выкидывает блафкетчер по MDF (Q={q_ob})"

        # 7. Велью-бет на ривере против Автоответчика (Calling Station) с топ-парой (eq=0.74)
        q_vb_stn = ask([0.74, 0.25, 0.25, 0.00, 0.60, 0.00, 1.00, 1.00, 0.00, 0.00, 1.00,
                        0.25, 0.15, 0.12, 0.15, 0.30, 0.75, 0.85, 0.50, 0.88, 0.85, 0.25, 0.25, 0.55, 0.20])
        assert np.argmax(q_vb_stn) in (2, 3), f"ТЕСТ ПОСТ-УЧИТЕЛЯ 7: не добирает с автоответчика на ривере (Q={q_vb_stn})"

        # 8. Учет правдоподобности линии (story_cred): против блефера с нелогичной линией EV кола выше
        q_cred_low  = ask([0.55, 0.40, 0.50, 0.33, 0.55, 0.00, 1.00, 0.00, 0.33, 0.00, 1.00,
                           0.35, 0.85, 0.45, 0.15, 0.75, 0.25, 0.15, 0.50, 0.88, 0.88, 0.50, 0.40, 0.60, 0.20])
        q_cred_high = ask([0.55, 0.40, 0.50, 0.33, 0.55, 0.00, 1.00, 0.00, 0.33, 0.00, 1.00,
                           0.75, 0.15, 0.60, 0.15, 0.75, 0.25, 0.92, 0.50, 0.88, 0.88, 0.20, 0.75, 0.60, 0.20])
        assert q_cred_low[1] > q_cred_high[1] + 0.20, f"ТЕСТ ПОСТ-УЧИТЕЛЯ 8: не учитывает story_cred ({q_cred_low[1]:.2f} vs {q_cred_high[1]:.2f})"

        # 9. Низкий SPR (0.12) на позднем уровне турнира с сильным дро (eq=0.52, draw=0.16) -> пуш/ставка (2, 3)
        q_low_spr = ask([0.52, 0.35, 0.45, 0.00, 0.12, 0.16, 0.33, 1.00, 0.00, 0.00, 1.00,
                         0.50, 0.40, 0.55, 0.20, 0.40, 0.75, 0.85, 0.50, 0.85, 0.85, 0.45, 0.50, 0.82, 0.25])
        assert np.argmax(q_low_spr) in (2, 3), f"ТЕСТ ПОСТ-УЧИТЕЛЯ 9: не пушит на низком SPR с сильным комбо-дро (Q={q_low_spr})"

        # 10. Слоуплей натсов (eq=0.94) на сухом флопе против маньяка vs скалы -> чек привлекательнее
        q_nuts_maniac = ask([0.94, 0.20, 0.10, 0.00, 0.85, 0.00, 0.33, 1.00, 0.00, 0.00, 1.00,
                             0.20, 0.88, 0.25, 0.15, 0.30, 0.75, 0.85, 0.35, 0.90, 0.88, 0.85, 0.25, 0.55, 0.15])
        q_nuts_nit    = ask([0.94, 0.20, 0.10, 0.00, 0.85, 0.00, 0.33, 1.00, 0.00, 0.00, 1.00,
                             0.85, 0.10, 0.80, 0.15, 0.30, 0.75, 0.85, 0.50, 0.90, 0.88, 0.15, 0.80, 0.55, 0.15])
        assert q_nuts_maniac[1] > q_nuts_nit[1] + 0.025, f"ТЕСТ ПОСТ-УЧИТЕЛЯ 10: не провоцирует блеф маньяка с натсами ({q_nuts_maniac[1]:.2f} vs {q_nuts_nit[1]:.2f})"

def train_postflop(total_samples=650000, teacher_epochs=24, epochs=50, batch_size=2048, lr=0.004, rl_teacher=None):
    tag = "V10-RL" if rl_teacher is not None else "V10-Base"
    print(f"\n[Постфлоп {tag}] Обучение/дистилляция (Учитель 256->128 -> QAT 48->24->4)...")
    t0 = time.time()
    generate_postflop_batch_v10(16, 42)
    X, Y = generate_postflop_batch_v10(total_samples, 99991)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    perm = np.random.permutation(len(X))
    X, Y = X[perm], Y[perm]
    split = int(len(X) * 0.9)

    train_loader = DataLoader(TensorDataset(torch.from_numpy(X[:split]), torch.from_numpy(Y[:split])), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X[split:]), torch.from_numpy(Y[split:])), batch_size=batch_size * 2, shuffle=False)

    criterion = nn.SmoothL1Loss(beta=0.15)

    if rl_teacher is not None:
        teacher = rl_teacher.to(device)
        best_t_acc = 99.0
    else:
        torch.manual_seed(105)
        np.random.seed(105)
        teacher = PostflopTeacher_FP32(25, 256, 128, 4).to(device)
        t_opt = torch.optim.AdamW(teacher.parameters(), lr=0.003, weight_decay=1e-4)
        t_sched = torch.optim.lr_scheduler.CosineAnnealingLR(t_opt, T_max=teacher_epochs, eta_min=1e-4)

        best_t_acc = 0.0
        best_t_state = None
        for ep in range(1, teacher_epochs + 1):
            teacher.train()
            for bx, by in train_loader:
                bx, by = bx.to(device), by.to(device)
                target_safe = torch.where(by > -50.0, by, torch.full_like(by, -3.5))
                t_opt.zero_grad()
                pred = teacher(bx)
                loss = criterion(pred, target_safe)
                loss.backward()
                t_opt.step()
            t_sched.step()

            teacher.eval()
            corr = 0; tot = 0
            with torch.no_grad():
                for bx, by in val_loader:
                    bx, by = bx.to(device), by.to(device)
                    pred = teacher(bx)
                    pred_m = torch.where(by > -50.0, pred, torch.full_like(pred, -999.0))
                    corr += (pred_m.argmax(dim=1) == by.argmax(dim=1)).sum().item()
                    tot += len(bx)
            t_acc = (corr / tot) * 100.0
            if t_acc > best_t_acc:
                best_t_acc = t_acc
                best_t_state = {k: v.cpu().clone() for k, v in teacher.state_dict().items()}
            print_progress("Пост-Учитель", ep, teacher_epochs, t0, f"Точность: {t_acc:.2f}%")
        teacher.load_state_dict(best_t_state)

    verify_postflop_teacher(teacher, device)
    print(f"      [OK] Тесты Постфлоп-Учителя ({tag}) 10/10 пройдены!")
# ==============================================================================
# ЧАСТЬ 15/20: ДИСТИЛЛЯЦИЯ ПОСТФЛОП-УЧИТЕЛЯ В QAT И ПРОВЕРКА БАЛАНСА
# ==============================================================================

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    t1 = time.time()
    model = PostflopKANFiLMNet_QAT(kan_f=5, tact_f=16, ctx_f=14, h1_size=48, h2_size=24, out_actions=4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)
    kl_loss_fn = nn.KLDivLoss(reduction='batchmean')
    T_distill = 2.0

    best_acc = 0.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            valid_mask = (by > -50.0).float()

            with torch.no_grad():
                t_logits = teacher(bx)
                t_logits_masked = torch.where(by > -50.0, t_logits, torch.full_like(t_logits, -50.0))
                t_probs = torch.softmax(t_logits_masked / T_distill, dim=1)
                teacher_best = t_logits_masked.argmax(dim=1)

            target_student = torch.where(by > -50.0, by, torch.full_like(by, -3.5))
            optimizer.zero_grad()
            pred = model(bx)
            loss_q = criterion(pred, target_student)
            pred_masked = torch.where(by > -50.0, pred, torch.full_like(pred, -50.0))
            loss_ce = F.cross_entropy(pred_masked, teacher_best if rl_teacher is not None else by.argmax(dim=1))

            s_log_probs = torch.log_softmax(pred_masked / T_distill, dim=1)
            loss_kd = kl_loss_fn(s_log_probs, t_probs) * (T_distill * T_distill)

            min_act_std = pred[:, 1:].std(dim=0).min()
            collapse_pen = torch.relu(0.22 - min_act_std) * 0.45
            logit_reg = (pred_masked * valid_mask).pow(2).mean() * 0.03
            kan_reg = model.kan.smoothness_loss() * 0.15

            if rl_teacher is not None:
                loss = 0.60 * loss_kd + 0.25 * loss_ce + 0.15 * loss_q + collapse_pen + logit_reg + kan_reg
            else:
                loss = 0.45 * loss_q + 0.35 * loss_kd + 0.20 * loss_ce + collapse_pen + logit_reg + kan_reg
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        correct = 0; total = 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                pred = model(bx)
                pred_masked = torch.where(by > -50.0, pred, torch.full_like(pred, -999.0))
                t_m = torch.where(by > -50.0, teacher(bx), torch.full_like(pred, -999.0))
                target_cls = t_m.argmax(dim=1) if rl_teacher is not None else by.argmax(dim=1)
                correct += (pred_masked.argmax(dim=1) == target_cls).sum().item()
                total += len(bx)
        acc = (correct / total) * 100.0
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print_progress(f"Пост-QAT {tag}", epoch, epochs, t1, f"Точность: {acc:.2f}%")

    model.load_state_dict(best_state)
    model.cpu().eval()

    knots_i = np.clip(np.round(model.kan.knots.detach().numpy() * SCALE), 0, SCALE).astype(np.int32)
    wt1 = np.round(model.fc_tact1.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    bt1 = np.round(model.fc_tact1.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)
    wf = np.round(model.film.fc_gamma.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    bf = np.round(model.film.fc_gamma.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)
    wt2 = np.round(model.fc_tact2.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    bt2 = np.round(model.fc_tact2.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)
    wo = np.round(model.fc_out.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    bo = np.round(model.fc_out.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)

    # --- 5 ПРОВЕРОК INT8-СТУДЕНТА ДЛЯ PICOCALC ---
    test_cbet = np.array([
        0.68, 0.20, 0.15, 0.00, 0.70, 0.00, 0.33, 1.00, 0.00, 0.00, 1.00,
        0.50, 0.50, 0.50, 0.25, 0.30, 0.80, 0.85, 0.50, 0.85, 0.85, 0.50, 0.50, 0.60, 0.20
    ], dtype=np.float32)
    assert np.argmax(_eval_postflop_pico_int(test_cbet, knots_i, wt1, bt1, wf, bf, wt2, bt2, wo, bo)) in (2, 3), "INT8 ПОСТ-ТЕСТ 1: нет контбета"

    river_trash = np.array([
        0.10, 0.05, 0.75, 0.00, 0.60, 0.00, 1.00, 1.00, 0.00, 0.00, 1.00,
        0.65, 0.25, 0.72, 0.15, 0.35, 0.75, 0.80, 0.45, 0.85, 0.85, 0.75, 0.55, 0.50, 0.10
    ], dtype=np.float32)
    assert np.argmax(_eval_postflop_pico_int(river_trash, knots_i, wt1, bt1, wf, bf, wt2, bt2, wo, bo)) in (0, 1), "INT8 ПОСТ-ТЕСТ 2: блеф мусором без блокеров"

    vb_station = np.array([
        0.74, 0.25, 0.25, 0.00, 0.60, 0.00, 1.00, 1.00, 0.00, 0.00, 1.00,
        0.25, 0.15, 0.12, 0.15, 0.30, 0.75, 0.85, 0.50, 0.88, 0.85, 0.25, 0.25, 0.55, 0.20
    ], dtype=np.float32)
    assert np.argmax(_eval_postflop_pico_int(vb_station, knots_i, wt1, bt1, wf, bf, wt2, bt2, wo, bo)) in (2, 3), "INT8 ПОСТ-ТЕСТ 3: нет добора с автоответчика"

    val_preds = np.array([_eval_postflop_pico_int(row, knots_i, wt1, bt1, wf, bf, wt2, bt2, wo, bo) for row in X[split:split+3000]])
    chosen = np.argmax(val_preds, axis=1)
    dist = [np.mean(chosen == i) * 100.0 for i in range(4)]
    print(f"      Баланс Пост-QAT ({tag}): Fold={dist[0]:.1f}%, Call/Chk={dist[1]:.1f}%, BetSmall={dist[2]:.1f}%, BetBig={dist[3]:.1f}%")
    assert (dist[2] + dist[3]) >= 18.0, f"ТЕСТ БАЛАНСА ПОСТ ({tag}) ПРОВАЛЕН: Слишком пассивный бот ({dist[2]+dist[3]:.1f}% ставок)!"

    return (knots_i, wt1, bt1, wf, bf, wt2, bt2, wo, bo), teacher.cpu()
# ==============================================================================
# ЧАСТЬ 16/20: СИМУЛЯТОР ТУРНИРОВ SNG PICOCALC (MONTE CARLO + 10 АРХЕТИПОВ)
# ==============================================================================

@njit
def mc_equity_weighted_numba(c0, c1, board, b_cnt, rng_tight, pf_aggr, street_raises, sims=32):
    """Точный аналог CalcMonteCarloEquity из MMBasic с фильтрацией диапазона minPfScore."""
    used = np.zeros(52, dtype=np.int8)
    used[c0] = 1
    used[c1] = 1
    for i in range(b_cnt):
        used[board[i]] = 1

    rem = np.empty(52 - 2 - b_cnt, dtype=np.int32)
    rem_cnt = 0
    for c in range(52):
        if used[c] == 0:
            rem[rem_cnt] = c
            rem_cnt += 1

    min_pf_score = 14 + int(rng_tight * 60)
    if pf_aggr == 0:
        min_pf_score += 8
    if street_raises > 0:
        min_pf_score += street_raises * 10
    if min_pf_score > 82:
        min_pf_score = 82

    wins = 0.0
    for _ in range(sims):
        p0 = rem[0]
        p1 = rem[1]
        for _attempt in range(16):
            i0 = np.random.randint(0, rem_cnt)
            i1 = np.random.randint(0, rem_cnt - 1)
            if i1 >= i0:
                i1 += 1
            ca = rem[i0]
            cb = rem[i1]
            is_pair = ((ca % 13) == (cb % 13))
            if PF_SCORE_52[ca, cb] >= min_pf_score or (is_pair and np.random.random() < 0.5) or (np.random.random() < 0.125):
                p0, p1 = ca, cb
                break

        b3 = board[3] if b_cnt >= 4 else np.int32(-1)
        b4 = board[4] if b_cnt >= 5 else np.int32(-1)

        if b_cnt == 3:
            i3 = np.random.randint(0, rem_cnt)
            while rem[i3] == p0 or rem[i3] == p1:
                i3 = (i3 + 1) % rem_cnt
            i4 = np.random.randint(0, rem_cnt)
            while rem[i4] == p0 or rem[i4] == p1 or i4 == i3:
                i4 = (i4 + 1) % rem_cnt
            b3, b4 = rem[i3], rem[i4]
        elif b_cnt == 4:
            i4 = np.random.randint(0, rem_cnt)
            while rem[i4] == p0 or rem[i4] == p1:
                i4 = (i4 + 1) % rem_cnt
            b4 = rem[i4]

        sc_a = eval_fast7_numba(c0, c1, board[0], board[1], board[2], b3, b4)
        sc_b = eval_fast7_numba(p0, p1, board[0], board[1], board[2], b3, b4)
        if sc_a > sc_b:
            wins += 1.0
        elif sc_a == sc_b:
            wins += 0.5
    return wins / float(sims)

@njit
def sim_archetype_policy(arch, street, pf_eq, post_eq, draw_p, call_val, pot, p_stack, can_raise, min_raise_to, p_bet, bb_cur):
    """Симуляция 10 архетипов оппонента с точными ставками и округлением как в PicoCalc."""
    eq = pf_eq if street == 0 else min(0.98, post_eq + draw_p * 0.35)
    pot_odds = call_val / max(1.0, float(pot + call_val))

    act = 1  # 0=Fold, 1=Check/Call, 2=Raise
    target_bet = 0

    if arch == 0:    # 0. Скала (Nit)
        if call_val > 0 and eq < 0.58 + pot_odds * 0.42:
            act = 0
        elif can_raise and eq > 0.80:
            act = 2
            target_bet = p_bet + int((pot + call_val) * 0.85)
    elif arch == 1:  # 1. Маньяк (Maniac)
        if call_val > 0 and eq < 0.22 and np.random.random() < 0.45:
            act = 0
        elif can_raise and np.random.random() < 0.62:
            act = 2
            target_bet = p_bet + int((pot + call_val) * (1.35 if np.random.random() < 0.35 else 0.75))
    elif arch == 2:  # 2. Автоответчик (Calling Station)
        if call_val > 0 and eq < 0.16:
            act = 0
        elif can_raise and eq > 0.88:
            act = 2
            target_bet = p_bet + int((pot + call_val) * 0.65)
    elif arch == 4:  # 4. Блеф-машина на постфлопе
        if call_val > 0 and eq < pot_odds + 0.06:
            act = 0
        elif can_raise and (eq > 0.74 or (street > 0 and eq < 0.30 and np.random.random() < 0.55)):
            act = 2
            target_bet = p_bet + int((pot + call_val) * 0.90)
    elif arch == 5:  # 5. Овербет-спамер
        if call_val > 0 and eq < pot_odds + 0.10:
            act = 0
        elif can_raise and (eq > 0.76 or (street > 0 and np.random.random() < 0.42)):
            act = 2
            target_bet = p_bet + int((pot + call_val) * 1.65)
    elif arch == 7:  # 7. Траппер (слоуплеер)
        if call_val > 0 and eq < 0.42:
            act = 0
        elif can_raise and street == 3 and eq > 0.75:
            act = 2
            target_bet = p_bet + int((pot + call_val) * 1.25)
    elif arch == 8:  # 8. Мин-рейзер / Префлоп-спамер (давит мелкими ставками)
        if call_val > 0 and eq < pot_odds + 0.12:
            act = 0
        elif can_raise and ((street == 0 and np.random.random() < 0.75) or (street == 1 and np.random.random() < 0.60)):
            act = 2
            target_bet = min_raise_to if street == 0 else (p_bet + int((pot + call_val) * 0.35))
    elif arch == 9:  # 9. Ривер-овербеттер / Поляризатор
        if call_val > 0 and eq < pot_odds + 0.07:
            act = 0
        elif can_raise and street == 3 and (eq > 0.80 or (eq < 0.28 and np.random.random() < 0.48)):
            act = 2
            target_bet = p_bet + int((pot + call_val) * 1.80)
    else:            # 3. ТАГ / 6. Хамелеон
        if call_val > 0 and eq < pot_odds + 0.08:
            act = 0
        elif can_raise and (eq > 0.72 or (street > 0 and eq < 0.26 and np.random.random() < 0.25)):
            act = 2
            target_bet = p_bet + int((pot + call_val) * 0.80)

    if act == 2:
        if target_bet < min_raise_to:
            target_bet = min_raise_to
        target_bet = ((target_bet + 5) // 10) * 10
        add_val = target_bet - p_bet
        if add_val > p_stack:
            add_val = p_stack
        if add_val <= call_val:
            act = 1
            add_val = call_val
        return act, add_val
    return act, call_val
# ==============================================================================
# ЧАСТЬ 17А/20: СИМУЛЯТОР ТУРНИРА SNG PICOCALC (ИНИЦИАЛИЗАЦИЯ И РАЗДАЧА)
# ==============================================================================

class PicoCalcTournamentSim:
    """Точный симулятор SNG-турнира PicoCalc (1000 vs 1000, рост блайндов каждые 6 раздач)."""
    BLIND_LEVELS = BLIND_LEVELS

    def __init__(self, prof_w, mem_w, brain_w):
        self.prof_w = prof_w
        self.mem_w = mem_w
        self.brain_w = brain_w

    def _step_liquid(self, x_vec, h, w_tuple):
        w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out = w_tuple
        x_i = np.round(x_vec * SCALE).astype(np.int64)
        z_g = (x_i @ w_in + h @ w_rec + b_gate) // SCALE
        cand = np.clip(z_g, 0, SCALE)
        z_t = (x_i @ w_tau + b_tau) // SCALE
        tau = np.clip(z_t + (SCALE // 2), 16, SCALE)
        h_new = (h * (SCALE - tau) + cand * tau) // SCALE
        y = np.clip((h_new @ w_out + b_out) // SCALE, 0, SCALE)
        return h_new, y / float(SCALE)

    @torch.no_grad()
    def play_tournament_match(self, pf_net, post_net, device, opp_arch=10, temp=1.0, opp_pf=None, opp_post=None, match_seed=None):
        """
        Проигрывает 1 полный турнир 1000 vs 1000 до банкротства в строгом соответствии с poker_62MU5L.bas.
        Если задан match_seed, колода и стартовый дилер фиксируются для группового сравнения GRPO.
        """
        pf_net.eval()
        post_net.eval()
        if opp_pf is not None:
            opp_pf.eval()
            opp_post.eval()

        rng = np.random.RandomState(match_seed) if match_seed is not None else np.random

        p_stack = START_STACK
        ai_stack = START_STACK
        dealer = int(rng.randint(0, 2))
        hand_num = 0
        momentum = 0.0

        prof_h = np.zeros(20, dtype=np.int64)
        mem_h = np.zeros(20, dtype=np.int64)
        brain_h = np.zeros(28, dtype=np.int64)

        vpip_num, vpip_den = 1.5, 3.0
        pfr_num, pfr_den = 0.8, 3.0
        fold_num, fold_den = 1.5, 3.0

        opp_state = np.array([64, 45, 58, 122], dtype=np.float32) / SCALE
        mem_state = np.array([19, 64, 102, 64], dtype=np.float32) / SCALE
        brain_state = np.array([90, 109, 50, 64, 64, 80], dtype=np.float32) / SCALE

        pf_traj, post_traj = [], []
        prof_inputs, mem_inputs, brain_inputs = [], [], []

        while p_stack > 0 and ai_stack > 0 and hand_num < 120:
            hand_num += 1
            lvl = min(6, (hand_num - 1) // HANDS_PER_LVL)
            sb_cur, bb_cur = self.BLIND_LEVELS[lvl]

            cur_arch = opp_arch
            if opp_arch == 6:
                cur_arch = 0 if hand_num < 10 else 1

            start_ai_stack = ai_stack
            deck = rng.permutation(52).astype(np.int32)
            p_card = (int(deck[0]), int(deck[1]))
            ai_card = (int(deck[2]), int(deck[3]))
            board = deck[4:9]

            p_bet, ai_bet, pot = 0, 0, 0
            pf_aggr = -1
            style_shock, mem_shock = 0, 0
            ai_barrels, p_barrels = 0, 0
            prev_wet, wet_int, wet_delta = 15, 15, 0
            is_new_hand = 1.0

            if dealer == 0:
                p_bet = min(sb_cur, p_stack); p_stack -= p_bet
                ai_bet = min(bb_cur, ai_stack); ai_stack -= ai_bet
                cur_turn = 0
            else:
                ai_bet = min(sb_cur, ai_stack); ai_stack -= ai_bet
                p_bet = min(bb_cur, p_stack); p_stack -= p_bet
                cur_turn = 1
            pot = p_bet + ai_bet

            hand_pf_steps = []
            hand_post_steps = []
            st_flag = 0

            for street in range(4):
                if st_flag == 2:
                    break
                if street > 0:
                    p_bet, ai_bet = 0, 0
                    cur_turn = 1 - dealer
                    b_cnt = 2 + street
                    wet_f, blk_f, draw_f = compute_board_features_numba(ai_card[0], ai_card[1], board, b_cnt)
                    wet_int = int(round(wet_f * SCALE))
                    wet_delta = min(110, max(0, wet_int - prev_wet))
                    prev_wet = wet_int
                    if wet_delta >= 38:
                        mem_shock = max(mem_shock, min(SCALE, wet_delta * 2))
                else:
                    b_cnt = 0
                    wet_f, blk_f, draw_f = 0.0, 0.0, 0.0

                raise_step = bb_cur
                min_raise_to = bb_cur if street > 0 else bb_cur * 2
                street_raises = 0

                if not ((p_stack == 0 and ai_stack == 0) or (p_stack == 0 and ai_bet >= p_bet) or (ai_stack == 0 and p_bet >= ai_bet)):
                    moves_cnt = 0
                    while moves_cnt < 8:
                        if cur_turn == 0:  # ХОД ОППОНЕНТА
                            if p_stack == 0:
                                if ai_bet >= p_bet:
                                    break
                                cur_turn = 1
                                moves_cnt += 1
                                continue
                            call_val = max(0, min(p_stack, ai_bet - p_bet))
                            faced_int = min(SCALE, (call_val * SCALE) // max(1, pot + call_val)) if call_val > 0 else 0
                            can_bet = (p_stack > call_val and ai_stack > 0)
                            max_bet_to = min(p_bet + p_stack, ai_bet + ai_stack)

                            if cur_arch == 10 and opp_pf is not None:
                                eff_s = min(p_stack, ai_stack + call_val)
                                po_op = call_val / max(1.0, float(pot + call_val))
                                if street == 0:
                                    sv = np.array([
                                        get_pf_score(p_card[0], p_card[1]), float(1 - dealer),
                                        min(eff_s / float(bb_cur), 25.0) / 25.0, po_op,
                                        min(street_raises, 3) / 3.0, -momentum,
                                        mem_state[3], opp_state[0], opp_state[1], opp_state[2], opp_state[3],
                                        brain_state[0], brain_state[1], brain_state[2], brain_state[3], brain_state[4], brain_state[5]
                                    ], dtype=np.float32)
                                    lg = opp_pf(torch.from_numpy(sv).unsqueeze(0).to(device))[0]
                                else:
                                    w_op, b_op, d_op = compute_board_features_numba(p_card[0], p_card[1], board, b_cnt)
                                    eq_op = mc_equity_weighted_numba(p_card[0], p_card[1], board, b_cnt, 0.5, 1 if pf_aggr == 0 else 0, street_raises, 16)
                                    spr_op = min(1.0, (eff_s / max(1.0, float(pot * 10))))
                                    sv = np.array([
                                        eq_op, b_op, w_op, po_op, spr_op, d_op, street / 3.0, 1.0 if pf_aggr == 0 else 0.0,
                                        min(street_raises, 3) / 3.0, -momentum, float(1 - dealer),
                                        opp_state[0], opp_state[1], opp_state[2], opp_state[3],
                                        mem_state[0], mem_state[1], mem_state[2], mem_state[3],
                                        brain_state[0], brain_state[1], brain_state[2], brain_state[3], brain_state[4], brain_state[5]
                                    ], dtype=np.float32)
                                    lg = opp_post(torch.from_numpy(sv).unsqueeze(0).to(device))[0]
                                msk = torch.ones(4, dtype=torch.bool, device=device)
                                if call_val == 0: msk[0] = False
                                if not can_bet: msk[2] = False; msk[3] = False
                                a_op = int(torch.multinomial(torch.softmax(lg.masked_fill(~msk, -1e9), dim=0), 1).item())
                                if a_op == 0:
                                    act_op, add_val = 0, 0
                                elif a_op == 1:
                                    act_op, add_val = 1, call_val
                                else:
                                    act_op = 2
                                    t_bet = max(int(bb_cur * 2.5), p_bet + int((pot + call_val) * (0.85 if a_op == 2 else 1.25)))
                                    if a_op == 3: t_bet = p_bet + eff_s
                                    t_bet = min(max_bet_to, ((t_bet + 5) // 10) * 10)
                                    add_val = min(p_stack, max(call_val + 1, t_bet - p_bet))
                            else:
                                eq_op_pf = get_pf_score(p_card[0], p_card[1])
                                eq_op_po = mc_equity_weighted_numba(p_card[0], p_card[1], board, b_cnt, 0.5, 1 if pf_aggr == 0 else 0, street_raises, 12) if street > 0 else 0.5
                                act_op, add_val = sim_archetype_policy(cur_arch, street, eq_op_pf, eq_op_po, 0.0, call_val, pot, p_stack, can_bet, min_raise_to, p_bet, bb_cur)

                            if act_op == 0 and call_val > 0:
                                style_shock = int(opp_state[1] * SCALE * 0.3)
                                act_t, btp, bnorm, is_ag = 0.0, 0.0, 0.0, 0.0
                            elif act_op == 1:
                                style_shock = max(0, int(opp_state[1] * SCALE) - 83)
                                btp = min(SCALE, (call_val * SCALE) // max(1, pot + call_val)) / float(SCALE) if call_val > 0 else 0.0
                                bnorm = min(SCALE, (call_val * SCALE) // max(1, pot * 2)) / float(SCALE) if call_val > 0 else 0.0
                                act_t = (51.0 / SCALE) if call_val > 0 else (32.0 / SCALE)
                                is_ag = 0.0
                            else:
                                btp_i = min(SCALE, (add_val * SCALE) // max(1, pot + add_val))
                                bn_i = min(SCALE, (add_val * SCALE) // max(1, pot * 2))
                                act_c = 1.0 if bn_i >= 74 else (96.0 / SCALE)
                                style_shock = min(SCALE, max(0, ((int(opp_state[0]*SCALE) - 58)*14)//10 + ((64 - int(opp_state[1]*SCALE))*6)//10))
                                if mem_state[1]*SCALE > 80 or mem_state[2]*SCALE < 60 or bn_i > 74:
                                    mem_shock = max(mem_shock, min(SCALE, 70 + (bn_i // 2)))
                                act_t, btp, bnorm, is_ag = act_c, btp_i / float(SCALE), bn_i / float(SCALE), 1.0

                            if vpip_den > 12.0: vpip_num *= 0.875; vpip_den *= 0.875
                            if pfr_den > 12.0: pfr_num *= 0.875; pfr_den *= 0.875
                            if fold_den > 12.0: fold_num *= 0.875; fold_den *= 0.875
                            if street == 0:
                                vpip_den += 1.0
                                if act_t * SCALE > 12: vpip_num += 1.0
                                pfr_den += 1.0
                                if is_ag > 0.5: pfr_num += 1.0
                            if faced_int > 0:
                                w_o = min(176, max(80, 192 - faced_int if act_t == 0 else 64 + faced_int)) / 128.0
                                fold_den += w_o
                                if act_t == 0: fold_num += w_o
                            tot_obs = max(0.0, (vpip_den - 3.0) + (fold_den - 3.0))
                            b_unc = 3.0 / (tot_obs + 3.0)
                            surp = min(1.0, abs(1.0 - (fold_num / fold_den)) if act_t == 0 else (abs(1.0 - 0.5*(vpip_num/vpip_den + pfr_num/pfr_den)) if is_ag > 0.5 else 0.15))

                            p_in = np.array([act_t, btp, street/3.0, is_ag, vpip_num/vpip_den, pfr_num/pfr_den, fold_num/fold_den, b_unc, surp, 0.0], dtype=np.float32)
                            prof_inputs.append(p_in)
                            prof_h, opp_state = self._step_liquid(p_in, prof_h, self.prof_w)

                            m_in = np.array([0.0, 0.0 if act_t == 0 else (42.0/SCALE if act_op == 1 else act_t), bnorm, street/3.0, wet_int/float(SCALE), min(1.0, pot/max(1.0, bb_cur*15.0)), min(1.0, street_raises/3.0), float(dealer), is_new_hand, 0.0, 0.0, wet_delta/float(SCALE)], dtype=np.float32)
                            mem_inputs.append(m_in)
                            mem_h, mem_state = self._step_liquid(m_in, mem_h, self.mem_w)
                            is_new_hand = 0.0; wet_delta = 0

                            if act_op == 0 and call_val > 0:
                                ai_stack += pot; pot = 0; st_flag = 2; break
                            elif act_op == 1:
                                p_stack -= call_val; p_bet += call_val; pot += call_val
                            else:
                                p_stack -= add_val; p_bet += add_val; pot += add_val
                                raise_step = max(raise_step, p_bet - ai_bet)
                                min_raise_to = p_bet + raise_step
                                street_raises += 1; p_barrels += 1
                                if street == 0: pf_aggr = 0

                            cur_turn = 1
                        else:  # ХОД БОТА
                            if ai_stack == 0:
                                if p_bet >= ai_bet:
                                    break
                                cur_turn = 0
                                moves_cnt += 1
                                continue
                            call_val = max(0, min(ai_stack, p_bet - ai_bet))
                            if is_new_hand > 0.5 or (street > 0 and p_bet == 0):
                                fs = (style_shock / float(SCALE)) if style_shock >= 35 else 0.0
                                fm = (mem_shock / float(SCALE)) if mem_shock >= 35 else 0.0
                                eff_s = min(ai_stack, p_stack + call_val)
                                b_in = np.array([
                                    opp_state[0], opp_state[1], opp_state[2], opp_state[3],
                                    mem_state[0], mem_state[1], mem_state[2], mem_state[3],
                                    min(1.0, eff_s / max(1.0, bb_cur * 25.0)),
                                    call_val / max(1.0, float(pot + call_val)),
                                    street / 3.0, momentum, fs, fm, fs*0.8, fs*0.7, fm*0.8, fm*0.9
                                ], dtype=np.float32)
                                brain_inputs.append(b_in)
                                brain_h, brain_state = self._step_liquid(b_in, brain_h, self.brain_w)
                                style_shock, mem_shock = 0, 0

                            eff_s = min(ai_stack, p_stack + call_val)
                            po = call_val / max(1.0, float(pot + call_val))
                            can_raise = (eff_s > call_val and p_stack > 0)

                            if street == 0:
                                eq_pf = get_pf_score(ai_card[0], ai_card[1])
                                s_vec = np.array([
                                    eq_pf, float(dealer), min(1.0, eff_s / max(1.0, bb_cur * 25.0)), po,
                                    min(street_raises, 3) / 3.0, momentum,
                                    mem_state[3], opp_state[0], opp_state[1], opp_state[2], opp_state[3],
                                    brain_state[0], brain_state[1], brain_state[2], brain_state[3], brain_state[4], brain_state[5]
                                ], dtype=np.float32)
                                logits = pf_net(torch.from_numpy(s_vec).unsqueeze(0).to(device))[0]
                            else:
                                eq_po = mc_equity_weighted_numba(ai_card[0], ai_card[1], board, b_cnt, brain_state[3], 1 if pf_aggr == 0 else 0, street_raises, 20)
                                spr = min(1.0, eff_s / max(1.0, float(pot * 10)))
                                s_vec = np.array([
                                    eq_po, blk_f, wet_f, po, spr, draw_f, street / 3.0, 1.0 if pf_aggr == 1 else 0.0,
                                    min(street_raises, 3) / 3.0, momentum, float(dealer),
                                    opp_state[0], opp_state[1], opp_state[2], opp_state[3],
                                    mem_state[0], mem_state[1], mem_state[2], mem_state[3],
                                    brain_state[0], brain_state[1], brain_state[2], brain_state[3], brain_state[4], brain_state[5]
                                ], dtype=np.float32)
                                logits = post_net(torch.from_numpy(s_vec).unsqueeze(0).to(device))[0]

                            mask = torch.ones(4, dtype=torch.bool, device=device)
                            if call_val == 0:
                                mask[0] = False
                            if not can_raise:
                                mask[2] = False; mask[3] = False
                            elif street == 0 and eff_s <= call_val + int(bb_cur * 1.5):
                                mask[2] = False

                            probs = torch.softmax(logits.masked_fill(~mask, -1e9) / temp, dim=0)
                            act_ai = int(torch.multinomial(probs, 1).item())

                            if street == 0:
                                limp_trash = (act_ai == 1 and eq_pf < 0.36 and call_val > 0)
                                hand_pf_steps.append([s_vec, act_ai, mask.cpu().numpy(), limp_trash])
                            else:
                                hand_post_steps.append([s_vec, act_ai, mask.cpu().numpy(), 0.0])
                            if act_ai == 0 and call_val > 0:
                                m_in = np.array([1.0, 0.0, 0.0, street/3.0, wet_int/float(SCALE), min(1.0, pot/max(1.0, bb_cur*15.0)), min(1.0, street_raises/3.0), float(dealer), is_new_hand, 0.0, 0.0, wet_delta/float(SCALE)], dtype=np.float32)
                                mem_inputs.append(m_in)
                                mem_h, mem_state = self._step_liquid(m_in, mem_h, self.mem_w)
                                is_new_hand = 0.0; wet_delta = 0
                                p_stack += pot; pot = 0; st_flag = 2; break
                            elif act_ai >= 2 and can_raise:
                                if street == 0:
                                    t_bet = max(int(bb_cur * 2.5), p_bet + int((pot + call_val) * 0.85)) if act_ai == 2 else (ai_bet + eff_s)
                                else:
                                    if act_ai == 2:
                                        if call_val == 0:
                                            sm = 0.45 + (wet_int / 128.0) * 0.15
                                            if eq_po < 0.64 and wet_int < 55:
                                                sm -= brain_state[5] * 0.15
                                            t_bet = int(pot * sm)
                                        else:
                                            t_bet = p_bet * 2 + int((pot + call_val) * 0.25)
                                    else:
                                        sm = 1.30 if (street == 3 and call_val == 0 and (eq_po > 0.75 or blk_f > 0.55)) else 1.05
                                        t_bet = p_bet + int((pot + call_val) * sm)
                                if t_bet < min_raise_to and act_ai != 3:
                                    t_bet = min_raise_to
                                t_bet = ((t_bet + 5) // 10) * 10
                                if t_bet > ai_bet + eff_s:
                                    t_bet = ai_bet + eff_s
                                ai_raise = t_bet - ai_bet
                                if (eff_s - ai_raise) < (pot + ai_raise) // 4:
                                    ai_raise = eff_s
                                if ai_raise > call_val:
                                    max_ai_add = min(ai_stack, (p_bet + p_stack) - ai_bet)
                                    if ai_raise > max_ai_add: ai_raise = max_ai_add
                                    bn_i = min(SCALE, (ai_raise * SCALE) // max(1, pot * 2))
                                    m_in = np.array([1.0, 1.0 if bn_i >= 74 else 96.0/SCALE, bn_i/float(SCALE), street/3.0, wet_int/float(SCALE), min(1.0, pot/max(1.0, bb_cur*15.0)), min(1.0, street_raises/3.0), float(dealer), is_new_hand, 0.0, 0.0, wet_delta/float(SCALE)], dtype=np.float32)
                                    mem_inputs.append(m_in)
                                    mem_h, mem_state = self._step_liquid(m_in, mem_h, self.mem_w)
                                    is_new_hand = 0.0; wet_delta = 0
                                    ai_stack -= ai_raise; ai_bet += ai_raise; pot += ai_raise
                                    raise_step = max(raise_step, ai_bet - p_bet)
                                    min_raise_to = ai_bet + raise_step
                                    street_raises += 1; ai_barrels += 1
                                    if street == 0: pf_aggr = 1
                                else:
                                    act_ai = 1

                            if act_ai == 1:
                                bn_i = min(SCALE, (call_val * SCALE) // max(1, pot * 2))
                                m_in = np.array([1.0, 42.0/SCALE, bn_i/float(SCALE), street/3.0, wet_int/float(SCALE), min(1.0, pot/max(1.0, bb_cur*15.0)), min(1.0, street_raises/3.0), float(dealer), is_new_hand, 0.0, 0.0, wet_delta/float(SCALE)], dtype=np.float32)
                                mem_inputs.append(m_in)
                                mem_h, mem_state = self._step_liquid(m_in, mem_h, self.mem_w)
                                is_new_hand = 0.0; wet_delta = 0
                                ai_stack -= call_val; ai_bet += call_val; pot += call_val

                            cur_turn = 0

                        moves_cnt += 1
                        if p_bet == ai_bet and moves_cnt >= 2:
                            break
                        if p_stack == 0 and ai_bet >= p_bet:
                            break
                        if ai_stack == 0 and p_bet >= ai_bet:
                            break

                    if p_bet > ai_bet:
                        diff = p_bet - ai_bet; p_stack += diff; pot -= diff; p_bet = ai_bet
                    elif ai_bet > p_bet:
                        diff = ai_bet - p_bet; ai_stack += diff; pot -= diff; ai_bet = p_bet

            if st_flag != 2:
                sc_p = eval_fast7_numba(p_card[0], p_card[1], board[0], board[1], board[2], board[3], board[4])
                sc_ai = eval_fast7_numba(ai_card[0], ai_card[1], board[0], board[1], board[2], board[3], board[4])

                sd_str_p = min(SCALE, max(1, int(sc_p / 55000.0)))
                sd_str_ai = min(SCALE, int(sc_ai / 55000.0))

                vpip_b = vpip_num / vpip_den
                pfr_b = pfr_num / pfr_den
                fold_b = fold_num / fold_den
                tot_obs = max(0.0, (vpip_den - 3.0) + (fold_den - 3.0))
                b_unc = 3.0 / (tot_obs + 3.0)
                surp_sd = 0.10
                if p_barrels > 0 or pf_aggr == 0:
                    if sd_str_p < 32:
                        pfr_num = min(pfr_den, pfr_num + 0.6)
                        surp_sd = abs(1.0 - (pfr_num / pfr_den)) * 0.75
                    elif sd_str_p > 80:
                        pfr_num = max(0.1, pfr_num - 0.3)
                else:
                    if sd_str_p > 90:
                        vpip_num = max(0.2, vpip_num - 0.4)
                        surp_sd = abs(1.0 - (vpip_num / vpip_den)) * 0.65
                    elif sd_str_p < 60:
                        vpip_num = min(vpip_den, vpip_num + 0.3)
                p_in_sd = np.array([64.0/SCALE, 0.0, 1.0, 0.0, vpip_num/vpip_den, pfr_num/pfr_den, fold_b, b_unc, min(1.0, surp_sd), sd_str_p/float(SCALE)], dtype=np.float32)
                prof_inputs.append(p_in_sd)
                prof_h, opp_state = self._step_liquid(p_in_sd, prof_h, self.prof_w)

                if p_barrels >= 2:
                    sd_b = 1.0 if sd_str_p < 35 else 0.0
                    sd_n = 1.0 if sd_str_p > 65 else 0.0
                    m_in_p = np.array([0.0, 96.0/SCALE, 64.0/SCALE, 1.0, wet_int/float(SCALE), min(1.0, pot/max(1.0, bb_cur*15.0)), min(1.0, street_raises/3.0), float(dealer), 0.0, sd_b, sd_n, 0.0], dtype=np.float32)
                    mem_inputs.append(m_in_p)
                    mem_h, mem_state = self._step_liquid(m_in_p, mem_h, self.mem_w)

                sd_b_ai = 1.0 if (ai_barrels >= 2 and sd_str_ai < 35 and sc_p > sc_ai) else 0.0
                sd_n_ai = 1.0 if (ai_barrels >= 2 and sd_str_ai > 65) else 0.0
                m_in_ai = np.array([1.0, 96.0/SCALE, 64.0/SCALE, 1.0, wet_int/float(SCALE), min(1.0, pot/max(1.0, bb_cur*15.0)), min(1.0, street_raises/3.0), float(dealer), 0.0, sd_b_ai, sd_n_ai, 0.0], dtype=np.float32)
                mem_inputs.append(m_in_ai)
                mem_h, mem_state = self._step_liquid(m_in_ai, mem_h, self.mem_w)

                if sc_p > sc_ai:
                    p_stack += pot
                elif sc_ai > sc_p:
                    ai_stack += pot
                else:
                    p_stack += pot // 2
                    ai_stack += (pot - pot // 2)
                pot = 0

            hand_delta = (ai_stack - start_ai_stack) / (bb_cur * 10.0)
            momentum = min(1.0, max(-1.0, momentum * 0.65 + hand_delta * 0.35))
            dealer = 1 - dealer

            for sv, av, mv, is_limp_trash in hand_pf_steps:
                step_r = hand_delta - (0.35 if (is_limp_trash and hand_delta < 0.0) else 0.0)
                pf_traj.append([sv, av, mv, step_r])
            for sv, av, mv, _ in hand_post_steps:
                post_traj.append([sv, av, mv, hand_delta])

        match_win = 1.0 if ai_stack > p_stack else (-1.0 if ai_stack < p_stack else 0.0)

        for item in pf_traj:
            item[3] = 0.65 * match_win + 0.35 * np.clip(item[3], -1.5, 1.5)
        for item in post_traj:
            item[3] = 0.65 * match_win + 0.35 * np.clip(item[3], -1.5, 1.5)

        return pf_traj, post_traj, (1 if ai_stack > p_stack else 0), match_win, (prof_inputs, mem_inputs, brain_inputs)
# ==============================================================================
# ЧАСТЬ 19.1/20: ВЕРИФИКАЦИЯ УЧИТЕЛЕЙ V10 (12 ПОКЕРНЫХ ТЕСТОВ)
# ==============================================================================

def verify_teachers_v10(pf_teacher, post_teacher, device):
    """Комплекс из 12 покерных юнит-тестов непосредственно для FP32-Учителей после RL."""
    print("\n[Тест Учителей V10] Проверка покерной логики FP32-Учителей после GRPO + PSRO...")
    pf_teacher.eval()
    post_teacher.eval()

    with torch.no_grad():
        # 1. Префлоп: AA против 3-бета -> агрессия (Raise / All-in)
        aa = torch.tensor([[0.98, 1.0, 0.80, 0.35, 0.66, 0.10, 0.50, 0.50, 0.40, 0.50, 0.20, 0.85, 0.85, 0.30, 0.50, 0.70, 0.40]], device=device)
        q_aa = pf_teacher(aa)[0].cpu().numpy()
        assert np.argmax(q_aa) in (2, 3), f"УЧИТЕЛЬ ПФ ТЕСТ 1 ПРОВАЛЕН: AA не рейзит ({q_aa})"

        # 2. Префлоп: 72o на 3-бет -> строгий фолд
        t72 = torch.tensor([[0.14, 0.0, 0.80, 0.42, 0.66, -0.20, 0.50, 0.70, 0.20, 0.60, 0.20, 0.85, 0.85, 0.20, 0.70, 0.30, 0.20]], device=device)
        q_72 = pf_teacher(t72)[0].cpu().numpy()
        assert np.argmax(q_72) == 0, f"УЧИТЕЛЬ ПФ ТЕСТ 2 ПРОВАЛЕН: 72o не фолдит ({q_72})"

        # 3. Префлоп: короткий стек (6 ББ, L5 60/120) с KQo -> пуш (Act 3)
        p6 = torch.tensor([[0.72, 1.0, 0.24, 0.25, 0.00, 0.00, 0.50, 0.60, 0.30, 0.65, 0.25, 0.80, 0.80, 0.30, 0.50, 0.85, 0.40]], device=device)
        q_p6 = pf_teacher(p6)[0].cpu().numpy()
        assert np.argmax(q_p6) == 3, f"УЧИТЕЛЬ ПФ ТЕСТ 3 ПРОВАЛЕН: Нет пуша в 6 ББ с KQo ({q_p6})"

        # 4. Префлоп: запрет пуша на 45 ББ (L1 10/20) со слабым тузом (A4o)
        d45 = torch.tensor([[0.54, 1.0, 1.00, 0.25, 0.00, 0.00, 0.50, 0.50, 0.45, 0.58, 0.90, 0.15, 0.80, 0.30, 0.50, 0.50, 0.65]], device=device)
        q_d45 = pf_teacher(d45)[0].cpu().numpy()
        assert np.argmax(q_d45) != 3, f"УЧИТЕЛЬ ПФ ТЕСТ 4 ПРОВАЛЕН: Глубокий пуш 45 ББ с A4o ({q_d45})"

        # 5. Префлоп (Нэш L7 150/300): 4 ББ на ББ с A9s против олл-ина -> Call (1)
        c4 = torch.tensor([[0.68, 0.0, 0.16, 0.43, 0.33, 0.00, 0.50, 0.50, 0.50, 0.50, 0.20, 0.85, 0.85, 0.30, 0.50, 0.88, 0.20]], device=device)
        q_c4 = pf_teacher(c4)[0].cpu().numpy()
        assert np.argmax(q_c4) in (1, 3), f"УЧИТЕЛЬ ПФ ТЕСТ 5 ПРОВАЛЕН: Не защищает 4 ББ с A9s ({q_c4})"

        # 6. Префлоп (Нэш L6 100/200): 5 ББ на SB с Q9s -> пуш (Act 3)
        p5 = torch.tensor([[0.60, 1.0, 0.20, 0.25, 0.00, 0.00, 0.50, 0.55, 0.35, 0.55, 0.20, 0.85, 0.85, 0.30, 0.50, 0.86, 0.35]], device=device)
        q_p5 = pf_teacher(p5)[0].cpu().numpy()
        assert np.argmax(q_p5) == 3, f"УЧИТЕЛЬ ПФ ТЕСТ 6 ПРОВАЛЕН: Не пушит 5 ББ с Q9s по Нэшу ({q_p5})"

        # 7. Постфлоп: Контбет на сухом флопе с топ-парой
        cbet = torch.tensor([[0.70, 0.20, 0.15, 0.00, 0.70, 0.00, 0.33, 1.00, 0.00, 0.00, 1.00, 0.50, 0.50, 0.50, 0.25, 0.30, 0.80, 0.85, 0.50, 0.85, 0.85, 0.50, 0.50, 0.60, 0.20]], device=device)
        q_cb = post_teacher(cbet)[0].cpu().numpy()
        assert np.argmax(q_cb) in (2, 3), f"УЧИТЕЛЬ ПОСТ ТЕСТ 7 ПРОВАЛЕН: Нет контбета с топ-парой ({q_cb})"

        # 8. Постфлоп: Мусор на ривере без блокеров -> Чек/Фолд
        r_air = torch.tensor([[0.09, 0.05, 0.75, 0.00, 0.60, 0.00, 1.00, 1.00, 0.00, 0.00, 1.00, 0.65, 0.25, 0.72, 0.15, 0.35, 0.75, 0.80, 0.45, 0.85, 0.85, 0.75, 0.55, 0.50, 0.10]], device=device)
        q_ra = post_teacher(r_air)[0].cpu().numpy()
        assert np.argmax(q_ra) in (0, 1), f"УЧИТЕЛЬ ПОСТ ТЕСТ 8 ПРОВАЛЕН: Блеф без блокеров на ривере ({q_ra})"

        # 9. Постфлоп: Средняя пара на ривере -> Чек (шоудаун-велью)
        r_mp = torch.tensor([[0.52, 0.15, 0.40, 0.00, 0.65, 0.00, 1.00, 1.00, 0.00, 0.00, 1.00, 0.55, 0.35, 0.50, 0.20, 0.40, 0.65, 0.80, 0.50, 0.85, 0.85, 0.40, 0.55, 0.50, 0.15]], device=device)
        q_mp = post_teacher(r_mp)[0].cpu().numpy()
        assert np.argmax(q_mp) == 1, f"УЧИТЕЛЬ ПОСТ ТЕСТ 9 ПРОВАЛЕН: Нет чека со средней парой на ривере ({q_mp})"

        # 10. Постфлоп: Защита по MDF против овербета с блокером
        ob_def = torch.tensor([[0.64, 0.78, 0.60, 0.42, 0.50, 0.00, 1.00, 0.00, 0.33, 0.00, 1.00, 0.42, 0.85, 0.60, 0.15, 0.80, 0.20, 0.30, 0.50, 0.88, 0.85, 0.55, 0.45, 0.65, 0.20]], device=device)
        q_ob = post_teacher(ob_def)[0].cpu().numpy()
        assert np.argmax(q_ob) in (1, 2, 3), f"УЧИТЕЛЬ ПОСТ ТЕСТ 10 ПРОВАЛЕН: Выбросил блафкетчер на овербет ({q_ob})"

        # 11. Постфлоп: Велью-бет против автоответчика на ривере
        vb_stn = torch.tensor([[0.74, 0.25, 0.25, 0.00, 0.60, 0.00, 1.00, 1.00, 0.00, 0.00, 1.00, 0.25, 0.15, 0.12, 0.15, 0.30, 0.75, 0.85, 0.50, 0.88, 0.85, 0.25, 0.25, 0.55, 0.20]], device=device)
        q_vb = post_teacher(vb_stn)[0].cpu().numpy()
        assert np.argmax(q_vb) in (2, 3), f"УЧИТЕЛЬ ПОСТ ТЕСТ 11 ПРОВАЛЕН: Не добирает с автоответчика ({q_vb})"

        # 12. Постфлоп: Низкий SPR (0.12) с сильным флеш-дро -> ставка/пуш
        low_spr = torch.tensor([[0.52, 0.35, 0.45, 0.00, 0.12, 0.16, 0.33, 1.00, 0.00, 0.00, 1.00, 0.50, 0.40, 0.55, 0.20, 0.40, 0.75, 0.85, 0.50, 0.85, 0.85, 0.45, 0.50, 0.82, 0.25]], device=device)
        q_ls = post_teacher(low_spr)[0].cpu().numpy()
        assert np.argmax(q_ls) in (2, 3), f"УЧИТЕЛЬ ПОСТ ТЕСТ 12 ПРОВАЛЕН: Не ставит на низком SPR с дро ({q_ls})"

    print("      Все 12 покерных юнит-тестов Учителей V10 пройдены успешно!")
# ==============================================================================
# ЧАСТЬ 19.2/20: АРЕНА РЕВАНША И СБОР ГРУППОВЫХ ТРАЕКТОРИЙ GRPO + PSRO
# ==============================================================================

def evaluate_arena_v10_vs_base(sim, pf_v10, post_v10, pf_base, post_base, device, num_matches=240):
    """Турнирный матч-реванш V10 против базовой версии в формате 1000 vs 1000 SNG."""
    print(f"\n[Арена V10 vs Base] Запуск контрольного турнира из {num_matches} SNG-матчей...")
    pf_v10_c, post_v10_c = pf_v10.cpu().eval(), post_v10.cpu().eval()
    pf_base_c, post_base_c = pf_base.cpu().eval(), post_base.cpu().eval()
    cpu_dev = torch.device("cpu")
    wins_v10 = 0
    for m in range(num_matches):
        _, _, won, _, _ = sim.play_tournament_match(
            pf_v10_c, post_v10_c, cpu_dev, opp_arch=10, temp=0.75, opp_pf=pf_base_c, opp_post=post_base_c
        )
        wins_v10 += won
    winrate = (wins_v10 / float(num_matches)) * 100.0
    print(f"      Результат турнира: V10 выиграл {wins_v10}/{num_matches} матчей ({winrate:.1f}% винрейт против Base)!")
    return winrate

def _pack_liquid_weights(model):
    """Извлекает целочисленные матрицы весов (SCALE=128) из QAT-модели LiquidNet."""
    m = model.cpu()
    w_in = np.round(m.cell.fc_in.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    w_rec = np.round(m.cell.fc_rec.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b_gate = np.round((m.cell.fc_in.fc.bias.detach().numpy() + m.cell.fc_rec.fc.bias.detach().numpy()) * (SCALE * SCALE)).astype(np.int32)
    w_tau = np.round(m.cell.fc_tau.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b_tau = np.round(m.cell.fc_tau.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)
    w_out = np.round(m.fc_out.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b_out = np.round(m.fc_out.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)
    return (w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)

def run_rl_tournament_training(
    pf_base, post_base, prof_model, mem_model, brain_model,
    rl_epochs=80, groups_per_epoch=14, group_size=4, lr=8e-5
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cpu_dev = torch.device("cpu")

    prof_w = _pack_liquid_weights(prof_model)
    mem_w = _pack_liquid_weights(mem_model)
    brain_w = _pack_liquid_weights(brain_model)
    sim = PicoCalcTournamentSim(prof_w, mem_w, brain_w)

    pf_anchor = PreflopTeacher_FP32(17, 256, 128, 4).to(device)
    pf_anchor.load_state_dict(pf_base.state_dict())
    pf_anchor.eval()

    post_anchor = PostflopTeacher_FP32(25, 256, 128, 4).to(device)
    post_anchor.load_state_dict(post_base.state_dict())
    post_anchor.eval()

    pf_net = PreflopTeacher_FP32(17, 256, 128, 4).to(device)
    pf_net.load_state_dict(pf_base.state_dict())

    post_net = PostflopTeacher_FP32(25, 256, 128, 4).to(device)
    post_net.load_state_dict(post_base.state_dict())

    opt_pf = torch.optim.AdamW(pf_net.parameters(), lr=lr, weight_decay=1e-4)
    opt_post = torch.optim.AdamW(post_net.parameters(), lr=lr, weight_decay=1e-4)

    prof_rl = copy.deepcopy(prof_model).to(device)
    brain_rl = copy.deepcopy(brain_model).to(device)
    prof_anc_state = {k: v.clone().to(device) for k, v in prof_model.state_dict().items()}
    brain_anc_state = {k: v.clone().to(device) for k, v in brain_model.state_dict().items()}
    opt_mem_e2e = torch.optim.AdamW(
        list(prof_rl.parameters()) + list(brain_rl.parameters()), lr=1.2e-5, weight_decay=1e-4
    )

    psro_pool = [
        (copy.deepcopy(pf_anchor).cpu().eval(), copy.deepcopy(post_anchor).cpu().eval())
    ]

    print(f"\n[6/7] Турнирное GRPO + PSRO RL-обучение (SNG 1000 vs 1000, группа G={group_size}, 10 архетипов + PSRO)...")
    t0 = time.time()

    pf_cpu = PreflopTeacher_FP32(17, 256, 128, 4).eval()
    post_cpu = PostflopTeacher_FP32(25, 256, 128, 4).eval()
    league_archs = (1, 3, 4, 5, 6, 7, 8, 9, 0, 2)

    for ep in range(1, rl_epochs + 1):
        base_temp = max(0.85, 1.15 - (ep / rl_epochs) * 0.30)
        pf_batch, post_batch = [], []
        e2e_brain_seqs = []
        ep_wins = 0
        tot_matches = groups_per_epoch * group_size

        pf_cpu.load_state_dict(pf_net.state_dict())
        post_cpu.load_state_dict(post_net.state_dict())

        if ep in (25, 50):
            psro_pool.append((copy.deepcopy(pf_cpu).eval(), copy.deepcopy(post_cpu).eval()))

        for g in range(groups_per_epoch):
            match_seed = 500000 + ep * 1009 + g * 37
            is_psro = (g % 2 == 0)
            arch = 10 if is_psro else league_archs[g % len(league_archs)]
            opp_pf, opp_po = psro_pool[(ep + g) % len(psro_pool)]

            group_results = []
            group_wins = []
            for k in range(group_size):
                t_k = base_temp * (0.90 + 0.07 * k)
                pft, pot, won, m_win, seqs = sim.play_tournament_match(
                    pf_cpu, post_cpu, cpu_dev, opp_arch=arch, temp=t_k,
                    opp_pf=opp_pf, opp_post=opp_po, match_seed=match_seed
                )
                group_results.append((pft, pot, m_win, seqs))
                group_wins.append(won)
                ep_wins += won

            mean_win = float(np.mean(group_wins))
            for pft, pot, m_win, (_, _, b_in_seq) in group_results:
                grpo_adv = (m_win - (mean_win * 2.0 - 1.0))
                for step in pft:
                    step[3] = 0.70 * grpo_adv + 0.30 * step[3]
                    pf_batch.append(step)
                for step in pot:
                    step[3] = 0.70 * grpo_adv + 0.30 * step[3]
                    post_batch.append(step)

                if ep > rl_epochs - 25 and abs(grpo_adv) > 0.15:
                    if len(b_in_seq) >= 4:
                        e2e_brain_seqs.append((np.array(b_in_seq[-16:], dtype=np.float32), grpo_adv))
# ==============================================================================
# ЧАСТЬ 19.3/20: ГРАДИЕНТНОЕ ОБНОВЛЕНИЕ RL И END-TO-END ТЮНИНГ ПАМЯТИ
# ==============================================================================

        # 1. Обновление Префлоп-Учителя (KL-якорь 0.45 сохраняет равновесие Нэша и баланс фолдов)
        if len(pf_batch) > 32:
            pf_net.train()
            bx = torch.from_numpy(np.array([x[0] for x in pf_batch], dtype=np.float32)).to(device)
            ba = torch.from_numpy(np.array([x[1] for x in pf_batch], dtype=np.int64)).to(device)
            bm = torch.from_numpy(np.array([x[2] for x in pf_batch], dtype=np.bool_)).to(device)
            br = torch.from_numpy(np.array([x[3] for x in pf_batch], dtype=np.float32)).to(device)
            br = (br - br.mean()) / (br.std() + 1e-6)

            logits = pf_net(bx).masked_fill(~bm, -1e9)
            log_p = torch.log_softmax(logits, dim=1)
            probs = torch.softmax(logits, dim=1)
            with torch.no_grad():
                anc_p = torch.softmax(pf_anchor(bx).masked_fill(~bm, -1e9), dim=1)

            pg_loss = -(log_p.gather(1, ba.unsqueeze(1)).squeeze(1) * br).mean()
            kl_loss = F.kl_div(log_p, anc_p, reduction="batchmean")
            ent = -(probs * torch.clamp(log_p, -20.0, 0.0)).sum(dim=1).mean()
            loss = pg_loss + 0.45 * kl_loss - 0.015 * ent
            opt_pf.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(pf_net.parameters(), 1.0)
            opt_pf.step()

        # 2. Обновление Постфлоп-Учителя
        if len(post_batch) > 32:
            post_net.train()
            bx = torch.from_numpy(np.array([x[0] for x in post_batch], dtype=np.float32)).to(device)
            ba = torch.from_numpy(np.array([x[1] for x in post_batch], dtype=np.int64)).to(device)
            bm = torch.from_numpy(np.array([x[2] for x in post_batch], dtype=np.bool_)).to(device)
            br = torch.from_numpy(np.array([x[3] for x in post_batch], dtype=np.float32)).to(device)
            br = (br - br.mean()) / (br.std() + 1e-6)

            logits = post_net(bx).masked_fill(~bm, -1e9)
            log_p = torch.log_softmax(logits, dim=1)
            probs = torch.softmax(logits, dim=1)
            with torch.no_grad():
                anc_p = torch.softmax(post_anchor(bx).masked_fill(~bm, -1e9), dim=1)

            pg_loss = -(log_p.gather(1, ba.unsqueeze(1)).squeeze(1) * br).mean()
            kl_loss = F.kl_div(log_p, anc_p, reduction="batchmean")
            ent = -(probs * torch.clamp(log_p, -20.0, 0.0)).sum(dim=1).mean()
            loss = pg_loss + 0.22 * kl_loss - 0.02 * ent
            opt_post.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(post_net.parameters(), 1.0)
            opt_post.step()

        # 3. Сквозной End-to-End тюнинг Психолога и Арбитра (эпохи 56..80)
        if ep > rl_epochs - 25 and len(e2e_brain_seqs) > 8:
            prof_rl.train()
            brain_rl.train()
            opt_mem_e2e.zero_grad()
            e2e_loss = torch.tensor(0.0, device=device)

            for seq_arr, adv in e2e_brain_seqs[:24]:
                t_seq = torch.from_numpy(seq_arr).unsqueeze(0).to(device)
                out_b = brain_rl(t_seq)[:, -1, :]
                e2e_loss = e2e_loss - adv * 0.02 * out_b.mean()

            anchor_pen = torch.tensor(0.0, device=device)
            for name, param in prof_rl.named_parameters():
                anchor_pen = anchor_pen + ((param - prof_anc_state[name]) ** 2).mean()
            for name, param in brain_rl.named_parameters():
                anchor_pen = anchor_pen + ((param - brain_anc_state[name]) ** 2).mean()

            total_e2e = e2e_loss + 2.5 * anchor_pen
            total_e2e.backward()
            torch.nn.utils.clip_grad_norm_(list(prof_rl.parameters()) + list(brain_rl.parameters()), 0.5)
            opt_mem_e2e.step()

            sim.prof_w = _pack_liquid_weights(prof_rl)
            sim.brain_w = _pack_liquid_weights(brain_rl)

        wr = (ep_wins / float(tot_matches)) * 100.0
        print_progress("GRPO+PSRO RL", ep, rl_epochs, t0, f"WinRate лиги: {wr:5.1f}%")

    verify_teachers_v10(pf_net, post_net, device)
    evaluate_arena_v10_vs_base(sim, pf_net, post_net, pf_anchor, post_anchor, device, num_matches=240)

    final_prof_w = _pack_liquid_weights(prof_rl)
    final_brain_w = _pack_liquid_weights(brain_rl)
    return pf_net.cpu().eval(), post_net.cpu().eval(), final_prof_w, final_brain_w
# ==============================================================================
# ЧАСТЬ 20/20: ЭКСПОРТ ВЕСОВ В MMBASIC (100% СООТВЕТСТВИЕ BAS) И MAIN()
# ==============================================================================

def _write_data_array(f, arr, max_line_len=190):
    """Запись весов в DATA с жестким лимитом длины строки <= 190 симв. для PicoMite 7.0."""
    flat = np.asarray(arr).flatten()
    cur_line = "DATA "
    first_in_line = True
    for v in flat:
        token = f"{int(v):d}"
        sep = "" if first_in_line else ", "
        if len(cur_line) + len(sep) + len(token) > max_line_len and not first_in_line:
            f.write(cur_line + "\n")
            cur_line = "DATA " + token
            first_in_line = False
        else:
            cur_line += sep + token
            first_in_line = False
    if not first_in_line:
        f.write(cur_line + "\n")

def export_all_to_basic(prof_w, mem_w, brain_w, pf_w, post_w, filename="poker_nn_weights_v10.bas"):
    # Точное количество чисел, считываемых циклами READ в InitTables (poker.bas):
    # Profiler: 10*20 + 20*20 + 20 + 10*20 + 20 + 20*4 + 4 = 924
    # Memory:   12*20 + 20*20 + 20 + 12*20 + 20 + 20*4 + 4 = 1004
    # Brain:    18*28 + 28*28 + 28 + 18*28 + 28 + 28*6 + 6 = 2022
    # Preflop:  4*9 + 10*48 + 48 + 11*48 + 48 + 48*24 + 24 + 24*4 + 4 = 2416
    # Postflop: 5*9 + 16*48 + 48 + 14*48 + 48 + 48*24 + 24 + 24*4 + 4 = 2857
    expected_counts = {
        "ProfilerNNData": 924,
        "MemoryNNData": 1004,
        "BrainNNData": 2022,
        "PreflopNNData": 2416,
        "PostflopNNData": 2857,
    }
    sections = [
        ("ProfilerNNData", prof_w),
        ("MemoryNNData", mem_w),
        ("BrainNNData", brain_w),
        ("PreflopNNData", pf_w),
        ("PostflopNNData", post_w),
    ]

    total_params = 0
    max_abs_val = 0
    for sec_name, group in sections:
        sec_cnt = sum(np.asarray(arr).size for arr in group)
        assert sec_cnt == expected_counts[sec_name], (
            f"ОШИБКА СОВМЕСТИМОСТИ С BAS ({sec_name}): выгружается {sec_cnt} чисел вместо {expected_counts[sec_name]}!"
        )
        total_params += sec_cnt
        for arr in group:
            cur_max = int(np.max(np.abs(np.asarray(arr))))
            if cur_max > max_abs_val:
                max_abs_val = cur_max

    assert total_params == 9223, f"ОШИБКА ОБЩЕГО ОБЪЕМА ВЕСОВ: {total_params} != 9223!"
    assert max_abs_val < 500000, f"ОШИБКА QAT: Слишком большое значение веса/смещения ({max_abs_val})!"

    with open(filename, "w", encoding="utf-8") as f:
        f.write("' ==========================================================================\n")
        f.write("' NEURO-SYMBOLIC POKER AI V10 WEIGHTS (NASH PUSH/FOLD + GRPO + PSRO + QAT)\n")
        f.write(f"' SCALE = {SCALE} | TOTAL PARAMETERS = {total_params} | MAX LINE LEN <= 190\n")
        f.write("' ==========================================================================\n\n")

        for sec_name, group in sections:
            f.write(f"{sec_name}:\n")
            for arr in group:
                _write_data_array(f, arr)
            f.write("\n")

    max_found_len = 0
    count_nums = 0
    with open(filename, "r", encoding="utf-8") as f:
        for line in f:
            s = line.rstrip("\r\n")
            if len(s) > max_found_len:
                max_found_len = len(s)
            if s.startswith("DATA "):
                count_nums += len(s[5:].split(","))

    assert max_found_len <= 195, f"ОШИБКА ЭКСПОРТА: Найдена строка длиной {max_found_len} символов!"
    assert count_nums == total_params, f"ОШИБКА ЭКСПОРТА: Выгружено {count_nums} чисел вместо {total_params}!"
    print(f"\n[OK] Файл '{filename}' успешно создан и проверен на 100% соответствие poker.bas:")
    print(f"     Всего весов: {count_nums} (924+1004+2022+2416+2857) | Макс. значение: {max_abs_val} | Макс. строка: {max_found_len} симв.")

def main():
    torch.manual_seed(42)
    np.random.seed(42)
    t_start = time.time()
    print("==========================================================================")
    print("  ОБУЧЕНИЕ 5-СЕТЕВОГО ПОКЕРНОГО ИИ V10 (NASH + GRPO + PSRO ДЛЯ PICOCALC)  ")
    print("==========================================================================")

    # Прогрев JIT-функций Numba
    _ = get_pf_score(0, 13)
    _ = get_nash_probs(0, 13, 6.0)
    _ = showdown_win_prob_v10(0, 13, 0.25)
    _ = eval_fast7_numba(0, 1, 2, 3, 4, 5, 6)
    _ = mc_equity_weighted_numba(0, 13, np.array([2, 3, 4, 5, 6], dtype=np.int32), 3, 0.5, 1, 0, 8)

    # Этап 1: Обучение 3 рекуррентных сетей (Психолог, Гиппокамп, Арбитр)
    prof_w_base, prof_model = train_profiler(num_seqs=28000, seq_len=28, epochs=42)
    mem_w_base, mem_model = train_memory(num_seqs=20000, seq_len=32, epochs=38)
    brain_w_base, brain_model = train_brain(num_seqs=20000, seq_len=24, epochs=36)

    # Этап 2: Базовое обучение Учителей V10 с таблицами равновесия Нэша Push/Fold
    pf_w_base, pf_teacher_base = train_preflop(total_samples=550000, teacher_epochs=22, epochs=46)
    post_w_base, post_teacher_base = train_postflop(total_samples=650000, teacher_epochs=24, epochs=50)
    export_all_to_basic(prof_w_base, mem_w_base, brain_w_base, pf_w_base, post_w_base, filename="poker_nn_weights_v10_base.bas")

    # Этап 3: Турнирное GRPO + PSRO RL-обучение (SNG 1000 vs 1000, рост блайндов 6 раздач) + End-to-End тюнинг памяти
    pf_teacher_rl, post_teacher_rl, prof_w_rl, brain_w_rl = run_rl_tournament_training(
        pf_teacher_base, post_teacher_base, prof_model, mem_model, brain_model,
        rl_epochs=80, groups_per_epoch=14, group_size=4, lr=8e-5
    )

    # Этап 4: Финальная дистилляция RL-Учителей V10 в QAT-Студентов (int8) для PicoCalc
    print("\n[7/7] Дистилляция RL-Учителей V10 в компактных int8-Студентов (48 -> 24 -> 4)...")
    pf_w_v10, _ = train_preflop(total_samples=550000, epochs=46, rl_teacher=pf_teacher_rl)
    post_w_v10, _ = train_postflop(total_samples=650000, epochs=50, rl_teacher=post_teacher_rl)

    export_all_to_basic(prof_w_base, mem_w_base, brain_w_base, pf_w_v10, post_w_v10, filename="poker_nn_weights_v10.bas")

    elapsed = time.time() - t_start
    print(f"\nГотово! Полный цикл обучения V10, GRPO+PSRO турниры и все 40+ тестов завершены за {elapsed / 60.0:.1f} мин.")

if __name__ == "__main__":
    main()