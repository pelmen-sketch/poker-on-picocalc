import os
import time
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from numba import njit, prange

# Фиксированная точка для 100% бит-в-бит совпадения с MMBasic на PicoCalc (RP2350)
SCALE = 128

# ==============================================================================
# ЧАСТЬ 1/10: БАЗОВЫЕ КВАНТОВАННЫЕ БЛОКИ (QAT), KAN, FiLM И УТИЛИТЫ
# ==============================================================================

def print_progress(stage, current, total, start_time, extra=""):
    pct = (current / max(1, total)) * 100.0
    bar_len = 24
    filled = int(round(bar_len * current / max(1, total)))
    bar = "█" * filled + "░" * (bar_len - filled)
    elapsed = time.time() - start_time
    eta = (elapsed / max(1, current)) * (total - current) if current > 0 else 0.0
    msg = f"\r  [{stage:<12}] |{bar}| {pct:5.1f}% ({current}/{total}) | {elapsed:4.1f}s (ETA {eta:4.1f}s) {extra}"
    print(msg, end="" if current < total else "\n", flush=True)


def ste_clamp(x, min_v, max_v):
    return (torch.clamp(x, min_v, max_v) - x).detach() + x


def leaky_unit_clamp(x, slope=0.05):
    """Forward строго [0, 1] как на PicoCalc, backward пропускает градиент 0.05 за границами (нет dead neurons)."""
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
    """Точный целочисленный аналог PiecewiseKAN_QAT для MMBasic."""
    out = np.zeros(len(x_int), dtype=np.int64)
    for i in range(len(x_int)):
        v = int(np.clip(x_int[i], 0, SCALE))
        if v >= SCALE:
            out[i] = knots_i[i, 8]
        else:
            b = v >> 4          # 0..7 (128 / 8 = 16)
            rem = v & 15        # 0..15
            k0 = int(knots_i[i, b])
            k1 = int(knots_i[i, b + 1])
            out[i] = k0 + ((k1 - k0) * rem) // 16
    return out


class FiLMBlock_QAT(nn.Module):
    """Feature-wise Linear Modulation (модуляция тактики психологическим контекстом)."""
    def __init__(self, ctx_features, target_features):
        super().__init__()
        self.fc_gamma = QATLinear(ctx_features, target_features, w_std=0.18, b_init=1.0)

    def forward(self, h, x_ctx):
        w_q = ste_clamp(self.fc_gamma.fc.weight, -127.0 / SCALE, 127.0 / SCALE)
        zg = F.linear(x_ctx, w_q, self.fc_gamma.fc.bias)
        gamma = ste_clamp(zg, 0.0, 2.0)
        return leaky_unit_clamp(h * gamma)


# ==============================================================================
# ЧАСТЬ 2/10: БЫСТРЫЙ 7-КАРТОЧНЫЙ ОЦЕНЩИК И КОМБИНАТОРНАЯ МАТЕМАТИКА (NUMBA)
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


@njit(inline='always')
def eval_fast7_numba(c0, c1, b0, b1, b2, b3, b4):
    """Сверхбыстрый 7-карточный оценщик комбинаций (идентичен EvalFast7 в MMBasic)."""
    cards = (c0, c1, b0, b1, b2, b3, b4)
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
    r1, s1 = c1 % 13, c1 // 13
    r2, s2 = c2 % 13, c2 // 13
    hi = max(r1, r2)
    lo = min(r1, r2)
    if hi == lo:
        return min(0.99, 0.50 + (hi / 12.0) * 0.48)
    score = 0.14 + (hi / 12.0) * 0.34 + (lo / 12.0) * 0.18
    if s1 == s2:
        score += 0.07
    gap = hi - lo
    if gap == 1:
        score += 0.05
    elif gap == 2:
        score += 0.03
    elif gap >= 5:
        score -= 0.04
    return min(0.95, max(0.08, score))


@njit(inline='always')
def showdown_win_prob_v6(c1, c2, opp_range_min):
    """
    Реалистичное префлоп-эквити против диапазона оппонента с учетом комбинаторики:
    - Карманные пары (даже мелкие) имеют ~50-54% против двух оверкарт (коинфлип).
    - Одномастные коннекторы хорошо реализуют эквити против широких диапазонов.
    - Доминированные руки (A2o против диапазона тузов) сильно проседают.
    """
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
        # Коинфлип-бонус против диапазона бродвея и оверкарт
        if opp_range_min < 0.55:
            win_p = max(win_p, 0.49 + (hi / 12.0) * 0.34)
        else:
            # Против узкого диапазона (премиум-пары + AK/AQ) мелкие пары под доминацией
            win_p = 0.24 + (hi / 12.0) * 0.56
    else:
        # Штраф за доминацию (слабый кикер при высоком ранге против тайтового диапазона)
        if hi >= 10 and lo <= 6 and opp_range_min > 0.35:
            win_p -= 0.08 * ((opp_range_min - 0.35) / 0.55)
        # Бонус за играбельность одномастных коннекторов
        if is_suited and gap <= 2 and lo >= 4:
            win_p += 0.035

    return min(0.88, max(0.12, win_p))


@njit(inline='always')
def compute_board_features_numba(c0, c1, board, b_cnt):
    """
    Точный расчет wetness, blocker_score и draw_pot по реальным картам
    (логика синхронизирована с CalcBoardWetness и CalcBlockerScore в MMBasic).
    """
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

    # 1. Wetness (мокрота борда)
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

    # 2. Blocker Score (блокеры на натсы)
    blk = 0
    fl_suit = -1
    for s in range(4):
        if b_suit[s] >= 3:
            fl_suit = s
            break

    ai_cards = (c0, c1)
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

    # 3. Draw Potential (флеш-дро и OESD на флопе/терне)
    draw_pot = 0.0
    if b_cnt < 5:
        d_suit = np.zeros(4, dtype=np.int32)
        for s in range(4):
            d_suit[s] = b_suit[s]
        d_suit[c0 // 13] += 1
        d_suit[c1 // 13] += 1
        if d_suit[0] == 4 or d_suit[1] == 4 or d_suit[2] == 4 or d_suit[3] == 4:
            draw_pot += 0.16

        for w in range(10):
            r_bit = (full_msk_w >> w) & 31
            k_run = (r_bit & 1) + ((r_bit >> 1) & 1) + ((r_bit >> 2) & 1) + ((r_bit >> 3) & 1) + ((r_bit >> 4) & 1)
            if k_run == 4:
                draw_pot += 0.12
                break

    return wet_norm, blk_norm, draw_pot
# ==============================================================================
# ЧАСТЬ 3/10: СЕТЬ №1 — БАЙЕСОВСКИЙ АКТИВНЫЙ ПСИХОЛОГ V6 (ProfilerLiquid_QAT: 9->20->4)
# ==============================================================================

@njit(parallel=True)
def generate_profiler_sequences(num_seqs, seq_len=24):
    X_seq = np.zeros((num_seqs, seq_len, 9), dtype=np.float32)
    Y_seq = np.zeros((num_seqs, seq_len, 4), dtype=np.float32)

    for s in prange(num_seqs):
        np.random.seed(10007 + s * 7919)

        arch = s % 7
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
        else:              # 6. Турнирный хамелеон
            t_true, b_true, f_true = np.random.uniform(0.70, 0.88), np.random.uniform(0.10, 0.25), np.random.uniform(0.65, 0.82)

        switch_step = np.random.randint(10, 16) if arch == 6 else 999

        vpip_num, vpip_den = 1.5, 3.0
        pfr_num, pfr_den = 0.8, 3.0
        fold_num, fold_den = 1.5, 3.0

        for t in range(seq_len):
            if t == switch_step:
                t_true = 1.0 - t_true
                b_true = min(0.92, max(0.08, 1.0 - b_true))
                f_true = min(0.88, max(0.12, 1.0 - f_true))

            street = (t % 4) / 3.0
            is_preflop = (t % 4 == 0)
            faced_bet = True if (is_preflop or np.random.random() < 0.75) else False

            r = np.random.random()
            fold_prob = f_true * (0.90 if is_preflop else 1.05)
            aggr_prob = (1.0 - t_true) * 0.45 + b_true * 0.55

            if faced_bet and r < fold_prob * 0.75:
                act_type = 0.0; bet_norm = 0.0; is_aggr = 0.0
            elif r < (fold_prob * 0.75 if faced_bet else 0.0) + (1.0 - aggr_prob) * 0.65:
                if faced_bet:
                    act_type = 0.40; bet_norm = np.random.uniform(0.10, 0.45); is_aggr = 0.0
                else:
                    act_type = 0.25; bet_norm = 0.0; is_aggr = 0.0
            else:
                if arch == 5 and not is_preflop:
                    act_type = 1.0
                    bet_norm = np.random.uniform(1.35, 2.50)
                else:
                    act_type = 1.0 if (np.random.random() < b_true * 0.30 and street > 0.5) else 0.75
                    bet_norm = np.random.uniform(0.45, 1.25) if act_type < 0.9 else np.random.uniform(1.2, 2.5)
                is_aggr = 1.0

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

            if faced_bet:
                fold_den += 1.0
                if act_type < 0.1:
                    fold_num += 1.0

            vpip_b = vpip_num / vpip_den
            pfr_b = pfr_num / pfr_den
            fold_b = fold_num / fold_den

            total_obs = (vpip_den - 3.0) + (fold_den - 3.0)
            bayes_unc = 3.0 / (total_obs + 3.0)

            expected_aggr = 0.5 * vpip_b + 0.5 * pfr_b
            if act_type < 0.1:
                surprise = abs(1.0 - fold_b)
            elif is_aggr > 0.5:
                size_shock = 0.25 if bet_norm > 1.3 else 0.0
                surprise = abs(1.0 - expected_aggr) + size_shock
            else:
                surprise = abs(0.5 - vpip_b) * 0.5

            X_seq[s, t, 0] = act_type
            X_seq[s, t, 1] = min(2.0, bet_norm) / 2.0
            X_seq[s, t, 2] = street
            X_seq[s, t, 3] = is_aggr
            X_seq[s, t, 4] = vpip_b
            X_seq[s, t, 5] = pfr_b
            X_seq[s, t, 6] = fold_b
            X_seq[s, t, 7] = bayes_unc
            X_seq[s, t, 8] = min(1.0, surprise)

            w_obs = 1.0 - bayes_unc
            Y_seq[s, t, 0] = t_true * w_obs + 0.50 * bayes_unc
            Y_seq[s, t, 1] = b_true * w_obs + 0.35 * bayes_unc
            Y_seq[s, t, 2] = f_true * w_obs + 0.45 * bayes_unc
            Y_seq[s, t, 3] = min(0.95, bayes_unc + max(0.0, surprise - 0.55) * 0.45)

    return X_seq, Y_seq
def _eval_liquid_seq_pico_int(x_seq, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out):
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


def train_profiler(num_seqs=24000, seq_len=24, epochs=38, batch_size=256, lr=0.005):
    print("\n[1/5] Обучение Сети №1: Байесовский Психолог V6 (ProfilerLiquid_QAT 9->20->4)...")
    t0 = time.time()
    generate_profiler_sequences(8, 10)
    X, Y = generate_profiler_sequences(num_seqs, seq_len)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = int(num_seqs * 0.9)
    train_loader = DataLoader(TensorDataset(torch.from_numpy(X[:split]), torch.from_numpy(Y[:split])), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X[split:]), torch.from_numpy(Y[split:])), batch_size=batch_size * 2, shuffle=False)

    model = ProfilerLiquid_QAT(in_size=9, hid_size=20, out_size=4).to(device)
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
            # Считаем линейный выход до жесткого clamp, чтобы градиенты не умирали на границах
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
        print_progress("Психолог V6", epoch, epochs, t0, f"Val Loss: {avg_v:.4f}")

    model.load_state_dict(best_state)
    model.cpu().eval()

    w_in = np.round(model.cell.fc_in.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    w_rec = np.round(model.cell.fc_rec.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b_gate = np.round((model.cell.fc_in.fc.bias.detach().numpy() + model.cell.fc_rec.fc.bias.detach().numpy()) * (SCALE * SCALE)).astype(np.int32)
    w_tau = np.round(model.cell.fc_tau.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b_tau = np.round(model.cell.fc_tau.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)
    w_out = np.round(model.fc_out.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b_out = np.round(model.fc_out.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)

    maniac_seq = np.tile(np.array([0.85, 0.65, 0.50, 1.0, 0.85, 0.75, 0.18, 0.15, 0.20], dtype=np.float32), (24, 1))
    nit_seq = np.tile(np.array([0.00, 0.00, 0.20, 0.0, 0.18, 0.12, 0.82, 0.15, 0.15], dtype=np.float32), (24, 1))
    station_seq = np.tile(np.array([0.40, 0.20, 0.40, 0.0, 0.75, 0.14, 0.12, 0.15, 0.15], dtype=np.float32), (24, 1))
    out_m = _eval_liquid_seq_pico_int(maniac_seq, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    out_n = _eval_liquid_seq_pico_int(nit_seq, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    out_s = _eval_liquid_seq_pico_int(station_seq, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]

    assert out_m[1] > out_n[1] + 0.28, f"ТЕСТ ПСИХОЛОГА 1 ПРОВАЛЕН: bluff Маньяка <= Скалы ({out_m[1]:.2f} vs {out_n[1]:.2f})"
    assert out_n[0] > out_m[0] + 0.28, f"ТЕСТ ПСИХОЛОГА 2 ПРОВАЛЕН: tight Скалы <= Маньяка ({out_n[0]:.2f} vs {out_m[0]:.2f})"
    assert out_n[2] > out_s[2] + 0.28, f"ТЕСТ ПСИХОЛОГА 3 ПРОВАЛЕН: fold_p Скалы <= Автоответчика ({out_n[2]:.2f} vs {out_s[2]:.2f})"

    first_hand = np.array([[0.75, 0.50, 0.00, 1.0, 0.55, 0.33, 0.50, 0.88, 0.60]], dtype=np.float32)
    out_1st = _eval_liquid_seq_pico_int(first_hand, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[0]
    assert out_1st[3] > 0.50, f"ТЕСТ ПСИХОЛОГА 4 ПРОВАЛЕН: Низкая неопределенность на 1-й раздаче ({out_1st[3]:.2f})"

    print(f"      Тесты Психолога V6 ОК: Маньяк(bluff={out_m[1]:.2f}), Скала(tight={out_n[0]:.2f}), Автоответчик(fold={out_s[2]:.2f}), 1-я(unc={out_1st[3]:.2f})")
    return w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out
# ==============================================================================
# ЧАСТЬ 4/10: СЕТЬ №2 — ЖИДКИЙ ГИППОКАМП / ПАМЯТЬ РАЗДАЧИ V6 (MemoryLiquid_QAT: 12->20->4)
# ==============================================================================

@njit(parallel=True)
def generate_memory_sequences(num_seqs, seq_len=32):
    X_seq = np.zeros((num_seqs, seq_len, 12), dtype=np.float32)
    Y_seq = np.zeros((num_seqs, seq_len, 4), dtype=np.float32)

    for s in prange(num_seqs):
        np.random.seed(20013 + s * 6151)
        pressure = 0.15
        initiative = 0.50
        cred = 0.80
        self_img = 0.50
        prev_wet = 0.20

        # Чередуем агрессивные, пассивные и смешанные эпизоды для чистого разделения состояний
        mode = s % 3

        for t in range(seq_len):
            is_new_hand = (t % 4 == 0)
            if is_new_hand:
                pressure = 0.15
                initiative = 0.50
                cred = min(0.90, cred + 0.08)
                prev_wet = np.random.uniform(0.08, 0.30)

            actor = 1.0 if ((s + t) % 2 == 0) else 0.0   # 1 = бот, 0 = оппонент
            r_act = np.random.random()
            if mode == 0:
                # Преимущественно пассивный розыгрыш (чеки / мелкие коллы)
                act_type = 0.33 if r_act < 0.80 else 0.70
            elif mode == 1:
                # Преимущественно агрессивный розыгрыш (баррелинг / рейзы)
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
            showdown_bluff = 1.0 if (t % 4 == 3 and act_type > 0.5 and np.random.random() < 0.20) else 0.0
            showdown_nuts = 1.0 if (t % 4 == 3 and act_type > 0.5 and showdown_bluff == 0.0 and np.random.random() < 0.25) else 0.0

            if act_type > 0.5:
                pressure = min(0.96, pressure + 0.24 + bet_sz * 0.15)
                if actor > 0.5:
                    initiative = min(0.95, initiative + 0.28)
                    if showdown_bluff > 0.5:
                        self_img = min(0.95, self_img + 0.32)
                    elif showdown_nuts > 0.5:
                        self_img = max(0.10, self_img - 0.25)
                else:
                    if initiative > 0.65 and street > 0.1:
                        cred = max(0.12, cred - 0.22)
                    initiative = max(0.05, initiative - 0.30)
                    if bet_sz > 1.15 and wetness < 0.38:
                        cred = max(0.10, cred - 0.30)
            else:
                pressure = max(0.08, pressure * 0.72)
                initiative = 0.50 + (initiative - 0.50) * 0.85
                self_img = 0.50 + (self_img - 0.50) * 0.94

            X_seq[s, t, 0] = actor; X_seq[s, t, 1] = act_type; X_seq[s, t, 2] = min(2.0, bet_sz) / 2.0
            X_seq[s, t, 3] = street; X_seq[s, t, 4] = wetness; X_seq[s, t, 5] = pot_norm
            X_seq[s, t, 6] = raises_norm; X_seq[s, t, 7] = in_pos; X_seq[s, t, 8] = 1.0 if is_new_hand else 0.0
            X_seq[s, t, 9] = showdown_bluff; X_seq[s, t, 10] = showdown_nuts; X_seq[s, t, 11] = wet_delta

            Y_seq[s, t, 0] = pressure
            Y_seq[s, t, 1] = initiative
            Y_seq[s, t, 2] = cred
            Y_seq[s, t, 3] = self_img

    return X_seq, Y_seq


def train_memory(num_seqs=18000, seq_len=32, epochs=35, batch_size=256, lr=0.005):
    print("\n[2/5] Обучение Сети №2: Жидкий Гиппокамп / Память V6 (MemoryLiquid_QAT 12->20->4)...")
    t0 = time.time()
    generate_memory_sequences(8, 10)
    X, Y = generate_memory_sequences(num_seqs, seq_len)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = int(num_seqs * 0.9)
    train_loader = DataLoader(TensorDataset(torch.from_numpy(X[:split]), torch.from_numpy(Y[:split])), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X[split:]), torch.from_numpy(Y[split:])), batch_size=batch_size * 2, shuffle=False)

    model = MemoryLiquid_QAT(in_size=12, hid_size=20, out_size=4).to(device)
    with torch.no_grad():
        model.fc_out.fc.bias.fill_(0.05)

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
            pred = model(bx)
            out_weights = torch.tensor([1.5, 1.5, 1.0, 1.5], device=device).view(1, 1, 4)
            loss_mse = (torch.abs(pred - by) * out_weights).mean()
            std_pen = torch.relu(0.10 - pred.std(dim=(0, 1)).mean()) * 0.25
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
        print_progress("Гиппокамп V6", epoch, epochs, t0, f"Val Loss: {avg_v:.4f}")

    model.load_state_dict(best_state)
    model.cpu().eval()

    w_in = np.round(model.cell.fc_in.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    w_rec = np.round(model.cell.fc_rec.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b_gate = np.round((model.cell.fc_in.fc.bias.detach().numpy() + model.cell.fc_rec.fc.bias.detach().numpy()) * (SCALE * SCALE)).astype(np.int32)
    w_tau = np.round(model.cell.fc_tau.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b_tau = np.round(model.cell.fc_tau.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)
    w_out = np.round(model.fc_out.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b_out = np.round(model.fc_out.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)

    # Юнит-тест Памяти: рост pressure и initiative при агрессии бота vs пассивный чек-колл
    agg_bot = np.tile(np.array([1.0, 0.80, 0.60, 0.50, 0.40, 0.65, 0.50, 1.0, 0.0, 0.0, 0.0, 0.10], dtype=np.float32), (8, 1))
    pas_bot = np.tile(np.array([0.0, 0.33, 0.00, 0.50, 0.25, 0.15, 0.00, 1.0, 0.0, 0.0, 0.0, 0.00], dtype=np.float32), (8, 1))
    opp_agg = np.tile(np.array([0.0, 0.80, 0.60, 0.50, 0.40, 0.65, 0.50, 1.0, 0.0, 0.0, 0.0, 0.10], dtype=np.float32), (8, 1))
    m_agg = _eval_liquid_seq_pico_int(agg_bot, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    m_pas = _eval_liquid_seq_pico_int(pas_bot, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    m_opp = _eval_liquid_seq_pico_int(opp_agg, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    assert m_agg[0] > m_pas[0] + 0.25, f"ТЕСТ ПАМЯТИ 1 ПРОВАЛЕН: pressure не растет ({m_agg[0]:.2f} vs {m_pas[0]:.2f})"
    assert m_agg[1] > m_opp[1] + 0.25, f"ТЕСТ ПАМЯТИ 2 ПРОВАЛЕН: initiative не разделяет агрессию бота и оппонента ({m_agg[1]:.2f} vs {m_opp[1]:.2f})"
    print(f"      Тесты Гиппокампа V6 ОК: Pressure({m_agg[0]:.2f} vs {m_pas[0]:.2f}), Initiative({m_agg[1]:.2f} vs {m_opp[1]:.2f})")

    return w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out

# ==============================================================================
# ЧАСТЬ 5/10: СЕТЬ №3 — АРБИТР И ДЕТЕКТОР ШОКОВ V6 (BrainLiquid_QAT: 19->28->6)
# ==============================================================================

@njit(parallel=True)
def generate_brain_sequences(num_seqs, seq_len=24):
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

            # 18 входов: [4 prof, 4 mem, 4 ctx, 2 shocks, 4 deltas]
            X_seq[s, t, 0] = tight; X_seq[s, t, 1] = bluff; X_seq[s, t, 2] = fold_p; X_seq[s, t, 3] = bayes_unc
            X_seq[s, t, 4] = pressure; X_seq[s, t, 5] = init; X_seq[s, t, 6] = cred; X_seq[s, t, 7] = self_img
            X_seq[s, t, 8] = bb_left; X_seq[s, t, 9] = pot_odds; X_seq[s, t, 10] = street; X_seq[s, t, 11] = momentum
            X_seq[s, t, 12] = style_shock; X_seq[s, t, 13] = mem_shock
            X_seq[s, t, 14] = style_shock * 0.8; X_seq[s, t, 15] = style_shock * 0.7
            X_seq[s, t, 16] = mem_shock * 0.8; X_seq[s, t, 17] = mem_shock * 0.9

            # Таргеты [trust_prof, trust_mem, deception, rng_tight, commit, probe_drive]
            trust_prof = max(0.12, min(0.95, (1.0 - bayes_unc) * (1.0 - style_shock * 0.75)))
            trust_mem = max(0.12, min(0.95, 0.86 - mem_shock * 0.68))
            deception = max(0.08, min(0.92, bluff * trust_prof * 0.65 + (1.0 - self_img) * 0.30))
            rng_tight = max(0.12, min(0.92, tight * trust_prof * 0.75 + (1.0 - trust_prof) * 0.25))
            # Турбо-давление при коротком стеке усиливает commit
            turbo_push_pressure = max(0.0, (0.40 - bb_left) * 0.65)
            commit = max(0.15, min(0.95, (1.0 - bb_left) * 0.52 + pressure * 0.32 + turbo_push_pressure))
            probe_drive = max(0.05, min(0.90, fold_p * trust_prof * 0.55 + (1.0 - init) * 0.25))

            Y_seq[s, t, 0] = trust_prof
            Y_seq[s, t, 1] = trust_mem
            Y_seq[s, t, 2] = deception
            Y_seq[s, t, 3] = rng_tight
            Y_seq[s, t, 4] = commit
            Y_seq[s, t, 5] = probe_drive

    return X_seq, Y_seq


def train_brain(num_seqs=16000, seq_len=24, epochs=32, batch_size=256, lr=0.006):
    print("\n[3/5] Обучение Сети №3: Арбитр / Жидкое Сознание V6 (BrainLiquid_QAT 18->28->6)...")
    t0 = time.time()
    generate_brain_sequences(8, 10)
    X, Y = generate_brain_sequences(num_seqs, seq_len)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = int(num_seqs * 0.9)
    train_loader = DataLoader(TensorDataset(torch.from_numpy(X[:split]), torch.from_numpy(Y[:split])), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X[split:]), torch.from_numpy(Y[split:])), batch_size=batch_size * 2, shuffle=False)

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
        print_progress("Арбитр V6", epoch, epochs, t0, f"Val Loss: {avg_v:.4f}")

    model.load_state_dict(best_state)
    model.cpu().eval()

    w_in = np.round(model.cell.fc_in.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    w_rec = np.round(model.cell.fc_rec.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b_gate = np.round((model.cell.fc_in.fc.bias.detach().numpy() + model.cell.fc_rec.fc.bias.detach().numpy()) * (SCALE * SCALE)).astype(np.int32)
    w_tau = np.round(model.cell.fc_tau.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b_tau = np.round(model.cell.fc_tau.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)
    w_out = np.round(model.fc_out.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b_out = np.round(model.fc_out.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)

    # Юнит-тесты Арбитра V6
    calm_seq = np.tile(np.array([0.75, 0.20, 0.65, 0.12, 0.30, 0.40, 0.85, 0.50, 0.70, 0.20, 0.33, 0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), (10, 1))
    shock_seq = calm_seq.copy()
    shock_seq[-1, 3] = 0.85; shock_seq[-1, 12] = 0.85; shock_seq[-1, 14] = 0.70
    out_calm = _eval_liquid_seq_pico_int(calm_seq, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    out_shock = _eval_liquid_seq_pico_int(shock_seq, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    assert out_calm[0] > out_shock[0] + 0.20, f"ТЕСТ АРБИТРА 1 ПРОВАЛЕН: Не снизил доверие при шоке ({out_calm[0]:.2f} vs {out_shock[0]:.2f})"

    short_stack = calm_seq.copy()
    short_stack[-1, 8] = 0.12; short_stack[-1, 4] = 0.85
    out_ss = _eval_liquid_seq_pico_int(short_stack, w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out)[-1]
    assert out_ss[4] > out_calm[4] + 0.15, f"ТЕСТ АРБИТРА 2 ПРОВАЛЕН: Не вырос commit при коротком стеке ({out_ss[4]:.2f} vs {out_calm[4]:.2f})"

    print(f"      Тесты Арбитра V6 ОК: Доверие норма={out_calm[0]:.2f}, шок={out_shock[0]:.2f}, commit(шорт)={out_ss[4]:.2f}")
    return w_in, w_rec, b_gate, w_tau, b_tau, w_out, b_out
# ==============================================================================
# ЧАСТЬ 6/10: СЕТЬ №4 — ПРЕФЛОП-ТАКТИК V6 (PreflopKANFiLMNet_QAT: 4-KAN+6+11->40->4)
# ==============================================================================

class PreflopFiLMNet_QAT(nn.Module):
    def __init__(self, kan_f=4, tact_f=6, ctx_f=11, hid_size=40, out_actions=4):
        super().__init__()
        self.kan_f = kan_f
        self.tact_f = tact_f
        self.kan = PiecewiseKAN_QAT(kan_f, num_bins=8)
        self.fc_tact = QATLinear(tact_f, hid_size, w_std=0.20, b_init=0.15)
        self.film = FiLMBlock_QAT(ctx_f, hid_size)
        self.fc_out = QATLinear(hid_size, out_actions, w_std=0.16, b_init=0.0)

    def forward(self, x):
        # Входы 0, 2, 3, 4 (pf_eq, bb_left, pot_odds, raises) пропускаем через KAN
        x_kan_in = torch.stack([x[:, 0], x[:, 2], x[:, 3], x[:, 4]], dim=1)
        x_kan_out = self.kan(x_kan_in)
        x_tact = torch.stack([x_kan_out[:, 0], x[:, 1], x_kan_out[:, 1], x_kan_out[:, 2], x_kan_out[:, 3], x[:, 5]], dim=1)
        h = self.fc_tact(x_tact, is_output=False)
        h_mod = self.film(h, x[:, self.tact_f:])
        return self.fc_out(h_mod, is_output=True)


def _eval_preflop_pico_int(x_vec, knots_i, wt, bt, wf, bf, wo, bo):
    x_int = np.round(x_vec * SCALE).astype(np.int64)
    k_in = np.array([x_int[0], x_int[2], x_int[3], x_int[4]], dtype=np.int64)
    k_out = eval_kan_pico_int(k_in, knots_i)
    x_tact = np.array([k_out[0], x_int[1], k_out[1], k_out[2], k_out[3], x_int[5]], dtype=np.int64)
    x_ctx = x_int[6:]

    z1 = (x_tact @ wt + bt) // SCALE
    h = np.clip(z1, 0, SCALE)

    zg = (x_ctx @ wf + bf) // SCALE
    gamma = np.clip(zg, 0, SCALE * 2)

    h_mod = np.clip((h * gamma) // SCALE, 0, SCALE)
    q_vals_scaled = h_mod @ wo + bo
    return q_vals_scaled / float(SCALE * SCALE)


@njit(parallel=True)
def generate_preflop_batch(num_samples, seed_offset):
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
        is_pair_ai = (r1 == r2)
        has_blocker = (r1 >= 11 or r2 >= 11)
        pf_eq = get_pf_score(c1, c2)

        dealer = 1.0 if (idx & 1) == 0 else 0.0
        bb_left = np.random.uniform(2.5, 11.0) if np.random.random() < 0.42 else np.random.uniform(11.0, 35.0)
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

        scen = np.random.randint(0, 5)
        if scen == 0 and dealer == 1.0:
            pot = 1.5; to_call = min(bb_left, 0.5); raises = 0
            opp_range_min = 0.08
        elif scen == 1 and dealer == 0.0:
            pot = 2.0; to_call = 0.0; raises = 0
            opp_range_min = 0.12 + tight * 0.24 * trust_prof
        elif scen == 2:
            open_sz = min(bb_left + 0.5, np.random.uniform(2.2, 3.2))
            pot = 1.0 + open_sz
            to_call = min(bb_left, open_sz - (0.5 if dealer == 1.0 else 1.0))
            raises = 1
            opp_range_min = 0.18 + (tight * 0.36 - bluff * 0.16) * trust_prof + rng_tight * 0.12
        elif scen == 3:
            three_bet = min(bb_left + 2.0, np.random.uniform(6.0, 13.0))
            pot = 2.5 + three_bet
            to_call = min(bb_left, three_bet - 2.5)
            raises = 2
            opp_range_min = 0.38 + (tight * 0.34 - bluff * 0.18) * trust_prof + rng_tight * 0.18
        else:
            four_bet = min(bb_left + 6.0, np.random.uniform(14.0, 24.0))
            pot = 7.5 + four_bet
            to_call = min(bb_left, four_bet - 7.5)
            raises = 3
            opp_range_min = 0.54 + (tight * 0.28 - bluff * 0.20) * trust_prof + rng_tight * 0.15

        opp_range_min = min(0.90, max(0.08, opp_range_min))
        pot_odds = to_call / (pot + to_call) if (pot + to_call) > 0.0 else 0.0

        win_eq = showdown_win_prob_v6(c1, c2, opp_range_min)
        if dealer == 1.0:
            win_eq = min(0.92, win_eq + 0.025)

        ev_fold = 0.0

        # 1. CALL
        trap_call_bonus = deception * max(0.0, pf_eq - 0.90) * 0.85 if raises <= 2 else 0.0
        eqr = 0.85 + (0.05 if dealer == 1.0 else -0.07) - bluff * 0.12 * trust_prof
        if raises == 0 and to_call > 0.0:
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

        # 2. STD RAISE / 3-BET / 4-BET
        if bb_left <= to_call + 1.5 or (bb_left < 8.5 and raises >= 1):
            ev_std_raise = -99.0
        elif raises >= 2 and pf_eq < 0.52 and not has_blocker:
            ev_std_raise = -6.50 if pf_eq < 0.35 else -3.50
        else:
            std_add = min(bb_left, max(to_call + 1.5, pot * 0.85))
            base_fe = 0.68 if raises == 0 else (0.50 if raises == 1 else 0.30)
            img_fe_mod = max(0.0, (self_img - 0.5) * 0.35)
            fe_std = (fold_p * (base_fe - opp_range_min * 0.35) + tight * 0.22 - bluff * 0.10) * trust_prof + 0.25 * (1.0 - trust_prof) - img_fe_mod
            if raises >= 2:
                fe_std *= 0.40
            fe_std = min(0.84, max(0.05, fe_std))

            called_range_min = min(0.94, opp_range_min + 0.14 - img_fe_mod * 0.20)
            win_when_called = showdown_win_prob_v6(c1, c2, called_range_min)
            deception_bluff = deception * max(0.0, 0.55 - pf_eq) * 0.55 if (raises == 0 and self_img < 0.65) else 0.0

            blocker_3bet = 0.0
            if raises == 1 and has_blocker and (0.50 <= pf_eq <= 0.72) and (tight * trust_prof > 0.56) and bb_left > 14.0:
                blocker_3bet = 0.36 * fold_p

            playable_probe = (0.48 <= pf_eq <= 0.74) and (raises <= 1) and (bb_left > 10.0)
            probe_bonus = probe_drive * 0.32 if playable_probe else 0.0

            initiative_bonus = (0.34 if dealer == 1.0 else 0.22) + commit * 0.22
            ev_when_called = (pot + std_add * 2.0) * win_when_called - std_add + initiative_bonus
            ev_std_raise = fe_std * pot + (1.0 - fe_std) * ev_when_called + deception_bluff + probe_bonus + blocker_3bet
            if raises >= 2 and pf_eq < 0.65:
                ev_std_raise -= 1.80

        # 3. ALL-IN
        if bb_left <= to_call + 0.15:
            ev_allin = -99.0
        elif raises >= 2 and pf_eq < 0.48:
            ev_allin = -4.50
        else:
            push_amt = bb_left
            stack_pressure = 1.12 if bb_left <= 11.0 else 0.65
            fe_push = ((fold_p * 0.56 + tight * 0.32 - opp_range_min * 0.28) * trust_prof + 0.20 * (1.0 - trust_prof)) * stack_pressure
            if raises >= 2:
                fe_push *= 0.50
            fe_push = min(0.86, max(0.06, fe_push))

            call_allin_min = min(0.95, max(0.32, 0.42 + (tight * 0.25 + fold_p * 0.15) * trust_prof + rng_tight * 0.12 - (0.14 if bb_left < 8.0 else 0.0)))
            win_allin = showdown_win_prob_v6(c1, c2, call_allin_min)
            commit_bonus = (commit - 0.5) * 0.38
            ev_called_allin = (pot + push_amt * 2.0) * win_allin - push_amt + commit_bonus
            ev_allin = fe_push * pot + (1.0 - fe_push) * ev_called_allin

        if momentum < -0.45 and bb_left < 9.0 and pf_eq > 0.52:
            ev_allin += 0.20

        X_out[idx, 0] = pf_eq; X_out[idx, 1] = dealer; X_out[idx, 2] = min(bb_left, 25.0) / 25.0
        X_out[idx, 3] = pot_odds; X_out[idx, 4] = min(float(raises), 3.0) / 3.0; X_out[idx, 5] = momentum
        X_out[idx, 6] = self_img; X_out[idx, 7] = tight; X_out[idx, 8] = bluff
        X_out[idx, 9] = fold_p; X_out[idx, 10] = uncertainty; X_out[idx, 11] = trust_prof
        X_out[idx, 12] = trust_mem; X_out[idx, 13] = deception; X_out[idx, 14] = rng_tight
        X_out[idx, 15] = commit; X_out[idx, 16] = probe_drive

        Y_out[idx, 0] = ev_fold; Y_out[idx, 1] = ev_call; Y_out[idx, 2] = ev_std_raise; Y_out[idx, 3] = ev_allin

    return X_out, Y_out
def train_preflop(total_samples=500000, epochs=44, batch_size=2048, lr=0.0045):
    print("\n[4/5] Обучение Сети №4: Префлоп-Тактик V6 (PreflopFiLMNet_QAT 4-KAN+6+11->40->4)...")
    t0 = time.time()
    generate_preflop_batch(16, 42)
    X, Y = generate_preflop_batch(total_samples, 77713)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    perm = np.random.permutation(len(X))
    X, Y = X[perm], Y[perm]
    split = int(len(X) * 0.9)

    train_loader = DataLoader(TensorDataset(torch.from_numpy(X[:split]), torch.from_numpy(Y[:split])), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X[split:]), torch.from_numpy(Y[split:])), batch_size=batch_size * 2, shuffle=False)
    torch.manual_seed(104)
    np.random.seed(104)
    model = PreflopFiLMNet_QAT(kan_f=4, tact_f=6, ctx_f=11, hid_size=40, out_actions=4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)
    criterion = nn.SmoothL1Loss(beta=0.15)
    ce_criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            valid_mask = (by > -50.0).float()
            target_safe = torch.where(by > -50.0, by, torch.zeros_like(by))

            optimizer.zero_grad()
            pred = model(bx)
            loss_q = (criterion(pred, target_safe) * valid_mask).sum() / valid_mask.sum()

            pred_masked = torch.where(by > -50.0, pred, torch.full_like(pred, -50.0))
            best_act = by.argmax(dim=1)
            loss_ce = ce_criterion(pred_masked, best_act)

            act_std = pred[:, 1:].std(dim=0).mean()
            collapse_pen = torch.relu(0.16 - act_std) * 0.20
            logit_reg = (pred_masked * valid_mask).pow(2).mean() * 0.015
            kan_reg = model.kan.smoothness_loss() * 0.12

            loss = 0.65 * loss_q + 0.35 * loss_ce + collapse_pen + logit_reg + kan_reg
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
                correct += (pred_m.argmax(dim=1) == by.argmax(dim=1)).sum().item()
                total += len(bx)
        acc = (correct / total) * 100.0
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print_progress("Префлоп V6", epoch, epochs, t0, f"Точность: {acc:.2f}%")

    model.load_state_dict(best_state)
    model.cpu().eval()

    knots_pf = np.clip(np.round(model.kan.knots.detach().numpy() * SCALE), 0, SCALE).astype(np.int32)
    wt = np.round(model.fc_tact.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    bt = np.round(model.fc_tact.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)
    wf = np.round(model.film.fc_gamma.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    bf = np.round(model.film.fc_gamma.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)
    wo = np.round(model.fc_out.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    bo = np.round(model.fc_out.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)

    # Юнит-тесты Префлопа V6
    aces_vec = np.array([0.98, 1.0, 0.80, 0.35, 0.66, 0.10, 0.50, 0.50, 0.40, 0.50, 0.20, 0.85, 0.85, 0.30, 0.50, 0.70, 0.40], dtype=np.float32)
    q_aa = _eval_preflop_pico_int(aces_vec, knots_pf, wt, bt, wf, bf, wo, bo)
    assert np.argmax(q_aa) in (2, 3), f"ТЕСТ ПРЕФЛОПА 1 ПРОВАЛЕН: Бот не ставит с AA (Q={q_aa})"

    trash_vec = np.array([0.14, 0.0, 0.80, 0.42, 0.66, -0.20, 0.50, 0.70, 0.20, 0.60, 0.20, 0.85, 0.85, 0.20, 0.70, 0.30, 0.20], dtype=np.float32)
    q_72 = _eval_preflop_pico_int(trash_vec, knots_pf, wt, bt, wf, bf, wo, bo)
    assert np.argmax(q_72) == 0, f"ТЕСТ ПРЕФЛОПА 2 ПРОВАЛЕН: Бот не фолдит 72o на 3-бет (Q={q_72})"

    push_vec = np.array([0.72, 1.0, 0.20, 0.25, 0.00, 0.00, 0.50, 0.65, 0.30, 0.70, 0.25, 0.80, 0.80, 0.30, 0.50, 0.80, 0.40], dtype=np.float32)
    q_sh = _eval_preflop_pico_int(push_vec, knots_pf, wt, bt, wf, bf, wo, bo)
    assert np.argmax(q_sh) in (2, 3), f"ТЕСТ ПРЕФЛОПА 3 ПРОВАЛЕН: Бот пассивен в коротком стеке с сильной рукой (Q={q_sh})"

    print(f"      Тесты Префлопа V6 ОК: AA={np.argmax(q_aa)}, 72o={np.argmax(q_72)}, ShortPush={np.argmax(q_sh)} (Val Acc={best_acc:.2f}%)")
    return knots_pf, wt, bt, wf, bf, wo, bo
# ==============================================================================
# ЧАСТЬ 7/10: ПОСТФЛОП-УЧИТЕЛЬ V6 (MDF, ЗАЩИТА ОТ ОВЕРБЕТОВ И РЕАЛЬНЫЕ РАЗДАЧИ)
# ==============================================================================

@njit(inline='always')
def calc_postflop_evs_v6(eq, draw_pot, blocker_score, wetness, pot_odds, spr, street_norm,
                         pf_aggr, raises_norm, momentum, dealer,
                         tight, bluff, fold_p, uncertainty,
                         pressure, initiative, story_cred, self_img,
                         trust_prof, trust_mem, deception, rng_tight, commit, probe_drive):
    oop_eqr_tax = 0.05 if (dealer < 0.5 and draw_pot < 0.08 and 0.32 < eq < 0.68) else 0.0
    eff_eq = min(0.98, max(0.02, eq - oop_eqr_tax + draw_pot * (1.0 - street_norm * 0.55)))
    to_call_pot = pot_odds / max(1e-4, 1.0 - pot_odds) if pot_odds > 0.0 else 0.0

    eff_tight = tight * trust_prof + 0.50 * (1.0 - trust_prof)
    eff_bluff = bluff * trust_prof + 0.45 * (1.0 - trust_prof)
    eff_fold = fold_p * trust_prof + 0.45 * (1.0 - trust_prof)

    eff_init = initiative * trust_mem + 0.50 * (1.0 - trust_mem)
    eff_cred = story_cred * trust_mem + 0.70 * (1.0 - trust_mem)

    mom_fe_shift = momentum * 0.05
    mom_catch_shift = -momentum * 0.06
    is_sd_value = (0.38 <= eq <= 0.68) and (draw_pot < 0.05)

    # Minimum Defense Frequency (MDF) против овербет-спама: MDF = 1 / (1 + Bet/Pot)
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
        cred_penalty = max(0.0, 0.55 - eff_cred) * (0.28 if eff_bluff > 0.55 else -0.22)
        bluff_catch_boost = eff_bluff * (0.15 if street_norm > 0.8 else 0.08) + cred_penalty + mom_catch_shift + blocker_catch

        mdf_anti_exploit = 0.0
        if is_overbet_faced:
            top_percentile_req = 1.0 - max(0.28, mdf)
            if (eq + blocker_score * 0.22) >= top_percentile_req and eff_bluff > 0.48:
                mdf_anti_exploit = 0.14 * (eff_bluff - 0.45) * 2.0 + blocker_score * 0.08
            elif eq < 0.42 and draw_pot < 0.12:
                mdf_anti_exploit = -0.18

        donk_defend = 0.08 if (is_donk_faced and to_call_pot < 0.55 and (eq > 0.45 or draw_pot > 0.10)) else 0.0

        if trust_prof < 0.35 and eq < 0.60 and not is_overbet_faced:
            bluff_catch_boost -= 0.10

        adj_eq = min(0.96, max(0.04, eff_eq + bluff_catch_boost + mdf_anti_exploit + donk_defend + pos_bonus * 0.5))
        implied = draw_pot * (1.0 - eff_fold * 0.7) * min(spr, 0.85) * 0.65 * (1.0 - street_norm * 0.5) if street_norm < 0.85 else 0.0
        ev_call = (1.0 + to_call_pot) * adj_eq - to_call_pot + implied

    # 2. BET SMALL
    bet_small = max(to_call_pot * 2.0, 0.45)
    if spr * 10.0 < bet_small * 0.8 or (spr < 0.16 and to_call_pot == 0.0 and eq > 0.55):
        ev_bet_small = -99.0
    else:
        cbet_boost = 0.14 if (pf_aggr > 0.5 and street_norm < 0.4) else (eff_init - 0.5) * 0.16
        img_fe_drop = max(0.0, (self_img - 0.55) * 0.45)
        fe_small = eff_fold * (0.56 - wetness * 0.10) + cbet_boost - raises_norm * 0.24 - img_fe_drop + pos_bonus + mom_fe_shift
        if to_call_pot > 0.0:
            fe_small *= 0.68
        fe_small = min(0.80, max(0.05, fe_small))

        pen_small = (0.35 + eff_tight * 0.30 + rng_tight * 0.25) * (1.0 - img_fe_drop)
        called_eq_small = max(0.04, eff_eq ** (1.0 + pen_small))

        value_extract = max(0.0, eq - 0.55) * (1.0 - eff_fold + img_fe_drop * 0.5) * 0.42
        barrel_brake = max(0.0, (pressure - 0.60) * 0.40)
        pot_ctrl_bonus = 0.14 if (wetness > 0.58 and eff_tight < 0.45 and 0.55 <= eq <= 0.78 and raises_norm == 0.0) else 0.0

        has_equity_or_block = (draw_pot >= 0.10) or (blocker_score >= 0.45)
        semibluff_bonus = max(0.0, (draw_pot * 0.34 + blocker_score * 0.14 + deception * 0.10 * max(0.0, 0.45 - eq) - barrel_brake - img_fe_drop * 0.35)) if (street_norm < 0.8 and has_equity_or_block) else 0.0

        probe_bonus = 0.0
        if to_call_pot == 0.0 and raises_norm == 0.0 and street_norm < 0.7 and wetness < 0.45:
            probe_bonus = probe_drive * 0.24 * (1.0 - barrel_brake)

        ev_called_small = (1.0 + bet_small * 2.0) * called_eq_small - bet_small + value_extract + semibluff_bonus
        ev_bet_small = fe_small * 1.0 + (1.0 - fe_small) * ev_called_small + probe_bonus + pot_ctrl_bonus

        if street_norm > 0.8:
            if eq < 0.28 and blocker_score < 0.45:
                ev_bet_small -= 0.38
            elif is_sd_value:
                ev_bet_small -= 0.22
        else:
            if eq < 0.24 and not has_equity_or_block and (wetness > 0.45 or eff_fold < 0.55):
                ev_bet_small -= 0.12

    # 3. BET BIG / OVERBET / ALL-IN
    bet_big = max(to_call_pot * 3.1, 1.05)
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

        pen_big = (0.78 + eff_tight * 0.40 + rng_tight * 0.35) * (1.0 - img_fe_drop)
        called_eq_big = max(0.03, eff_eq ** (1.0 + pen_big))

        protect_bonus = (0.12 + wetness * 0.35) * max(0.0, eq - 0.65)
        low_spr_jam_bonus = 0.24 if (spr < 0.18 and (eq > 0.58 or draw_pot >= 0.16)) else 0.0
        img_value_trap = max(0.0, (self_img - 0.55)) * max(0.0, eq - 0.70) * 0.85
        commit_boost = (commit - 0.5) * 0.28 * max(0.0, eq - 0.52)
        xraise_risk_pen = 0.20 if (wetness > 0.62 and eff_tight < 0.42 and 0.55 <= eq <= 0.78 and raises_norm == 0.0 and spr > 0.30) else 0.0

        river_bluff = 0.0
        if street_norm > 0.8:
            if eq < 0.28:
                if blocker_score >= 0.55 and eff_fold > 0.52 and pressure < 0.70 and img_fe_drop < 0.15:
                    river_bluff = (0.20 + blocker_score * 0.26) * (0.5 + deception * 0.5)
                elif blocker_score < 0.45:
                    river_bluff = -0.40
            elif is_sd_value:
                river_bluff = -0.32
        else:
            if eq < 0.24 and draw_pot < 0.10 and blocker_score < 0.45:
                river_bluff = -0.24

        ev_called_big = (1.0 + bet_big * 2.0) * called_eq_big - bet_big + protect_bonus + commit_boost + img_value_trap + low_spr_jam_bonus - xraise_risk_pen
        ev_bet_big = fe_big * 1.0 + (1.0 - fe_big) * ev_called_big + river_bluff
    if momentum < -0.5 and eq < 0.28 and street_norm > 0.8 and blocker_score < 0.55:
        ev_bet_big -= 0.15

    return ev_fold, ev_call, ev_bet_small, ev_bet_big
@njit(parallel=True)
def generate_postflop_batch(num_samples, seed_offset):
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

        r_act = np.random.random()
        if r_act < 0.48:
            pot_odds = 0.0; raises = 0
            spr = np.random.uniform(0.10, 1.0)
        elif r_act < 0.84:
            bet_rel = np.random.uniform(0.25, 2.20)
            pot_odds = bet_rel / (1.0 + 2.0 * bet_rel)
            raises = 1
            spr = np.random.uniform(0.08, 0.85)
        else:
            bet_rel = np.random.uniform(0.75, 2.50)
            pot_odds = bet_rel / (1.0 + 2.0 * bet_rel)
            raises = 2
            spr = np.random.uniform(0.05, 0.55)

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

        ev0, ev1, ev2, ev3 = calc_postflop_evs_v6(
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
# ==============================================================================
# ЧАСТЬ 8/10: СЕТЬ №5 — ПОСТФЛОП-ТАКТИК V6 (УЧИТЕЛЬ 256->128 + ДИСТИЛЛЯЦИЯ В QAT)
# ==============================================================================

class PostflopTeacher_FP32(nn.Module):
    """Широкий float32-учитель (256 -> 128) для Knowledge Distillation без потерь квантования."""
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
    def __init__(self, kan_f=5, tact_f=11, ctx_f=14, h1_size=48, h2_size=24, out_actions=4):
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
        x_tact_rest = x[:, self.kan_f:self.tact_f]
        x_ctx = x[:, self.tact_f:]

        x_kan_mapped = self.kan(x_kan_raw)
        x_tact = torch.cat([x_kan_mapped, x_tact_rest], dim=-1)

        h1 = self.fc_tact1(x_tact, is_output=False)
        h1_mod = self.film(h1, x_ctx)
        h2 = self.fc_tact2(h1_mod, is_output=False)
        return self.fc_out(h2, is_output=True)


def _eval_postflop_pico_int(x_vec, knots_i, wt1, bt1, wf, bf, wt2, bt2, wo, bo):
    x_int = np.round(x_vec * SCALE).astype(np.int64)
    x_kan_mapped = eval_kan_pico_int(x_int[:5], knots_i)
    x_tact = np.concatenate([x_kan_mapped, x_int[5:11]])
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


def train_postflop(total_samples=650000, teacher_epochs=24, epochs=50, batch_size=2048, lr=0.004):
    print(f"\n[5/5] Обучение Сети №5: Постфлоп-Тактик V6 (Учитель 256->128 -> QAT 48->24->4)...")
    t0 = time.time()
    generate_postflop_batch(16, 42)
    X, Y = generate_postflop_batch(total_samples, 99991)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    perm = np.random.permutation(len(X))
    X, Y = X[perm], Y[perm]
    split = int(len(X) * 0.9)

    train_loader = DataLoader(TensorDataset(torch.from_numpy(X[:split]), torch.from_numpy(Y[:split])), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X[split:]), torch.from_numpy(Y[split:])), batch_size=batch_size * 2, shuffle=False)

    # ЭТАП 1: Обучение большого FP32-Учителя (256 -> 128 -> 4)
    torch.manual_seed(105)
    np.random.seed(105)
    teacher = PostflopTeacher_FP32(25, 256, 128, 4).to(device)
    t_opt = torch.optim.AdamW(teacher.parameters(), lr=0.003, weight_decay=1e-4)
    t_sched = torch.optim.lr_scheduler.CosineAnnealingLR(t_opt, T_max=teacher_epochs, eta_min=1e-4)
    criterion = nn.SmoothL1Loss(beta=0.15)

    best_t_acc = 0.0
    best_t_state = None
    for ep in range(1, teacher_epochs + 1):
        teacher.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            valid_mask = (by > -50.0).float()
            target_safe = torch.where(by > -50.0, by, torch.zeros_like(by))
            t_opt.zero_grad()
            pred = teacher(bx)
            loss = (criterion(pred, target_safe) * valid_mask).sum() / valid_mask.sum()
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
        print_progress("Учитель V6", ep, teacher_epochs, t0, f"Точность: {t_acc:.2f}%")

    teacher.load_state_dict(best_t_state)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    # ЭТАП 2: Дистилляция знаний из Учителя в компактный QAT-Студент (48 -> 24 -> 4)
    t1 = time.time()
    model = PostflopKANFiLMNet_QAT(kan_f=5, tact_f=11, ctx_f=14, h1_size=48, h2_size=24, out_actions=4).to(device)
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
            target_safe = torch.where(by > -50.0, by, torch.zeros_like(by))

            with torch.no_grad():
                t_logits = teacher(bx)
                t_logits_masked = torch.where(by > -50.0, t_logits, torch.full_like(t_logits, -50.0))
                t_probs = torch.softmax(t_logits_masked / T_distill, dim=1)

            optimizer.zero_grad()
            pred = model(bx)
            loss_q = (criterion(pred, target_safe) * valid_mask).sum() / valid_mask.sum()

            pred_masked = torch.where(by > -50.0, pred, torch.full_like(pred, -50.0))
            best_act = by.argmax(dim=1)
            loss_ce = F.cross_entropy(pred_masked, best_act)

            s_log_probs = torch.log_softmax(pred_masked / T_distill, dim=1)
            loss_kd = kl_loss_fn(s_log_probs, t_probs) * (T_distill * T_distill)

            # Защита каждого выхода (Check, BetSmall, BetBig) от затухания в int8
            min_act_std = pred[:, 1:].std(dim=0).min()
            collapse_pen = torch.relu(0.22 - min_act_std) * 0.45
            logit_reg = (pred_masked * valid_mask).pow(2).mean() * 0.015
            kan_reg = model.kan.smoothness_loss() * 0.15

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
                correct += (pred_masked.argmax(dim=1) == by.argmax(dim=1)).sum().item()
                total += len(bx)
        acc = (correct / total) * 100.0
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print_progress("QAT Дистилл.", epoch, epochs, t1, f"Точность: {acc:.2f}% (Учитель: {best_t_acc:.2f}%)")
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

    # --- 7 ЮНИТ-ТЕСТОВ НА ЦЕЛОЧИСЛЕННОМ СИМУЛЯТОРЕ PICOCALC ---
    # Тест 1: Контбет с топ-парой
    test_cbet = np.array([
        0.68, 0.20, 0.15, 0.00, 0.70,
        0.00, 0.33, 1.00, 0.00, 0.00, 1.00,
        0.50, 0.50, 0.50, 0.25, 0.30, 0.80, 0.85, 0.50, 0.85, 0.85, 0.50, 0.50, 0.60, 0.20
    ], dtype=np.float32)
    q_cb = _eval_postflop_pico_int(test_cbet, knots_i, wt1, bt1, wf, bf, wt2, bt2, wo, bo)
    assert np.argmax(q_cb) in (2, 3), f"ТЕСТ 1 ПРОВАЛЕН: Бот не ставит контбет с топ-парой (Q={q_cb})!"

    # Тест 2: Запрет блефа с мусором на ривере vs блеф с блокерами
    river_trash = np.array([
        0.10, 0.05, 0.75, 0.00, 0.60,
        0.00, 1.00, 1.00, 0.00, 0.00, 1.00,
        0.65, 0.25, 0.72, 0.15, 0.35, 0.75, 0.80, 0.45, 0.85, 0.85, 0.75, 0.55, 0.50, 0.10
    ], dtype=np.float32)
    river_blocker = river_trash.copy(); river_blocker[1] = 0.88
    q_tr = _eval_postflop_pico_int(river_trash, knots_i, wt1, bt1, wf, bf, wt2, bt2, wo, bo)
    q_bl = _eval_postflop_pico_int(river_blocker, knots_i, wt1, bt1, wf, bf, wt2, bt2, wo, bo)
    assert np.argmax(q_tr) in (0, 1), f"ТЕСТ 2 ПРОВАЛЕН: Бот блефует с мусором (Q={q_tr})!"
    assert q_bl[3] > q_tr[3] + 0.22, f"ТЕСТ 2Б ПРОВАЛЕН: Блокеры не усилили блеф ({q_bl[3]:.3f} vs {q_tr[3]:.3f})!"

    # Тест 3: Чек с воздухом на мокром флопе без позиции
    wet_flop_air = np.array([
        0.12, 0.05, 0.80, 0.00, 0.75,
        0.00, 0.33, 0.00, 0.00, 0.00, 0.00,
        0.30, 0.40, 0.30, 0.20, 0.30, 0.50, 0.85, 0.50, 0.85, 0.85, 0.35, 0.50, 0.50, 0.05
    ], dtype=np.float32)
    q_wfa = _eval_postflop_pico_int(wet_flop_air, knots_i, wt1, bt1, wf, bf, wt2, bt2, wo, bo)
    assert np.argmax(q_wfa) in (0, 1), f"ТЕСТ 3 ПРОВАЛЕН: Бот ставит с воздухом в мокрый борд (Q={q_wfa})!"


    # Тест 4: Поляризация ривера — средняя пара играет чек
    river_mid_pair = np.array([
        0.52, 0.15, 0.40, 0.00, 0.65,
        0.00, 1.00, 1.00, 0.00, 0.00, 1.00,
        0.55, 0.35, 0.50, 0.20, 0.40, 0.65, 0.80, 0.50, 0.85, 0.85, 0.40, 0.55, 0.50, 0.15
    ], dtype=np.float32)
    q_rmp = _eval_postflop_pico_int(river_mid_pair, knots_i, wt1, bt1, wf, bf, wt2, bt2, wo, bo)
    assert np.argmax(q_rmp) == 1, f"ТЕСТ 4 ПРОВАЛЕН: Бот не чекает среднее шоудаун-велью (Q={q_rmp})!"

    # Тест 5: Колл с сильным флеш-дро на флопе по имплайд-оддсам
    flop_flush_draw = np.array([
        0.35, 0.30, 0.55, 0.25, 0.85,
        0.18, 0.33, 0.00, 0.33, 0.00, 1.00,
        0.45, 0.40, 0.35, 0.25, 0.45, 0.35, 0.85, 0.50, 0.85, 0.85, 0.45, 0.45, 0.55, 0.20
    ], dtype=np.float32)
    q_ffd = _eval_postflop_pico_int(flop_flush_draw, knots_i, wt1, bt1, wf, bf, wt2, bt2, wo, bo)
    assert np.argmax(q_ffd) in (1, 2, 3), f"ТЕСТ 5 ПРОВАЛЕН: Бот выкидывает сильное дро на флопе (Q={q_ffd})!"

    # Тест 6: Защита по MDF против овербет-спамера с блокером и хорошим эквити
    overbet_defend = np.array([
        0.64, 0.78, 0.60, 0.42, 0.50,
        0.00, 1.00, 0.00, 0.33, 0.00, 1.00,
        0.42, 0.85, 0.60, 0.15, 0.80, 0.20, 0.30, 0.50, 0.88, 0.85, 0.55, 0.45, 0.65, 0.20
    ], dtype=np.float32)
    q_obd = _eval_postflop_pico_int(overbet_defend, knots_i, wt1, bt1, wf, bf, wt2, bt2, wo, bo)
    assert np.argmax(q_obd) in (1, 2, 3), f"ТЕСТ 6 ПРОВАЛЕН: Бот выкидывает топ-блафкетчер с блокером на овербет (Q={q_obd})!"

    # Тест 7: Низкий SPR (< 0.15) с сильной рукой -> BetBig / Push вместо мелкой ставки
    low_spr_jam = np.array([
        0.74, 0.30, 0.45, 0.00, 0.12,
        0.00, 0.33, 1.00, 0.00, 0.00, 1.00,
        0.50, 0.45, 0.50, 0.20, 0.40, 0.75, 0.85, 0.50, 0.85, 0.85, 0.40, 0.50, 0.75, 0.20
    ], dtype=np.float32)
    q_lsj = _eval_postflop_pico_int(low_spr_jam, knots_i, wt1, bt1, wf, bf, wt2, bt2, wo, bo)
    assert np.argmax(q_lsj) == 3, f"ТЕСТ 7 ПРОВАЛЕН: При низком SPR бот не пушит топ-руку (Q={q_lsj})!"

    val_preds = np.array([_eval_postflop_pico_int(row, knots_i, wt1, bt1, wf, bf, wt2, bt2, wo, bo) for row in X[split:split+3000]])
    chosen = np.argmax(val_preds, axis=1)
    dist = [np.mean(chosen == i) * 100.0 for i in range(4)]
    print(f"      Баланс Постфлопа V6: Fold={dist[0]:.1f}%, Call/Chk={dist[1]:.1f}%, BetSmall={dist[2]:.1f}%, BetBig={dist[3]:.1f}%")
    assert (dist[2] + dist[3]) >= 20.0, f"ТЕСТ БАЛАНСА ПРОВАЛЕН: Слишком пассивный бот ({dist[2]+dist[3]:.1f}% ставок)!"

    return knots_i, wt1, bt1, wf, bf, wt2, bt2, wo, bo
# ==============================================================================
# ЧАСТЬ 9/10: БЕЗОПАСНЫЙ ЭКСПОРТ ВСЕХ 5 СЕТЕЙ В MMBASIC (СТРОКИ <= 190 СИМВОЛОВ)
# ==============================================================================

def _write_data_array(f, arr, max_line_len=190):
    """
    Записывает массив в виде строк DATA с жестким контролем длины строки <= max_line_len
    (защита от переполнения буфера строк редактора и компилятора PicoMite 7.0).
    """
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


def export_all_to_basic(prof_w, mem_w, brain_w, pf_w, post_w, filename="poker_nn_weights_v6.bas"):
    total_params = 0
    for group in (prof_w, mem_w, brain_w, pf_w, post_w):
        for arr in group:
            total_params += np.asarray(arr).size

    with open(filename, "w", encoding="utf-8") as f:
        f.write("' ==========================================================================\n")
        f.write("' NEURO-SYMBOLIC POKER AI V6 WEIGHTS (COMBINATORIAL + MDF + KAN + FiLM + QAT)\n")
        f.write(f"' SCALE = {SCALE} | TOTAL PARAMETERS = {total_params} | MAX LINE LEN <= 190\n")
        f.write("' ==========================================================================\n\n")

        f.write("ProfilerNNData:\n")
        for arr in prof_w:
            _write_data_array(f, arr)
        f.write("\n")

        f.write("MemoryNNData:\n")
        for arr in mem_w:
            _write_data_array(f, arr)
        f.write("\n")

        f.write("BrainNNData:\n")
        for arr in brain_w:
            _write_data_array(f, arr)
        f.write("\n")

        f.write("PreflopNNData:\n")
        for arr in pf_w:
            _write_data_array(f, arr)
        f.write("\n")

        f.write("PostflopNNData:\n")
        for arr in post_w:
            _write_data_array(f, arr)
        f.write("\n")

    # Верификация сгенерированного BAS-файла на длину строк и количество чисел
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
    print(f"\n[OK] Файл '{filename}' успешно создан и проверен:")
    print(f"     Всего весов: {count_nums} | Макс. длина строки: {max_found_len} симв. (безопасно для PicoMite 7.0)")
# ==============================================================================
# ЧАСТЬ 10/10: ГЛАВНЫЙ ПАЙПЛАЙН ЗАПУСКА ОБУЧЕНИЯ ВСЕХ 5 СЕТЕЙ V6
# ==============================================================================

def main():
    torch.manual_seed(42)
    np.random.seed(42)
    t_start = time.time()
    print("==========================================================================")
    print("  ОБУЧЕНИЕ 5-СЕТЕВОГО ПОКЕРНОГО ИИ V6 ДЛЯ PICOCALC (RP2350 / MMBASIC 7.0)  ")
    print("==========================================================================")

    # Быстрый JIT-прогрев вспомогательных функций Numba перед запуском
    _ = get_pf_score(0, 13)
    _ = showdown_win_prob_v6(0, 13, 0.25)
    _ = eval_fast7_numba(0, 1, 2, 3, 4, 5, 6)

    prof_w = train_profiler(num_seqs=24000, seq_len=24, epochs=38)
    mem_w = train_memory(num_seqs=16000, seq_len=32, epochs=30)
    brain_w = train_brain(num_seqs=16000, seq_len=24, epochs=32)
    pf_w = train_preflop(total_samples=500000, epochs=44)
    post_w = train_postflop(total_samples=650000, teacher_epochs=24, epochs=50)

    export_all_to_basic(prof_w, mem_w, brain_w, pf_w, post_w, filename="poker_nn_weights_v6.bas")

    elapsed = time.time() - t_start
    print(f"\nГотово! Полный цикл обучения и тестирования V6 завершен за {elapsed / 60.0:.1f} мин.")


if __name__ == "__main__":
    main()