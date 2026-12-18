import os
import time
import math
import numpy as np
from numba import njit, prange
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# ==============================================================================
# ЧАСТЬ 1/10: БАЗОВЫЕ ТАБЛИЦЫ, УТИЛИТЫ И QAT-СЛОИ (SCALE = 128)
# ==============================================================================

SCALE = 128

PF_RAW = """
99, 92, 86, 80, 76, 66, 62, 58, 56, 52, 48, 45, 42
88, 96, 82, 75, 70, 60, 54, 50, 46, 42, 38, 35, 32
80, 76, 92, 72, 68, 58, 50, 44, 40, 36, 32, 29, 26
74, 68, 65, 88, 66, 58, 50, 42, 36, 32, 28, 25, 22
68, 62, 58, 56, 84, 58, 52, 45, 38, 30, 26, 23, 20
58, 50, 46, 46, 48, 78, 50, 44, 38, 30, 24, 20, 17
52, 42, 38, 36, 40, 38, 72, 46, 40, 34, 26, 20, 16
48, 38, 32, 30, 32, 32, 34, 66, 42, 36, 28, 22, 16
44, 34, 28, 24, 26, 24, 28, 30, 60, 38, 32, 24, 18
40, 30, 24, 20, 18, 18, 22, 24, 26, 55, 34, 26, 20
36, 26, 20, 16, 14, 12, 14, 16, 20, 22, 50, 28, 22
32, 22, 16, 14, 12, 10, 10, 12, 14, 16, 18, 46, 24
28, 18, 14, 12, 10,  8,  8,  8, 10, 12, 14, 16, 42
"""
PF_TABLE = np.array(
    [[int(x) for x in line.split(",")] for line in PF_RAW.strip().splitlines()],
    dtype=np.int32
)

def print_progress(stage_name, current, total, t_start, extra_info=""):
    pct = (current / max(1, total)) * 100.0
    elapsed = time.time() - t_start
    bar_len = 24
    filled = int(bar_len * current // max(1, total))
    bar = "█" * filled + "-" * (bar_len - filled)
    msg = f"\r      [{bar}] {pct:6.2f}% | {stage_name} ({current}/{total}) | {elapsed:5.1f}с"
    if extra_info:
        msg += f" | {extra_info}"
    print(msg, end="", flush=True)
    if current >= total:
        print()

@njit(inline='always')
def get_pf_score(c1, c2):
    r1 = c1 % 13; s1 = c1 // 13
    r2 = c2 % 13; s2 = c2 // 13
    idx1 = 12 - r1; idx2 = 12 - r2
    if idx1 == idx2:
        return PF_TABLE[idx1, idx2] / 100.0
    elif s1 == s2:
        return (PF_TABLE[idx1, idx2] if idx1 < idx2 else PF_TABLE[idx2, idx1]) / 100.0
    else:
        return (PF_TABLE[idx1, idx2] if idx1 > idx2 else PF_TABLE[idx2, idx1]) / 100.0

@njit(inline='always')
def showdown_win_prob_realistic(ai_pf, op_pf, is_pair_ai=False, is_pair_op=False):
    eff_ai = ai_pf + (0.06 if is_pair_ai and not is_pair_op else 0.0)
    eff_op = op_pf + (0.06 if is_pair_op and not is_pair_ai else 0.0)
    diff = (eff_ai - eff_op) * 3.8
    p = 1.0 / (1.0 + math.exp(-diff))
    return min(0.87, max(0.13, p))

@njit(inline='always')
def sample_archetype(arch_id):
    if arch_id == 0:    # Скала (Nit)
        return np.random.uniform(0.75, 0.95), np.random.uniform(0.05, 0.20), np.random.uniform(0.70, 0.92)
    elif arch_id == 1:  # Маньяк (LAG/Maniac)
        return np.random.uniform(0.08, 0.28), np.random.uniform(0.72, 0.95), np.random.uniform(0.15, 0.35)
    elif arch_id == 2:  # Автоответчик (Calling Station)
        return np.random.uniform(0.10, 0.30), np.random.uniform(0.05, 0.22), np.random.uniform(0.05, 0.22)
    elif arch_id == 3:  # ТАГ (Tight-Aggressive)
        return np.random.uniform(0.62, 0.82), np.random.uniform(0.35, 0.58), np.random.uniform(0.42, 0.62)
    elif arch_id == 4:  # Блеф-машина
        return np.random.uniform(0.15, 0.35), np.random.uniform(0.60, 0.85), np.random.uniform(0.65, 0.88)
    else:               # Сбалансированный (Reg)
        return np.random.uniform(0.35, 0.70), np.random.uniform(0.28, 0.62), np.random.uniform(0.35, 0.65)

class QATLinear(nn.Module):
    def __init__(self, in_f, out_f, w_std=0.22, b_init=0.25):
        super().__init__()
        self.fc = nn.Linear(in_f, out_f)
        nn.init.normal_(self.fc.weight, mean=0.0, std=w_std)
        if b_init == 0.0:
            nn.init.zeros_(self.fc.bias)
        else:
            nn.init.constant_(self.fc.bias, b_init)

    def forward(self, x, is_output=False):
        w_q = torch.clamp(torch.round(self.fc.weight * SCALE), -32767, 32767) / float(SCALE)
        b_q = torch.clamp(torch.round(self.fc.bias * (SCALE * SCALE)), -2147483647, 2147483647) / float(SCALE * SCALE)
        w = self.fc.weight + (w_q - self.fc.weight).detach()
        b = self.fc.bias + (b_q - self.fc.bias).detach()
        out = torch.nn.functional.linear(x, w, b)
        if not is_output:
            out = torch.clamp(out, 0.0, 1.0)
        return out
# ==============================================================================
# ЧАСТЬ 2/10: LIQUID CfC, INPUT-KAN (LUT) И FiLM-МОДУЛЯЦИЯ ПОД QAT
# ==============================================================================

class LiquidCell_QAT(nn.Module):
    def __init__(self, in_f, state_size, hidden_size, w_std=0.20, b_init=0.25):
        super().__init__()
        self.state_size = state_size
        self.fc1 = QATLinear(in_f + state_size, hidden_size, w_std=w_std, b_init=b_init)
        self.fc2 = QATLinear(hidden_size, state_size * 2, w_std=w_std, b_init=0.50)
        with torch.no_grad():
            self.fc2.fc.bias[state_size:].fill_(0.65)

    def forward(self, x_t, h_prev):
        inp = torch.cat([x_t, h_prev], dim=-1)
        h1 = self.fc1(inp, is_output=False)
        raw = torch.clamp(self.fc2(h1, is_output=True), 0.0, 1.0)
        h_cand = raw[:, :self.state_size]
        gate = raw[:, self.state_size:]
        h_new = h_prev + gate * (h_cand - h_prev)
        return torch.clamp(h_new, 0.0, 1.0)

class PiecewiseKAN_QAT(nn.Module):
    """
    Кусочно-линейный Input-KAN (8 интервалов, 9 узлов на каждый из num_features входов).
    Совместим с PicoCalc: шаг узла = 16 (в масштабе SCALE=128), интерполяция через >> 4.
    """
    def __init__(self, num_features, num_bins=8):
        super().__init__()
        self.num_features = num_features
        self.num_bins = num_bins
        grid = torch.linspace(0.0, 1.0, num_bins + 1).unsqueeze(0).repeat(num_features, 1)
        self.knots = nn.Parameter(grid)

    def forward(self, x):
        # x: [B, num_features] in [0, 1]
        knots_q = torch.clamp(torch.round(self.knots * SCALE), 0, SCALE) / float(SCALE)
        knots = self.knots + (knots_q - self.knots).detach()

        scaled = torch.clamp(x * self.num_bins, 0.0, float(self.num_bins) - 1e-5)
        idx0 = scaled.long()
        idx1 = torch.clamp(idx0 + 1, max=self.num_bins)
        rem = scaled - idx0.float()

        # Выбор значений в узлах для каждого признака
        f_idx = torch.arange(self.num_features, device=x.device).unsqueeze(0).expand_as(idx0)
        y0 = knots[f_idx, idx0]
        y1 = knots[f_idx, idx1]
        return y0 + (y1 - y0) * rem

    def smoothness_loss(self):
        # Штраф за резкие изломы (вторая производная по узлам)
        d1 = self.knots[:, 1:] - self.knots[:, :-1]
        d2 = d1[:, 1:] - d1[:, :-1]
        return (d2 ** 2).mean()

class FiLMBlock_QAT(nn.Module):
    """
    Мультипликативная модуляция тактического слоя психологическим контекстом:
    h_mod = clamp((h_tact * gamma) / SCALE, 0, 1), где gamma in [0, 2.0] (0..256 в int).
    """
    def __init__(self, ctx_features, tact_hidden):
        super().__init__()
        self.fc_gamma = nn.Linear(ctx_features, tact_hidden)
        nn.init.normal_(self.fc_gamma.weight, mean=0.0, std=0.12)
        nn.init.constant_(self.fc_gamma.bias, 1.0)  # Старт с нейтрального множителя 1.0 (128)

    def forward(self, h_tact, x_ctx):
        w_q = torch.clamp(torch.round(self.fc_gamma.weight * SCALE), -32767, 32767) / float(SCALE)
        b_q = torch.clamp(torch.round(self.fc_gamma.bias * (SCALE * SCALE)), -2147483647, 2147483647) / float(SCALE * SCALE)
        w = self.fc_gamma.weight + (w_q - self.fc_gamma.weight).detach()
        b = self.fc_gamma.bias + (b_q - self.fc_gamma.bias).detach()

        gamma = torch.clamp(torch.nn.functional.linear(x_ctx, w, b), 0.0, 2.0)
        return torch.clamp(h_tact * gamma, 0.0, 1.0)

def eval_liquid_step_pico_int(x_int, state, w1_i, b1_i, w2_i, b2_i):
    st_len = len(state)
    nn_in = np.concatenate([x_int, state])
    z1 = (nn_in @ w1_i + b1_i) // SCALE
    h1 = np.clip(z1, 0, SCALE)
    z2 = (h1 @ w2_i + b2_i) // SCALE
    raw = np.clip(z2, 0, SCALE)
    h_cand = raw[:st_len]
    gate = raw[st_len:]
    state_new = state + (gate * (h_cand - state)) // SCALE
    return np.clip(state_new, 0, SCALE)

def eval_kan_pico_int(x_kan_int, knots_i):
    # x_kan_int: значения в [0..128], knots_i: [num_features, 9] в [0..128]
    out = np.zeros_like(x_kan_int, dtype=np.int64)
    for i in range(len(x_kan_int)):
        v = min(127, max(0, int(x_kan_int[i])))
        idx = v >> 4          # v \ 16 -> 0..7
        rem = v & 15          # v MOD 16 -> 0..15
        y0 = int(knots_i[i, idx])
        y1 = int(knots_i[i, idx + 1])
        out[i] = y0 + ((y1 - y0) * rem) // 16
    return out
# ==============================================================================
# ЧАСТЬ 3А/10: СЕТЬ №1 — АКТИВНЫЙ ПСИХОЛОГ (ГЕНЕРАТОР ЭПИЗОДОВ)
# ==============================================================================

PROF_SEQ_LEN = 40

@njit(parallel=True)
def generate_profiler_batch(num_episodes, seed_offset):
    X_out = np.zeros((num_episodes, PROF_SEQ_LEN, 5), dtype=np.float32)
    Y_out = np.zeros((num_episodes, PROF_SEQ_LEN, 4), dtype=np.float32)

    for ep in prange(num_episodes):
        np.random.seed(seed_offset + ep * 1999)
        arch1 = ep % 6
        tight, bluff, fold_p = sample_archetype(arch1)

        is_chameleon = (np.random.random() < 0.65)
        switch_step = np.random.randint(8, 35)
        arch2 = (arch1 + np.random.randint(1, 6)) % 6
        t2, b2, f2 = sample_archetype(arch2)

        deck = np.arange(52, dtype=np.int32)
        step = 0
        uncertainty = 0.92

        while step < PROF_SEQ_LEN:
            if is_chameleon and step >= switch_step:
                tight, bluff, fold_p = t2, b2, f2
                uncertainty = min(0.95, uncertainty + 0.65)
                is_chameleon = False

            i1 = np.random.randint(0, 52)
            i2 = np.random.randint(0, 51)
            if i2 >= i1:
                i2 += 1
            hand_str = get_pf_score(deck[i1], deck[i2])
            hit_fluct = np.random.normal(0.0, 0.22)

            pot = 30.0
            hand_active = True
            cur_str = hand_str
            aggr_steps = 0

            for street in range(4):
                if not hand_active or step >= PROF_SEQ_LEN:
                    break

                cur_str = hand_str if street == 0 else min(0.98, max(0.02, hand_str * 0.65 + 0.20 + hit_fluct * (street * 0.6)))

                if street == 0:
                    faced_bet = 1.0
                    bot_raise = (np.random.random() < 0.45)
                    to_call = 40.0 if bot_raise else 10.0
                else:
                    is_probe = (uncertainty > 0.45 and np.random.random() < 0.55)
                    bot_bet = True if is_probe else (np.random.random() < 0.50)
                    if bot_bet:
                        faced_bet = 1.0
                        to_call = pot * (np.random.uniform(0.28, 0.40) if is_probe else np.random.uniform(0.50, 0.90))
                    else:
                        faced_bet = 0.0
                        to_call = 0.0

                pot_odds = to_call / (pot + to_call) if (pot + to_call) > 0.0 else 0.0
                info_gain = 0.03

                if faced_bet > 0.5:
                    req_str = (0.18 + tight * 0.48) * (0.7 + pot_odds * 0.9)
                    if street == 0 and not bot_raise:
                        req_str *= 0.65

                    fold_chance = fold_p * max(0.0, (req_str - cur_str) * 2.4)
                    if cur_str < req_str and np.random.random() < min(0.95, fold_chance + 0.15):
                        act_type = 1.0
                        bet_to_pot = 0.0
                        hand_active = False
                        info_gain = 0.16 if pot_odds < 0.28 else 0.08
                    else:
                        bluff_raise = (np.random.random() < bluff * 0.45)
                        value_raise = (cur_str > 0.72 + (1.0 - bluff) * 0.12)
                        if (value_raise or bluff_raise) and np.random.random() < 0.65:
                            act_type = 0.66
                            raise_sz = (to_call + pot * np.random.uniform(0.5, 1.1))
                            bet_to_pot = min(1.0, raise_sz / (pot + raise_sz))
                            pot += raise_sz * 1.8
                            aggr_steps += 1
                            info_gain = 0.18
                        else:
                            act_type = 0.33
                            bet_to_pot = min(1.0, to_call / (pot + to_call))
                            pot += to_call * 2.0
                            info_gain = 0.06
                else:
                    value_bet = (cur_str > 0.55 + tight * 0.22)
                    bluff_bet = (np.random.random() < bluff * (0.35 + street * 0.12))
                    if value_bet or bluff_bet:
                        act_type = 0.66
                        bet_sz = pot * (0.45 + bluff * 0.35 + np.random.uniform(-0.1, 0.2))
                        bet_to_pot = min(1.0, bet_sz / (pot + bet_sz))
                        pot += bet_sz * 1.6
                        aggr_steps += 1
                        info_gain = 0.14
                    else:
                        act_type = 0.0
                        bet_to_pot = 0.0
                        info_gain = 0.03

                uncertainty = min(0.94, max(0.08, uncertainty - info_gain + 0.015))

                X_out[ep, step, 0] = street / 3.0
                X_out[ep, step, 1] = act_type
                X_out[ep, step, 2] = bet_to_pot
                X_out[ep, step, 3] = faced_bet
                X_out[ep, step, 4] = pot_odds

                Y_out[ep, step, 0] = tight
                Y_out[ep, step, 1] = bluff
                Y_out[ep, step, 2] = fold_p
                Y_out[ep, step, 3] = uncertainty
                step += 1

            if hand_active and step < PROF_SEQ_LEN:
                uncertainty = max(0.05, uncertainty * 0.40)
                X_out[ep, step, 0] = 1.0
                X_out[ep, step, 1] = 0.50
                X_out[ep, step, 2] = cur_str
                X_out[ep, step, 3] = min(1.0, aggr_steps / 3.0)
                X_out[ep, step, 4] = hand_str

                Y_out[ep, step, 0] = tight
                Y_out[ep, step, 1] = bluff
                Y_out[ep, step, 2] = fold_p
                Y_out[ep, step, 3] = uncertainty
                step += 1

    return X_out, Y_out
# ==============================================================================
# ЧАСТЬ 3Б/10: СЕТЬ №1 — МОДЕЛЬ И ОБУЧЕНИЕ ПСИХОЛОГА (9 -> 20 -> 4)
# ==============================================================================

class ProfilerLiquid_QAT(nn.Module):
    def __init__(self, in_features=5, state_size=4, hidden_size=20):
        super().__init__()
        self.state_size = state_size
        self.cell = LiquidCell_QAT(in_features, state_size, hidden_size, w_std=0.22, b_init=0.25)

    def forward(self, x_seq):
        B, T, _ = x_seq.shape
        init_h = torch.tensor([0.50, 0.50, 0.50, 0.92], dtype=x_seq.dtype, device=x_seq.device)
        h = init_h.unsqueeze(0).expand(B, -1)
        outputs = []
        for t in range(T):
            h = self.cell(x_seq[:, t, :], h)
            outputs.append(h)
        return torch.stack(outputs, dim=1)

def _eval_profiler_pico_int(seq_5, w1_i, b1_i, w2_i, b2_i):
    state = np.array([64, 64, 64, 118], dtype=np.int64)
    for step_x in seq_5:
        x_int = np.round(step_x * SCALE).astype(np.int64)
        state = eval_liquid_step_pico_int(x_int, state, w1_i, b1_i, w2_i, b2_i)
    return state / float(SCALE)

def train_profiler(total_episodes=45000, epochs=55, batch_size=512, lr=0.003):
    print(f"\n[1/5] Обучение Сети №1: Активный Психолог Liquid CfC (9 -> 20 -> 4)...")
    t0 = time.time()
    generate_profiler_batch(8, 42)
    X, Y = generate_profiler_batch(total_episodes, 10000)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    perm = np.random.permutation(len(X))
    X, Y = X[perm], Y[perm]
    split = int(len(X) * 0.9)

    train_loader = DataLoader(TensorDataset(torch.from_numpy(X[:split]), torch.from_numpy(Y[:split])), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X[split:]), torch.from_numpy(Y[split:])), batch_size=batch_size * 2, shuffle=False)
    torch.manual_seed(42)
    model = ProfilerLiquid_QAT(5, 4, 20).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)
    step_weights = torch.linspace(0.5, 1.3, PROF_SEQ_LEN, device=device).view(1, PROF_SEQ_LEN, 1)
    out_weights = torch.tensor([1.0, 1.0, 1.0, 3.0], device=device).view(1, 1, 4)

    best_mae = 999.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss_mse = (torch.abs(pred - by) * step_weights * out_weights).mean()
            batch_std = pred.reshape(-1, 4).std(dim=0)
            collapse_pen = torch.relu(0.12 - batch_std).sum() * 0.40
            loss = loss_mse + collapse_pen
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        val_mae = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                pred = model(bx)
                val_mae += torch.abs(pred[:, 10:, :] - by[:, 10:, :]).mean().item() * len(bx)
        val_mae /= (len(X) - split)
        if val_mae < best_mae:
            best_mae = val_mae
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print_progress("Психолог", epoch, epochs, t0, f"Val MAE: {val_mae:.4f}")

    model.load_state_dict(best_state)
    model.cpu().eval()

    w1_i = np.round(model.cell.fc1.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b1_i = np.round(model.cell.fc1.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)
    w2_i = np.round(model.cell.fc2.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b2_i = np.round(model.cell.fc2.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)

    val_preds_end = np.array([_eval_profiler_pico_int(s, w1_i, b1_i, w2_i, b2_i) for s in X[split:split+400]])
    val_preds_early = np.array([_eval_profiler_pico_int(s[:3], w1_i, b1_i, w2_i, b2_i) for s in X[split:split+400]])
    for i, nm in enumerate(["Tight", "Bluff", "Fold"]):
        assert val_preds_end[:, i].std() > 0.11, f"ОШИБКА: Выход Психолога {nm} выродился!"
    assert val_preds_end[:, 3].mean() < val_preds_early[:, 3].mean() - 0.15, "ОШИБКА: Uncertainty не снижается!"

    return w1_i, b1_i, w2_i, b2_i
# ==============================================================================
# ЧАСТЬ 4А/10: СЕТЬ №2 — ЖИДКИЙ ГИППОКАМП V4 (ГЕНЕРАТОР ЭПИЗОДОВ)
# ==============================================================================

MEM_SEQ_LEN = 26

@njit(parallel=True)
def generate_memory_batch(num_episodes, seed_offset):
    # 8 внешних входов + 4 рекуррентных состояния = 12 входов
    X_out = np.zeros((num_episodes, MEM_SEQ_LEN, 8), dtype=np.float32)
    Y_out = np.zeros((num_episodes, MEM_SEQ_LEN, 4), dtype=np.float32)

    for ep in prange(num_episodes):
        np.random.seed(seed_offset + ep * 2713)
        step = 0
        self_image = 0.50

        while step < MEM_SEQ_LEN:
            # Начало новой раздачи: имидж сохраняется с плавным затуханием, остальное сбрасывается
            self_image = 0.50 + (self_image - 0.50) * 0.82
            pressure = 0.10
            initiative = 0.50
            story_cred = 0.85

            ai_barrels = 0
            p_aggr = 0
            pot_bb = 1.5
            prev_wet = np.random.uniform(0.05, 0.35)

            plot = np.random.randint(0, 5)
            end_by_fold = (np.random.random() < 0.35)
            fold_street = np.random.randint(1, 4)

            for street in range(4):
                if step >= MEM_SEQ_LEN:
                    break
                if end_by_fold and street >= fold_street:
                    break

                is_new_hand = 1.0 if street == 0 else 0.0
                st_norm = street / 3.0
                cur_wet = prev_wet if street == 0 else min(1.0, max(0.0, prev_wet + np.random.uniform(-0.05, 0.45)))
                wet_delta = max(0.0, cur_wet - prev_wet)
                prev_wet = cur_wet

                last_aggr = 0.50
                intercept = 0.0

                if plot == 0:
                    if np.random.random() < 0.5:
                        last_aggr = 1.0; ai_barrels += 1; pot_bb += 1.5 * (street + 1)
                        initiative = min(1.0, initiative + 0.22); pressure = min(1.0, pressure + 0.18)
                    else:
                        last_aggr = 0.5; p_aggr += 1; pot_bb += 1.5 * (street + 1)
                        initiative = max(0.0, initiative - 0.22); pressure = min(1.0, pressure + 0.18)
                elif plot == 1:
                    if street <= 1:
                        last_aggr = 1.0; ai_barrels += 1; initiative = 0.80; pot_bb += 2.0
                    else:
                        last_aggr = 0.5; intercept = 1.0; p_aggr += 2; initiative = 0.10
                        pressure = min(1.0, pressure + 0.40); story_cred = max(0.25, story_cred - 0.20); pot_bb += 6.0
                elif plot == 2:
                    if street < 3:
                        last_aggr = 0.0; pressure = max(0.05, pressure - 0.03); story_cred = min(0.95, story_cred + 0.02)
                    else:
                        last_aggr = 0.5; intercept = 1.0; p_aggr += 2; initiative = 0.05
                        pressure = 0.90; story_cred = 0.15; pot_bb += 10.0
                elif plot == 3:
                    last_aggr = 1.0; ai_barrels += 1; initiative = min(1.0, 0.70 + ai_barrels * 0.10)
                    pressure = min(1.0, pressure + 0.25); pot_bb += 2.5 * (street + 1)
                    story_cred = max(0.20, story_cred - 0.15 * ai_barrels)
                else:
                    last_aggr = 1.0; pot_bb += 0.6; initiative = min(1.0, initiative + 0.10)
                    pressure = min(1.0, pressure + 0.06)

                X_out[ep, step, 0] = st_norm
                X_out[ep, step, 1] = last_aggr
                X_out[ep, step, 2] = intercept
                X_out[ep, step, 3] = min(1.0, ai_barrels / 3.0)
                X_out[ep, step, 4] = min(1.0, p_aggr / 3.0)
                X_out[ep, step, 5] = min(1.0, pot_bb / 15.0)
                X_out[ep, step, 6] = wet_delta
                X_out[ep, step, 7] = is_new_hand

                Y_out[ep, step, 0] = pressure
                Y_out[ep, step, 1] = initiative
                Y_out[ep, step, 2] = story_cred
                Y_out[ep, step, 3] = self_image
                step += 1

            # Событие вскрытия карт (если не было фолда)
            if not end_by_fold and step < MEM_SEQ_LEN:
                sd_outcome = np.random.random()
                if plot == 3 and sd_outcome < 0.70:
                    self_image = 1.0; sd_signal = 1.0; aggr_flag = 1.0
                elif ai_barrels >= 2 and sd_outcome >= 0.70:
                    self_image = 0.05; sd_signal = 0.0; aggr_flag = 1.0
                else:
                    sd_signal = 0.5; aggr_flag = 0.0

                X_out[ep, step, 0] = 1.0
                X_out[ep, step, 1] = aggr_flag
                X_out[ep, step, 2] = sd_signal
                X_out[ep, step, 3] = min(1.0, ai_barrels / 3.0)
                X_out[ep, step, 4] = min(1.0, p_aggr / 3.0)
                X_out[ep, step, 5] = min(1.0, pot_bb / 15.0)
                X_out[ep, step, 6] = 1.0
                X_out[ep, step, 7] = 0.0

                Y_out[ep, step, 0] = 0.10
                Y_out[ep, step, 1] = 0.50
                Y_out[ep, step, 2] = 0.85
                Y_out[ep, step, 3] = self_image
                step += 1

    return X_out, Y_out
# ==============================================================================
# ЧАСТЬ 4Б/10: СЕТЬ №2 — МОДЕЛЬ И ОБУЧЕНИЕ ГИППОКАМПА V4 (12 -> 20 -> 4)
# ==============================================================================

class MemoryLiquid_QAT(nn.Module):
    def __init__(self, in_features=8, state_size=4, hidden_size=20):
        super().__init__()
        self.state_size = state_size
        self.cell = LiquidCell_QAT(in_features, state_size, hidden_size, w_std=0.22, b_init=0.25)

    def forward(self, x_seq):
        B, T, _ = x_seq.shape
        init_h = torch.tensor([0.10, 0.50, 0.85, 0.50], dtype=x_seq.dtype, device=x_seq.device)
        h = init_h.unsqueeze(0).expand(B, -1)
        outputs = []
        for t in range(T):
            h = self.cell(x_seq[:, t, :], h)
            outputs.append(h)
        return torch.stack(outputs, dim=1)

def _eval_memory_pico_int(seq_8, w1_i, b1_i, w2_i, b2_i):
    state = np.array([13, 64, 109, 64], dtype=np.int64)
    for step_x in seq_8:
        x_int = np.round(step_x * SCALE).astype(np.int64)
        state = eval_liquid_step_pico_int(x_int, state, w1_i, b1_i, w2_i, b2_i)
    return state / float(SCALE)

def train_memory(total_episodes=45000, epochs=45, batch_size=512, lr=0.004):
    print(f"\n[2/5] Обучение Сети №2: Жидкий Гиппокамп V4 (12 -> 20 -> 4)...")
    t0 = time.time()
    generate_memory_batch(8, 42)
    X, Y = generate_memory_batch(total_episodes, 22223)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    perm = np.random.permutation(len(X))
    X, Y = X[perm], Y[perm]
    split = int(len(X) * 0.9)

    train_loader = DataLoader(TensorDataset(torch.from_numpy(X[:split]), torch.from_numpy(Y[:split])), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X[split:]), torch.from_numpy(Y[split:])), batch_size=batch_size * 2, shuffle=False)

    model = MemoryLiquid_QAT(8, 4, 20).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    best_mae = 999.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            out_weights = torch.tensor([1.0, 1.0, 1.0, 4.0], device=device).view(1, 1, 4)
            sd_boost = 1.0 + 14.0 * ((bx[:, :, 0] > 0.9) & (bx[:, :, 6] > 0.9)).float().unsqueeze(-1)
            nh_boost = 1.0 + 6.0 * (bx[:, :, 7] > 0.5).float().unsqueeze(-1)

            loss_mse = (torch.abs(pred - by) * out_weights * sd_boost * nh_boost).mean()
            out_stds = pred.reshape(-1, 4).std(dim=0)
            collapse_pen = torch.relu(0.14 - out_stds).sum() * 0.45
            loss = loss_mse + collapse_pen
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        val_mae = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                val_mae += torch.abs(model(bx) - by).mean().item() * len(bx)
        val_mae /= (len(X) - split)
        if val_mae < best_mae:
            best_mae = val_mae
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print_progress("Гиппокамп", epoch, epochs, t0, f"Val MAE: {val_mae:.4f}")

    model.load_state_dict(best_state)
    model.cpu().eval()

    w1_i = np.round(model.cell.fc1.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b1_i = np.round(model.cell.fc1.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)
    w2_i = np.round(model.cell.fc2.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b2_i = np.round(model.cell.fc2.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)

    seq_test = np.array([
        [0.00, 1.0, 0.0, 0.33, 0.0, 0.15, 0.00, 1.0],
        [0.33, 1.0, 0.0, 0.66, 0.0, 0.35, 0.10, 0.0],
        [0.66, 1.0, 0.0, 1.00, 0.0, 0.65, 0.15, 0.0],
        [1.00, 1.0, 1.0, 1.00, 0.0, 0.90, 1.00, 0.0],
        [0.00, 0.5, 0.0, 0.00, 0.33, 0.10, 0.00, 1.0]
    ], dtype=np.float32)
    m_res = _eval_memory_pico_int(seq_test, w1_i, b1_i, w2_i, b2_i)
    assert m_res[3] > 0.58 and m_res[0] < 0.35, f"ОШИБКА Памяти V4: SelfImage={m_res[3]:.2f}, Pressure={m_res[0]:.2f}"

    return w1_i, b1_i, w2_i, b2_i
# ==============================================================================
# ЧАСТЬ 5А/10: СЕТЬ №3 — ЖИДКОЕ СОЗНАНИЕ / АРБИТР (ГЕНЕРАТОР ЭПИЗОДОВ)
# ==============================================================================

BRAIN_SEQ = 32

@njit(parallel=True)
def generate_brain_batch(num_episodes, seed_offset):
    X_out = np.zeros((num_episodes, BRAIN_SEQ, 13), dtype=np.float32)
    Y_out = np.zeros((num_episodes, BRAIN_SEQ, 6), dtype=np.float32)

    for ep in prange(num_episodes):
        np.random.seed(seed_offset + ep * 2311)
        arch1 = ep % 6
        tight, bluff, fold_p = sample_archetype(arch1)

        is_trapper = (np.random.random() < 0.55)
        trap_step = np.random.randint(10, 22)
        arch2 = 1 if arch1 in (0, 2, 3) else 0
        t2, b2, f2 = sample_archetype(arch2)

        est_t, est_b, est_f = tight, bluff, fold_p
        uncertainty = 0.92
        sd_mem = 0.5
        self_img = 0.5
        deception_phase = 0.0
        step = 0

        while step < BRAIN_SEQ:
            if is_trapper and step >= trap_step:
                tight, bluff, fold_p = t2, b2, f2
                uncertainty = min(0.95, uncertainty + 0.50)

            dealer = 1.0 if (step & 1) == 0 else 0.0
            spr = np.random.uniform(0.15, 1.0)
            deception_phase = (deception_phase + np.random.uniform(0.14, 0.28)) % 1.0

            pressure = 0.15
            initiative = 0.50
            story_cred = 0.85
            self_img = 0.50 + (self_img - 0.50) * 0.65

            for street in range(4):
                if step >= BRAIN_SEQ:
                    break

                act_roll = np.random.random()
                raw_style_shock = 0.0
                raw_mem_shock = 0.0

                if act_roll < 0.25 + fold_p * 0.25:
                    hand_done = True
                    sd_mem = 0.5 + (sd_mem - 0.5) * 0.75
                    uncertainty = max(0.08, uncertainty - 0.07)
                elif act_roll < 0.65 - bluff * 0.25:
                    raw_style_shock = max(0.0, est_b - 0.65) * 0.8
                    pressure = min(1.0, pressure + 0.12)
                    uncertainty = max(0.08, uncertainty - 0.06)
                    hand_done = False
                else:
                    raw_style_shock = min(1.0, max(0.0, (est_t - 0.45) * 1.4 + (0.5 - est_b) * 0.6))
                    if initiative > 0.55 or story_cred < 0.65 or np.random.random() < 0.25:
                        raw_mem_shock = min(1.0, 0.55 + np.random.uniform(0.0, 0.45))
                        story_cred = max(0.15, story_cred - 0.35)
                        uncertainty = min(0.95, uncertainty + 0.18)
                    else:
                        uncertainty = max(0.08, uncertainty - 0.10)

                    initiative = max(0.0, initiative - 0.35)
                    pressure = min(1.0, pressure + 0.30)
                    hand_done = False

                style_shock = raw_style_shock if raw_style_shock >= 0.27 else 0.0
                mem_shock = raw_mem_shock if raw_mem_shock >= 0.27 else 0.0

                est_t = est_t * 0.86 + tight * 0.14
                est_b = est_b * 0.86 + bluff * 0.14
                est_f = est_f * 0.86 + fold_p * 0.14

                if street == 3 and not hand_done:
                    uncertainty = max(0.05, uncertainty * 0.50)
                    if np.random.random() < 0.30:
                        self_img = 0.90
                    elif np.random.random() < bluff:
                        sd_mem = 0.90

                st_norm = street / 3.0

                trust_prof = min(0.96, max(0.10, 0.86 - style_shock * 0.85 - abs(sd_mem - 0.5) * 0.45 - uncertainty * 0.25))
                trust_mem = min(0.96, max(0.10, 0.88 - mem_shock * 0.90))

                trap_sig = 0.5 + 0.42 * math.sin(deception_phase * 6.283)
                img_penalty = max(0.0, (self_img - 0.55) * 0.85)
                deception = min(0.95, max(0.05, trap_sig * (0.65 + dealer * 0.25) - img_penalty))

                agg_boost = (1.0 - initiative) * 0.35 * trust_mem
                rng_tight = 0.20 + est_t * 0.32 * trust_prof + agg_boost - (sd_mem - 0.5) * 0.25
                rng_tight = min(0.95, max(0.08, rng_tight))

                commit = 0.48 + (1.0 - spr) * 0.28 + (self_img - 0.5) * 0.35 - (1.0 - initiative) * 0.20 * trust_mem
                commit = min(0.95, max(0.08, commit))

                probe_drive = uncertainty * (1.0 - st_norm * 0.65) * (0.45 + initiative * 0.55) * (1.0 - mem_shock * 0.80)
                probe_drive = min(0.95, max(0.04, probe_drive))

                X_out[ep, step, 0] = est_t; X_out[ep, step, 1] = est_b; X_out[ep, step, 2] = est_f
                X_out[ep, step, 3] = uncertainty
                X_out[ep, step, 4] = pressure; X_out[ep, step, 5] = initiative; X_out[ep, step, 6] = story_cred
                X_out[ep, step, 7] = self_img; X_out[ep, step, 8] = style_shock; X_out[ep, step, 9] = mem_shock
                X_out[ep, step, 10] = sd_mem; X_out[ep, step, 11] = dealer; X_out[ep, step, 12] = st_norm

                Y_out[ep, step, 0] = trust_prof; Y_out[ep, step, 1] = trust_mem; Y_out[ep, step, 2] = deception
                Y_out[ep, step, 3] = rng_tight; Y_out[ep, step, 4] = commit; Y_out[ep, step, 5] = probe_drive

                step += 1
                if hand_done:
                    sd_mem = 0.5 + (sd_mem - 0.5) * 0.80
                    break

    return X_out, Y_out
# ==============================================================================
# ЧАСТЬ 5Б/10: СЕТЬ №3 — МОДЕЛЬ И ОБУЧЕНИЕ СОЗНАНИЯ / АРБИТРА (19 -> 28 -> 6)
# ==============================================================================

class BrainLiquid_QAT(nn.Module):
    def __init__(self, in_features=13, state_size=6, hidden_size=28):
        super().__init__()
        self.state_size = state_size
        self.cell = LiquidCell_QAT(in_features, state_size, hidden_size, w_std=0.20, b_init=0.25)

    def forward(self, x_seq):
        B, T, _ = x_seq.shape
        init_h = torch.tensor([0.80, 0.85, 0.50, 0.50, 0.50, 0.75], dtype=x_seq.dtype, device=x_seq.device)
        h = init_h.unsqueeze(0).expand(B, -1)
        outputs = []
        for t in range(T):
            h = self.cell(x_seq[:, t, :], h)
            outputs.append(h)
        return torch.stack(outputs, dim=1)

def _eval_brain_pico_int(seq_13, w1_i, b1_i, w2_i, b2_i):
    state = np.array([102, 109, 64, 64, 64, 96], dtype=np.int64)
    for step_x in seq_13:
        x_int = np.round(step_x * SCALE).astype(np.int64)
        state = eval_liquid_step_pico_int(x_int, state, w1_i, b1_i, w2_i, b2_i)
    return state / float(SCALE)

def train_brain(total_episodes=45000, epochs=45, batch_size=512, lr=0.004):
    print(f"\n[3/5] Обучение Сети №3: Жидкое Сознание / Арбитр CfC (19 -> 28 -> 6)...")
    t0 = time.time()
    generate_brain_batch(8, 42)
    X, Y = generate_brain_batch(total_episodes, 33331)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    perm = np.random.permutation(len(X))
    X, Y = X[perm], Y[perm]
    split = int(len(X) * 0.9)

    train_loader = DataLoader(TensorDataset(torch.from_numpy(X[:split]), torch.from_numpy(Y[:split])), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X[split:]), torch.from_numpy(Y[split:])), batch_size=batch_size * 2, shuffle=False)

    model = BrainLiquid_QAT(13, 6, 28).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    best_mae = 999.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            bx_noisy = torch.clamp(bx + torch.randn_like(bx) * 0.035, 0.0, 1.0)
            optimizer.zero_grad()
            pred = model(bx_noisy)
            shock_boost = 1.0 + 5.0 * ((bx[:, :, 8] > 0.3) | (bx[:, :, 9] > 0.3)).float().unsqueeze(-1)
            loss_mse = (torch.abs(pred - by) * shock_boost).mean()

            out_stds = pred.reshape(-1, 6).std(dim=0)
            collapse_pen = torch.relu(0.13 - out_stds).sum() * 0.45
            loss = loss_mse + collapse_pen
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        val_mae = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                val_mae += torch.abs(model(bx) - by).mean().item() * len(bx)
        val_mae /= (len(X) - split)
        if val_mae < best_mae:
            best_mae = val_mae
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print_progress("Сознание", epoch, epochs, t0, f"Val MAE: {val_mae:.4f}")

    model.load_state_dict(best_state)
    model.cpu().eval()

    w1_i = np.round(model.cell.fc1.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b1_i = np.round(model.cell.fc1.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)
    w2_i = np.round(model.cell.fc2.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b2_i = np.round(model.cell.fc2.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)

    seq_trap = np.array([
        [0.50, 0.50, 0.50, 0.20, 0.15, 0.50, 0.85, 0.50, 0.00, 0.00, 0.50, 1.0, 0.00],
        [0.50, 0.50, 0.50, 0.40, 0.85, 0.10, 0.20, 0.50, 0.00, 0.85, 0.50, 1.0, 1.00]
    ], dtype=np.float32)
    b_res = _eval_brain_pico_int(seq_trap, w1_i, b1_i, w2_i, b2_i)
    assert b_res[1] < 0.40, f"ОШИБКА Мозга: Trust_Memory не упал при сломе линии ({b_res[1]:.2f})!"

    return w1_i, b1_i, w2_i, b2_i
# ==============================================================================
# ЧАСТЬ 6А/10: СЕТЬ №4 — ПРЕФЛОП-ТАКТИК V4 (ГЕНЕРАТОР ДАННЫХ)
# ==============================================================================

@njit(parallel=True)
def generate_preflop_batch(num_samples, seed_offset):
    # Входы 0..5: тактика (pf_eq, dealer, bb_left, pot_odds, raises, momentum)
    # Входы 6..16: психология/контекст для FiLM (self_img, tight..probe_drive)
    X_out = np.zeros((num_samples, 17), dtype=np.float32)
    Y_out = np.zeros((num_samples, 4), dtype=np.float32)

    for idx in prange(num_samples):
        np.random.seed(seed_offset + idx * 1301)

        c1 = np.random.randint(0, 52)
        c2 = np.random.randint(0, 51)
        if c2 >= c1:
            c2 += 1
        r1, r2 = c1 % 13, c2 % 13
        is_pair_ai = (r1 == r2)
        pf_eq = get_pf_score(c1, c2)

        dealer = 1.0 if (idx & 1) == 0 else 0.0
        bb_left = np.random.uniform(3.0, 12.0) if np.random.random() < 0.40 else np.random.uniform(12.0, 35.0)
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

        scen = np.random.randint(0, 4)
        if scen == 0 and dealer == 1.0:
            pot = 1.5; to_call = min(bb_left, 0.5); raises = 0
            opp_range_min = 0.08
        elif scen == 1 and dealer == 0.0:
            pot = 2.0; to_call = 0.0; raises = 0
            opp_range_min = 0.12 + tight * 0.25 * trust_prof
        elif scen == 2:
            open_sz = min(bb_left + 0.5, np.random.uniform(2.2, 3.2))
            pot = 1.0 + open_sz
            to_call = min(bb_left, open_sz - (0.5 if dealer == 1.0 else 1.0))
            raises = 1
            opp_range_min = 0.20 + (tight * 0.35 - bluff * 0.15) * trust_prof + rng_tight * 0.12
        else:
            three_bet = min(bb_left + 2.0, np.random.uniform(6.0, 14.0))
            pot = 2.5 + three_bet
            to_call = min(bb_left, three_bet - 2.5)
            raises = 2
            opp_range_min = 0.40 + (tight * 0.32 - bluff * 0.16) * trust_prof + rng_tight * 0.18

        opp_range_min = min(0.88, max(0.08, opp_range_min))
        pot_odds = to_call / (pot + to_call) if (pot + to_call) > 0.0 else 0.0

        avg_opp_pf = (opp_range_min + 0.99) * 0.5
        is_pair_op = (avg_opp_pf > 0.65 and np.random.random() < 0.35)
        win_eq = showdown_win_prob_realistic(pf_eq, avg_opp_pf, is_pair_ai, is_pair_op)
        if dealer == 1.0:
            win_eq = min(0.92, win_eq + 0.03)

        ev_fold = 0.0

        trap_call_bonus = deception * max(0.0, pf_eq - 0.90) * 0.85
        eqr = 0.84 + (0.05 if dealer == 1.0 else -0.07) - bluff * 0.12 * trust_prof
        if raises == 0 and to_call > 0.0:
            eqr -= 0.14

        implied_bonus = max(0.0, (pf_eq - 0.66) * (1.0 - fold_p * trust_prof) * 0.45)
        ev_call = (pot + to_call) * (win_eq * eqr) - to_call + implied_bonus + trap_call_bonus

        if bb_left <= to_call + 1.5:
            ev_std_raise = -99.0
        else:
            std_add = min(bb_left, max(to_call + 1.5, pot * 0.85))
            base_fe = 0.68 if raises == 0 else 0.50
            img_fe_mod = max(0.0, (self_img - 0.5) * 0.35)
            fe_std = (fold_p * (base_fe - opp_range_min * 0.35) + tight * 0.22 - bluff * 0.10) * trust_prof + 0.25 * (1.0 - trust_prof) - img_fe_mod
            if raises >= 2:
                fe_std *= 0.45
            fe_std = min(0.84, max(0.06, fe_std))

            called_opp_pf = min(0.95, avg_opp_pf + 0.08 - img_fe_mod * 0.25)
            win_when_called = showdown_win_prob_realistic(pf_eq, called_opp_pf, is_pair_ai, False)
            deception_bluff = deception * max(0.0, 0.55 - pf_eq) * 0.55 if (raises == 0 and self_img < 0.65) else 0.0

            playable_probe = (0.48 <= pf_eq <= 0.74) and (raises <= 1) and (bb_left > 10.0)
            probe_bonus = probe_drive * 0.32 if playable_probe else 0.0

            initiative_bonus = (0.34 if dealer == 1.0 else 0.22) + commit * 0.22
            ev_when_called = (pot + std_add * 2.0) * win_when_called - std_add + initiative_bonus
            ev_std_raise = fe_std * pot + (1.0 - fe_std) * ev_when_called + deception_bluff + probe_bonus

        if bb_left <= to_call + 0.2:
            ev_allin = -99.0
        else:
            push_amt = bb_left
            stack_pressure = 1.05 if bb_left <= 12.0 else 0.65
            fe_push = ((fold_p * 0.55 + tight * 0.30 - opp_range_min * 0.30) * trust_prof + 0.20 * (1.0 - trust_prof)) * stack_pressure
            if raises >= 2:
                fe_push *= 0.55
            fe_push = min(0.85, max(0.06, fe_push))

            call_opp_pf = min(0.96, 0.55 + (tight * 0.20 + fold_p * 0.12) * trust_prof + rng_tight * 0.10)
            win_allin = showdown_win_prob_realistic(pf_eq, call_opp_pf, is_pair_ai, True)
            commit_bonus = (commit - 0.5) * 0.35
            ev_called_allin = (pot + push_amt * 2.0) * win_allin - push_amt + commit_bonus
            ev_allin = fe_push * pot + (1.0 - fe_push) * ev_called_allin

        if momentum < -0.45 and bb_left < 9.0:
            ev_allin += 0.18

        X_out[idx, 0] = pf_eq; X_out[idx, 1] = dealer; X_out[idx, 2] = min(bb_left, 25.0) / 25.0
        X_out[idx, 3] = pot_odds; X_out[idx, 4] = min(float(raises), 3.0) / 3.0; X_out[idx, 5] = momentum
        X_out[idx, 6] = self_img; X_out[idx, 7] = tight; X_out[idx, 8] = bluff
        X_out[idx, 9] = fold_p; X_out[idx, 10] = uncertainty; X_out[idx, 11] = trust_prof
        X_out[idx, 12] = trust_mem; X_out[idx, 13] = deception; X_out[idx, 14] = rng_tight
        X_out[idx, 15] = commit; X_out[idx, 16] = probe_drive

        Y_out[idx, 0] = ev_fold; Y_out[idx, 1] = ev_call; Y_out[idx, 2] = ev_std_raise; Y_out[idx, 3] = ev_allin

    return X_out, Y_out
# ==============================================================================
# ЧАСТЬ 6Б/10: СЕТЬ №4 — МОДЕЛЬ И ОБУЧЕНИЕ ПРЕФЛОПА V4 (FiLM-МОДУЛЯЦИЯ)
# ==============================================================================

class PreflopFiLMNet_QAT(nn.Module):
    def __init__(self, tact_f=6, ctx_f=11, hidden_size=32, out_actions=4):
        super().__init__()
        self.tact_f = tact_f
        self.fc_tact = QATLinear(tact_f, hidden_size, w_std=0.22, b_init=0.25)
        self.film = FiLMBlock_QAT(ctx_f, hidden_size)
        self.fc_out = QATLinear(hidden_size, out_actions, w_std=0.18, b_init=0.0)

    def forward(self, x):
        x_tact = x[:, :self.tact_f]
        x_ctx = x[:, self.tact_f:]
        h1 = self.fc_tact(x_tact, is_output=False)
        h1_mod = self.film(h1, x_ctx)
        return self.fc_out(h1_mod, is_output=True)

def _eval_preflop_pico_int(x_vec, wt1, bt1, wf, bf, wo, bo):
    x_int = np.round(x_vec * SCALE).astype(np.int64)
    x_tact = x_int[:6]
    x_ctx = x_int[6:]

    z1 = (x_tact @ wt1 + bt1) // SCALE
    h1 = np.clip(z1, 0, SCALE)

    zg = (x_ctx @ wf + bf) // SCALE
    gamma = np.clip(zg, 0, SCALE * 2)

    h1_mod = np.clip((h1 * gamma) // SCALE, 0, SCALE)
    q_vals_scaled = h1_mod @ wo + bo
    return q_vals_scaled / float(SCALE * SCALE)

def train_preflop(total_samples=360000, epochs=42, batch_size=2048, lr=0.004):
    print(f"\n[4/5] Обучение Сети №4: Префлоп-Тактик V4 с FiLM (6+11 -> 32 -> 4)...")
    t0 = time.time()
    generate_preflop_batch(16, 42)
    X, Y = generate_preflop_batch(total_samples, 77777)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    perm = np.random.permutation(len(X))
    X, Y = X[perm], Y[perm]
    split = int(len(X) * 0.9)

    train_loader = DataLoader(TensorDataset(torch.from_numpy(X[:split]), torch.from_numpy(Y[:split])), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X[split:]), torch.from_numpy(Y[split:])), batch_size=batch_size * 2, shuffle=False)

    model = PreflopFiLMNet_QAT(6, 11, 32, 4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)
    criterion = nn.SmoothL1Loss(beta=1.0)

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
            act_std = pred[:, 1:].std(dim=0).mean()
            collapse_pen = torch.relu(0.75 - act_std) * 0.25
            loss = loss_q + collapse_pen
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

        print_progress("Префлоп V4", epoch, epochs, t0, f"Точность: {acc:.2f}%")

    model.load_state_dict(best_state)
    model.cpu().eval()

    wt1 = np.round(model.fc_tact.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    bt1 = np.round(model.fc_tact.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)
    wf = np.round(model.film.fc_gamma.weight.detach().numpy().T * SCALE).astype(np.int32)
    bf = np.round(model.film.fc_gamma.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)
    wo = np.round(model.fc_out.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    bo = np.round(model.fc_out.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)

    test_ak = np.array([0.86, 1.0, 0.80, 0.25, 0.0, 0.0, 0.50, 0.50, 0.50, 0.50, 0.20, 0.85, 0.85, 0.50, 0.50, 0.60, 0.15], dtype=np.float32)
    q_ak = _eval_preflop_pico_int(test_ak, wt1, bt1, wf, bf, wo, bo)
    assert np.argmax(q_ak) in (2, 3), f"ОШИБКА Префлопа V4: с AKs на баттоне бот не рейзит (Q={q_ak})!"

    val_preds = np.array([_eval_preflop_pico_int(row, wt1, bt1, wf, bf, wo, bo) for row in X[split:split+2500]])
    chosen = np.argmax(val_preds, axis=1)
    dist = [np.mean(chosen == i) * 100.0 for i in range(4)]
    print(f"      Баланс Префлопа V4: Fold={dist[0]:.1f}%, Call={dist[1]:.1f}%, StdRaise={dist[2]:.1f}%, All-In={dist[3]:.1f}%")
    assert dist[2] >= 15.0, f"ОШИБКА Префлопа V4: Слишком мало рейзов ({dist[2]:.1f}% < 15%)!"

    return wt1, bt1, wf, bf, wo, bo
# ==============================================================================
# ЧАСТЬ 7А/10: СЕТЬ №5 — ПОСТФЛОП-УЧИТЕЛЬ V4 (ЧИСТАЯ МАТЕМАТИКА EV)
# ==============================================================================

@njit(inline='always')
def calc_postflop_evs_v4(eq, draw_pot, blocker_score, wetness, pot_odds, spr, street_norm,
                         pf_aggr, raises_norm, momentum, dealer,
                         tight, bluff, fold_p, uncertainty,
                         pressure, initiative, story_cred, self_img,
                         trust_prof, trust_mem, deception, rng_tight, commit, probe_drive):
    eff_eq = min(0.98, eq + draw_pot * (1.0 - street_norm * 0.60))
    to_call_pot = pot_odds / max(1e-4, 1.0 - pot_odds) if pot_odds > 0.0 else 0.0

    eff_tight = tight * trust_prof + 0.50 * (1.0 - trust_prof)
    eff_bluff = bluff * trust_prof + 0.45 * (1.0 - trust_prof)
    eff_fold = fold_p * trust_prof + 0.45 * (1.0 - trust_prof)

    eff_init = initiative * trust_mem + 0.50 * (1.0 - trust_mem)
    eff_cred = story_cred * trust_mem + 0.70 * (1.0 - trust_mem)

    mom_fe_shift = momentum * 0.05
    mom_catch_shift = -momentum * 0.06

    # 0. FOLD
    ev_fold = 0.0

    # 1. CHECK / CALL
    pos_bonus = 0.05 if dealer > 0.5 else -0.04
    if to_call_pot <= 0.001:
        trap_bonus = deception * max(0.0, eq - 0.78) * 0.35 * (1.0 - max(0.0, self_img - 0.5))
        # Штраф за бесплатную карту применяется только к рукам с реальным эквити (> 0.25), но не к воздуху!
        protect_need = min(1.0, max(0.0, (eq - 0.25) * 1.6))
        free_card_tax = (0.08 + wetness * 0.14) * (1.0 - street_norm * 0.45) * protect_need
        ev_call = eq * (0.82 + pos_bonus) + trap_bonus - free_card_tax
    else:
        blocker_catch = blocker_score * 0.09 if street_norm > 0.8 else 0.0
        cred_penalty = max(0.0, 0.55 - eff_cred) * (0.25 if eff_bluff > 0.55 else -0.25)
        bluff_catch_boost = eff_bluff * (0.14 if street_norm > 0.8 else 0.08) + cred_penalty + mom_catch_shift + blocker_catch
        if trust_prof < 0.35 and eq < 0.60:
            bluff_catch_boost -= 0.12
        adj_eq = min(0.96, max(0.04, eff_eq + bluff_catch_boost + pos_bonus * 0.5))
        implied = draw_pot * (1.0 - eff_fold) * min(spr, 0.65) * 0.50 if street_norm < 0.9 else 0.0
        ev_call = (1.0 + to_call_pot) * adj_eq - to_call_pot + implied

    # 2. BET SMALL (Умеренный контбет, добор или мин-рейз)
    bet_small = max(to_call_pot * 2.0, 0.45)
    if spr * 10.0 < bet_small * 0.8:
        ev_bet_small = -99.0
    else:
        cbet_boost = 0.14 if (pf_aggr > 0.5 and street_norm < 0.4) else (eff_init - 0.5) * 0.16
        img_fe_drop = max(0.0, (self_img - 0.55) * 0.45)
        fe_small = eff_fold * (0.56 - wetness * 0.10) + cbet_boost - raises_norm * 0.24 - img_fe_drop + pos_bonus + mom_fe_shift
        if to_call_pot > 0.0:
            fe_small *= 0.68
        fe_small = min(0.80, max(0.05, fe_small))

        # Нелинейное сжатие эквити при колле (натсы не теряют силу так сильно, как средние руки)
        pen_small = (0.35 + eff_tight * 0.30 + rng_tight * 0.25) * (1.0 - img_fe_drop)
        called_eq_small = max(0.04, eff_eq ** (1.0 + pen_small))

        value_extract = max(0.0, eq - 0.55) * (1.0 - eff_fold + img_fe_drop * 0.5) * 0.42
        barrel_brake = max(0.0, (pressure - 0.60) * 0.40)

        has_equity_or_block = (draw_pot >= 0.10) or (blocker_score >= 0.45)
        semibluff_bonus = max(0.0, (draw_pot * 0.34 + blocker_score * 0.14 + deception * 0.10 * max(0.0, 0.45 - eq) - barrel_brake - img_fe_drop * 0.35)) if (street_norm < 0.8 and has_equity_or_block) else 0.0

        probe_bonus = 0.0
        if to_call_pot == 0.0 and raises_norm == 0.0 and street_norm < 0.7 and wetness < 0.45:
            probe_bonus = probe_drive * 0.24 * (1.0 - barrel_brake)

        ev_called_small = (1.0 + bet_small * 2.0) * called_eq_small - bet_small + value_extract + semibluff_bonus
        ev_bet_small = fe_small * 1.0 + (1.0 - fe_small) * ev_called_small + probe_bonus
        if street_norm > 0.8 and eq < 0.28 and blocker_score < 0.45:
            ev_bet_small -= 0.35

    # 3. BET BIG / OVERBET / ALL-IN
    bet_big = max(to_call_pot * 3.1, 1.05)
    if spr * 10.0 < to_call_pot + 0.15:
        ev_bet_big = -99.0
    else:
        img_fe_drop = max(0.0, (self_img - 0.55) * 0.45)
        blocker_fe_boost = blocker_score * 0.10 * wetness
        fe_big = eff_fold * (0.70 - wetness * 0.08) + eff_tight * 0.14 + blocker_fe_boost - raises_norm * 0.22 - img_fe_drop + pos_bonus + mom_fe_shift
        if to_call_pot > 0.0:
            fe_big *= 0.75
        fe_big = min(0.85, max(0.05, fe_big))

        pen_big = (0.55 + eff_tight * 0.40 + rng_tight * 0.35) * (1.0 - img_fe_drop)
        called_eq_big = max(0.03, eff_eq ** (1.0 + pen_big))

        protect_bonus = (0.12 + wetness * 0.35) * max(0.0, eq - 0.62)
        img_value_trap = max(0.0, (self_img - 0.55)) * max(0.0, eq - 0.70) * 0.85
        commit_boost = (commit - 0.5) * 0.28 * max(0.0, eq - 0.52)

        river_bluff = 0.0
        if street_norm > 0.8 and eq < 0.28:
            if blocker_score >= 0.55 and eff_fold > 0.52 and pressure < 0.70 and img_fe_drop < 0.15:
                river_bluff = (0.16 + blocker_score * 0.22) * (0.5 + deception * 0.5)
            elif blocker_score < 0.45:
                river_bluff = -0.35

        ev_called_big = (1.0 + bet_big * 2.0) * called_eq_big - bet_big + protect_bonus + commit_boost + img_value_trap
        ev_bet_big = fe_big * 1.0 + (1.0 - fe_big) * ev_called_big + river_bluff

    if momentum < -0.5 and eq < 0.28 and street_norm > 0.8 and blocker_score < 0.55:
        ev_bet_big -= 0.15

    return ev_fold, ev_call, ev_bet_small, ev_bet_big
# ==============================================================================
# ЧАСТЬ 7Б/10: СЕТЬ №5 — ГЕНЕРАТОР ДАННЫХ ПОСТФЛОП-ТАКТИКА V4 (25 ВХОДОВ)
# ==============================================================================

@njit(parallel=True)
def generate_postflop_batch(num_samples, seed_offset):
    # Входы 0..10: тактика (0..4 идут через Input-KAN: eq, blocker_score, wetness, pot_odds, spr)
    # Входы 11..24: контекст и психология для FiLM-модуляции
    X_out = np.zeros((num_samples, 25), dtype=np.float32)
    Y_out = np.zeros((num_samples, 4), dtype=np.float32)

    for idx in prange(num_samples):
        np.random.seed(seed_offset + idx * 1747)

        r_st = np.random.random()
        street = 1 if r_st < 0.42 else (2 if r_st < 0.74 else 3)
        street_norm = street / 3.0

        eq = np.random.uniform(0.05, 0.96)
        wetness = np.random.uniform(0.0, 1.0)
        dealer = 1.0 if (idx & 1) == 0 else 0.0

        if street < 3 and eq < 0.65 and np.random.random() < 0.35:
            r_dr = np.random.random()
            draw_pot = 0.16 if r_dr < 0.35 else (0.12 if r_dr < 0.70 else 0.24)
        else:
            draw_pot = 0.0

        if wetness < 0.25:
            blocker_score = np.random.uniform(0.0, 0.35)
        else:
            blocker_score = np.random.uniform(0.0, 1.0) if np.random.random() < 0.65 else np.random.uniform(0.55, 1.0)

        r_act = np.random.random()
        if r_act < 0.52:
            pot_odds = 0.0; raises = 0
            spr = np.random.uniform(0.25, 1.0)
        elif r_act < 0.86:
            bet_rel = np.random.uniform(0.25, 1.15)
            pot_odds = bet_rel / (1.0 + 2.0 * bet_rel)
            raises = 1
            spr = np.random.uniform(0.10, 0.85)
        else:
            bet_rel = np.random.uniform(0.60, 1.60)
            pot_odds = bet_rel / (1.0 + 2.0 * bet_rel)
            raises = 2
            spr = np.random.uniform(0.05, 0.55)

        pf_aggr = 1.0 if ((idx >> 1) & 1) == 0 else 0.0
        raises_norm = min(float(raises), 3.0) / 3.0
        momentum = np.random.uniform(-1.0, 1.0)

        tight = np.random.uniform(0.10, 0.92)
        bluff = np.random.uniform(0.10, 0.90)
        fold_p = np.random.uniform(0.10, 0.90)
        uncertainty = np.random.uniform(0.08, 0.95)

        pressure = np.random.uniform(0.10, 0.95)
        initiative = np.random.uniform(0.05, 0.95)
        story_cred = np.random.uniform(0.15, 0.95)
        self_img = np.random.uniform(0.15, 0.95)

        trust_prof = np.random.uniform(0.15, 0.95)
        trust_mem = np.random.uniform(0.15, 0.95)
        deception = np.random.uniform(0.08, 0.92)
        rng_tight = np.random.uniform(0.12, 0.90)
        commit = np.random.uniform(0.12, 0.92)
        probe_drive = np.random.uniform(0.05, 0.92)

        ev0, ev1, ev2, ev3 = calc_postflop_evs_v4(
            eq, draw_pot, blocker_score, wetness, pot_odds, spr, street_norm,
            pf_aggr, raises_norm, momentum, dealer,
            tight, bluff, fold_p, uncertainty,
            pressure, initiative, story_cred, self_img,
            trust_prof, trust_mem, deception, rng_tight, commit, probe_drive
        )

        # Первые 5 входов - ключевые нелинейные величины для Input-KAN!
        X_out[idx, 0] = eq; X_out[idx, 1] = blocker_score; X_out[idx, 2] = wetness
        X_out[idx, 3] = pot_odds; X_out[idx, 4] = spr
        # Входы 5..10 - остальная тактика
        X_out[idx, 5] = draw_pot; X_out[idx, 6] = street_norm; X_out[idx, 7] = pf_aggr
        X_out[idx, 8] = raises_norm; X_out[idx, 9] = momentum; X_out[idx, 10] = dealer
        # Входы 11..24 - контекст и психология для FiLM
        X_out[idx, 11] = tight; X_out[idx, 12] = bluff; X_out[idx, 13] = fold_p
        X_out[idx, 14] = uncertainty; X_out[idx, 15] = pressure; X_out[idx, 16] = initiative
        X_out[idx, 17] = story_cred; X_out[idx, 18] = self_img; X_out[idx, 19] = trust_prof
        X_out[idx, 20] = trust_mem; X_out[idx, 21] = deception; X_out[idx, 22] = rng_tight
        X_out[idx, 23] = commit; X_out[idx, 24] = probe_drive

        Y_out[idx, 0] = ev0; Y_out[idx, 1] = ev1; Y_out[idx, 2] = ev2; Y_out[idx, 3] = ev3

    return X_out, Y_out
# ==============================================================================
# ЧАСТЬ 8/10: СЕТЬ №5 — ПОСТФЛОП-ТАКТИК V4 (INPUT-KAN + FiLM-МОДУЛЯЦИЯ)
# ==============================================================================

class PostflopKANFiLMNet_QAT(nn.Module):
    """
    Гибридная архитектура Постфлоп-Тактика V4:
    - Первые 5 входов (eq, blocker, wetness, pot_odds, spr) проходят через PiecewiseKAN_QAT (8 сегментов).
    - Все 11 тактических входов формируют скрытый слой h1 (48 нейронов).
    - 14 контекстных входов (Психолог, Память, Арбитр) модулируют h1 через FiLMBlock_QAT (множитель gamma).
    - Второй тактический слой h2 (24 нейрона) выдает итоговые EV 4 действий.
    """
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
# ==============================================================================
# ЧАСТЬ 9/10: ОБУЧЕНИЕ И ПРОВЕРКА ПОСТФЛОП-ТАКТИКА V4
# ==============================================================================

def train_postflop(total_samples=550000, epochs=48, batch_size=2048, lr=0.004):
    print(f"\n[5/5] Обучение Сети №5: Постфлоп-Тактик V4 (Input-KAN + FiLM, 11+14 -> 48 -> 24 -> 4)...")
    t0 = time.time()
    generate_postflop_batch(16, 42)
    X, Y = generate_postflop_batch(total_samples, 99991)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    perm = np.random.permutation(len(X))
    X, Y = X[perm], Y[perm]
    split = int(len(X) * 0.9)

    train_loader = DataLoader(TensorDataset(torch.from_numpy(X[:split]), torch.from_numpy(Y[:split])), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X[split:]), torch.from_numpy(Y[split:])), batch_size=batch_size * 2, shuffle=False)

    model = PostflopKANFiLMNet_QAT(kan_f=5, tact_f=11, ctx_f=14, h1_size=48, h2_size=24, out_actions=4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)
    criterion = nn.SmoothL1Loss(beta=0.15)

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
            act_std = pred[:, 1:].std(dim=0).mean()
            collapse_pen = torch.relu(0.18 - act_std) * 0.30
            kan_reg = model.kan.smoothness_loss() * 0.15
            loss = loss_q + collapse_pen + kan_reg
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

        print_progress("Постфлоп V4", epoch, epochs, t0, f"Точность: {acc:.2f}%")

    model.load_state_dict(best_state)
    model.cpu().eval()

    knots_i = np.clip(np.round(model.kan.knots.detach().numpy() * SCALE), 0, SCALE).astype(np.int32)
    wt1 = np.round(model.fc_tact1.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    bt1 = np.round(model.fc_tact1.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)
    wf = np.round(model.film.fc_gamma.weight.detach().numpy().T * SCALE).astype(np.int32)
    bf = np.round(model.film.fc_gamma.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)
    wt2 = np.round(model.fc_tact2.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    bt2 = np.round(model.fc_tact2.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)
    wo = np.round(model.fc_out.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    bo = np.round(model.fc_out.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)

    # Юнит-тест 1: Контбет с топ-парой (входы 0..4: eq, blocker, wetness, pot_odds, spr; 5..10: draw, street, pf_aggr, raises, mom, dealer)
    test_cbet = np.array([
        0.68, 0.20, 0.15, 0.00, 0.70,
        0.00, 0.33, 1.00, 0.00, 0.00, 1.00,
        0.50, 0.50, 0.50, 0.25, 0.30, 0.80, 0.85, 0.50, 0.85, 0.85, 0.50, 0.50, 0.60, 0.20
    ], dtype=np.float32)
    q_cb = _eval_postflop_pico_int(test_cbet, knots_i, wt1, bt1, wf, bf, wt2, bt2, wo, bo)
    assert np.argmax(q_cb) in (2, 3), f"ОШИБКА Постфлопа V4: Бот не ставит контбет с топ-парой (Q={q_cb})!"

    # Юнит-тест 2: Запрет блефа с голым мусором на ривере vs блеф с натс-блокером
    river_trash = np.array([
        0.10, 0.05, 0.75, 0.00, 0.60,
        0.00, 1.00, 1.00, 0.00, 0.00, 1.00,
        0.65, 0.25, 0.72, 0.15, 0.35, 0.75, 0.80, 0.45, 0.85, 0.85, 0.75, 0.55, 0.50, 0.10
    ], dtype=np.float32)
    river_blocker = river_trash.copy(); river_blocker[1] = 0.88  # blocker_score стоит на индексе 1!
    q_tr = _eval_postflop_pico_int(river_trash, knots_i, wt1, bt1, wf, bf, wt2, bt2, wo, bo)
    q_bl = _eval_postflop_pico_int(river_blocker, knots_i, wt1, bt1, wf, bf, wt2, bt2, wo, bo)
    assert np.argmax(q_tr) in (0, 1), f"ОШИБКА Постфлопа V4: Бот блефует с голым мусором без блокеров (Q={q_tr})!"
    assert q_bl[3] > q_tr[3] + 0.25, f"ОШИБКА Постфлопа V4: Блокеры не усилили блеф на ривере ({q_bl[3]:.3f} vs {q_tr[3]:.3f})!"

    # Юнит-тест 3: Чек с воздухом на мокром флопе без позиции (проверка исправления free_card_tax)
    wet_flop_air = np.array([
        0.12, 0.05, 0.80, 0.00, 0.75,
        0.00, 0.33, 0.00, 0.00, 0.00, 0.00,
        0.30, 0.40, 0.30, 0.20, 0.30, 0.50, 0.85, 0.50, 0.85, 0.85, 0.35, 0.50, 0.50, 0.05
    ], dtype=np.float32)
    q_wfa = _eval_postflop_pico_int(wet_flop_air, knots_i, wt1, bt1, wf, bf, wt2, bt2, wo, bo)
    assert np.argmax(q_wfa) == 1, f"ОШИБКА Постфлопа V4: Бот ставит с пустым воздухом в мокрый борд без дро/блокеров (Q={q_wfa})!"

    val_preds = np.array([_eval_postflop_pico_int(row, knots_i, wt1, bt1, wf, bf, wt2, bt2, wo, bo) for row in X[split:split+3000]])
    chosen = np.argmax(val_preds, axis=1)
    dist = [np.mean(chosen == i) * 100.0 for i in range(4)]
    print(f"      Баланс Постфлопа V4: Fold={dist[0]:.1f}%, Call/Chk={dist[1]:.1f}%, BetSmall={dist[2]:.1f}%, BetBig={dist[3]:.1f}%")
    assert (dist[2] + dist[3]) >= 20.0, f"ОШИБКА Постфлопа V4: Слишком пассивный бот ({dist[2]+dist[3]:.1f}% ставок)!"

    return knots_i, wt1, bt1, wf, bf, wt2, bt2, wo, bo
# ==============================================================================
# ЧАСТЬ 10/10: ЭКСПОРТ ВСЕХ 5 СЕТЕЙ V4 (CfC + FiLM + INPUT-KAN) В MMBASIC
# ==============================================================================

def _write_data_array(f, arr, chunk_size=16):
    flat = np.asarray(arr).flatten()
    for i in range(0, len(flat), chunk_size):
        chunk = flat[i:i + chunk_size]
        f.write("DATA " + ", ".join(f"{int(v):d}" for v in chunk) + "\n")

def export_all_to_basic(prof_w, mem_w, brain_w, pf_w, post_w, out_file="poker_nn_weights_v4.bas"):
    with open(out_file, "w", encoding="utf-8") as f:
        pw1, pb1, pw2, pb2 = prof_w
        f.write("ProfilerNNData:\n")
        _write_data_array(f, pw1); _write_data_array(f, pb1)
        _write_data_array(f, pw2); _write_data_array(f, pb2)
        f.write("\n")

        mw1, mb1, mw2, mb2 = mem_w
        f.write("MemoryNNData:\n")
        _write_data_array(f, mw1); _write_data_array(f, mb1)
        _write_data_array(f, mw2); _write_data_array(f, mb2)
        f.write("\n")

        bw1, bb1, bw2, bb2 = brain_w
        f.write("BrainNNData:\n")
        _write_data_array(f, bw1); _write_data_array(f, bb1)
        _write_data_array(f, bw2); _write_data_array(f, bb2)
        f.write("\n")

        p_wt1, p_bt1, p_wf, p_bf, p_wo, p_bo = pf_w
        f.write("PreflopNNData:\n")
        _write_data_array(f, p_wt1); _write_data_array(f, p_bt1)
        _write_data_array(f, p_wf);  _write_data_array(f, p_bf)
        _write_data_array(f, p_wo);  _write_data_array(f, p_bo)
        f.write("\n")

        knots_i, s_wt1, s_bt1, s_wf, s_bf, s_wt2, s_bt2, s_wo, s_bo = post_w
        f.write("PostflopNNData:\n")
        _write_data_array(f, knots_i)
        _write_data_array(f, s_wt1); _write_data_array(f, s_bt1)
        _write_data_array(f, s_wf);  _write_data_array(f, s_bf)
        _write_data_array(f, s_wt2); _write_data_array(f, s_bt2)
        _write_data_array(f, s_wo);  _write_data_array(f, s_bo)

    print(f"\n[УСПЕХ] Веса V4 безопасно экспортированы в '{out_file}' ({os.path.getsize(out_file)} байт)!")


if __name__ == "__main__":
    t_total = time.time()
    w_prof = train_profiler()
    w_mem = train_memory()
    w_brain = train_brain()
    w_pf = train_preflop()
    w_post = train_postflop()
    export_all_to_basic(w_prof, w_mem, w_brain, w_pf, w_post, out_file="poker_nn_weights_v4.bas")
    print(f"Общее время выполнения: {time.time() - t_total:.1f} сек.")