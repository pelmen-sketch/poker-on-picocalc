import os
import time
import math
import numpy as np
from numba import njit, prange
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# ==============================================================================
# ЧАСТЬ 1/5: БАЗОВЫЕ ТАБЛИЦЫ, МАТРИЦА ЭКВИТИ И QAT-СЛОИ (SCALE = 128)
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
    # Учитываем реальную покерную динамику: карманные пары против оверкарт (коинфлип ~52/48)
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
    elif arch_id == 4:  # Блеф-машина (Слабо-агрессивный)
        return np.random.uniform(0.15, 0.35), np.random.uniform(0.60, 0.85), np.random.uniform(0.65, 0.88)
    else:               # Сбалансированный / Непредсказуемый
        return np.random.uniform(0.25, 0.75), np.random.uniform(0.20, 0.70), np.random.uniform(0.25, 0.75)


class QATLinear(nn.Module):
    """Линейный слой с Straight-Through Estimator под целочисленную арифметику PicoCalc."""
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
# ЧАСТЬ 2: СЕТЬ №1 — ПСИХОЛОГ (8 -> 12 -> 3) С ПОДДЕРЖКОЙ ШОУДАУНА И ХАМЕЛЕОНОВ
# ==============================================================================

SEQ_LEN = 45

@njit(parallel=True)
def generate_profiler_batch(num_episodes, seed_offset):
    X_out = np.zeros((num_episodes, SEQ_LEN, 5), dtype=np.float32)
    Y_out = np.zeros((num_episodes, SEQ_LEN, 3), dtype=np.float32)

    for ep in prange(num_episodes):
        np.random.seed(seed_offset + ep * 1999)
        arch1 = ep % 6
        tight, bluff, fold_p = sample_archetype(arch1)

        is_chameleon = (np.random.random() < 0.55)
        switch_step = np.random.randint(14, 28)
        arch2 = (arch1 + np.random.randint(1, 6)) % 6
        t2, b2, f2 = sample_archetype(arch2)

        deck = np.arange(52, dtype=np.int32)
        step = 0

        while step < SEQ_LEN:
            if is_chameleon and step >= switch_step:
                tight = tight * 0.5 + t2 * 0.5
                bluff = bluff * 0.5 + b2 * 0.5
                fold_p = fold_p * 0.5 + f2 * 0.5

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
                if not hand_active or step >= SEQ_LEN:
                    break

                cur_str = hand_str if street == 0 else min(0.98, max(0.02, hand_str * 0.65 + 0.20 + hit_fluct * (street * 0.6)))

                if street == 0:
                    faced_bet = 1.0
                    bot_raise = (np.random.random() < 0.45)
                    to_call = 40.0 if bot_raise else 10.0
                else:
                    bot_bet = (np.random.random() < 0.52)
                    if bot_bet:
                        faced_bet = 1.0
                        to_call = pot * np.random.uniform(0.35, 0.85)
                    else:
                        faced_bet = 0.0
                        to_call = 0.0

                pot_odds = to_call / (pot + to_call) if (pot + to_call) > 0.0 else 0.0

                if faced_bet > 0.5:
                    req_str = (0.18 + tight * 0.48) * (0.7 + pot_odds * 0.9)
                    if street == 0 and not bot_raise:
                        req_str *= 0.65

                    fold_chance = fold_p * max(0.0, (req_str - cur_str) * 2.4)
                    if cur_str < req_str and np.random.random() < min(0.95, fold_chance + 0.15):
                        act_type = 1.0
                        bet_to_pot = 0.0
                        hand_active = False
                    else:
                        bluff_raise = (np.random.random() < bluff * 0.45)
                        value_raise = (cur_str > 0.72 + (1.0 - bluff) * 0.12)
                        if (value_raise or bluff_raise) and np.random.random() < 0.65:
                            act_type = 0.66
                            raise_sz = (to_call + pot * np.random.uniform(0.5, 1.1))
                            bet_to_pot = min(1.0, raise_sz / (pot + raise_sz))
                            pot += raise_sz * 1.8
                            aggr_steps += 1
                        else:
                            act_type = 0.33
                            bet_to_pot = min(1.0, to_call / (pot + to_call))
                            pot += to_call * 2.0
                else:
                    value_bet = (cur_str > 0.55 + tight * 0.22)
                    bluff_bet = (np.random.random() < bluff * (0.35 + street * 0.12))
                    if value_bet or bluff_bet:
                        act_type = 0.66
                        bet_sz = pot * (0.45 + bluff * 0.35 + np.random.uniform(-0.1, 0.2))
                        bet_to_pot = min(1.0, bet_sz / (pot + bet_sz))
                        pot += bet_sz * 1.6
                        aggr_steps += 1
                    else:
                        act_type = 0.0
                        bet_to_pot = 0.0

                X_out[ep, step, 0] = street / 3.0
                X_out[ep, step, 1] = act_type
                X_out[ep, step, 2] = bet_to_pot
                X_out[ep, step, 3] = faced_bet
                X_out[ep, step, 4] = pot_odds

                Y_out[ep, step, 0] = tight
                Y_out[ep, step, 1] = bluff
                Y_out[ep, step, 2] = fold_p
                step += 1

            # --- СИГНАЛ ШОУДАУНА (ВСКРЫТИЕ КАРТ) ---
            if hand_active and step < SEQ_LEN:
                X_out[ep, step, 0] = 1.0
                X_out[ep, step, 1] = 0.50
                X_out[ep, step, 2] = cur_str
                X_out[ep, step, 3] = min(1.0, aggr_steps / 3.0)
                X_out[ep, step, 4] = hand_str

                Y_out[ep, step, 0] = tight
                Y_out[ep, step, 1] = bluff
                Y_out[ep, step, 2] = fold_p
                step += 1

    return X_out, Y_out


class ProfilerRNN_QAT(nn.Module):
    def __init__(self, in_features=5, state_size=3, hidden_size=12):
        super().__init__()
        self.state_size = state_size
        self.fc1 = QATLinear(in_features + state_size, hidden_size, w_std=0.22, b_init=0.25)
        self.fc2 = QATLinear(hidden_size, state_size, w_std=0.22, b_init=0.35)

    def step(self, x_t, h_prev):
        inp = torch.cat([x_t, h_prev], dim=-1)
        h1 = self.fc1(inp, is_output=False)
        out = torch.clamp(self.fc2(h1, is_output=True), 0.0, 1.0)
        return out

    def forward(self, x_seq):
        B, T, _ = x_seq.shape
        h = torch.full((B, self.state_size), 0.5, dtype=x_seq.dtype, device=x_seq.device)
        outputs = []
        for t in range(T):
            h = self.step(x_seq[:, t, :], h)
            outputs.append(h)
        return torch.stack(outputs, dim=1)


def _eval_profiler_pico_int(seq_5, w1_i, b1_i, w2_i, b2_i):
    state = np.array([64, 64, 64], dtype=np.int64)
    for step_x in seq_5:
        x_int = np.round(step_x * SCALE).astype(np.int64)
        nn_in = np.concatenate([x_int, state])
        z1 = (nn_in @ w1_i + b1_i) // SCALE
        h1 = np.clip(z1, 0, SCALE)
        z2 = (h1 @ w2_i + b2_i) // SCALE
        state = np.clip(z2, 0, SCALE)
    return state / float(SCALE)


def train_profiler(total_episodes=45000, epochs=45, batch_size=512, lr=0.004):
    print(f"\n[1/4] Обучение Сети №1: Психолог (8 -> 12 -> 3, QAT + Шоудаун)...")
    t0 = time.time()
    generate_profiler_batch(8, 42)
    X, Y = generate_profiler_batch(total_episodes, 10000)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    perm = np.random.permutation(len(X))
    X, Y = X[perm], Y[perm]
    split = int(len(X) * 0.9)

    train_loader = DataLoader(TensorDataset(torch.from_numpy(X[:split]), torch.from_numpy(Y[:split])), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X[split:]), torch.from_numpy(Y[split:])), batch_size=batch_size * 2, shuffle=False)

    model = ProfilerRNN_QAT(5, 3, 12).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)
    step_weights = torch.linspace(0.4, 1.3, SEQ_LEN, device=device).view(1, SEQ_LEN, 1)

    best_mae = 999.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss_mse = (torch.abs(pred - by) * step_weights).mean()
            batch_std = pred.std(dim=0).mean()
            collapse_pen = torch.relu(0.18 - batch_std) * 0.5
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
                val_mae += torch.abs(pred[:, 15:, :] - by[:, 15:, :]).mean().item() * len(bx)
        val_mae /= (len(X) - split)
        if val_mae < best_mae:
            best_mae = val_mae
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    print(f"      Готово за {time.time() - t0:.1f}с | Val MAE: {best_mae:.4f}")
    model.load_state_dict(best_state)
    model.cpu().eval()

    w1_i = np.round(model.fc1.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b1_i = np.round(model.fc1.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)
    w2_i = np.round(model.fc2.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b2_i = np.round(model.fc2.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)

    seq_bluff_sd = np.vstack([
        np.tile([0.33, 0.66, 0.80, 1.0, 0.40], (5, 1)),
        np.array([[1.0, 0.50, 0.12, 1.0, 0.10]])
    ])
    p_sd = _eval_profiler_pico_int(seq_bluff_sd, w1_i, b1_i, w2_i, b2_i)
    print(f"      Тест (Пойман на блефе на вскрытии): Tight={p_sd[0]:.2f}, Bluff={p_sd[1]:.2f}, Fold={p_sd[2]:.2f}")

    val_preds = np.array([_eval_profiler_pico_int(s, w1_i, b1_i, w2_i, b2_i) for s in X[split:split+400]])
    for i, nm in enumerate(["Tight", "Bluff", "Fold"]):
        assert val_preds[:, i].std() > 0.12, f"Выход {nm} выродился!"
        print(f"        - {nm:6s}: min={val_preds[:, i].min():.2f}, mean={val_preds[:, i].mean():.2f}, max={val_preds[:, i].max():.2f}")

    return w1_i, b1_i, w2_i, b2_i
# ==============================================================================
# ЧАСТЬ 3: СЕТЬ №4 — ГОЛОВНОЙ МОЗГ (12 -> 16 -> 4, СТРАТЕГ-КООРДИНАТОР)
# ==============================================================================

BRAIN_SEQ = 32

@njit(parallel=True)
def generate_brain_batch(num_episodes, seed_offset):
    X_out = np.zeros((num_episodes, BRAIN_SEQ, 8), dtype=np.float32)
    Y_out = np.zeros((num_episodes, BRAIN_SEQ, 4), dtype=np.float32)

    for ep in prange(num_episodes):
        np.random.seed(seed_offset + ep * 2311)
        arch1 = ep % 6
        tight, bluff, fold_p = sample_archetype(arch1)

        # Капканщик: сначала притворяется пассивным/тайтовым, затем резко атакует
        is_trapper = (np.random.random() < 0.60)
        trap_step = np.random.randint(10, 22)
        arch2 = 1 if arch1 in (0, 2, 3) else 0
        t2, b2, f2 = sample_archetype(arch2)

        est_t, est_b, est_f = tight, bluff, fold_p
        sd_mem = 0.5          # 0.5 = нейтрально, >0.5 = пойман на блефе, <0.5 = слоуплей-ловушка
        deception_phase = 0.0 # Внутренний цикл смены имиджа самого бота
        step = 0

        while step < BRAIN_SEQ:
            if is_trapper and step >= trap_step:
                tight, bluff, fold_p = t2, b2, f2

            hand_aggr = 0.0
            dealer = 1.0 if (step & 1) == 0 else 0.0
            spr = np.random.uniform(0.15, 1.0)
            mom = np.random.uniform(-0.8, 0.8)

            # Цикл смены темпа бота (раз в 5-8 ходов бот меняет тактику для непредсказуемости)
            deception_phase = (deception_phase + np.random.uniform(0.14, 0.28)) % 1.0

            for street in range(4):
                if step >= BRAIN_SEQ:
                    break

                # Имитируем действие игрока на улице
                act_roll = np.random.random()
                if act_roll < 0.25 + fold_p * 0.25:
                    # Фолд (конец раздачи)
                    style_shock = abs(0.0 - est_b) * 0.3
                    sd_mem = 0.5 + (sd_mem - 0.5) * 0.75
                    hand_done = True
                elif act_roll < 0.65 - bluff * 0.25:
                    # Чек / Колл
                    style_shock = max(0.0, est_b - 0.65) * 0.8
                    hand_aggr = max(0.0, hand_aggr - 0.1)
                    hand_done = False
                else:
                    # Рейз / Агрессия! Если "Скала" внезапно рейзит -> style_shock взлетает!
                    hand_aggr = min(1.0, hand_aggr + 0.38)
                    style_shock = min(1.0, max(0.0, (est_t - 0.45) * 1.4 + (0.5 - est_b) * 0.6))
                    hand_done = False

                # Плавное запаздывание Психолога (как в реальной игре)
                est_t = est_t * 0.86 + tight * 0.14
                est_b = est_b * 0.86 + bluff * 0.14
                est_f = est_f * 0.86 + fold_p * 0.14

                # Вскрытие на ривере
                if street == 3 and not hand_done:
                    if hand_aggr > 0.6 and np.random.random() < bluff:
                        sd_mem = 0.90  # Поймали на блефе!
                    elif hand_aggr < 0.2 and np.random.random() < tight:
                        sd_mem = 0.10  # Оппонент заманил нас с натсом!
                    else:
                        sd_mem = 0.50

                pot_odds = 0.0 if hand_aggr == 0.0 else np.random.uniform(0.20, 0.48)
                st_norm = street / 3.0

                # --- ЦЕЛЕВЫЕ КОМАНДЫ ГОЛОВНОГО МОЗГА (4 ВЫХОДА) ---
                # 0. Trust (Доверие к профилю): падает при шоке стиля или неожиданном вскрытии
                trust = min(0.96, max(0.06, 0.88 - style_shock * 0.95 - abs(sd_mem - 0.5) * 0.55))

                # 1. Deception (Режим ловушки бота): выше против наблюдательных/агрессивных в позиции
                trap_signal = 0.5 + 0.42 * math.sin(deception_phase * 6.283)
                deception = min(0.95, max(0.05, trap_signal * (0.65 + dealer * 0.25 + (1.0 - trust) * 0.25)))

                # 2. Range Filter (Команда "Глазам"): насколько сузить диапазон соперника в Монте-Карло
                rng_tight = 0.22 + est_t * 0.35 * trust + hand_aggr * 0.38 - (sd_mem - 0.5) * 0.30
                rng_tight = min(0.95, max(0.08, rng_tight))

                # 3. Commitment (Готовность играть на стек в раздаче)
                commit = 0.45 + (1.0 - spr) * 0.30 + (sd_mem - 0.5) * 0.25 - hand_aggr * (0.25 * trust * est_t)
                commit = min(0.95, max(0.08, commit))

                X_out[ep, step, 0] = est_t
                X_out[ep, step, 1] = est_b
                X_out[ep, step, 2] = est_f
                X_out[ep, step, 3] = style_shock
                X_out[ep, step, 4] = sd_mem
                X_out[ep, step, 5] = hand_aggr
                X_out[ep, step, 6] = st_norm
                X_out[ep, step, 7] = dealer

                Y_out[ep, step, 0] = trust
                Y_out[ep, step, 1] = deception
                Y_out[ep, step, 2] = rng_tight
                Y_out[ep, step, 3] = commit

                step += 1
                if hand_done:
                    sd_mem = 0.5 + (sd_mem - 0.5) * 0.80
                    break

    return X_out, Y_out


class BrainRNN_QAT(nn.Module):
    def __init__(self, in_features=8, state_size=4, hidden_size=16):
        super().__init__()
        self.state_size = state_size
        self.fc1 = QATLinear(in_features + state_size, hidden_size, w_std=0.22, b_init=0.25)
        self.fc2 = QATLinear(hidden_size, state_size, w_std=0.22, b_init=0.30)

    def step(self, x_t, h_prev):
        inp = torch.cat([x_t, h_prev], dim=-1)
        h1 = self.fc1(inp, is_output=False)
        return torch.clamp(self.fc2(h1, is_output=True), 0.0, 1.0)

    def forward(self, x_seq):
        B, T, _ = x_seq.shape
        h = torch.full((B, self.state_size), 0.5, dtype=x_seq.dtype, device=x_seq.device)
        outputs = []
        for t in range(T):
            h = self.step(x_seq[:, t, :], h)
            outputs.append(h)
        return torch.stack(outputs, dim=1)


def _eval_brain_pico_int(seq_8, w1_i, b1_i, w2_i, b2_i):
    state = np.array([64, 64, 64, 64], dtype=np.int64)
    for step_x in seq_8:
        x_int = np.round(step_x * SCALE).astype(np.int64)
        nn_in = np.concatenate([x_int, state])
        z1 = (nn_in @ w1_i + b1_i) // SCALE
        h1 = np.clip(z1, 0, SCALE)
        z2 = (h1 @ w2_i + b2_i) // SCALE
        state = np.clip(z2, 0, SCALE)
    return state / float(SCALE)


def train_brain(total_episodes=40000, epochs=45, batch_size=512, lr=0.004):
    print(f"\n[2/4] Обучение Сети №4: Головной мозг (12 -> 16 -> 4, QAT + Ловушки)...")
    t0 = time.time()
    generate_brain_batch(8, 42)
    X, Y = generate_brain_batch(total_episodes, 33331)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    perm = np.random.permutation(len(X))
    X, Y = X[perm], Y[perm]
    split = int(len(X) * 0.9)

    train_loader = DataLoader(TensorDataset(torch.from_numpy(X[:split]), torch.from_numpy(Y[:split])), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X[split:]), torch.from_numpy(Y[split:])), batch_size=batch_size * 2, shuffle=False)

    model = BrainRNN_QAT(8, 4, 16).to(device)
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
            loss_mse = torch.abs(pred - by).mean()
            # Жёсткая защита от вырождения всех 4 нейронов мозга
            out_stds = pred.reshape(-1, 4).std(dim=0)
            collapse_pen = torch.relu(0.16 - out_stds).sum() * 0.4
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

    print(f"      Готово за {time.time() - t0:.1f}с | Val MAE: {best_mae:.4f}")
    model.load_state_dict(best_state)
    model.cpu().eval()

    w1_i = np.round(model.fc1.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b1_i = np.round(model.fc1.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)
    w2_i = np.round(model.fc2.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b2_i = np.round(model.fc2.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)

    # Контрольный тест на ловушку игрока ("Скала" внезапно атакует на ривере)
    seq_trap = np.array([
        [0.85, 0.15, 0.80, 0.00, 0.50, 0.00, 0.00, 1.0],
        [0.85, 0.15, 0.80, 0.85, 0.50, 0.80, 1.00, 1.0] # Шок стиля + высокая агрессия!
    ])
    b_res = _eval_brain_pico_int(seq_trap, w1_i, b1_i, w2_i, b2_i)
    print(f"      Тест (Скала поймана на смене стиля): Trust={b_res[0]:.2f}, Trap={b_res[1]:.2f}, Range={b_res[2]:.2f}, Commit={b_res[3]:.2f}")

    val_preds = np.array([_eval_brain_pico_int(s, w1_i, b1_i, w2_i, b2_i) for s in X[split:split+400]])
    for i, nm in enumerate(["Trust", "Trap", "Range", "Commit"]):
        assert val_preds[:, i].std() > 0.10, f"Выход мозга {nm} выродился!"
        print(f"        - {nm:6s}: min={val_preds[:, i].min():.2f}, mean={val_preds[:, i].mean():.2f}, max={val_preds[:, i].max():.2f}")

    return w1_i, b1_i, w2_i, b2_i
# ==============================================================================
# ЧАСТЬ 4: СЕТЬ №2 — ПРЕФЛОП-ТАКТИК (13 -> 20 -> 4, QAT + СИГНАЛЫ МОЗГА)
# ==============================================================================

@njit(parallel=True)
def generate_preflop_batch(num_samples, seed_offset):
    X_out = np.zeros((num_samples, 13), dtype=np.float32)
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
        bb_left = np.random.uniform(2.0, 11.0) if np.random.random() < 0.45 else np.random.uniform(11.0, 30.0)
        momentum = np.random.uniform(-1.0, 1.0)

        tight = np.random.uniform(0.08, 0.94)
        bluff = np.random.uniform(0.08, 0.92)
        fold_p = np.random.uniform(0.08, 0.92)

        # 4 управляющих сигнала от Головного мозга (brainState)
        trust = np.random.uniform(0.08, 0.96)
        deception = np.random.uniform(0.06, 0.95)
        rng_tight = np.random.uniform(0.10, 0.92)
        commit = np.random.uniform(0.10, 0.95)

        scen = np.random.randint(0, 4)
        if scen == 0 and dealer == 1.0:
            pot = 1.5; to_call = min(bb_left, 0.5); raises = 0
            opp_range_min = 0.08
        elif scen == 1 and dealer == 0.0:
            pot = 2.0; to_call = 0.0; raises = 0
            opp_range_min = 0.12 + tight * 0.25 * trust
        elif scen == 2:
            open_sz = min(bb_left + 0.5, np.random.uniform(2.2, 3.5))
            pot = 1.0 + open_sz
            to_call = min(bb_left, open_sz - (0.5 if dealer == 1.0 else 1.0))
            raises = 1
            opp_range_min = 0.20 + (tight * 0.40 - bluff * 0.15) * trust + rng_tight * 0.15
        else:
            three_bet = min(bb_left + 2.0, np.random.uniform(6.0, 15.0))
            pot = 2.5 + three_bet
            to_call = min(bb_left, three_bet - 2.5)
            raises = 2
            opp_range_min = 0.40 + (tight * 0.35 - bluff * 0.18) * trust + rng_tight * 0.20

        opp_range_min = min(0.88, max(0.08, opp_range_min))
        pot_odds = to_call / (pot + to_call) if (pot + to_call) > 0.0 else 0.0

        avg_opp_pf = (opp_range_min + 0.99) * 0.5
        is_pair_op = (avg_opp_pf > 0.65 and np.random.random() < 0.35)
        win_eq = showdown_win_prob_realistic(pf_eq, avg_opp_pf, is_pair_ai, is_pair_op)
        if dealer == 1.0:
            win_eq = min(0.92, win_eq + 0.03)

        ev_fold = 0.0

        # Слоуплей-ловушка (если Deception высок и у бота монстр AA/KK/QQ, бот чаще заманивает коллом)
        trap_call_bonus = deception * max(0.0, pf_eq - 0.85) * 2.2
        eqr = 0.85 + (0.06 if dealer == 1.0 else -0.08) - bluff * 0.14 * trust
        if raises == 0 and to_call > 0.0:
            eqr -= 0.12

        implied_bonus = max(0.0, (pf_eq - 0.58) * (1.0 - fold_p * trust) * 1.1)
        ev_call = (pot + to_call) * (win_eq * eqr) - to_call + implied_bonus + trap_call_bonus

        # Стандартный рейз (усиливается при высоком Deception для блеф-стила или при высоком Commitment)
        if bb_left <= to_call + 1.5:
            ev_std_raise = -99.0
        else:
            std_add = min(bb_left, max(to_call + 1.5, pot * 0.85))
            base_fe = 0.72 if raises == 0 else 0.55
            fe_std = (fold_p * (base_fe - opp_range_min * 0.38) + tight * 0.24 - bluff * 0.10) * trust + 0.25 * (1.0 - trust)
            if raises >= 2:
                fe_std *= 0.45
            fe_std = min(0.85, max(0.08, fe_std))

            called_opp_pf = min(0.96, avg_opp_pf + 0.12)
            win_when_called = showdown_win_prob_realistic(pf_eq, called_opp_pf, is_pair_ai, False)
            deception_bluff = deception * max(0.0, 0.55 - pf_eq) * 0.75 if raises == 0 else 0.0
            initiative_bonus = (0.18 if dealer == 1.0 else 0.10) + commit * 0.12
            ev_when_called = (pot + std_add * 2.0) * win_when_called - std_add + initiative_bonus
            ev_std_raise = fe_std * pot + (1.0 - fe_std) * ev_when_called + deception_bluff

        # Олл-ин (пуш)
        if bb_left <= to_call + 0.2:
            ev_allin = -99.0
        else:
            push_amt = bb_left
            stack_pressure = 1.05 if bb_left <= 13.0 else 0.70
            fe_push = ((fold_p * 0.58 + tight * 0.32 - opp_range_min * 0.32) * trust + 0.22 * (1.0 - trust)) * stack_pressure
            if raises >= 2:
                fe_push *= 0.55
            fe_push = min(0.86, max(0.08, fe_push))

            call_opp_pf = min(0.97, 0.56 + (tight * 0.22 + fold_p * 0.12) * trust + rng_tight * 0.12)
            win_allin = showdown_win_prob_realistic(pf_eq, call_opp_pf, is_pair_ai, True)
            commit_bonus = (commit - 0.5) * 0.35
            ev_called_allin = (pot + push_amt * 2.0) * win_allin - push_amt + commit_bonus
            ev_allin = fe_push * pot + (1.0 - fe_push) * ev_called_allin

        if momentum < -0.4 and bb_left < 10.0:
            ev_allin += 0.15

        X_out[idx, 0] = pf_eq
        X_out[idx, 1] = dealer
        X_out[idx, 2] = min(bb_left, 25.0) / 25.0
        X_out[idx, 3] = pot_odds
        X_out[idx, 4] = min(float(raises), 3.0) / 3.0
        X_out[idx, 5] = momentum
        X_out[idx, 6] = tight
        X_out[idx, 7] = bluff
        X_out[idx, 8] = fold_p
        X_out[idx, 9] = trust
        X_out[idx, 10] = deception
        X_out[idx, 11] = rng_tight
        X_out[idx, 12] = commit

        Y_out[idx, 0] = ev_fold
        Y_out[idx, 1] = ev_call
        Y_out[idx, 2] = ev_std_raise
        Y_out[idx, 3] = ev_allin

    return X_out, Y_out


class PreflopValueNet_QAT(nn.Module):
    def __init__(self, in_features=13, hidden_size=20, out_actions=4):
        super().__init__()
        self.fc1 = QATLinear(in_features, hidden_size, w_std=0.24, b_init=0.25)
        self.fc2 = QATLinear(hidden_size, out_actions, w_std=0.20, b_init=0.0)

    def forward(self, x):
        h1 = self.fc1(x, is_output=False)
        return self.fc2(h1, is_output=True)


def _eval_preflop_pico_int(x_vec, w1_i, b1_i, w2_i, b2_i):
    x_int = np.round(x_vec * SCALE).astype(np.int64)
    z1 = (x_int @ w1_i + b1_i) // SCALE
    h1 = np.clip(z1, 0, SCALE)
    q_vals_scaled = h1 @ w2_i + b2_i
    return q_vals_scaled / float(SCALE * SCALE)


def train_preflop(total_samples=280000, epochs=40, batch_size=2048, lr=0.004):
    print(f"\n[3/4] Обучение Сети №2: Префлоп-Тактик (13 -> 20 -> 4, QAT + Мозг)...")
    t0 = time.time()
    generate_preflop_batch(16, 42)
    X, Y = generate_preflop_batch(total_samples, 77777)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    perm = np.random.permutation(len(X))
    X, Y = X[perm], Y[perm]
    split = int(len(X) * 0.9)

    train_loader = DataLoader(TensorDataset(torch.from_numpy(X[:split]), torch.from_numpy(Y[:split])), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X[split:]), torch.from_numpy(Y[split:])), batch_size=batch_size * 2, shuffle=False)

    model = PreflopValueNet_QAT(13, 20, 4).to(device)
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

    print(f"      Готово за {time.time() - t0:.1f}с | Точность выбора хода: {best_acc:.2f}%")
    model.load_state_dict(best_state)
    model.cpu().eval()

    w1_i = np.round(model.fc1.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b1_i = np.round(model.fc1.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)
    w2_i = np.round(model.fc2.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b2_i = np.round(model.fc2.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)

    # Проверка от вырождения распределения действий
    val_preds = np.array([_eval_preflop_pico_int(row, w1_i, b1_i, w2_i, b2_i) for row in X[split:split+2000]])
    chosen = np.argmax(val_preds, axis=1)
    dist = [np.mean(chosen == i) * 100.0 for i in range(4)]
    print(f"      Распределение ходов: Fold={dist[0]:.1f}%, Call={dist[1]:.1f}%, StdRaise={dist[2]:.1f}%, All-In={dist[3]:.1f}%")
    assert min(dist) > 3.0, "ОШИБКА: Одно из действий префлопа выродилось!"

    return w1_i, b1_i, w2_i, b2_i
# ==============================================================================
# ЧАСТЬ 5A: СЕТЬ №3 — ПОСТФЛОП-ТАКТИК (17 -> 24 -> 12 -> 4) — ГЕНЕРАТОР
# ==============================================================================

@njit(inline='always')
def calc_postflop_evs_linked(eq, draw_pot, wetness, pot_odds, spr, street_norm,
                             pf_aggr, raises_norm, momentum, tight, bluff, fold_p,
                             dealer, trust, deception, rng_tight, commit):
    eff_eq = min(0.98, eq + draw_pot * (1.0 - street_norm * 0.60))
    to_call_pot = pot_odds / max(1e-4, 1.0 - pot_odds) if pot_odds > 0.0 else 0.0

    # Эффективные параметры оппонента с учётом доверия (Trust) от Головного мозга
    eff_tight = tight * trust + 0.50 * (1.0 - trust)
    eff_bluff = bluff * trust + 0.45 * (1.0 - trust)
    eff_fold = fold_p * trust + 0.45 * (1.0 - trust)

    # 0. FOLD
    ev_fold = 0.0

    # 1. CHECK / CALL (слоуплей-ловушка при высоком Deception и натсе, + учет позиции)
    pos_bonus = 0.05 if dealer > 0.5 else -0.04
    if to_call_pot <= 0.001:
        trap_bonus = deception * max(0.0, eq - 0.70) * 0.55 + eff_bluff * max(0.0, eq - 0.68) * 0.30
        free_card_tax = (0.07 + wetness * 0.16) * (1.0 - street_norm * 0.5) * (1.0 - dealer * 0.25)
        ev_call = eq * (0.76 + pf_aggr * 0.04 + pos_bonus) + trap_bonus - free_card_tax
    else:
        bluff_catch_boost = eff_bluff * (0.16 if street_norm > 0.8 else 0.09) * (1.0 - eff_tight * 0.5)
        if trust < 0.35 and eq < 0.60:
            bluff_catch_boost -= 0.12
        adj_eq = min(0.96, eff_eq + bluff_catch_boost + pos_bonus * 0.5)
        implied = draw_pot * (1.0 - eff_fold) * min(spr, 0.65) * 0.52 if street_norm < 0.9 else 0.0
        ev_call = (1.0 + to_call_pot) * adj_eq - to_call_pot + implied

    # 2. VALUE / SEMI-BLUFF / C-BET 0.5x POT
    bet_small = max(to_call_pot * 2.2, 0.50)
    if spr * 10.0 < bet_small * 0.8:
        ev_bet_small = -99.0
    else:
        cbet_boost = 0.14 if (pf_aggr > 0.5 and street_norm < 0.4) else 0.06
        fe_small = eff_fold * (0.62 - wetness * 0.12) + cbet_boost - raises_norm * 0.22 + pos_bonus
        if to_call_pot > 0.0:
            fe_small *= 0.75
        fe_small = min(0.82, max(0.08, fe_small))

        called_eq_small = max(0.05, eff_eq - (0.09 + eff_tight * 0.08 + rng_tight * 0.06) * (1.0 - eff_bluff * 0.4))
        value_extract = max(0.0, eq - 0.55) * (1.0 - eff_fold) * 0.35
        semibluff_bonus = (draw_pot * 0.35 + deception * 0.14 * max(0.0, 0.45 - eq)) if street_norm < 0.8 else 0.0
        ev_called_small = (1.0 + bet_small * 2.0) * called_eq_small - bet_small + value_extract + semibluff_bonus
        ev_bet_small = fe_small * 1.0 + (1.0 - fe_small) * ev_called_small

    # 3. BIG BET 1.0x POT / OVERBET / ALL-IN
    bet_big = max(to_call_pot * 2.8, 1.00)
    if spr * 10.0 < to_call_pot + 0.15:
        ev_bet_big = -99.0
    else:
        fe_big = eff_fold * (0.75 - wetness * 0.08) + eff_tight * 0.14 - raises_norm * 0.20 + pos_bonus
        if to_call_pot > 0.0:
            fe_big *= 0.80
        fe_big = min(0.88, max(0.08, fe_big))

        called_eq_big = max(0.03, eff_eq - (0.15 + eff_tight * 0.10 + rng_tight * 0.08) * (1.0 - eff_bluff * 0.35))
        protect_bonus = (0.10 + wetness * 0.35) * max(0.0, eq - 0.65)
        commit_boost = (commit - 0.5) * 0.28 * max(0.0, eq - 0.50)
        river_deception_bluff = deception * 0.22 if (street_norm > 0.8 and eq < 0.25 and eff_fold > 0.55) else 0.0
        ev_called_big = (1.0 + bet_big * 2.0) * called_eq_big - bet_big + protect_bonus + commit_boost
        ev_bet_big = fe_big * 1.0 + (1.0 - fe_big) * ev_called_big + river_deception_bluff

    if momentum < -0.5 and eq < 0.30 and street_norm > 0.8 and deception < 0.6:
        ev_bet_big -= 0.12

    return ev_fold, ev_call, ev_bet_small, ev_bet_big


@njit(parallel=True)
def generate_postflop_batch(num_samples, seed_offset):
    X_out = np.zeros((num_samples, 17), dtype=np.float32)
    Y_out = np.zeros((num_samples, 4), dtype=np.float32)

    for idx in prange(num_samples):
        np.random.seed(seed_offset + idx * 1747)

        r_st = np.random.random()
        street = 1 if r_st < 0.45 else (2 if r_st < 0.77 else 3)
        street_norm = street / 3.0

        eq = np.random.uniform(0.05, 0.96)
        wetness = np.random.uniform(0.0, 1.0)
        dealer = 1.0 if (idx & 1) == 0 else 0.0

        if street < 3 and eq < 0.65 and np.random.random() < 0.35:
            r_dr = np.random.random()
            draw_pot = 0.16 if r_dr < 0.35 else (0.12 if r_dr < 0.70 else 0.24)
        else:
            draw_pot = 0.0

        r_act = np.random.random()
        if r_act < 0.48:
            pot_odds = 0.0; raises = 0
            spr = np.random.uniform(0.25, 1.0)
        elif r_act < 0.85:
            bet_rel = np.random.uniform(0.25, 1.25)
            pot_odds = bet_rel / (1.0 + 2.0 * bet_rel)
            raises = 1
            spr = np.random.uniform(0.10, 0.85)
        else:
            bet_rel = np.random.uniform(0.60, 1.80)
            pot_odds = bet_rel / (1.0 + 2.0 * bet_rel)
            raises = 2
            spr = np.random.uniform(0.05, 0.55)

        pf_aggr = 1.0 if ((idx >> 1) & 1) == 0 else 0.0
        raises_norm = min(float(raises), 3.0) / 3.0
        momentum = np.random.uniform(-1.0, 1.0)

        tight = np.random.uniform(0.08, 0.94)
        bluff = np.random.uniform(0.08, 0.92)
        fold_p = np.random.uniform(0.08, 0.92)

        trust = np.random.uniform(0.08, 0.96)
        deception = np.random.uniform(0.06, 0.95)
        rng_tight = np.random.uniform(0.10, 0.92)
        commit = np.random.uniform(0.10, 0.95)

        ev0, ev1, ev2, ev3 = calc_postflop_evs_linked(
            eq, draw_pot, wetness, pot_odds, spr, street_norm,
            pf_aggr, raises_norm, momentum, tight, bluff, fold_p,
            dealer, trust, deception, rng_tight, commit
        )

        X_out[idx, 0] = eq
        X_out[idx, 1] = draw_pot
        X_out[idx, 2] = wetness
        X_out[idx, 3] = pot_odds
        X_out[idx, 4] = spr
        X_out[idx, 5] = street_norm
        X_out[idx, 6] = pf_aggr
        X_out[idx, 7] = raises_norm
        X_out[idx, 8] = momentum
        X_out[idx, 9] = tight
        X_out[idx, 10] = bluff
        X_out[idx, 11] = fold_p
        X_out[idx, 12] = dealer
        X_out[idx, 13] = trust
        X_out[idx, 14] = deception
        X_out[idx, 15] = rng_tight
        X_out[idx, 16] = commit

        Y_out[idx, 0] = ev0
        Y_out[idx, 1] = ev1
        Y_out[idx, 2] = ev2
        Y_out[idx, 3] = ev3

    return X_out, Y_out
# ==============================================================================
# ЧАСТЬ 5B: ОБУЧЕНИЕ СЕТИ №3, ЭКСПОРТ ВСЕХ 4 СЕТЕЙ И ЗАПУСК
# ==============================================================================

class PostflopValueNet_QAT(nn.Module):
    def __init__(self, in_features=17, h1_size=24, h2_size=12, out_actions=4):
        super().__init__()
        self.fc1 = QATLinear(in_features, h1_size, w_std=0.22, b_init=0.25)
        self.fc2 = QATLinear(h1_size, h2_size, w_std=0.22, b_init=0.25)
        self.fc3 = QATLinear(h2_size, out_actions, w_std=0.18, b_init=0.0)

    def forward(self, x):
        z1 = self.fc1(x, is_output=False)
        z2 = self.fc2(z1, is_output=False)
        return self.fc3(z2, is_output=True)


def _eval_postflop_pico_int(x_vec, w1_i, b1_i, w2_i, b2_i, w3_i, b3_i):
    x_int = np.round(x_vec * SCALE).astype(np.int64)
    z1 = (x_int @ w1_i + b1_i) // SCALE
    h1 = np.clip(z1, 0, SCALE)
    z2 = (h1 @ w2_i + b2_i) // SCALE
    h2 = np.clip(z2, 0, SCALE)
    q_vals_scaled = h2 @ w3_i + b3_i
    return q_vals_scaled / float(SCALE * SCALE)


def train_postflop(total_samples=350000, epochs=45, batch_size=2048, lr=0.004):
    print(f"\n[4/4] Обучение Сети №3: Постфлоп-Тактик (17 -> 24 -> 12 -> 4, QAT + Позиция + Мозг)...")
    t0 = time.time()
    generate_postflop_batch(16, 42)
    X, Y = generate_postflop_batch(total_samples, 99991)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    perm = np.random.permutation(len(X))
    X, Y = X[perm], Y[perm]
    split = int(len(X) * 0.9)

    train_loader = DataLoader(TensorDataset(torch.from_numpy(X[:split]), torch.from_numpy(Y[:split])), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X[split:]), torch.from_numpy(Y[split:])), batch_size=batch_size * 2, shuffle=False)

    model = PostflopValueNet_QAT(17, 24, 12, 4).to(device)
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

    print(f"      Готово за {time.time() - t0:.1f}с | Точность выбора хода: {best_acc:.2f}%")
    model.load_state_dict(best_state)
    model.cpu().eval()

    w1_i = np.round(model.fc1.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b1_i = np.round(model.fc1.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)
    w2_i = np.round(model.fc2.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b2_i = np.round(model.fc2.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)
    w3_i = np.round(model.fc3.fc.weight.detach().numpy().T * SCALE).astype(np.int32)
    b3_i = np.round(model.fc3.fc.bias.detach().numpy() * (SCALE * SCALE)).astype(np.int32)

    val_preds = np.array([_eval_postflop_pico_int(row, w1_i, b1_i, w2_i, b2_i, w3_i, b3_i) for row in X[split:split+2000]])
    chosen = np.argmax(val_preds, axis=1)
    dist = [np.mean(chosen == i) * 100.0 for i in range(4)]
    print(f"      Распределение ходов: Fold={dist[0]:.1f}%, Call/Chk={dist[1]:.1f}%, Bet0.5x={dist[2]:.1f}%, Bet1.0x={dist[3]:.1f}%")
    assert min(dist) > 3.0, "ОШИБКА: Одно из действий постфлопа выродилось!"

    return w1_i, b1_i, w2_i, b2_i, w3_i, b3_i


def export_all_to_basic(prof_w, brain_w, pf_w, post_w, out_file="poker_nn_weights.bas"):
    with open(out_file, "w", encoding="utf-8") as f:
        pw1, pb1, pw2, pb2 = prof_w
        f.write("ProfilerNNData:\n")
        for r in range(8): f.write("DATA " + ", ".join(f"{v:d}" for v in pw1[r]) + "\n")
        f.write("DATA " + ", ".join(f"{v:d}" for v in pb1) + "\n")
        for r in range(12): f.write("DATA " + ", ".join(f"{v:d}" for v in pw2[r]) + "\n")
        f.write("DATA " + ", ".join(f"{v:d}" for v in pb2) + "\n\n")

        bw1, bb1, bw2, bb2 = brain_w
        f.write("BrainNNData:\n")
        for r in range(12): f.write("DATA " + ", ".join(f"{v:d}" for v in bw1[r]) + "\n")
        f.write("DATA " + ", ".join(f"{v:d}" for v in bb1) + "\n")
        for r in range(16): f.write("DATA " + ", ".join(f"{v:d}" for v in bw2[r]) + "\n")
        f.write("DATA " + ", ".join(f"{v:d}" for v in bb2) + "\n\n")

        fw1, fb1, fw2, fb2 = pf_w
        f.write("PreflopNNData:\n")
        for r in range(13): f.write("DATA " + ", ".join(f"{v:d}" for v in fw1[r]) + "\n")
        f.write("DATA " + ", ".join(f"{v:d}" for v in fb1) + "\n")
        for r in range(20): f.write("DATA " + ", ".join(f"{v:d}" for v in fw2[r]) + "\n")
        f.write("DATA " + ", ".join(f"{v:d}" for v in fb2) + "\n\n")

        sw1, sb1, sw2, sb2, sw3, sb3 = post_w
        f.write("PostflopNNData:\n")
        for r in range(17): f.write("DATA " + ", ".join(f"{v:d}" for v in sw1[r]) + "\n")
        f.write("DATA " + ", ".join(f"{v:d}" for v in sb1) + "\n")
        for r in range(24): f.write("DATA " + ", ".join(f"{v:d}" for v in sw2[r]) + "\n")
        f.write("DATA " + ", ".join(f"{v:d}" for v in sb2) + "\n")
        for r in range(12): f.write("DATA " + ", ".join(f"{v:d}" for v in sw3[r]) + "\n")
        f.write("DATA " + ", ".join(f"{v:d}" for v in sb3) + "\n")

    print(f"\n[ГОТОВО] Все 4 нейросети экспортированы в '{out_file}' ({os.path.getsize(out_file)} байт)!")


if __name__ == "__main__":
    w_prof = train_profiler()
    w_brain = train_brain()
    w_pf = train_preflop()
    w_post = train_postflop()
    export_all_to_basic(w_prof, w_brain, w_pf, w_post, out_file="poker_nn_weights.bas")
