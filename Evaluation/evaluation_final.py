# -*- coding: utf-8 -*-
"""
Plot global TRAIN (mean + std) pour :
- DQN / DQN+Replay / DQN+Replay+Target : eps + gamma dans le nom de fichier
- REINFORCE / A2C : lr + gamma dans le nom de fichier

Lit les CSV *_train_rewards.csv.
Supporte 2 formats :
    1) ancien : episode,reward
    2) nouveau : episode,reward_mean,reward_std

Trace 2 figures :
    - brut : mean +- k*std
    - moyenne mobile : MA(mean) +- k*std

Pas de "frozen" ici.

@author: Abdelouhab Yacine
"""

import os
import re
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# Regex / parsing
# ============================================================

# DQN-like : eps + gamma
PATTERN_TRAIN_EPS = re.compile(
    r"^(?P<algo>.+?)_eps(?P<eps>[0-9p]+)_gam(?P<gam>[0-9p]+)_(?P<env>.+?)_train_rewards\.csv$"
)

# PG-like : lr + gamma (REINFORCE / A2C)
PATTERN_TRAIN_LR = re.compile(
    r"^(?P<algo>.+?)_lr(?P<lr>[0-9p]+)_gam(?P<gam>[0-9p]+)_(?P<env>.+?)_train_rewards\.csv$"
)

def pfloat(s):
    return float(s.replace("p", "."))


# ============================================================
# Utils
# ============================================================

def moving_average(x, window):
    if window is None or window <= 1 or len(x) < window:
        return None
    kernel = np.ones(int(window), dtype=np.float64) / float(window)
    return np.convolve(x, kernel, mode="valid")


def plot_compare_curves(x_list, y_list, std_list, labels,
                        title, ylabel, window=20, show_std=True, k=2.0):
    """
    Trace 2 figures :
      - brut : mean (+- k std)
      - moyenne mobile : MA(mean) (+- k std)
    """

    # -------- Brut --------
    plt.figure()
    for x, y, s, lab in zip(x_list, y_list, std_list, labels):
        plt.plot(x, y, label=lab)
        if show_std:
            plt.fill_between(x, y - k * s, y + k * s, alpha=0.15)

    plt.xlabel("Episode")
    plt.ylabel(ylabel)
    plt.title(title + " (brut)")
    plt.grid(True)
    plt.legend()
    plt.show()

    # -------- Moyenne mobile --------
    plt.figure()
    for x, y, s, lab in zip(x_list, y_list, std_list, labels):
        ma = moving_average(y, window)
        if ma is None:
            continue
        x_ma = x[int(window) - 1:]
        s_ma = s[int(window) - 1:]

        plt.plot(x_ma, ma, label=lab)
        if show_std:
            plt.fill_between(x_ma, ma - k * s_ma, ma + k * s_ma, alpha=0.15)

    plt.xlabel("Episode")
    plt.ylabel(ylabel)
    plt.title(title + " (moyenne mobile)")
    plt.grid(True)
    plt.legend()
    plt.show()


# ============================================================
# CSV loader (mean + std)
# ============================================================

def read_rewards_csv(path):
    """
    Retourne (mean, std) :
      - si fichier a reward_mean/reward_std : les lit
      - sinon (ancien format) : std = 0
    """
    means = []
    stds = []

    with open(path, "r", encoding="utf-8") as f:
        header = f.readline().strip().split(",")

        if "reward_mean" in header:
            idx_mean = header.index("reward_mean")
        else:
            idx_mean = header.index("reward")

        idx_std = header.index("reward_std") if "reward_std" in header else None

        for line in f:
            parts = line.strip().split(",")
            means.append(float(parts[idx_mean]))
            if idx_std is not None:
                stds.append(float(parts[idx_std]))

    mean = np.array(means, dtype=np.float64)
    if idx_std is None:
        std = np.zeros_like(mean)
    else:
        std = np.array(stds, dtype=np.float64)

    return mean, std


# ============================================================
# Loaders (eps/gamma) and (lr/gamma)
# ============================================================

def load_train_runs_eps(algo_dir):
    """
    groups[(env, gamma, eps)] = list of (mean_curve, std_curve)
    """
    groups = {}
    for root, _, files in os.walk(algo_dir):
        for fn in files:
            m = PATTERN_TRAIN_EPS.match(fn)
            if not m:
                continue

            env = m.group("env")
            gam = pfloat(m.group("gam"))
            eps = pfloat(m.group("eps"))
            key = (env, gam, eps)

            mean, std = read_rewards_csv(os.path.join(root, fn))
            groups.setdefault(key, []).append((mean, std))

    return groups


def load_train_runs_lr(algo_dir):
    """
    groups[(env, gamma, lr)] = list of (mean_curve, std_curve)
    """
    groups = {}
    for root, _, files in os.walk(algo_dir):
        for fn in files:
            m = PATTERN_TRAIN_LR.match(fn)
            if not m:
                continue

            env = m.group("env")
            gam = pfloat(m.group("gam"))
            lr = pfloat(m.group("lr"))
            key = (env, gam, lr)

            mean, std = read_rewards_csv(os.path.join(root, fn))
            groups.setdefault(key, []).append((mean, std))

    return groups


def aggregate_runs(runs):
    """
    runs : list of (mean_curve, std_curve)
    Si plusieurs runs existent, on fait :
      - mean = moyenne des mean_curve
      - std  = moyenne des std_curve (simple et cohérent avec ton logging)
    """
    T = min(len(m) for (m, _) in runs)

    means = np.stack([m[:T] for (m, _) in runs], axis=0)
    stds  = np.stack([s[:T] for (_, s) in runs], axis=0)

    x = np.arange(T)
    mean = means.mean(axis=0)
    std = stds.mean(axis=0)

    return x, mean, std


# ============================================================
# Plot TRAIN (DQN : eps/gamma)
# ============================================================

def plot_train_eps_fixed_gamma(algo_name, algo_dir, env, gamma, epsilons, window=20, k=0.5):
    groups = load_train_runs_eps(algo_dir)

    x_list, y_list, std_list, labels = [], [], [], []
    for eps in epsilons:
        for (e, g, ep), runs in groups.items():
            if e == env and abs(g - gamma) < 1e-12 and abs(ep - eps) < 1e-12:
                x, mean, std = aggregate_runs(runs)
                x_list.append(x)
                y_list.append(mean)
                std_list.append(std)
                labels.append("eps=" + str(eps))

    if x_list:
        plot_compare_curves(
            x_list, y_list, std_list, labels,
            title=algo_name + " | " + env + " | gamma=" + str(gamma) + " | TRAIN",
            ylabel="Reward",
            window=window,
            show_std=True,
            k=k
        )


def plot_train_gamma_fixed_eps(algo_name, algo_dir, env, epsilon, gammas, window=20, k=0.5):
    groups = load_train_runs_eps(algo_dir)

    x_list, y_list, std_list, labels = [], [], [], []
    for gam in gammas:
        for (e, g, ep), runs in groups.items():
            if e == env and abs(g - gam) < 1e-12 and abs(ep - epsilon) < 1e-12:
                x, mean, std = aggregate_runs(runs)
                x_list.append(x)
                y_list.append(mean)
                std_list.append(std)
                labels.append("gamma=" + str(gam))

    if x_list:
        plot_compare_curves(
            x_list, y_list, std_list, labels,
            title=algo_name + " | " + env + " | eps=" + str(epsilon) + " | TRAIN",
            ylabel="Reward",
            window=window,
            show_std=True,
            k=k
        )


# ============================================================
# Plot TRAIN (PG : lr/gamma)  <-- NOUVEAU
# ============================================================

def plot_train_lr_fixed_gamma(algo_name, algo_dir, env, gamma, lrs, window=20, k=0.5):
    """
    Fixe gamma, compare plusieurs learning rates (REINFORCE / A2C).
    """
    groups = load_train_runs_lr(algo_dir)

    x_list, y_list, std_list, labels = [], [], [], []
    for lr in lrs:
        for (e, g, lr0), runs in groups.items():
            if e == env and abs(g - gamma) < 1e-12 and abs(lr0 - lr) < 1e-12:
                x, mean, std = aggregate_runs(runs)
                x_list.append(x)
                y_list.append(mean)
                std_list.append(std)
                labels.append("lr=" + str(lr))

    if x_list:
        plot_compare_curves(
            x_list, y_list, std_list, labels,
            title=algo_name + " | " + env + " | gamma=" + str(gamma) + " | TRAIN",
            ylabel="Reward",
            window=window,
            show_std=True,
            k=k
        )


def plot_train_gamma_fixed_lr(algo_name, algo_dir, env, lr, gammas, window=20, k=0.5):
    """
    Fixe lr, compare plusieurs gammas (REINFORCE / A2C).
    """
    groups = load_train_runs_lr(algo_dir)

    x_list, y_list, std_list, labels = [], [], [], []
    for gam in gammas:
        for (e, g, lr0), runs in groups.items():
            if e == env and abs(g - gam) < 1e-12 and abs(lr0 - lr) < 1e-12:
                x, mean, std = aggregate_runs(runs)
                x_list.append(x)
                y_list.append(mean)
                std_list.append(std)
                labels.append("gamma=" + str(gam))

    if x_list:
        plot_compare_curves(
            x_list, y_list, std_list, labels,
            title=algo_name + " | " + env + " | lr=" + str(lr) + " | TRAIN",
            ylabel="Reward",
            window=window,
            show_std=True,
            k=k
        )



# ============================================================
# Lancement 
# ============================================================

def plot_dqn_exp(algo_dirs,nom_jeu):
    if nom_jeu == "CartPole-v1":
        plot_train_gamma_fixed_eps(
        "DQN",
        algo_dirs["DQN"],
        "CartPole-v1",
         0.1,
         gammas=[0.99, 0.9, 0.8, 0.7],
         window=25,
         k=0
         )
    elif nom_jeu == "LunarLander-v3":
        plot_train_gamma_fixed_eps(
        "DQN",
        algo_dirs["DQN"],
        "LunarLander-v3",
         0.1,
         gammas=[0.99, 0.9, 0.8, 0.7],
         window=25,
         k=0
         )


def plot_dqn_replay_exp(algo_dirs,nom_jeu):
    if nom_jeu == "CartPole-v1":
        plot_train_gamma_fixed_eps(
        "DQN + Replay",
        algo_dirs["DQN + Replay"],
        "CartPole-v1",
         0.1,
         gammas=[0.99, 0.9, 0.8, 0.7],
         window=25,
         k=0
         )
    elif nom_jeu == "LunarLander-v3":
        plot_train_gamma_fixed_eps(
        "DQN + Replay",
        algo_dirs["DQN + Replay"],
        "LunarLander-v3",
         0.1,
         gammas=[0.99, 0.9, 0.8, 0.7],
         window=25,
         k=0         )

def plot_dqn_target_exp(algo_dirs,nom_jeu):
    if nom_jeu == "CartPole-v1":
        plot_train_gamma_fixed_eps(
        "DQN + Replay + Target",
        algo_dirs["DQN + Replay + Target"],
        "CartPole-v1",
         0.1,
         gammas=[0.99, 0.9, 0.8, 0.7],
         window=25,
         k=0
         )
    elif nom_jeu == "LunarLander-v3":
        plot_train_gamma_fixed_eps(
        "DQN + Replay + Target",
        algo_dirs["DQN + Replay + Target"],
        "LunarLander-v3",
         0.1,
         gammas=[0.99, 0.9, 0.8, 0.7],
         window=25,
         k=0
         )

def plot_reinforce_exp(algo_dirs,nom_jeu):
    if nom_jeu == "CartPole-v1":
        plot_train_gamma_fixed_lr(
            "REINFORCE",
            algo_dirs["REINFORCE"],
            "CartPole-v1",
            0.001,
            gammas=[0.7, 0.8, 0.9, 0.99],
            window=25,
            k=0
        )
    elif nom_jeu == "LunarLander-v3":
        plot_train_gamma_fixed_lr(
            "REINFORCE",
            algo_dirs["REINFORCE"],
            "LunarLander-v3",
            0.001,
            gammas=[0.7, 0.8, 0.9, 0.99],
            window=25,
            k=0
        )


def plot_a2c_exp(algo_dirs,nom_jeu):
    if nom_jeu == "CartPole-v1":
        plot_train_gamma_fixed_lr(
            "A2C",
            algo_dirs["A2C"],
            "CartPole-v1",
            0.001,
            gammas=[0.7, 0.8, 0.9, 0.99],
            window=50,
            k=0
        )
        
    elif nom_jeu == "LunarLander-v3":
        plot_train_gamma_fixed_lr(
            "A2C",
            algo_dirs["A2C"],
            "LunarLander-v3",
            0.001,
            gammas=[0.7, 0.8, 0.9, 0.99],
            window=50,
            k=0
        )



if __name__ == "__main__":


    algo_dirs = {
        "DQN": r"c:\users\abdel\desktop\m2dauphine\reinforcementlearning\projetrl\Algorithme\DeepQLearning\LOG_RESULTAT\dqn",
        "DQN + Replay": r"c:\users\abdel\desktop\m2dauphine\reinforcementlearning\projetrl\Algorithme\DeepQLearning\LOG_RESULTAT\dqn_replay",
        "DQN + Replay + Target": r"c:\users\abdel\desktop\m2dauphine\reinforcementlearning\projetrl\Algorithme\DeepQLearning\LOG_RESULTAT\dqn_replay_target",
        "REINFORCE": r"c:\users\abdel\desktop\m2dauphine\reinforcementlearning\projetrl\Algorithme\Reinforce\LOG_RESULTAT\reinforce",
        "A2C": r"c:\users\abdel\desktop\m2dauphine\reinforcementlearning\projetrl\Algorithme\A2C\LOG_RESULTAT\a2c"
    }


    plot_dqn_exp(algo_dirs,"CartPole-v1")
    plot_dqn_exp(algo_dirs,"LunarLander-v3")
    
    
    plot_dqn_replay_exp(algo_dirs,"CartPole-v1")
    plot_dqn_replay_exp(algo_dirs,"LunarLander-v3")
    
    
    plot_dqn_target_exp(algo_dirs,"CartPole-v1")
    plot_dqn_target_exp(algo_dirs,"LunarLander-v3")
    
    
    
    
    
    plot_reinforce_exp(algo_dirs,"CartPole-v1")
    plot_reinforce_exp(algo_dirs,"LunarLander-v3")
    
    plot_a2c_exp(algo_dirs,"CartPole-v1")
    plot_a2c_exp(algo_dirs,"LunarLander-v3")

    plot_train_gamma_fixed_eps(
            "DQN",
            algo_dirs["DQN"],
            "CartPole-v1",
             0.1,
             gammas=[0.99],
             window=25,
             k=1
             )

