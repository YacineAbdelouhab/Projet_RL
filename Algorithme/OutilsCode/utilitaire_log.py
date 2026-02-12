import os
import json
import csv


def ensure_dir(path,name_algo):
    if not os.path.exists(os.path.join(path,name_algo)):
        os.makedirs(os.path.join(path,name_algo))


def safe_float_str(x):
    # pour éviter les evenement bizarres quand on met des points dans les noms de fichiers
    # 0.1 -> "0p1"
    return str(x).replace(".", "p")


def build_run_name(algo_name, epsilon, lr, gamma, env_name, seed=None):
    name = algo_name
    
    if epsilon is not None:
        name += "_eps" + safe_float_str(epsilon)
    if lr is not None:
        name += "_lr" + safe_float_str(lr)
        
    name += "_gam" + safe_float_str(gamma)
    name += "_" + str(env_name)
    if seed is not None:
        name += "_seed" + str(seed)
    return name


def save_rewards_csv(filepath, rewards, std=None):
    """
    rewards : array-like (mean reward par épisode)
    std     : array-like ou None (std par épisode)
    """

    with open(filepath, "w", newline="") as f:
        writer = csv.writer(f)

        if std is None:
            # rétrocompatibilité
            writer.writerow(["episode", "reward"])
            for i, r in enumerate(rewards):
                writer.writerow([i, float(r)])
        else:
            writer.writerow(["episode", "reward_mean", "reward_std"])
            for i, (r, s) in enumerate(zip(rewards, std)):
                writer.writerow([i, float(r), float(s)])



def save_infos_json(filepath, infos_dict):
    with open(filepath, "w") as f:
        json.dump(infos_dict, f, indent=2)
