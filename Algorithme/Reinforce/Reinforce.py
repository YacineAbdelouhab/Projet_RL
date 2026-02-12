import os
import torch
import random
import numpy as np
from torch import nn
from torch import optim
import gymnasium as gym



CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(CURRENT_DIR,'..','OutilsCode'))
from Buffer import Buffer
import utilitaire_log
os.chdir(CURRENT_DIR)
from PolicyNetwork import SimplePolicyNetwork




def select_action(policy_net, state):
    """
    state : np.array shape (obs_dim,)
    retourne : action (int), log_prob (tensor scalaire)
    """
    state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)  # tenseur (1, obs_dim)
    logits = policy_net(state_tensor)             # tenseur (1, n_actions)
    probs = torch.softmax(logits, dim=-1)         # tenseur (1, n_actions)
    dist = torch.distributions.Categorical(probs)
    action = dist.sample()                        # (1,)
    log_prob = dist.log_prob(action)              # (1,)
    return action.item(), log_prob

def jouer_episode(nom_jeu, policy_net, gamma,nbr_episode,render_every):
    """
    Joue un épisode complet
    retourne :
      log_probs : liste de tensors log pi(a_t|s_t)
      returns   : liste des Gt
      total_reward : somme des rewards de l'épisode
    """
    
    
    if render_every is not None and nbr_episode % render_every == 0:
        env = gym.make(nom_jeu, render_mode="human")
    else:
        env = gym.make(nom_jeu)
    
    
    
    
    state, _ = env.reset()
    done = False

    log_probs = []
    rewards = []
    total_reward = 0.0

    while not done:
        action, log_prob = select_action(policy_net, state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        log_probs.append(log_prob)
        rewards.append(reward)
        total_reward += reward

        state = next_state

    env.close()
    
    
    
    
    # Calcul des retours Gt (Monte Carlo)
    returns = []
    G = 0.0
    for r in reversed(rewards):
        G = r + gamma * G
        returns = [G] + returns

    returns = torch.tensor(returns, dtype=torch.float32) # shape (dim_A,)


    log_probs = torch.stack(log_probs)  # shape (dim_A,)

    return log_probs, returns, total_reward

def Reinforce(nbr_episode_max,
              gamma,
              lr,
              nom_jeu,
              input_dim,
              output_dim,
              render_every = None):
    
    
    reward_per_episode = []
    policy_net = SimplePolicyNetwork(input_dim, output_dim)
    optimizer = optim.Adam(policy_net.parameters(), lr=lr)
    
    

    for episode in range(1,nbr_episode_max + 1):

        
        log_probs, returns, total_reward = jouer_episode(nom_jeu,policy_net,gamma,episode,render_every)
        

        # Loss Reinforce : - Somme log pi(a_t|s_t) * G_t
        optimizer.zero_grad()
        loss = -(log_probs * returns).sum() # returns pas dependant es param du reseau donc ok !
        loss.backward() 
        optimizer.step() 
        
        if render_every is not None:
            print(total_reward)
        reward_per_episode.append(total_reward)
        
        
    return reward_per_episode


def evaluation_algorithme_reinforce(gammas,learning_rates,jeux,algos):
    

    
    nombre_entrainement = 10
    nbr_episode_max_par_entrainement = { "CartPole-v1": 1000, 
                                        "LunarLander-v3": 1000,  
                                       }
    
    
    # gammas = [0.7,0.8,0.9]
    # epsilons = [0.1,0.2,0.3]
    # jeux = {"CartPole-v1": {"input_dim": 4, "output_dim": 2},
    #         "LunarLander-v3": {"input_dim": 8, "output_dim": 4}
    #         }
    
    
    # algos = [("reinforce", Reinforce)]
    
    
    
    # On creer les dossiers de log si il faut
    LOG_DIR = "LOG_RESULTAT"
    for algo in algos:
        utilitaire_log.ensure_dir(LOG_DIR,algo[0])
        
    

    for algo_name, algo_fct in algos:
        for gamma in gammas:
            for lr in learning_rates:
                for jeu in jeux.keys():

                    mean_reward = np.zeros(nbr_episode_max_par_entrainement[jeu], dtype=np.float64)
                    mean_reward_square = np.zeros(nbr_episode_max_par_entrainement[jeu], dtype=np.float64)
                        
                    for i in range(nombre_entrainement):
                        print(algo_name,gamma,lr,jeu,i)
                            


                        rewards = algo_fct(nbr_episode_max = nbr_episode_max_par_entrainement[jeu],
                                           gamma = gamma,
                                            lr = lr,
                                            nom_jeu = jeu,
                                             input_dim = jeux[jeu]["input_dim"],
                                             output_dim = jeux[jeu]["output_dim"])

                              
                           
                        rewards = np.array(rewards)
                        # moyenne en ligne
                        mean_reward = mean_reward + (rewards - mean_reward) / (i + 1)
                        mean_reward_square = mean_reward_square + (rewards**2 - mean_reward_square) / (i + 1)
                          
                          
                    
                    
                    run_name = utilitaire_log.build_run_name(algo_name,None, lr, gamma, jeu) # algo_name, epsilon, lr, gamma, env_name, seed=None
                    std_reward = np.sqrt(np.maximum(mean_reward_square - mean_reward**2, 0.0))
    
                    utilitaire_log.save_rewards_csv(os.path.join(LOG_DIR, algo_name ,run_name + "_train_rewards.csv"), mean_reward,std_reward)
                                 







# Reinforce(nbr_episode_max = 1000,
#           gamma = 0.99,
#           lr = 0.001,
#           nom_jeu = "LunarLander-v3",
#           input_dim = 8,
#           output_dim = 4,
#           render_every = None)

# Reinforce(nbr_episode_max = 100000,
#           gamma = 0.99,
#           lr = 0.0001,
#           nom_jeu = "CartPole-v1",
#           input_dim = 4,
#           output_dim = 2,
#           render_every = None)

evaluation_algorithme_reinforce([0.99,0.9,0.8,0.7],[0.001],{"LunarLander-v3": {"input_dim": 8, "output_dim": 4}},[("reinforce", Reinforce)])
# evaluation_algorithme_reinforce([0.99,0.9,0.8,0.7],[0.001],{"CartPole-v1": {"input_dim": 4, "output_dim": 2}},[("reinforce", Reinforce)])