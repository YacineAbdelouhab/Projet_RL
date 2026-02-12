# -*- coding: utf-8 -*-
"""
Created on Sun Nov 30 22:55:48 2025

@author: Abdelouhab Yacine
"""

import os
import torch
import random
import numpy as np
from torch import nn
from torch import optim
import gymnasium as gym



CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(CURRENT_DIR,'..','OutilsCode'))
import utilitaire_log
os.chdir(CURRENT_DIR)
from A2CNetwork import A2CNetwork




def select_action(net, state):
 
    state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0)  # (1, obs_dim)

    logits, value = net(state_t)           # logits : (1, n_actions), value : (1,)
    
    probs = torch.softmax(logits, dim=-1) 
    dist = torch.distributions.Categorical(probs)
    action = dist.sample()                 # (1,)
    log_prob = dist.log_prob(action)       # (1,)

    return action.item(), log_prob.squeeze(0), value.squeeze(0)

def run_episode(nom_jeu, net, gamma,nbr_episode,render_every):
    
    if render_every is not None and nbr_episode % render_every == 0:
        env = gym.make(nom_jeu, render_mode="human")
    else:
        env = gym.make(nom_jeu)
        
        
    
    state, _ = env.reset()
    done = False

    log_probs = [] # conserver les log(pi(a,s))
    values = [] # conserver les v_pi(s)
    rewards = [] # conserver les rewards pour le calcul des avantages
    dones = []

    total_reward = 0.0

    while not done:
        action, log_prob, value = select_action(net, state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated


        log_probs.append(log_prob)   # log pi(a_t | s_t)
        values.append(value)         # V(s_t)
        rewards.append(reward)
        dones.append(done)

        total_reward += reward
        state = next_state
    env.close()





    # Convertir en tensors
    rewards = torch.tensor(rewards, dtype=torch.float32)    # (T,)
    dones_t = torch.tensor(dones, dtype=torch.float32)      # (T,)
    values = torch.stack(values)                            # (T,)



    
    # TD(0) : on approxime V(s_t+1) par les valeurs décalées
    next_values = torch.zeros_like(values)
    next_values[:-1] = values[1:]
    next_values[-1] = 0.0
    # Cible TD : r_t + gamma (1 - done_t) V(s_t+1)
    targets = rewards + gamma * (1.0 - dones_t) * next_values
    # Avantage : A_t = target - V(s_t)
    advantages = targets - values
    log_probs = torch.stack(log_probs)  # (T,)


    # recap
    # log_prob [log_teta(a1,s1),...,log_teta(an,sn)]
    # values [v_teta(s1),...,v_teta(an,sn)]
    # targets [v_target(s1),...,v_target(an,sn)] TD0
    # advantages [v_target(s1) - v_teta(s1) ,...,v_target(an,sn) - v_teta(s1)] TD0
    # total_reward : reward sur tout l'episode
    return log_probs, values, targets, advantages, total_reward

def A2C(nbr_episode_max,gamma,lr,nom_jeu,input_dim,output_dim,render_every = None):

    

    network = A2CNetwork(input_dim, output_dim)
    optimizer = optim.Adam(network.parameters(), lr=lr)

    reward_per_episode = []


    for episode in range(1, nbr_episode_max + 1):
        
        
        log_probs, values, targets, advantages, total_reward = run_episode(nom_jeu, network, gamma, episode,render_every)
        
        
        
        # Critic : MSE entre V(s_t) et target_t
        critic_loss = 0.5 * (targets.detach() - values).pow(2).mean()
        # Actor 
        actor_loss = -(log_probs * advantages.detach()).mean()


        loss = actor_loss + critic_loss


        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        
        reward_per_episode.append(total_reward)
        if render_every is not None:
            print(total_reward)
    
    return reward_per_episode


def evaluation_algorithme_a2c(gammas,learning_rates,jeux,algos):
    

    
    nombre_entrainement = 10
    nbr_episode_max_par_entrainement = { "CartPole-v1": 5000, 
                                        "LunarLander-v3": 5000,  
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
                                 






# A2C(nbr_episode_max = 10000,
# gamma = 0.99,
# lr = 0.0001,
# nom_jeu = "CartPole-v1",
# input_dim = 4, 
#  output_dim=2,
# render_every = None)

# A2C(nbr_episode_max = 10000,
# gamma = 0.99,
# lr = 0.001,
# nom_jeu = "CartPole-v1",
# input_dim = 4, 
#  output_dim=2,
# render_every = None)


evaluation_algorithme_a2c([0.8],[0.001],{"CartPole-v1": {"input_dim": 4, "output_dim": 2}},[("a2c", A2C)])
evaluation_algorithme_a2c([0.8],[0.001],{"LunarLander-v3": {"input_dim": 8, "output_dim": 4}},[("a2c", A2C)])