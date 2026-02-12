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

os.chdir(os.path.join(CURRENT_DIR,'..','..','Evaluation'))


os.chdir(CURRENT_DIR)
from QNetwork import SimpleQNetwork





def dqn_politique(obs, q_network):
    """
        Cette fonction code la politique pi : S -> A.
        Renvoie la meilleur action à réaliser seulement le reseau de neurone :
            Soit notre state observé. Renvoie argmax q(state observé,a)
        
        Utilisée en phase d'évaluation (pas d'exploration, pas de gradient).
        
        obs : observation Gym - state courant (numpy array de shape (obs_dim,))
        q_network : réseau Q entraîné ou en cours d'entrainement'
    """
    
    # Pas de calcul de gradient : on est en phase d'évaluation
    with torch.no_grad():
        
        
        # obs : observation Gym - state courant
        # ajout d'une dimension batch pour avoir shape (1, obs_dim)
        x = torch.tensor(obs, dtype=torch.float32).unsqueeze(0) 
        
        # Passage dans le réseau Q
        # Sortie : tensor de shape (1, n_actions)
        q = q_network(x)
        
        # Sélection de l'action greedy :
        # argmax sur la dimension des actions (dim=1)
        # .item() pour récupérer un int Python compatible avec env.step(...)
        return int(torch.argmax(q, dim=1).item())


def initialisation_environement(nom_jeu,render_every,nbr_episode):
    """
        Crée un environnement Gym.
        
        Le rendu graphique est activé tous les 'render_every' épisodes si ce paramètre est fourni.
        
        nom_jeu : str
            Nom de l'environnement Gym (ex: "CartPole-v1")
        render_every : int ou None
            Fréquence d'affichage (None = pas de rendu)
        nbr_episode : int
            Numéro de l'épisode courant
    """
    if render_every is not None and nbr_episode % render_every == 0 :
        # Environnement avec affichage
        env = gym.make(nom_jeu, render_mode = "human") 
    else:
        # Environnement sans affichage (plus rapide)
        env = gym.make(nom_jeu) 
    return env
        


def epsilon_greedy(network, epsilon, state, set_actions):
    
    """
        Politique epsilon-greedy pour la phase d'entrinement du DQN.
        
        - Avec probabilité epsilon : exploration (action aléatoire)
        - Avec probabilité 1 - epsilon : exploitation (action greedy argmax Q)
        
        network : réseau Q
        epsilon : float dans [0,1]
        state : etat de l'environement donné par gym
        set_actions : liste des actions possibles
    """
    
    # Exploration
    if random.random() < epsilon:
        return random.choice(set_actions)

    # Exploitation (greedy)
    state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0) # (1,len_state)
    
    with torch.no_grad():   
        q_values = network(state_tensor)    # shape = [1,2]
    
    return torch.argmax(q_values).item()
    


def deep_Q_Learning(nbr_episode_max,
                    gamma,                  # Taux d'escompte
                    epsilon,                # Taux d'exploration pour epsilon-greedy
                    lr,                     # Learning rate pour la descente de gradient
                    N_batch,                # La taille max de mon batch, pour pouvoir faire ma descente de gradient
                    nom_jeu, 
                    input_dim,              # Nombre d'élèments qui décrit un état du jeu. Exemple :  (vitesse,position_x,position_y) doit etre un input dim de 3
                    output_dim ,            # Nombre d'actions possibles
                    render_every = None,    # Fréquence d'affichage (None = pas de rendu)
                    ):
    
    """
    Implémentation d'un DQN standard (sans replay buffer ni target network).
    
    Retourne :
    - reward_per_episode : liste des rewards cumulés par épisode
    """
    
    
    # ============================================================
    # Initialisation de quelques variables
    # Ensemble des actions possibles
    set_actions = [i for i in range(output_dim)]
    #
    #
    # Compteur d'épisodes
    nbr_episode = 0
    #
    #
    # Buffer simple 
    buffer = Buffer()
    #
    #
    # Reseau Neurone q_network + optimiseur
    q_network = SimpleQNetwork(input_dim, output_dim)
    optimizer = optim.Adam(q_network.parameters(), lr=lr)
    criterion = nn.MSELoss()
    #
    #
    # Rewards cumulés par épisode
    reward_per_episode = [0 for i in range(nbr_episode_max)]
    # ============================================================
    
    
    
    
    # ============================================================
    # Boucle principale d'entrainement
    # ============================================================
    while nbr_episode < nbr_episode_max:
        
        
        
        # ------------------------------------------------------------
        # Initialisation de l'environnement pour cet épisode
        # ------------------------------------------------------------
        env = initialisation_environement(nom_jeu,render_every,nbr_episode)
        s , _ = env.reset()
        done = False
        
        
        
        
        # ------------------------------------------------------------
        # Boucle de l'épisode
        # ------------------------------------------------------------
        while not done:

            # On choisit une action.
            a = epsilon_greedy(q_network, epsilon, s, set_actions)
            
            # On regarde notre environnement
            s_next, r, episode_terminated, episode_truncated, _ = env.step(a)
            done = episode_terminated or episode_truncated
            
            
            # On stocke dans le buffer
            buffer.push(s,a,r,s_next,done)

            
            # --------------------------------------------------------
            # Mise à jour du réseau (batch plein ou fin d'épisode)
            # --------------------------------------------------------
            if len(buffer) == N_batch or done :

                
                batch = buffer.pop_all() # [(s1,a1,r1,s1,done1),(s2,a2,r2,s2,done2),...]
                
                
                # Dépaquetage
                states, actions, rewards, next_states, dones = zip(*batch)
                
                
                # Transformation en Tenseur
                states = torch.from_numpy(np.stack(states))
                next_states = torch.from_numpy(np.stack(next_states))    
                
                actions = torch.tensor(np.array(actions), dtype=torch.int64)
                rewards = torch.tensor(np.array(rewards), dtype=torch.float32)
                dones = torch.tensor(np.array(dones), dtype=torch.float32)
                
            
                
                
               # ----------------------------------------------------
               # Calcul de la cible DQN :
               # y = r + gamma * max_a Q(s', a)
               # ----------------------------------------------------               
                
                with torch.no_grad():
                    # calcul de q_target
                    q_next_max = q_network(next_states).max(1)[0]  #q_network(states).max(1) renvoie un tuple contenant (0) Les valeurs max (1) Les indices max
                   
                    q_target = rewards + (1 - dones) * gamma * q_next_max # [value_target1,value_target2,...]
                    
                
                
                # Calcul de la prediction
                q_values = q_network(states) # (Batch,nbr_action)
                q_pred = q_values.gather(1,actions.unsqueeze(1)).squeeze(1) # On choisi les actions qui nous interesse !
                
            
                # ----------------------------------------------------
                # Descente de gradient
                # ----------------------------------------------------
                loss = criterion(q_target,q_pred)
                optimizer.zero_grad()
                loss.backward() 
                optimizer.step()
                
                
                
            # Accumulation du reward
            reward_per_episode[nbr_episode] += r
            
            # Passage à l'état suivant
            if not done:
               s = s_next
               
        if render_every is not None:
            print(reward_per_episode[nbr_episode])
        nbr_episode +=1 
       
             
    env.close()
    return reward_per_episode
   
def deep_Q_Learning_experience_replay(nbr_episode_max,
                                      gamma,
                                      epsilon,
                                      lr,
                                      N_batch,
                                      nom_jeu,
                                      input_dim,
                                      output_dim,
                                      render_every = None):
    

    """
    Implémentation d'un DQN standard avec replay buffer (sans target network).
    
    Retourne :
    - reward_per_episode : liste des rewards cumulés par épisode
    """
    

        
    
    # ============================================================
    # Initialisation de quelques variables
    # Ensemble des actions possibles
    set_actions = [i for i in range(output_dim)]
    nbr_episode = 0
    #
    #
    #
    # 
    buffer = Buffer()
    #
    #
    # Reseau Neurone q_network + optimiseur
    q_network = SimpleQNetwork(input_dim, output_dim)
    optimizer = optim.Adam(q_network.parameters(), lr=lr)
    criterion = nn.MSELoss()
    #
    #
    # Rewards cumulés par épisode
    reward_per_episode = [0 for i in range(nbr_episode_max)]
    # ============================================================
 
    
 
    # ============================================================
    # Boucle principale d'entrainement
    # ============================================================
    while nbr_episode < nbr_episode_max:
            
 
    
        
        # ------------------------------------------------------------
        # Initialisation de l'environnement pour cet épisode
        # ------------------------------------------------------------
        env = initialisation_environement(nom_jeu,render_every,nbr_episode)
        s , _ = env.reset()
        done = False
        
        
        
        
        
        
        # ------------------------------------------------------------
        # Boucle de l'épisode
        # ------------------------------------------------------------
        while not done:
            
            
            # On choisit une action.
            a = epsilon_greedy(q_network, epsilon, s, set_actions)
            
            # On regarde notre environnement
            s_next, r, episode_terminated, episode_truncated, info = env.step(a)
            
            done = episode_terminated or episode_truncated
            
            
            # On stocke dans le buffer
            buffer.push(s,a,r,s_next,done)

            


            # --------------------------------------------------------
            # Mise à jour du réseau (On a fait N_batch étape, on ne le videra pas !!!)
            # --------------------------------------------------------
            if len(buffer) >= N_batch :
                

                batch = buffer.mini_batch_aleatoire(N_batch) # [(s1,a1,r1,s1,done1),(s2,a2,r2,s2,done2),...]
                
                
                # Dépaquetage
                states, actions, rewards, next_states, dones = zip(*batch)
                
                
                # Transformation en Tenseur


                states      = torch.from_numpy(np.stack(states))
                next_states = torch.from_numpy(np.stack(next_states))
                
                actions = torch.tensor(np.array(actions), dtype=torch.int64)
                rewards = torch.tensor(np.array(rewards), dtype=torch.float32)
                dones = torch.tensor(np.array(dones), dtype=torch.float32)
                
            
                
                
                
                # ----------------------------------------------------
                # Calcul de la cible DQN :
                # y = r + gamma * max_a Q(s', a)
                # ----------------------------------------------------
                with torch.no_grad():
                    # calcul de q_target
                    q_next_max = q_network(next_states).max(1)[0]  #q_network(states).max(1) renvoie un tuple contenant (1) Les valeurs max (2) Les indices max
                    q_target = rewards + (1 - dones) * gamma * q_next_max # (Batch,1)
                
                
                
                # Calcul de la prediction
                q_values = q_network(states) # (Batch,nbr_action)
                q_pred = q_values.gather(1,actions.unsqueeze(1)).squeeze(1) # (Batch,1) On prend l'action qu'il faut !
                
            
                # ----------------------------------------------------
                # Descente de gradient
                # ----------------------------------------------------
                loss = criterion(q_pred, q_target)
                optimizer.zero_grad()
                loss.backward() 
                optimizer.step()
                
            # Accumulation du reward
            reward_per_episode[nbr_episode] += r
            
            # Passage à l'état suivant
            if not done:
               s = s_next
             
        if render_every is not None:
            print(reward_per_episode[nbr_episode])
        nbr_episode +=1 
       
             
    env.close()
    return reward_per_episode                   

def deep_Q_Learning_experience_replay_target_network(nbr_episode_max,
                    gamma,
                    epsilon,
                    lr,
                    N_batch,
                    C, # Au bout de combien de temps, on met a jour le reseau figé
                    nom_jeu,
                    input_dim,
                    output_dim,
                    render_every = None):
    
    """
    Implémentation d'un DQN standard avec replay buffer et target network
    
    Retourne :
    - reward_per_episode : liste des rewards cumulés par épisode
    """
    
    
    
    # ============================================================
    # Initialisation de quelques variables
    # Ensemble des actions possibles
    set_actions = [i for i in range(output_dim)]
    nbr_episode = 0
    #
    #
    #
    #
    #
    buffer = Buffer()
    #
    #
    # Reseau Neurone q_network + optimiseur
    q_network = SimpleQNetwork(input_dim, output_dim)
    optimizer = optim.Adam(q_network.parameters(), lr=lr)
    criterion = nn.MSELoss()
    #
    #
    # Reward au fil du temps
    reward_per_episode = [0 for i in range(nbr_episode_max)]
    #
    #
    # Reseau Target que l'on figera lors du calcul de 
    target_network = SimpleQNetwork(input_dim,output_dim)
    target_network.load_state_dict(q_network.state_dict())
    target_network.eval()
    #
    update_count = 0
    # ============================================================    
    
    
    
    # ============================================================
    # Boucle principale d'entrainement
    # ============================================================    
    while nbr_episode < nbr_episode_max:
        
        
        
        
    
        # ------------------------------------------------------------
        # Initialisation de l'environnement pour cet épisode
        # ------------------------------------------------------------
        env = initialisation_environement(nom_jeu,render_every,nbr_episode)
        s , _ = env.reset()
        done = False
        
        
        
        
        # ------------------------------------------------------------
        # Boucle de l'épisode
        # ------------------------------------------------------------        
        while not done:
            
            
            # On choisit une action.
            a = epsilon_greedy(q_network, epsilon, s, set_actions)
            
            # On regarde notre environnement
            s_next, r, episode_terminated, episode_truncated, info = env.step(a)
            
            done = episode_terminated or episode_truncated
            
            
            # On stocke dans le buffer
            buffer.push(s,a,r,s_next,done)

            
            if len(buffer) >= N_batch :
                

                batch = buffer.mini_batch_aleatoire(N_batch) # [(s1,a1,r1,s1,done1),(s2,a2,r2,s2,done2),...]
                
                
                # Dépaquetage
                states, actions, rewards, next_states, dones = zip(*batch)
                
                
                # Transformation en Tenseur

                states      = torch.from_numpy(np.stack(states)).float()
                next_states = torch.from_numpy(np.stack(next_states)).float()
                
                actions     = torch.tensor(actions, dtype=torch.int64)
                rewards     = torch.tensor(rewards, dtype=torch.float32)
                dones       = torch.tensor(dones, dtype=torch.float32)

                
            
                
                
                # Calcul de cible/Target DQN : r + gamma * max_a Q(s_next, a)
                # On le calcul avec le reseau figé
                with torch.no_grad():
                    # calcul de q_target
                    q_next_max = target_network(next_states).max(1)[0]
                    q_target = rewards + (1 - dones) * gamma * q_next_max #q_network(states).max(1) renvoie un tuple contenant (1) Les valeurs max (2) Les indices max
                
                
                
                # Calcul de la prediction
                q_values = q_network(states) # (Batch,2)
                q_pred = q_values.gather(1,actions.unsqueeze(1)).squeeze(1)
                
                
                
            
                # ----------------------------------------------------
                # Descente de gradient
                # ----------------------------------------------------
                loss = criterion(q_pred, q_target)
                optimizer.zero_grad()
                loss.backward() 
                optimizer.step()
                
                

            # ----------------------------------------------------
            # On change le reseau target qui est figé !
            # ----------------------------------------------------
            update_count += 1
            if update_count % C == 0:
                target_network.load_state_dict(q_network.state_dict())
                target_network.eval()
                update_count = 0
    
            # Accumulation du reward
            reward_per_episode[nbr_episode] += r
            
            # Passage à l'état suivant
            if not done:
               s = s_next
        
        if render_every is not None:
            print(reward_per_episode[nbr_episode])
        nbr_episode +=1 
        

       
             
    env.close()
    return reward_per_episode  



def evaluation_algorithme_dqn(gammas,epsilons,jeux,algos):
    
    """
    Campagne complète d’évaluation pour les algorithmes de Deep Q-Learning
    (DQN, DQN avec experience replay, DQN avec replay + target network).

    Pour chaque combinaison :
        - algorithme,
        - environnement Gym,
        - facteur d’actualisation gamma,
        - taux d’exploration epsilon,

    la fonction lance plusieurs entraînements indépendants afin de lisser
    la variance due à l’initialisation du réseau et à l’exploration.

    Pour chaque épisode, on calcule en ligne :
        - la moyenne empirique des rewards d’entraînement,
        - l’espérance du carré des rewards,
    ce qui permet d’estimer directement :
        - la moyenne des rewards,
        - l’écart-type des rewards (via Var = E[R²] − (E[R])²).

    Les statistiques sont agrégées épisode par épisode, sans stocker
    toutes les trajectoires en mémoire.

    Les résultats sont sauvegardés dans LOG_RESULTAT/ (un dossier par algorithme) :
        - un fichier CSV contenant, pour chaque épisode :
            * la reward moyenne,
            * l’écart-type associé,
        - (optionnellement) un fichier JSON pour des métriques complémentaires.

    Objectifs :
        - comparer la vitesse d’apprentissage et la stabilité des algorithmes,
        - analyser l’influence de gamma et epsilon,
        - produire des courbes exploitables avec bandes d’incertitude (± k·std).
    """

    
    nombre_entrainement = 10
    nbr_episode_max_par_entrainement = { "CartPole-v1": 10000, 
                                        "LunarLander-v3": 1000,  
                                       }
    
    
    # gammas = [0.7,0.8,0.9]
    # epsilons = [0.1,0.2,0.3]
    # jeux = {"CartPole-v1": {"input_dim": 4, "output_dim": 2},
    #         "LunarLander-v3": {"input_dim": 8, "output_dim": 4}
    #         }
    
    
    # algos = [("dqn", deep_Q_Learning),
    #          ("dqn_replay", deep_Q_Learning_experience_replay),
    #          ("dqn_replay_target", deep_Q_Learning_experience_replay_target_network)
    #          ]
    
    
    
    # On creer les dossiers de log si il faut
    LOG_DIR = "LOG_RESULTAT"
    for algo in algos:
        utilitaire_log.ensure_dir(LOG_DIR,algo[0])
        
    

    for algo_name, algo_fct in algos:
        for gamma in gammas:
            for epsilon in epsilons:
                for jeu in jeux.keys():

                    mean_reward = np.zeros(nbr_episode_max_par_entrainement[jeu], dtype=np.float64)
                    mean_reward_square = np.zeros(nbr_episode_max_par_entrainement[jeu], dtype=np.float64)
                        
                    for i in range(nombre_entrainement):
                        print(algo_name,gamma,epsilon,jeu,i)
                            
                           
                        kwargs = {"nbr_episode_max": nbr_episode_max_par_entrainement[jeu],
                                 "gamma": gamma,
                                 "epsilon": epsilon,
                                 "lr": 0.001,
                                 "N_batch": 32,
                                 "nom_jeu": jeu,
                                 "input_dim": jeux[jeu]["input_dim"],
                                 "output_dim": jeux[jeu]["output_dim"]}
                        if algo_name not in ("dqn", "dqn_replay"):
                           kwargs["C"] = 50
                           
                        rewards = algo_fct(**kwargs)

                              
                           
                        rewards = np.array(rewards)
                        # moyenne en ligne
                        mean_reward = mean_reward + (rewards - mean_reward) / (i + 1)
                        mean_reward_square = mean_reward_square + (rewards**2 - mean_reward_square) / (i + 1)
                          
                          
                    
                    
                    run_name = utilitaire_log.build_run_name(algo_name,epsilon, None, gamma,jeu) # algo_name, epsilon, lr, gamma, env_name, seed=None
                    std_reward = np.sqrt(np.maximum(mean_reward_square - mean_reward**2, 0.0))
    
                    utilitaire_log.save_rewards_csv(os.path.join(LOG_DIR, algo_name ,run_name + "_train_rewards.csv"), mean_reward,std_reward)
                                 




# deep_Q_Learning(nbr_episode_max = 500,
#                  gamma = 0.99,
#                  epsilon = 0.1,
#                  lr = 0.001,
#                  N_batch = 32,
#                  nom_jeu = "CartPole-v1",
#                  input_dim = 4, 
#                  output_dim=2
#                  )


# deep_Q_Learning_experience_replay(nbr_episode_max = 10000,
#                 gamma = 0.99,
#                 epsilon = 0.1,
#                 lr = 0.001,
#                 N_batch = 32,
#                 nom_jeu = "LunarLander-v3",
#                 input_dim = 8, 
#                 output_dim=4,
#                 render_every = 10)
    
# deep_Q_Learning_experience_replay_target_network(nbr_episode_max = 10000,
#                 gamma = 0.99,
#                 epsilon = 0.1,
#                 lr = 0.001,
#                 N_batch = 32,
#                 C = 50,
#                 nom_jeu = "LunarLander-v3",
#                 input_dim = 8, 
#                 output_dim=4,
#                 render_every = 5)


# deep_Q_Learning_experience_replay_target_network(nbr_episode_max = 500,
#                 gamma = 0.99,
#                 epsilon = 0.1,
#                 lr = 0.001,
#                 N_batch = 32,
#                 C = 50,
#                 nom_jeu = "CartPole-v1",
#                 input_dim = 4, 
#                 output_dim=2)


evaluation_algorithme_dqn([0.99],[0.1],{"CartPole-v1": {"input_dim": 4, "output_dim": 2}},[("dqn", deep_Q_Learning)])


# evaluation_algorithme_dqn([1],[0.1],{"LunarLander-v3": {"input_dim": 8, "output_dim": 4}},[("dqn", deep_Q_Learning),
#                                                                                                       ("dqn_replay", deep_Q_Learning_experience_replay),
#                                                                                                       ("dqn_replay_target", deep_Q_Learning_experience_replay_target_network)])



