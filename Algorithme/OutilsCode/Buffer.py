# -*- coding: utf-8 -*-
"""
Created on Mon Nov 17 21:53:00 2025

@author: Abdelouhab Yacine
"""

import random
from collections import deque

CAPACITY_MAX = 1000000
LIMITE_CRITIQUE = 900000


class Buffer():
    
    """
        Buffer pour le DeepQLearning
        
        Stocke les transitions sous forme de tuples :
            (state, action, reward, next_state, done)
            
        Utilisé pour :
            - échantillonner des mini-batchs aléatoires
            - stabiliser l'entraînement
            - décorréler les données successives
    """
    
    
    def __init__(self,capacity_max = CAPACITY_MAX):
        
        """
            Initialise le buffer avec une capacité maximale.
            Les données les plus anciennes sont automatiquement suprimées.
        """
        self.buffer = deque(maxlen = capacity_max)
        
        
        
    def __len__(self): 
        """
        Retourne le nombre d'éléments stockés.
        Permet d'utiliser len(buffer).
        """
        return len(self.buffer)
    

    
    def push(self,s,a,r,s_next,done):
        """
        Ajoute une transition au buffer.
        
        Paramètres :
            s      : état courant
            a      : action effectuée
            r      : récompense obtenue
            s_next : état suivant
            done   : booléen indiquant la fin d'épisode
        """
        self.buffer.append((s,a,r,s_next,done))

    

    def pop(self):
        """
        Retire et retourne l'élément le plus ancien du buffer.
        """
        return self.buffer.popleft()
    
    
    
    def pop_all(self):
        """
        Retire tous les éléments et vide complètement le buffer.
        Utile si tu veux réinitialiser entièrement la mémoire.
        """
        batch = list(self.buffer)
        self.buffer.clear()
        return batch
    
    
    
    def mini_batch_aleatoire(self,batch_size,limite = LIMITE_CRITIQUE):
        """
        Retourne un échantillon aléatoire de transitions.
        
        Paramètre :
            batch_size : nombre d'éléments à tirer
            
            limite     : taille maximale acceptée du buffer
                     (si dépassée alors suppression des plus anciens)
        
        Retour :
            Liste de transitions de taille batch_size
        """
        if len(self.buffer) > limite:
            nb_a_supprimer = (len(self.buffer) - LIMITE_CRITIQUE) // 2
            for _ in range(nb_a_supprimer):
                self.buffer.popleft() # supprime les plus anciens en premier
                
        return random.sample(self.buffer,batch_size)
    
    

