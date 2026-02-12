# -*- coding: utf-8 -*-
"""
Created on Sun Nov 30 22:39:22 2025

@author: Abdel
"""

import torch
import torch.nn as nn


class A2CNetwork(nn.Module):
    
    
    def __init__(self,input_dim,output_actor_dim,hidden = 128):
        super().__init__()
        
        
        # Tronc commun : une meme représentation de l'etat ...
        self.backbone = nn.Sequential(
            nn.Linear(input_dim,hidden),
            nn.ReLU(),
            nn.Linear(hidden,hidden),
            nn.ReLU(),
        )
        
        # Tête acteur : produit les logits des actions
        self.actor_head = nn.Sequential(
            nn.Linear(hidden,hidden),
            nn.ReLU(),
            nn.Linear(hidden,output_actor_dim)
            )
        
        
        # Tête critique : donne la valeur v_pi(s)
        self.value_head = nn.Sequential(
            nn.Linear(hidden,hidden),
            nn.ReLU(),
            nn.Linear(hidden,1)
            )
        
        
        
    def forward(self,x):
        
        common_features = self.backbone(x) # (B,hidden)
        
        logits_action = self.actor_head(common_features) # (B,n_actions)
        value = self.value_head(common_features) # (B,1)
        value = value.squeeze(1) # (B,)
        
        
        return logits_action, value
        
        
