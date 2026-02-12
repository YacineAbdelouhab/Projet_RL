# -*- coding: utf-8 -*-
"""
Created on Mon Nov 17 22:17:15 2025


Neural Network for the DeepQLearning Algorithm

@author : Abdelouhab Yacine
"""

import torch.nn as nn


class SimpleQNetwork(nn.Module):
    
    def __init__(self,input_dim,output_dim,hidden = 128):
        super().__init__()


        
        self.model = nn.Sequential(
                        nn.Linear(input_dim,hidden),
                        nn.ReLU(),
                        nn.Linear(hidden,hidden),
                        nn.ReLU(),
                        nn.Linear(hidden,output_dim)
                     )
    
    
    def forward(self,x):
        # Va permettre de faire automatiquement l'appel à model(x)
        # y = model(x) fera appel à model.forward(x)
        return self.model(x)
    
