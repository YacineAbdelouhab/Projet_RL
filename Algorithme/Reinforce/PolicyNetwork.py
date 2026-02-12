# -*- coding: utf-8 -*-
"""
Created on Sun Nov 30 13:08:07 2025

Neural Network for the REINFORCE Algortihm

@author : Abdelouhab Yacine
"""


import torch
import torch.nn as nn

class SimplePolicyNetwork(nn.Module):
    
    def __init__(self,input_dim,output_dim,hidden = 128):
        super().__init__()
        
        self.model = nn.Sequential(nn.Linear(input_dim,hidden),
                                   nn.ReLU(),
                                   nn.Linear(hidden,hidden),
                                   nn.ReLU(),
                                   nn.Linear(hidden,output_dim)
                                  )
        
    def forward(self,x):
        return self.model(x)

