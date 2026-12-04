"""Compact observation histories and optimizer experts for CIFAR search."""
import math
import torch
from torch import nn

WINDOW = 8
# Expert weights (5 original, Adam, momentum), log multiplier, move length,
# two losses, gain, gradient norm, two alignments, loss/gradient observed flags,
# current-state flag, remaining horizon.
TOKEN_SIZE = 19


def transition_token(action, move, before, after, old_grad, new_grad, loss_real, grad_real):
    length = move.norm().item()
    norm = old_grad.norm().item()
    next_norm = new_grad.norm().item()
    agreement = -move.dot(old_grad).item()/max(length*norm, 1e-30)
    turn = old_grad.dot(new_grad).item()/max(norm*next_norm, 1e-30)
    extra = action[6:8].tolist() if len(action)>=9 else [0.,0.]
    return move.new_tensor([*action[:5].tolist(), *extra, action[5].item(),
                            math.log1p(length), math.asinh(before), math.asinh(after),
                            math.asinh(before-after), math.log1p(next_norm), agreement, turn,
                            float(loss_real), float(grad_real), 0., 0., *action[8:-1].tolist()])


def sequence(state, horizon, history_input="rich"):
    tokens = state.gradient.new_zeros(WINDOW+1,TOKEN_SIZE+max(0,len(state.actions)-9))
    if state.history:
        tokens[WINDOW-len(state.history):WINDOW] = torch.stack(state.history)
    if history_input == 'old':
        # Preserve the original state input, including raw loss and the EMA
        # of simulated provenance. Expanded expert banks also expose the two
        # new expert identity weights. Zero padding keeps encoder sizes equal.
        n = len(state.actions)
        tokens[-1,:n] = state.actions
        tokens[-1,n:n+3] = tokens.new_tensor([state.loss, math.log1p(state.gradient.norm().item()), horizon])
    else:
        tokens[-1,10] = math.asinh(state.loss)
        tokens[-1,12] = math.log1p(state.gradient.norm().item())
        tokens[-1,15:19] = tokens.new_tensor([*state.observed,1.,horizon])
    return tokens[None]


class HistoryEncoder(nn.Module):
    def __init__(self, kind, token_size=TOKEN_SIZE):
        super().__init__()
        self.kind = kind
        if kind == 'mlp':
            self.net = nn.Sequential(nn.Flatten(1),nn.Linear((WINDOW+1)*token_size,24),nn.Tanh())
        elif kind == 'gru':
            self.net = nn.GRU(token_size,24,batch_first=True)
        else:
            self.input = nn.Linear(token_size,24)
            self.position = nn.Parameter(torch.zeros(WINDOW+1,24))
            nn.init.normal_(self.position,std=.02)
            self.net = nn.TransformerEncoderLayer(24, 2, 48, dropout=0., batch_first=True)

    def forward(self, tokens):
        if self.kind == 'mlp':
            return self.net(tokens)
        if self.kind == 'gru':
            return self.net(tokens)[0][:,-1]
        padding = (tokens==0).all(-1)
        return self.net(self.input(tokens)+self.position,src_key_padding_mask=padding)[:,-1]


def moments(previous, gradient):
    if previous is None:
        return 1,.1*gradient,.001*gradient.square()
    t,m,v = previous
    return t+1,.9*m+.1*gradient,.999*v+.001*gradient.square()


def native_move(stats, adam, lr):
    t,m,v = stats
    direction = m/(1-.9**t)
    if adam:
        return -lr*direction/((v/(1-.999**t)).sqrt()+1e-8)
    return -.1*direction
