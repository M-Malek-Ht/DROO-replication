"""
agent.py - the DROO learner: a copy of the authors' MemoryDNN
(DROO/memoryPyTorch.py), extended to several APs.

Kept exactly as in the authors' PyTorch code, so the baseline behaves the
same: network [inputs, 120, 80, outputs] with ReLU and a sigmoid output,
replay memory filled from index 1, training every `interval` frames on a
random batch, BCE loss, Adam re-created at every training step with
betas = (0.09, 0.999) and weight decay 1e-4, the order-preserving
quantization (knm) and KNN quantization (knn).

New for several APs (M > 1):
  - input:  all M x N channel gains (scaled), output: N x M scores in (0, 1),
            score[i, m] = "device i should offload to AP m"
  - target: one-hot, 1 at (i, m) if device i offloaded to AP m
  - decode: each device's offloading score is the sum of its AP scores
            (capped at 1), and its AP is the AP with the highest score. Order-preserving quantization (the authors'
            knm) on these scores decides who offloads. Extra candidates,
            all built from the first candidate: (1) every offloading device
            sent to its strongest-channel AP; (2) (ap_flips) the device
            whose AP choice is least certain moved to each of its other
            APs, then the next least certain device, and so on. The lists
            are interleaved: OP1, extra1, OP2, extra2, OP3, ...
With M = 1 the decode is exactly the authors' knm.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class MemoryDNN:
    def __init__(self, n_in, n_out, hidden=(120, 80), learning_rate=0.01,
                 training_interval=10, batch_size=128, memory_size=1024):
        self.n_in, self.n_out = n_in, n_out
        self.training_interval = training_interval
        self.lr = learning_rate
        self.batch_size = batch_size
        self.memory_size = memory_size
        self.enumerate_actions = []
        self.memory_counter = 1
        self.cost_his = []
        self.memory = np.zeros((memory_size, n_in + n_out))
        self.model = nn.Sequential(
            nn.Linear(n_in, hidden[0]), nn.ReLU(),
            nn.Linear(hidden[0], hidden[1]), nn.ReLU(),
            nn.Linear(hidden[1], n_out), nn.Sigmoid())

    # --- replay memory and training (authors' code) ---------------------------
    def remember(self, h, m):
        idx = self.memory_counter % self.memory_size
        self.memory[idx, :] = np.hstack((h, m))
        self.memory_counter += 1

    def encode(self, h, m):
        self.remember(h, m)
        if self.memory_counter % self.training_interval == 0:
            self.learn()

    def learn(self):
        if self.memory_counter > self.memory_size:
            sample_index = np.random.choice(self.memory_size, size=self.batch_size)
        else:
            sample_index = np.random.choice(self.memory_counter, size=self.batch_size)
        batch = self.memory[sample_index, :]
        h_train = torch.Tensor(batch[:, :self.n_in])
        m_train = torch.Tensor(batch[:, self.n_in:])
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr,
                               betas=(0.09, 0.999), weight_decay=0.0001)
        criterion = nn.BCELoss()
        self.model.train()
        optimizer.zero_grad()
        loss = criterion(self.model(h_train), m_train)
        loss.backward()
        optimizer.step()
        self.cost_his.append(loss.item())

    def predict(self, h):
        self.model.eval()
        with torch.no_grad():
            return self.model(torch.Tensor(h[np.newaxis, :]))[0].numpy()

    # --- quantization (authors' code) -----------------------------------------
    @staticmethod
    def knm(m, k=1):
        m_list = [1 * (m > 0.5)]
        if k > 1:
            m_abs = abs(m - 0.5)
            idx_list = np.argsort(m_abs)[:k - 1]
            for i in range(k - 1):
                if m[idx_list[i]] > 0.5:
                    m_list.append(1 * (m - m[idx_list[i]] > 0))
                else:
                    m_list.append(1 * (m - m[idx_list[i]] >= 0))
        return m_list

    def knn(self, m, k=1):
        if len(self.enumerate_actions) == 0:
            import itertools
            self.enumerate_actions = np.array(
                list(map(list, itertools.product([0, 1], repeat=len(m)))))
        sqd = ((self.enumerate_actions - m) ** 2).sum(1)
        idx = np.argsort(sqd)
        return list(self.enumerate_actions[idx[:k]])


class Agent:
    """DROO decisions for N devices and M APs (actions in {0, 1..M})."""

    def __init__(self, N, M, dp, input_scale):
        self.N, self.M = N, M
        self.dp = dp
        self.input_scale = input_scale
        hidden = tuple(max(1, int(round(x * dp.hidden_scale))) for x in dp.hidden)
        self.dnn = MemoryDNN(n_in=M * N, n_out=M * N, hidden=hidden,
                             learning_rate=dp.lr, training_interval=dp.interval,
                             batch_size=dp.batch, memory_size=dp.memory)

    def features(self, h):
        return (h * self.input_scale).ravel()        # (M*N,), AP-major

    def candidates(self, h, K):
        """Up to K candidate actions (int arrays of length N, values 0..M)."""
        x = self.dnn.predict(self.features(h))
        if self.M == 1:
            if self.dp.decoder == "KNN":
                return [np.asarray(c) for c in self.dnn.knn(x, K)]
            return self.dnn.knm(x, K)
        score = x.reshape(self.M, self.N)                # (M, N)
        best = score.argmax(axis=0)                      # each device's best AP
        # offloading score = chance of offloading to ANY AP (scores of the
        # APs add up; with several APs each single score can stay below 0.5
        # even when offloading somewhere is clearly best)
        o = np.minimum(score.sum(axis=0), 1.0)
        op = [c * (best + 1) for c in self.dnn.knm(o, min(K, self.N))]
        base = op[0]
        extra = []
        # the first candidate with every offloading device sent to the AP
        # with its strongest channel (a simple physical prior)
        strongest = h.argmax(axis=0) + 1
        alt = np.where(base > 0, strongest, 0)
        if not np.array_equal(alt, base):
            extra.append(alt)
        if self.dp.ap_flips:
            # least certain AP choices first: move that device to each of its
            # other APs, in order of the network's score
            order = np.argsort(-score, axis=0)           # (M, N) best..worst
            top = np.sort(score, axis=0)
            margin = top[-1] - top[-2]
            for i in np.argsort(margin):
                if base[i] == 0:
                    continue
                for r in range(1, self.M):
                    c = base.copy()
                    c[i] = order[r, i] + 1
                    extra.append(c)
        out = [op[0]]
        i, j = 1, 0
        while len(out) < K and (i < len(op) or j < len(extra)):
            if j < len(extra):
                out.append(extra[j])
                j += 1
            if len(out) < K and i < len(op):
                out.append(op[i])
                i += 1
        return out

    def target(self, x):
        y = np.zeros((self.M, self.N))
        for m in range(1, self.M + 1):
            y[m - 1] = (x == m)
        return y.ravel()

    def learn_from(self, h, x):
        self.dnn.encode(self.features(h), self.target(x))
