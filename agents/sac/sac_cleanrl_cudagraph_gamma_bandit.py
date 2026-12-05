# This file is adapted from CleanRL (https://github.com/vwxyzjn/cleanrl)
# Copyright (c) 2019 CleanRL developers
# Licensed under the MIT License (see LICENSE file)

import os

import csv
import math
import sys
import json
import time
import random
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
import gymnasium as gym
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

# Import custom modules.
# Replay buffer: MPO's buffer_acme.ReplayBuffer (loaded from its file, not modified, agents/mpo not put on sys.path),
# so replay_buffer.npz has the same format and Sim1/Sim2 source tags as the MPO runs. Sampled with n_step=1.
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "buffer_acme", os.path.abspath(os.path.join(os.path.dirname(__file__), '../mpo/buffer_acme.py')))
buffer_acme = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(buffer_acme)
ReplayBuffer = buffer_acme.ReplayBuffer
# RNG + MuJoCo env snapshot helpers MPO's --resume_in_place uses (same file, not modified).
_spec = importlib.util.spec_from_file_location(
    "resume_state", os.path.abspath(os.path.join(os.path.dirname(__file__), '../mpo/resume_state.py')))
resume_state = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(resume_state)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../sim')))
from ant_mujoco import AntEnv
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../embodied_ant_env')))
from embodied_ant_env import make_ant_env, ForwardTask, BackAndForthTask
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))
from reward import RewardTracker

class SoftQNetwork(nn.Module):
    """gamma_embed > 0 (--gamma_embed): Q([s; e_gamma], a), e_gamma = W gamma, W one Linear(1 -> gamma_embed) without
    bias, learned by backprop (Xu et al. 2018 sec. 1.4; as GammaEmbedCritic in mpo_acme_withkl_cudagraph_bkup_meta_gamma_bandit.py).
    forward then needs gamma: a 0-d tensor, the same for every row (here the per-step gamma^dt in use)."""
    def __init__(self, env, use_layer_norm=False, gamma_embed=0):
        super().__init__()
        self.use_layer_norm = use_layer_norm
        self.gamma_embed = gamma_embed
        if gamma_embed > 0:
            self.embed = nn.Linear(1, gamma_embed, bias=False)   # W_eta
        self.fc1 = nn.Linear(
            np.array(env.single_observation_space.shape).prod() + gamma_embed + np.prod(env.single_action_space.shape),
            256,
        )
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 1)

        if use_layer_norm:
            self.ln1 = nn.LayerNorm(256)
            self.ln2 = nn.LayerNorm(256)

    def forward(self, x, a, gamma=None):
        if self.gamma_embed > 0:
            e = self.embed(gamma.reshape(1, 1).to(x.dtype)).expand(x.shape[0], -1)   # the same e_gamma for every row
            x = torch.cat([x, e], 1)
        x = torch.cat([x, a], 1)
        x = self.fc1(x)
        if self.use_layer_norm:
            x = self.ln1(x)
        x = F.relu(x)
        x = self.fc2(x)
        if self.use_layer_norm:
            x = self.ln2(x)
        x = F.relu(x)
        x = self.fc3(x)
        return x

LOG_STD_MAX = 2
LOG_STD_MIN = -5

class Actor(nn.Module):
    def __init__(self, env, use_layer_norm=False):
        super().__init__()
        self.use_layer_norm = use_layer_norm
        self.fc1 = nn.Linear(np.array(env.single_observation_space.shape).prod(), 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc_mean = nn.Linear(256, np.prod(env.single_action_space.shape))
        self.fc_logstd = nn.Linear(256, np.prod(env.single_action_space.shape))

        if use_layer_norm:
            self.ln1 = nn.LayerNorm(256)
            self.ln2 = nn.LayerNorm(256)

        # Action rescaling.
        self.register_buffer(
            "action_scale",
            torch.tensor(
                (env.single_action_space.high - env.single_action_space.low) / 2.0,
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "action_bias",
            torch.tensor(
                (env.single_action_space.high + env.single_action_space.low) / 2.0,
                dtype=torch.float32,
            ),
        )

    def forward(self, x):
        x = self.fc1(x)
        if self.use_layer_norm:
            x = self.ln1(x)
        x = F.relu(x)
        x = self.fc2(x)
        if self.use_layer_norm:
            x = self.ln2(x)
        x = F.relu(x)
        mean = self.fc_mean(x)
        log_std = self.fc_logstd(x)
        log_std = torch.tanh(log_std)
        log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (log_std + 1)
        return mean, log_std

    def get_action(self, x):
        mean, log_std = self(x)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample() # for reparameterization trick (mean + std * N(0,1)).
        y_t = torch.tanh(x_t)
        action = y_t * self.action_scale + self.action_bias
        log_prob = normal.log_prob(x_t)
        # Enforcing Action Bound.
        log_prob -= torch.log(self.action_scale * (1 - y_t.pow(2)) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        mean = torch.tanh(mean) * self.action_scale + self.action_bias
        return action, log_prob, mean

    def get_action_eps(self, x, eps):
        """get_action with the N(0, 1) draw passed in (x_t = mean + std * eps, what rsample does), and Normal.log_prob
        written out: torch.distributions validates its arguments with a CPU sync, which a CUDA graph cannot capture."""
        mean, log_std = self(x)
        std = log_std.exp()
        x_t = mean + std * eps
        y_t = torch.tanh(x_t)
        action = y_t * self.action_scale + self.action_bias
        # Normal(mean, std).log_prob(x_t), same formula as torch.distributions.Normal
        log_prob = -((x_t - mean) ** 2) / (2 * std ** 2) - std.log() - math.log(math.sqrt(2 * math.pi))
        # Enforcing Action Bound.
        log_prob = log_prob - torch.log(self.action_scale * (1 - y_t.pow(2)) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        mean = torch.tanh(mean) * self.action_scale + self.action_bias
        return action, log_prob, mean


def make_ant_envs(args, task, disk_folder, run_name, runs_directory='runs'):
    """Create the vectorized environment outside the SAC class."""
    def make_env(seed, idx, capture_video, run_name):
        def _init():
            joint_config = {
                'hip_zero': 0,
                'knee_zero': -np.radians(50),
                'hip_range': np.radians(30),
                'knee_range': np.radians(20),
            }
            if args.hw_config is None:
                env = AntEnv(
                    control_dt=args.dt,
                    render_mode=args.render_mode,
                    terminate_on_upside_down=args.terminate_on_upside_down,
                    task=task,
                    joint_config=joint_config,
                    model_path=os.path.join(os.path.dirname(__file__), args.model_path),
                )
            else:
                with open(args.hw_config, 'r') as f:
                    cfg = json.load(f)
                env = make_ant_env(cfg, render_mode=args.render_mode,
                                   dt=args.dt,
                                   joint_config=joint_config,
                                   task=task,
                                   )
                # env.metadata['render_fps'] = 1/args.dt

            if capture_video and idx == 0:
                print('RecordVideo')
                env = gym.wrappers.RecordVideo(env, os.path.join(disk_folder, runs_directory, run_name, "videos", run_name),
                                               step_trigger=lambda x: x % args.save_every_n_steps == 0, video_length=args.save_every_n_steps)
            env.action_space.seed(seed)
            # Reward scaling.
            env = gym.wrappers.TransformReward(env, lambda reward: reward * args.reward_scale)
            return env
        return _init

    envs = gym.vector.SyncVectorEnv(
        [make_env(args.seed + i, i, args.capture_video, run_name) for i in range(args.num_envs)],
    )
    assert isinstance(envs.single_action_space, gym.spaces.Box), "[!] Only continuous action space is supported."
    print(f"[√] Created environment with {envs.num_envs} environments.")
    return envs


class GammaBandit:
    """--gamma_bandit (copied verbatim from mpo_acme_withkl_cudagraph_bkup_meta_gamma_bandit.py): epsilon-greedy over discrete gamma arms, arm values updated incrementally with step size
    max(alpha, 1/n): alpha = 0 -> sample average (Sutton & Barto eq. 2.3, Q <- Q + (R - Q) / n); alpha > 0 -> sample
    average for the first 1/alpha pulls, then constant alpha (eq. 2.5, recency-weighted, for nonstationary rewards).
    1/n on the first pull sets Q = R, so q_init's bias is gone after an arm's first pull (cf. Exercise 2.7). One pull = hold_steps env steps at that arm's gamma; its reward
    R = mean env reward over the pull, skipping the first burnin_steps. Q starts at q_init: optimistic (above any
    reachable R) makes greedy try every arm once (Sutton 2.6); with 1/n steps Q = R after an arm's first pull."""
    def __init__(self, gammas, epsilon, alpha, hold_steps, burnin_steps, q_init, seed):
        assert 0 <= burnin_steps < hold_steps and 0.0 <= alpha <= 1.0
        self.gammas, self.epsilon, self.alpha = list(gammas), epsilon, alpha
        self.hold, self.burnin = hold_steps, burnin_steps
        self.rng = np.random.default_rng(seed)
        self.Q = np.full(len(self.gammas), float(q_init))   # arm values
        self.n = np.zeros(len(self.gammas))                  # pulls per arm
        self.arm = self.select()
        self.t, self.acc = 0, 0.0                            # steps into the current pull, reward sum after burn-in

    def select(self):
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(self.gammas)))
        return int(self.rng.choice(np.flatnonzero(self.Q == self.Q.max())))   # ties broken at random

    def step(self, r, baseline=None):
        """One env step with reward r. At the end of a pull: update Q, pick the next arm, return (arm, R).
        baseline (--bandit_cond_baseline, as MPO): Q learns the advantage R - baseline instead of R; nan = no baseline
        yet (advantage 0)."""
        self.t += 1
        if self.t > self.burnin:
            self.acc += r
        if self.t < self.hold:
            return None
        a, R = self.arm, self.acc / (self.hold - self.burnin)
        x = R if baseline is None else (0.0 if math.isnan(baseline) else R - baseline)
        self.n[a] += 1
        self.Q[a] += max(self.alpha, 1.0 / self.n[a]) * (x - self.Q[a])
        self.arm, self.t, self.acc = self.select(), 0, 0.0
        return a, R

    def state_dict(self):
        return {"Q": self.Q.copy(), "n": self.n.copy(), "arm": self.arm, "t": self.t, "acc": self.acc,
                "rng": self.rng.bit_generator.state}

    def load_state_dict(self, s):
        self.Q, self.n = s["Q"].copy(), s["n"].copy()
        self.arm, self.t, self.acc = s["arm"], s["t"], s["acc"]
        self.rng.bit_generator.state = s["rng"]


class GradientGammaBandit:
    """--bandit_type gradient (copied from mpo_acme_withkl_cudagraph_bkup_meta_gamma_bandit.py, without its MPO-only
    logit): gradient bandit over the same discrete gamma arms (Sutton & Barto 2.8). Preferences H
    (start 0 = uniform), pi = softmax(H) (eq. 2.11), arm sampled from pi (no epsilon, no optimistic init). After a pull
    with reward R: H(a) += lr * (R - Rbar) * (1[a = A] - pi(a)) for every arm (eq. 2.12), then the baseline
    Rbar += max(baseline_alpha, 1/n) * (R - Rbar) (n = pulls so far; Rbar excludes the current R, Rbar_1 = R_1).
    Pull / burn-in exactly as GammaBandit."""
    def __init__(self, gammas, lr, baseline_alpha, hold_steps, burnin_steps, seed):
        assert 0 <= burnin_steps < hold_steps and lr > 0 and 0.0 <= baseline_alpha <= 1.0
        self.gammas, self.lr, self.baseline_alpha = list(gammas), lr, baseline_alpha
        self.hold, self.burnin = hold_steps, burnin_steps
        self.rng = np.random.default_rng(seed)
        self.H = np.zeros(len(self.gammas))   # preferences
        self.Rbar, self.num_pulls = 0.0, 0    # reward baseline, finished pulls so far (all arms)
        self.arm = self.select()
        self.t, self.acc = 0, 0.0             # steps into the current pull, reward sum after burn-in

    def probs(self):
        e = np.exp(self.H - self.H.max())
        return e / e.sum()

    def select(self):
        return int(self.rng.choice(len(self.gammas), p=self.probs()))

    def step(self, r, baseline=None):
        """One env step with reward r. At the end of a pull: update H and Rbar, pick the next arm, return (arm, R).
        baseline (--bandit_cond_baseline, as MPO): H uses R - baseline instead of R - Rbar (Rbar still updated, logged
        only); nan = no baseline yet (advantage 0)."""
        self.t += 1
        if self.t > self.burnin:
            self.acc += r
        if self.t < self.hold:
            return None
        a, R = self.arm, self.acc / (self.hold - self.burnin)
        self.num_pulls += 1
        if self.num_pulls == 1:
            self.Rbar = R
        onehot = np.zeros(len(self.gammas))
        onehot[a] = 1.0
        adv = R - self.Rbar if baseline is None else (0.0 if math.isnan(baseline) else R - baseline)
        self.H += self.lr * adv * (onehot - self.probs())
        self.Rbar += max(self.baseline_alpha, 1.0 / self.num_pulls) * (R - self.Rbar)
        self.arm, self.t, self.acc = self.select(), 0, 0.0
        return a, R

    def state_dict(self):
        return {"H": self.H.copy(), "Rbar": self.Rbar, "n": self.num_pulls, "arm": self.arm, "t": self.t, "acc": self.acc,
                "rng": self.rng.bit_generator.state}

    def load_state_dict(self, s):
        self.H, self.Rbar, self.num_pulls = s["H"].copy(), s["Rbar"], s["n"]
        self.arm, self.t, self.acc = s["arm"], s["t"], s["acc"]
        self.rng.bit_generator.state = s["rng"]


class SAC:
    def __init__(self,
                 envs: gym.vector.SyncVectorEnv,
                 device: torch.device,
                 seed: int,
                 q_lr: float,
                 alpha_lr: float,
                 policy_lr: float,
                 autotune: bool,
                 alpha: float,
                 buffer_size: int,
                 batch_size: int,
                 learning_starts: int,
                 policy_frequency: int,
                 target_network_frequency: int,
                 tau: float,
                 gamma: float,
                 use_layer_norm: bool,
                 dt: float,
                 torch_deterministic: bool = True,
                 record_infos_sac = True,
                 source_name: str = "unknown",
                 log_dir: str | None = None,
                 log_every_n_steps: int = 4000,
                 save_every_n_steps: int = 4000,
                 cuda_graph: bool = True,
                 graph_warmup: int = 3,
                 bandit_gammas=None,
                 bandit_epsilon: float = 0.1,
                 bandit_alpha: float = 0.0,
                 bandit_hold_steps: int = 5000,
                 bandit_burnin_steps: int = 2000,
                 bandit_q_init: float = 5.0,
                 bandit_type: str = "egreedy",
                 bandit_lr: float = 50.0,
                 bandit_baseline_alpha: float = 0.1,
                 gamma_embed: int = 0,
                 n_step: int = 1,
                 n_step_entropy: bool = False,
                 td_lambda=None,
                 td_lambda_entropy: bool = False,
                 td_lambda_arms=None,
                 n_step_arms=None,
                 n_step_bandit_lr: float = 50.0,
                 cond_baseline: bool = False,
                 ):
        # CUDA graphs (as mpo_acme_withkl_cudagraph_bkup.py): each learner update (critic, then on policy_frequency
        # steps the actor + alpha updates, then the target update) and the acting forward pass are captured once and
        # replayed, so each costs one launch instead of hundreds of small kernels + CPU syncs. Random draws are made
        # outside the graph and passed in. Off on CPU or with --no-cuda_graph (same code, run eagerly).
        self.use_cuda_graph = cuda_graph and torch.device(device).type == "cuda"
        self.graph_warmup = graph_warmup
        self._graphs = {}        # key -> (graph, static inputs, static outputs)
        self._warmup_left = {}   # key -> eager warmup iterations left before capture

        # Environment.
        self.envs = envs

        self.device = device
        print(f"[√] Using device: {self.device}")

        # Set seeds for reproducibility.
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = torch_deterministic
        torch.backends.cudnn.benchmark = not torch_deterministic

        # Networks.
        self.actor = Actor(self.envs, use_layer_norm=use_layer_norm).to(self.device)
        # --gamma_embed: every critic gets the per-step gamma^dt in use (self._gamma_dt), so it needs --gamma_bandit
        assert gamma_embed == 0 or bandit_gammas is not None, "--gamma_embed needs --gamma_bandit"
        self.gamma_embed = gamma_embed
        qkw = dict(use_layer_norm=use_layer_norm, gamma_embed=gamma_embed)
        self.qf1 = SoftQNetwork(self.envs, **qkw).to(self.device)
        self.qf2 = SoftQNetwork(self.envs, **qkw).to(self.device)
        self.qf1_target = SoftQNetwork(self.envs, **qkw).to(self.device)
        self.qf2_target = SoftQNetwork(self.envs, **qkw).to(self.device)
        self.qf1_target.load_state_dict(self.qf1.state_dict())
        self.qf2_target.load_state_dict(self.qf2.state_dict())
        cap = self.use_cuda_graph   # capturable Adam: its step counter stays on the GPU (needed inside a graph)
        self.q_optimizer = optim.Adam(list(self.qf1.parameters()) + list(self.qf2.parameters()), lr=q_lr,
                                      capturable=cap)
        self.actor_optimizer = optim.Adam(list(self.actor.parameters()), lr=policy_lr, capturable=cap)
        self.act_dim = int(np.prod(self.envs.single_action_space.shape))

        self.learning_starts = learning_starts
        self.autotune = autotune
        self.batch_size = batch_size
        self.gamma = gamma
        self.policy_frequency = policy_frequency
        self.n_step = n_step
        self.n_step_entropy = n_step_entropy
        # --td_lambda: Peng's Q(lambda) target over --n_step steps (Kozuno et al. 2021, their SAC version: no entropy
        # at the intermediate states, -alpha log pi only at the final bootstrap). lambda is a 0-d GPU tensor read by the
        # graph (a later lambda bandit only needs _lambda.fill_, no recapture). None = off (plain n-step target).
        self.td_lambda = td_lambda
        self.td_lambda_entropy = td_lambda_entropy   # also -alpha log pi at the intermediate states (full soft target)
        if td_lambda is not None:
            self._lambda = torch.tensor(float(td_lambda), device=self.device)
        self.target_network_frequency = target_network_frequency
        self.tau = tau
        self.dt = dt

        self.record_infos_sac = record_infos_sac

        # Alpha (entropy coefficient).
        if self.autotune:
            self.target_entropy = -torch.prod(torch.Tensor(self.envs.single_action_space.shape).to(self.device)).item()
            self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
            self.a_optimizer = optim.Adam([self.log_alpha], lr=alpha_lr, capturable=cap)
            self.alpha = self.log_alpha.exp().item()
        else:
            self.alpha = alpha
            self.log_alpha = None
            self.a_optimizer = None
        self._alpha_const = torch.tensor(float(self.alpha), device=self.device)   # used only without --autotune

        self.envs.single_observation_space.dtype = np.float32

        # Replay buffer (MPO's): transitions tagged with the XML they came from (e.g. ant_sim_1 / ant_sim_2).
        self.rb = ReplayBuffer(
                buffer_size,
                self.envs.single_observation_space,
                self.envs.single_action_space,
                device=device,
                n_envs=self.envs.num_envs,
            )
        self.rb.set_source(source_name)

        self.global_step = 0
        self.learner_step = 0
        self.obs = None
        # The env loop calls envs.reset() after a boundary but keeps acting from the terminal obs, so the transition
        # right after a boundary crosses an episode reset: stored with valid=False (never sampled), as in MPO.
        self.pending_autoreset = np.zeros(self.envs.num_envs, dtype=bool)

        # MPO-style logs (opened by open_logs, after any buffer load).
        self.log_dir = log_dir
        self.log_every_n_steps = log_every_n_steps
        self.save_every_n_steps = save_every_n_steps
        self.csv_file_batch_sources = None
        self.batch_source_rows = []
        self.csv_file_td_terms = None
        self.td_terms_rows = []
        self._overwritten = None

        # --gamma_bandit: the per-second gamma of the critic target picked by an epsilon-greedy bandit (GammaBandit).
        # The target uses gamma^dt from the GPU tensor _gamma_dt, written in place between updates (the CUDA graph
        # reads the tensor; a Python float would be baked into the captured graph). Off: unchanged (self.gamma ** self.dt).
        self.bandit = None
        if bandit_gammas is not None:
            assert all(0.0 < g < 1.0 for g in bandit_gammas)
            if bandit_type == "gradient":
                self.bandit = GradientGammaBandit(bandit_gammas, bandit_lr, bandit_baseline_alpha, bandit_hold_steps,
                                                  bandit_burnin_steps, seed)
            else:
                self.bandit = GammaBandit(bandit_gammas, bandit_epsilon, bandit_alpha, bandit_hold_steps,
                                          bandit_burnin_steps, bandit_q_init, seed)
            self._gamma_dt = torch.tensor(0.0, device=self.device)
            self._bandit_apply()
        # --n_step_bandit: a second GRADIENT bandit (GradientGammaBandit, generic over its arm values) picks the n of the
        # uncorrected n-step TD target, same pull window as the gamma bandit (as MPO's --actor_lr_bandit, seed + 1).
        # n is read by sample_nstep in Python each update (outside the CUDA graph), so switching it needs no graph change.
        self.bandit_baseline_alpha = bandit_baseline_alpha
        self.n_bandit = None
        if n_step_arms is not None:
            assert self.bandit is not None and all(int(v) == v and v >= 1 for v in n_step_arms)
            self.n_bandit = GradientGammaBandit([int(v) for v in n_step_arms], n_step_bandit_lr, bandit_baseline_alpha,
                                                bandit_hold_steps, bandit_burnin_steps, seed + 1)
            self.n_step = self.n_bandit.gammas[self.n_bandit.arm]
        # --td_lambda_bandit: the second gradient bandit picks lambda of the --td_lambda target instead of n (same lr,
        # Rbar step, window, seed + 1 as the n bandit; it takes the n bandit's place below: self.n_bandit, cb_* tables).
        # lambda goes into the GPU tensor _lambda read by the graph, so switching it needs no recapture.
        self.bandit2_kind = "n"
        if td_lambda_arms is not None:
            assert self.bandit is not None and self.n_bandit is None and td_lambda is not None
            assert all(0.0 <= v <= 1.0 for v in td_lambda_arms)
            self.bandit2_kind = "lam"
            self.n_bandit = GradientGammaBandit([float(v) for v in td_lambda_arms], n_step_bandit_lr,
                                                bandit_baseline_alpha, bandit_hold_steps, bandit_burnin_steps, seed + 1)
            self._lambda.fill_(self.n_bandit.gammas[self.n_bandit.arm])
        # --bandit_cond_baseline (as MPO): one joint pull = one gamma arm + one n arm, one reward R. Each bandit learns
        # from R minus a baseline conditioned on the OTHER bandit's arm: A_gamma = R - Rbar_gamma(n in use),
        # A_n = R - Rbar_n(gamma in use); then Rbar <- Rbar + max(beta, 1/count) (R - Rbar) for the two entries used
        # (beta = --bandit_baseline_alpha). An entry not seen yet gives advantage 0.
        self.cond_baseline = cond_baseline
        if cond_baseline:
            assert self.n_bandit is not None, "--bandit_cond_baseline needs --n_step_bandit or --td_lambda_bandit"
            self.cb_g, self.cb_g_n = np.zeros(len(self.n_bandit.gammas)), np.zeros(len(self.n_bandit.gammas))
            self.cb_n, self.cb_n_n = np.zeros(len(self.bandit.gammas)), np.zeros(len(self.bandit.gammas))
        
    def get_action(self, obs, evaluate=False):
        if self.obs is None:
            self.obs = obs
            return np.array([self.envs.single_action_space.sample() for _ in range(self.envs.num_envs)])

        # If we are in evaluation mode or we have reached the learning starts, get the action from the actor.
        if evaluate == True or self.global_step > self.learning_starts:
            obs_t = torch.as_tensor(self.obs, dtype=torch.float32, device=self.device)
            eps = torch.randn(obs_t.shape[0], self.act_dim, device=self.device)
            actions = self._graphed(("act",), self._act, [obs_t, eps])
            return actions.cpu().numpy()

        # Otherwise, pick a random action.
        actions = np.array([self.envs.single_action_space.sample() for _ in range(self.envs.num_envs)])

        return actions
 
    def _bandit_apply(self):
        """Current arm's per-second gamma -> per-step gamma^dt, written in place (the CUDA graph reads this tensor)."""
        self.gamma = self.bandit.gammas[self.bandit.arm]
        self._gamma_dt.fill_(self.gamma ** self.dt)

    def _bandit_step(self, r):
        base_g = base_n = None   # --bandit_cond_baseline: baselines of this joint pull (arms switch only at its end)
        if self.cond_baseline:
            gi, ni = self.bandit.arm, self.n_bandit.arm
            base_g = self.cb_g[ni] if self.cb_g_n[ni] > 0 else math.nan
            base_n = self.cb_n[gi] if self.cb_n_n[gi] > 0 else math.nan
        done = self.bandit.step(r, base_g)
        if done is not None:
            arm, R = done
            self._bandit_apply()
            path = os.path.join(self.log_dir, "bandit.csv")
            new = not os.path.exists(path)
            b = self.bandit
            with open(path, "a") as f:
                if isinstance(b, GradientGammaBandit):   # Rbar after the update; pi_k = for the next pull (as MPO)
                    if new:
                        f.write("step,arm,gamma,reward,Rbar," + ",".join(f"pi_{k}" for k in range(len(b.gammas)))
                                + ",next_gamma\n")
                    f.write(f"{self.global_step},{arm},{b.gammas[arm]},{R},{b.Rbar},"
                            + ",".join(f"{p}" for p in b.probs()) + f",{b.gammas[b.arm]}\n")
                else:
                    if new:
                        f.write("step,arm,gamma,reward,Q,next_gamma\n")
                    f.write(f"{self.global_step},{arm},{b.gammas[arm]},{R},{b.Q[arm]},{b.gammas[b.arm]}\n")
        done_n = None
        if self.n_bandit is not None:   # --n_step_bandit: same reward, same window
            b = self.n_bandit
            done_n = b.step(r, base_n)
            if done_n is not None:   # end of a pull: next n (or lambda), one row to n_step_bandit.csv / td_lambda_bandit.csv
                arm, R = done_n
                v = self.bandit2_kind
                if v == "lam":
                    self._lambda.fill_(b.gammas[b.arm])
                else:
                    self.n_step = b.gammas[b.arm]
                path = os.path.join(self.log_dir, "td_lambda_bandit.csv" if v == "lam" else "n_step_bandit.csv")
                new = not os.path.exists(path)
                with open(path, "a") as f:
                    if new:
                        f.write(f"step,arm,{v},reward,Rbar," + ",".join(f"pi_{k}" for k in range(len(b.gammas)))
                                + f",next_{v}\n")
                    f.write(f"{self.global_step},{arm},{b.gammas[arm]},{R},{b.Rbar},"
                            + ",".join(f"{p}" for p in b.probs()) + f",{b.gammas[b.arm]}\n")
        if self.cond_baseline and done is not None:   # end of a joint pull -> update the two baselines used
            assert done_n is not None, "gamma and second-bandit pulls out of step"
            R, beta = done[1], self.bandit_baseline_alpha
            ag = 0.0 if math.isnan(base_g) else R - base_g
            an = 0.0 if math.isnan(base_n) else R - base_n
            for tab, cnt, k in ((self.cb_g, self.cb_g_n, ni), (self.cb_n, self.cb_n_n, gi)):
                cnt[k] += 1
                tab[k] += max(beta, 1.0 / cnt[k]) * (R - tab[k])
            path = os.path.join(self.log_dir, "joint_bandit.csv")
            new = not os.path.exists(path)
            with open(path, "a") as f:
                if new:
                    v = self.bandit2_kind
                    f.write(f"step,gamma,{v},reward,base_gamma,base_{v},adv_gamma,adv_{v}\n")
                f.write(f"{self.global_step},{self.bandit.gammas[gi]},{self.n_bandit.gammas[ni]},{R},"
                        f"{base_g},{base_n},{ag},{an}\n")

    def agent_step(self, next_obs, actions, rewards, terminations, truncations, infos):

        terminations = np.asarray(terminations, dtype=bool)
        truncations = np.asarray(truncations, dtype=bool)
        self.rb.add(
            obs=torch.as_tensor(self.obs, dtype=torch.float32, device=self.device),
            next_obs=torch.as_tensor(next_obs, dtype=torch.float32, device=self.device),
            action=torch.as_tensor(actions, dtype=torch.float32, device=self.device),
            reward=torch.as_tensor(rewards, dtype=torch.float32, device=self.device),
            terminated=torch.as_tensor(terminations, device=self.device),
            truncated=torch.as_tensor(truncations, device=self.device),
            valid=torch.as_tensor(~self.pending_autoreset, device=self.device),
        )
        if self.bandit is not None and not self.pending_autoreset.any():   # reset-only rows carry no real reward
            self._bandit_step(float(np.mean(infos['original_reward'])))
        self.pending_autoreset = terminations | truncations
 
        self.global_step += 1
        self.obs = next_obs

        stats = None   # this update's logged scalars, kept on the GPU (see INFO_STAT_KEYS / materialize_info_sac)

        # Learning.
        if self.global_step > self.learning_starts and self.rb.size() >= self.batch_size:
            # 1-step sample: rewards = r_t, discounts = 1 - terminated_t (truncations still bootstrap), as before.
            # --n_step: per-STEP gamma (self.gamma is per second); the buffer sums gamma^k r_{t+k} and returns
            # gamma^(h-1) * env discounts, _update applies the last gamma^dt (unchanged). n_step 1: as before.
            batch = self.rb.sample_nstep(self.batch_size, n_step=self.n_step, gamma=self.gamma ** self.dt)
            with_actor = self.global_step % self.policy_frequency == 0
            with_target = self.global_step % self.target_network_frequency == 0
            # N(0, 1) draws for: a' ~ pi(.|s') in the target, then per actor iteration pi(.|s) for the actor loss and
            # a fresh one for the alpha loss (the three rsample calls of sac_cleanrl.py)
            n_noise = 1 + 2 * self.policy_frequency if with_actor else 1
            noise = torch.randn(n_noise, self.batch_size, self.act_dim, device=self.device)
            inputs = [batch.observations, batch.actions, batch.next_observations, batch.rewards, batch.discounts, noise]
            if self.td_lambda is not None:
                inputs += self._td_lambda_inputs(batch.slots)
            elif self.n_step_entropy and self.n_step > 1:
                inputs += self._mid_entropy_inputs(batch.slots)
            stats, td = self._graphed(
                ("update", with_actor, with_target),
                lambda *x: self._update(*x, with_actor=with_actor, with_target=with_target), inputs)
            stats = stats.clone()   # the graph's outputs are overwritten by its next replay

            # MPO-style logs: batch_sources.csv every update, td_terms.csv (all batch_size rows) every log_every_n_steps.
            self.learner_step += 1
            if self.csv_file_batch_sources is not None:
                self.batch_source_rows.append((self.learner_step, self.global_step,
                                               torch.bincount(batch.sources.long(), minlength=len(self.rb.source_names))))
            if self.csv_file_td_terms is not None and self.global_step % self.log_every_n_steps == 0:
                self._collect_td_terms(batch, *td)   # values from before this update's optimizer steps, as before

        info_sac = None
        if self.record_infos_sac == True:
            # the GPU scalars become the qf1_loss ... alpha_loss columns in materialize_info_sac, once per save
            info_sac = {
                'global_step': self.global_step,
                '_stats': stats,
                'alpha': self.alpha,   # only used for rows without an update (stats is None)
                'rewards': rewards.flatten().tolist(),
                'original_rewards': infos['original_reward'].flatten().tolist(),
            }
        return info_sac

    # ---------------- CUDA graph helpers ----------------
    def _graphed(self, key, fn, inputs):
        """fn(*inputs), run as a CUDA graph: graph_warmup eager calls on a side stream, then one capture (records
        only), then replays with the inputs copied into the captured static tensors. Each key is captured once."""
        if not self.use_cuda_graph:
            return fn(*inputs)
        if key not in self._graphs:
            left = self._warmup_left.get(key, self.graph_warmup)
            if left > 0:
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    out = fn(*inputs)
                torch.cuda.current_stream().wait_stream(side)
                self._warmup_left[key] = left - 1
                return out
            static_in = [x.clone() for x in inputs]
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_out = fn(*static_in)
            self._graphs[key] = (graph, static_in, static_out)
            print(f"[√] Captured CUDA graph {key}")
        graph, static_in, static_out = self._graphs[key]
        for s, x in zip(static_in, inputs):
            s.copy_(x)
        graph.replay()
        return static_out

    def _alpha_t(self):
        return self.log_alpha.exp().detach() if self.autotune else self._alpha_const

    def _act(self, obs, eps):
        with torch.no_grad():
            actions, _, _ = self.actor.get_action_eps(obs, eps)
        return actions

    def _td_lambda_inputs(self, slots):
        """--td_lambda: the gamma- and lambda-free pieces of the n-step rows sampled by sample_nstep(n) (as MPO's meta
        path): step_r [B, n] = r_{t+k} up to the row's horizon h (0 after an episode end; reward of a terminal row kept),
        h [B], env_prod e [B] (0 if the window ends in a termination), the intermediate states s_{t+k}, k = 1 .. n-1
        [B*(n-1), obs] with inside [B, n-1] = 1 if k < h, and N(0, 1) draws for a_k ~ pi(.|s_{t+k})."""
        rb, n = self.rb, self.n_step
        idx = (slots.unsqueeze(1) + torch.arange(n, device=self.device)) % rb.buffer_size        # rows t .. t+n-1
        r_k, term_k = rb.rewards[idx, 0], rb.terminations[idx, 0]
        ended = term_k | rb.truncations[idx, 0]
        valid = torch.cumprod(torch.cat([torch.ones_like(r_k[:, :1]), (~ended[:, :-1]).to(r_k.dtype)], 1), 1)
        step_r = valid * r_k
        horizon = valid.sum(1)
        env_prod = 1.0 - (valid * term_k.to(r_k.dtype)).sum(1)          # 0 iff a counted row terminated
        mid_obs = rb.next_observations[idx[:, :-1], 0].reshape(-1, rb.next_observations.shape[-1])   # s_{t+1..t+n-1}
        inside = valid[:, 1:]                                             # s_{t+k} counts iff k < h
        mid_noise = torch.randn(mid_obs.shape[0], self.act_dim, device=self.device)
        return [step_r, horizon, env_prod, mid_obs, inside, mid_noise]

    @staticmethod
    def lambda_target(step_r, horizon, env_prod, inside, mid_v, boot, g, lam, dt, mid_ent=None):
        """Peng's Q(lambda) target, truncated at h (no intermediate entropy):
          y = dt sum_{k<h} (g lam)^k r_{t+k} + (1 - lam) sum_{k=1}^{h-1} g^k lam^(k-1) Vbar(s_{t+k}) + g^h lam^(h-1) e boot
        Vbar(s) = min Qbar(s, a), a ~ pi; boot = min Qbar - alpha log pi at s_{t+h} (as the 1-step target).
        Same as the recursion G_k = dt r_k + g [(1 - lam) Vbar(s_{k+1}) + lam G_{k+1}], G_{h-1} = dt r_{h-1} + g e boot.
        mid_ent [B, n-1] (--td_lambda_entropy) = -alpha log pi(a_k|s_{t+k}): the full soft target, the recursion with
        + g (-alpha log pi(a_{k+1}|s_{k+1})) at FULL weight, i.e. sum_{k=1}^{h-1} g^k lam^(k-1) mid_ent_k added
        (lam = 1: the n-step target with the intermediate entropies, --n_step_entropy)."""
        n = step_r.shape[1]
        k = torch.arange(n, device=step_r.device, dtype=step_r.dtype)
        r_sum = dt * (step_r * (g * lam) ** k).sum(1)
        km = k[1:]
        mid = (1.0 - lam) * (inside * g ** km * lam ** (km - 1.0) * mid_v).sum(1)
        if mid_ent is not None:
            mid = mid + (inside * g ** km * lam ** (km - 1.0) * mid_ent).sum(1)
        return r_sum + mid + g ** horizon * lam ** (horizon - 1.0) * env_prod * boot

    def _mid_entropy_inputs(self, slots):
        """--n_step_entropy: the intermediate states s_{t+k}, k = 1 .. n-1, of the sampled n-step rows and their weights
        w_k = gamma^k (per step) if s_{t+k} lies inside the row's horizon h (no episode end in rows t .. t+k-1), else 0.
        Built outside the CUDA graph (fixed shapes for a fixed n); _update adds -alpha sum_k w_k log pi(a_k|s_{t+k}),
        a_k ~ pi(.|s_{t+k}) a fresh draw from the current policy (same as the final bootstrap's entropy term)."""
        rb, n = self.rb, self.n_step
        k = torch.arange(1, n, device=self.device)                                        # 1 .. n-1
        rows = (slots.unsqueeze(1) + k - 1) % rb.buffer_size                              # row t+k-1: its s' = s_{t+k}
        mid_obs = rb.next_observations[rows, 0].reshape(-1, rb.next_observations.shape[-1])
        ended = rb.terminations[rows, 0] | rb.truncations[rows, 0]                       # episode ended in row t+k-1
        inside = torch.cumprod((~ended).float(), dim=1)                                   # no end in rows t .. t+k-1
        mid_w = inside * (self.gamma ** self.dt) ** k.float()
        mid_noise = torch.randn(mid_obs.shape[0], self.act_dim, device=self.device)
        return [mid_obs, mid_w, mid_noise]

    def _update(self, obs, actions, next_obs, rewards, discounts, noise, *mid, with_actor, with_target):
        """One learner update, the same as sac_cleanrl.py's agent_step: critic step, then (with_actor) policy_frequency
        actor + alpha steps, then (with_target) the Polyak target update. No CPU syncs (graph-capturable): grads are
        zeroed in place (set_to_none=False) so they stay the same tensors across replays, and alpha is read from
        log_alpha on the GPU instead of a Python float."""
        alpha = self._alpha_t()
        g = (self._gamma_dt,) if self.gamma_embed else ()   # --gamma_embed: per-step gamma^dt in use, read by the graph
        with torch.no_grad():
            next_state_actions, next_state_log_pi, _ = self.actor.get_action_eps(next_obs, noise[0])
            qf1_next_target = self.qf1_target(next_obs, next_state_actions, *g)
            qf2_next_target = self.qf2_target(next_obs, next_state_actions, *g)
            min_q_next = torch.min(qf1_next_target, qf2_next_target).view(-1)
            alpha_log_pi_next = (alpha * next_state_log_pi).view(-1)
            # bootstrap = min(Q1', Q2')(s', a') - alpha * log pi(a'|s'),  a' ~ pi(.|s')
            min_qf_next_target = min_q_next - alpha_log_pi_next
            # target = r_t + pcont_t * bootstrap
            # See K. De Asis, R. Sutton, "An Idiosyncrasy of Time-discretization in Reinforcement Learning"
            r_t = rewards.flatten() * self.dt
            pcont_t = discounts.flatten() * (self._gamma_dt if self.bandit is not None else self.gamma ** self.dt)
            next_q_value = r_t + pcont_t * min_qf_next_target
            if self.td_lambda is not None:   # --td_lambda: Peng's Q(lambda), replaces the n-step target above
                step_r, horizon, env_prod, mid_obs, inside, mid_noise = mid
                g_step = self._gamma_dt if self.bandit is not None else torch.tensor(self.gamma ** self.dt, device=obs.device)
                mid_a, mid_log_pi, _ = self.actor.get_action_eps(mid_obs, mid_noise)
                mid_ent = -(alpha * mid_log_pi).view(inside.shape) if self.td_lambda_entropy else None
                mid_v = torch.min(self.qf1_target(mid_obs, mid_a, *g), self.qf2_target(mid_obs, mid_a, *g)).view(inside.shape)
                next_q_value = self.lambda_target(step_r, horizon, env_prod, inside, mid_v, min_qf_next_target,
                                                  g_step, self._lambda, self.dt, mid_ent)
                r_t = self.dt * step_r[:, 0]                                    # td_terms.csv: first reward
                pcont_t = g_step ** horizon * self._lambda ** (horizon - 1.0) * env_prod   # final bootstrap weight
            elif mid:   # --n_step_entropy: - alpha sum_{k=1}^{n-1} gamma^k log pi(a_k|s_{t+k}), a_k ~ pi (uncorrected)
                mid_obs, mid_w, mid_noise = mid
                _, mid_log_pi, _ = self.actor.get_action_eps(mid_obs, mid_noise)
                next_q_value = next_q_value - alpha * (mid_w * mid_log_pi.view(mid_w.shape)).sum(1)
        qf1_a_values = self.qf1(obs, actions, *g).view(-1)
        qf2_a_values = self.qf2(obs, actions, *g).view(-1)
        qf1_loss = F.mse_loss(qf1_a_values, next_q_value)
        qf2_loss = F.mse_loss(qf2_a_values, next_q_value)
        qf_loss = qf1_loss + qf2_loss

        # Optimize the Action-Value networks.
        self.q_optimizer.zero_grad(set_to_none=False)
        qf_loss.backward()
        self.q_optimizer.step()

        nan = torch.full((), float("nan"), device=obs.device)
        actor_loss, alpha_loss = nan, nan
        if with_actor:
            for k in range(self.policy_frequency):   # Compensate for the delay by doing policy_frequency updates.
                alpha = self._alpha_t()
                pi, log_pi, _ = self.actor.get_action_eps(obs, noise[1 + 2 * k])
                qf1_pi = self.qf1(obs, pi, *g)
                qf2_pi = self.qf2(obs, pi, *g)
                min_qf_pi = torch.min(qf1_pi, qf2_pi)
                actor_loss = ((alpha * log_pi) - min_qf_pi).mean()

                # Optimize the Actor network.
                self.actor_optimizer.zero_grad(set_to_none=False)
                actor_loss.backward()
                self.actor_optimizer.step()

                if self.autotune:
                    with torch.no_grad():
                        _, log_pi, _ = self.actor.get_action_eps(obs, noise[2 + 2 * k])
                    alpha_loss = (-self.log_alpha.exp() * (log_pi + self.target_entropy)).mean()

                    self.a_optimizer.zero_grad(set_to_none=False)
                    alpha_loss.backward()
                    self.a_optimizer.step()

        # Update the target networks.
        if with_target:
            with torch.no_grad():
                for param, target_param in zip(self.qf1.parameters(), self.qf1_target.parameters()):
                    target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
                for param, target_param in zip(self.qf2.parameters(), self.qf2_target.parameters()):
                    target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        # INFO_STAT_KEYS order; alpha = after this update's alpha steps (sac_cleanrl.py's self.alpha)
        stats = torch.stack([qf1_loss.detach(), qf2_loss.detach(), qf1_a_values.detach().mean(),
                             qf2_a_values.detach().mean(), actor_loss.detach(), self._alpha_t().detach().reshape(()),
                             alpha_loss.detach()])
        td = (r_t, pcont_t, min_qf_next_target, qf1_a_values.detach(), qf2_a_values.detach(), next_q_value,
              min_q_next, alpha_log_pi_next)
        return stats, td

    def agent_step_eval(self, next_obs):
        self.global_step += 1
        self.obs = next_obs

    def set_global_step(self, global_step: int):
        self.global_step = global_step

    def get_replay_buffer(self):
        return self.rb

    def load_replay_buffer(self, replay_buffer_path):
        """replay_buffer.npz (MPO format, with its Sim1/Sim2 source tags)."""
        self.rb.load(replay_buffer_path, self.device)
        print(f"[√] Loaded replay buffer {replay_buffer_path} (size {self.rb.size()}, sources {self.rb.source_names})")

    # ---------------- MPO-style logs (same files / columns as mpo_acme_withkl_cudagraph_bkup.py) ----------------
    def open_logs(self, append=False):
        """batch_sources.csv + td_terms.csv in log_dir. Call after any buffer load (the source columns come from it).
        append (--resume_in_place): continue the run's existing files, keeping their columns."""
        # batch_sources.csv: one row per learner update, how many of its batch_size sampled transitions came from
        # each source XML. Columns: the sources in the buffer now + the current one.
        rows = self.rb.buffer_size if self.rb.full else self.rb.pos
        stored = set(self.rb.source[:rows][self.rb.valid[:rows]].unique().tolist())
        self.batch_source_idx = [i for i in range(len(self.rb.source_names))
                                 if i == self.rb.current_source or i in stored]
        bs_path = os.path.join(self.log_dir, "batch_sources.csv")
        if append and os.path.exists(bs_path):   # keep the file's columns (a source may have left the buffer since)
            with open(bs_path, newline="") as f:
                self.batch_source_idx = [self.rb.source_names.index(n) for n in next(csv.reader(f))[2:]]
            self.csv_file_batch_sources = open(bs_path, "a", newline="")
            self.writer_batch_sources = csv.writer(self.csv_file_batch_sources)
        else:
            self.csv_file_batch_sources = open(bs_path, "w", newline="")
            self.writer_batch_sources = csv.writer(self.csv_file_batch_sources)
            self.writer_batch_sources.writerow(["learner_step", "global_step"]
                                               + [self.rb.source_names[i] for i in self.batch_source_idx])
        # td_terms.csv: every transition of the update on each log_every_n_steps step. Two critics -> _0 / _1.
        # target = r_t + pcont_t * bootstrap ; td_error = target - online_q ; critic_loss = mean(td_error^2) per critic
        # r_t = reward * dt ; pcont_t = (1 - terminated) * gamma^dt ; bootstrap = min_q_next - alpha_log_pi_next
        # slot / age: buffer slot of the sampled transition and writes since it was added (0 = newest), so it was
        # collected at env step `step - age` (true return from replay_buffer.npz + overwritten_buffer.npz).
        td_path = os.path.join(self.log_dir, "td_terms.csv")
        resume_td = append and os.path.exists(td_path)
        self.csv_file_td_terms = open(td_path, "a" if resume_td else "w", newline="")
        self.writer_td_terms = csv.writer(self.csv_file_td_terms)
        if not resume_td:
            self.writer_td_terms.writerow(["step", "learner_step", "idx", "source", "r_t", "pcont_t", "bootstrap",
                                           "online_q_0", "online_q_1", "target", "td_error_0", "td_error_1",
                                           "slot", "age", "min_q_next", "alpha_log_pi_next"])

    def _collect_td_terms(self, batch, r_t, pcont_t, bootstrap, q1, q2, target, min_q_next, alpha_log_pi_next):
        """One batch of TD terms -> CPU rows for td_terms.csv (slot / age taken now, while the slot still holds it)."""
        cols = torch.stack([r_t, pcont_t, bootstrap, q1, q2, target, target - q1, target - q2,
                            min_q_next, alpha_log_pi_next]).float().cpu().T.tolist()
        src = batch.sources.reshape(-1).long().cpu().tolist()
        slot = batch.slots.reshape(-1).long().cpu().tolist()
        for i, (r, pc, boot, qa, qb, tgt, ea, eb, mq, alp) in enumerate(cols):
            self.td_terms_rows.append([self.global_step, self.learner_step, i, self.rb.source_names[src[i]], r, pc,
                                       boot, qa, qb, tgt, ea, eb, slot[i],
                                       (self.rb.pos - 1 - slot[i]) % self.rb.buffer_size, mq, alp])

    def flush_logs(self):
        if self.csv_file_batch_sources is not None and self.batch_source_rows:
            counts = torch.stack([c for _, _, c in self.batch_source_rows]).cpu()[:, self.batch_source_idx].tolist()
            self.writer_batch_sources.writerows(
                [[ls, gs, *c] for (ls, gs, _), c in zip(self.batch_source_rows, counts)])
            self.csv_file_batch_sources.flush()
            self.batch_source_rows = []
        if self.csv_file_td_terms is not None and self.td_terms_rows:
            self.writer_td_terms.writerows(self.td_terms_rows)
            self.csv_file_td_terms.flush()
            self.td_terms_rows = []

    def close_logs(self):
        self.flush_logs()
        for f in (self.csv_file_batch_sources, self.csv_file_td_terms):
            if f is not None:
                f.close()

    def save_buffer(self):
        """replay_buffer.npz + overwritten_buffer.npz in log_dir (call every save_every_n_steps env steps)."""
        self.rb.save(os.path.join(self.log_dir, "replay_buffer.npz"))
        self.save_overwritten()

    def save_overwritten(self):
        """Append the slots the next save_every_n_steps writes will overwrite to overwritten_buffer.npz, so every
        transition of the run survives somewhere (this file + replay_buffer.npz). step = env step it was collected at.
        Same as MPO's save_overwritten."""
        path = os.path.join(self.log_dir, "overwritten_buffer.npz")
        if self._overwritten is None:   # first call; a resumed run continues its file (as MPO)
            self._overwritten = [dict(np.load(path))] if os.path.exists(path) else []
        rb = self.rb
        idx = (rb.pos + np.arange(self.save_every_n_steps)) % rb.buffer_size
        idx = idx[rb.full | (idx < rb.pos)]   # only slots that hold a transition now
        if len(idx) == 0:
            return
        chunk = {k: getattr(rb, k)[idx].cpu().numpy() for k in
                 ("observations", "next_observations", "actions", "rewards", "terminations", "truncations",
                  "valid", "source")}
        chunk["step"] = self.global_step - (rb.pos - 1 - idx) % rb.buffer_size
        self._overwritten.append(chunk)
        np.savez(path, source_names=np.array(rb.source_names),
                 **{k: np.concatenate([c[k] for c in self._overwritten]) for k in chunk})

    def get_state(self):
        """Returns the full state of the agent including all network weights and optimizers."""
        if self.autotune:   # self.alpha is not updated per step here (no CPU sync); read it once per save
            self.alpha = self.log_alpha.exp().item()
        state = {
            "actor": self.actor.state_dict(),
            "qf1": self.qf1.state_dict(),
            "qf2": self.qf2.state_dict(),
            "qf1_target": self.qf1_target.state_dict(),
            "qf2_target": self.qf2_target.state_dict(),
            "q_optimizer": self.q_optimizer.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "global_step": self.global_step,
            # For --resume_in_place (as MPO's checkpoint): random generators, simulator / task state and the
            # in-flight episode, so a resume continues exactly where this step left off. Warm starts ignore these.
            "rng": resume_state.get_rng_state(),
            "envs": resume_state.snapshot_envs(self.envs),
            "obs": self.obs,
            "pending_autoreset": self.pending_autoreset.copy(),
            "learner_step": self.learner_step,
        }
        if self.bandit is not None:
            state["bandit"] = self.bandit.state_dict()
        if self.n_bandit is not None:
            state["n_step_bandit"] = self.n_bandit.state_dict()
        if self.cond_baseline:
            state["cond_baseline"] = {k: getattr(self, k).copy() for k in ("cb_g", "cb_g_n", "cb_n", "cb_n_n")}
        if self.autotune:
            state["log_alpha"] = self.log_alpha.cpu().detach()
            state["alpha"] = self.alpha
            state["a_optimizer"] = self.a_optimizer.state_dict()
        return state

    def load_state(self, state_dict):
        """Loads the full state of the agent from a state dictionary."""
        self.actor.load_state_dict(state_dict["actor"])
        self.qf1.load_state_dict(state_dict["qf1"])
        self.qf2.load_state_dict(state_dict["qf2"])
        self.qf1_target.load_state_dict(state_dict["qf1_target"])
        self.qf2_target.load_state_dict(state_dict["qf2_target"])
        self.q_optimizer.load_state_dict(state_dict["q_optimizer"])
        self.actor_optimizer.load_state_dict(state_dict["actor_optimizer"])
        self.global_step = state_dict.get("global_step", 0)
        if self.bandit is not None:
            if "bandit" in state_dict:   # e.g. Sim2 loading Sim1's weights.pth: Sim1's bandit continues
                self.bandit.load_state_dict(state_dict["bandit"])
            self._bandit_apply()
        if self.n_bandit is not None:   # absent (e.g. a checkpoint without --n_step_bandit): stays fresh
            if "n_step_bandit" in state_dict:
                self.n_bandit.load_state_dict(state_dict["n_step_bandit"])
            if self.bandit2_kind == "lam":
                self._lambda.fill_(self.n_bandit.gammas[self.n_bandit.arm])
            else:
                self.n_step = self.n_bandit.gammas[self.n_bandit.arm]
        if self.cond_baseline and "cond_baseline" in state_dict:
            for k, v in state_dict["cond_baseline"].items():
                setattr(self, k, v.copy())
        if self.autotune and "log_alpha" in state_dict:
            log_alpha_tensor = state_dict["log_alpha"].to(self.device)
            if not log_alpha_tensor.requires_grad:
                log_alpha_tensor.requires_grad_(True)
            self.log_alpha.data = log_alpha_tensor
            if "alpha" in state_dict:
                self.alpha = state_dict["alpha"]
            else:
                self.alpha = self.log_alpha.exp().item()
            if "a_optimizer" in state_dict and self.a_optimizer is not None:
                self.a_optimizer.load_state_dict(state_dict["a_optimizer"])
        # A checkpoint from sac_cleanrl.py (e.g. its Sim1 run) stores capturable=False and a CPU step counter: switch
        # them to capturable (the same Adam math, step counter on the GPU) so the CUDA graphs can capture step().
        for opt in (self.q_optimizer, self.actor_optimizer, self.a_optimizer):
            if opt is None:
                continue
            for group in opt.param_groups:
                group["capturable"] = self.use_cuda_graph
            if self.use_cuda_graph:
                for st in opt.state.values():
                    if "step" in st:
                        st["step"] = torch.as_tensor(st["step"], dtype=torch.float32, device=self.device)


    def restore_run_state(self, state):
        """--resume_in_place, after envs.reset(): the get_state run state on top of load_state's nets / optimizers."""
        if "rng" not in state:
            raise RuntimeError("weights.pth has no run state (saved before --resume_in_place existed)")
        if state["envs"] is None or not resume_state.restore_envs(self.envs, state["envs"]):
            raise RuntimeError("could not restore the env state from weights.pth")
        self.obs = state["obs"]
        self.pending_autoreset = state["pending_autoreset"].copy()
        self.learner_step = state["learner_step"]
        resume_state.set_rng_state(state["rng"])


# RewardTracker fields that carry across steps (its unwritten buffer is written by log() right after each save).
REWARD_TRACKER_FIELDS = ("step", "queue", "_queue_sum", "episode_returns", "_mean_return", "_average_reward_per_second")


# info_sac_logs.csv columns from each update's GPU stats (same columns / order as sac_cleanrl.py)
INFO_STAT_KEYS = ("qf1_loss", "qf2_loss", "qf1_values_mean", "qf2_values_mean", "actor_loss", "alpha", "alpha_loss")


def materialize_info_sac(rows):
    """info_sac dicts from agent_step -> sac_cleanrl.py's info_sac_logs rows. All GPU stats copied to the CPU in one
    transfer (once per save, instead of ~7 syncs per step); NaN (no actor / alpha step that update) -> None, as before."""
    with_stats = [r["_stats"] for r in rows if r["_stats"] is not None]
    values = iter(torch.stack(with_stats).cpu().tolist()) if with_stats else iter(())
    out = []
    for r in rows:
        row = {"global_step": r["global_step"]}
        if r["_stats"] is None:
            row.update({k: None for k in INFO_STAT_KEYS})
            row["alpha"] = r["alpha"]
        else:
            row.update({k: (None if math.isnan(v) else v) for k, v in zip(INFO_STAT_KEYS, next(values))})
        row["rewards"] = r["rewards"]
        row["original_rewards"] = r["original_rewards"]
        out.append(row)
    return out


# For logging.
def arr_to_str(x):
    if isinstance(x, np.ndarray):
        return "[" + " ".join(map(str, x.tolist())) + "]"
    return x

def parse_args():
    parser = argparse.ArgumentParser()

    # General.
    parser.add_argument("--exp_name", type=str, default="sac_ant",
                        help="the name of this experiment")
    parser.add_argument("--runs_directory", type=str, default="runs",
                        help="the directory to save the runs in")
    parser.add_argument("--seed", type=int, default=1,
                        help="seed of the experiment")
    parser.add_argument("--no-torch_deterministic", action="store_false",
                        dest="torch_deterministic",
                        help="disable torch deterministic mode")
    parser.add_argument("--cuda", action="store_true", default=False,
                        help="if toggled, cuda will be enabled by default")
    parser.add_argument("--cuda_graph", action=argparse.BooleanOptionalAction, default=True,
                        help="capture the learner update and the acting forward pass as CUDA graphs (CUDA only); "
                             "--no-cuda_graph runs the same code eagerly")
    parser.add_argument("--capture_video", action="store_true",
                        help="capture video of agent performances")
    parser.add_argument("--eval", action="store_true", default=False,
                        help="evaluate the agent")
    parser.add_argument("--save_every_n_steps", type=int, default=4000,
                        help="save every n steps")
    parser.add_argument("--keep_checkpoints", action=argparse.BooleanOptionalAction, default=True,
                        help="also keep every save as checkpoint_<global_step>.pth (as MPO), not only the "
                             "overwritten weights.pth; needed for true-return rollouts at each checkpoint")

    # Algorithm.
    parser.add_argument("--env_id", type=str, default="EAnt",
                        help="environment ID")
    parser.add_argument("--total_timesteps", type=int, default=60_000,
                        help="total training timesteps")
    parser.add_argument("--num_envs", type=int, default=1,
                        help="number of parallel envs")
    parser.add_argument("--buffer_size", type=int, default=int(1e6),
                        help="replay buffer size")
    parser.add_argument("--tau", type=float, default=0.005,
                        help="target smoothing coefficient")
    parser.add_argument("--batch_size", type=int, default=256,
                        help="batch size")
    parser.add_argument("--learning_starts", type=int, default=2000,
                        help="timestep to start learning")
    parser.add_argument("--policy_lr", type=float, default=3e-4,
                        help="policy learning rate")
    parser.add_argument("--q_lr", type=float, default=None,
                        help="Q-network learning rate (default 1e-3); when given with --weights_path it replaces the "
                             "checkpoint's critic lr, else the checkpoint's lr is kept")
    parser.add_argument("--alpha_lr", type=float, default=1e-3,
                        help="alpha learning rate")
    parser.add_argument("--td_lambda", type=float, default=None,
                        help="Peng's Q(lambda) target truncated at --n_step steps (Kozuno et al. 2021, SAC version: "
                             "entropy only at the final bootstrap): dt sum (g lam)^k r + (1-lam) sum_{k>=1} g^k "
                             "lam^(k-1) min Qbar(s_{t+k}, a~pi) + g^h lam^(h-1) (min Qbar - alpha log pi)(s_{t+h}). "
                             "Default None = off")
    parser.add_argument("--td_lambda_bandit", action="store_true",
                        help="gradient bandit over lambda of the --td_lambda target (--td_lambda_arms), same window, lr "
                             "(--n_step_bandit_lr) and Rbar step as the n bandit; log <run>/td_lambda_bandit.csv")
    parser.add_argument("--td_lambda_arms", type=str, default="0.5,0.6,0.7,0.8,0.9")
    parser.add_argument("--td_lambda_entropy", action="store_true",
                        help="--td_lambda: also -alpha log pi(a_k|s_{t+k}) at the intermediate states, weight g^k "
                             "lam^(k-1) (full soft lambda-return; default off = Kozuno's SAC version)")
    parser.add_argument("--n_step_entropy", action="store_true",
                        help="with --n_step n: also subtract alpha sum_{k=1}^{n-1} gamma^k log pi(a_k|s_{t+k}) at the "
                             "intermediate states, a_k a fresh draw from the current policy (still uncorrected)")
    parser.add_argument("--n_step", type=int, default=1,
                        help="uncorrected n-step TD target (as MPO --td_horizon): sum_{k<n} gamma^k r_{t+k} dt + "
                             "gamma^n (min Q_targ - alpha log pi) at s_{t+n}; entropy only at the bootstrap state")
    parser.add_argument("--n_step_bandit", action="store_true",
                        help="gradient bandit over the n of the n-step TD target (--n_step_arms), same pull window as "
                             "the gamma bandit, lr --n_step_bandit_lr, Rbar step --bandit_baseline_alpha; log "
                             "<run>/n_step_bandit.csv")
    parser.add_argument("--n_step_arms", type=str, default="1,3,5,7,9")
    parser.add_argument("--n_step_bandit_lr", type=float, default=50.0, help="n-step gradient bandit: step size of H")
    parser.add_argument("--bandit_cond_baseline", action="store_true",
                        help="decouple the gamma and n-step bandits: each learns from R minus a baseline conditioned "
                             "on the other's arm (step --bandit_baseline_alpha); log <run>/joint_bandit.csv")
    parser.add_argument("--policy_frequency", type=int, default=2,
                        help="policy update frequency")
    parser.add_argument("--target_network_frequency", type=int, default=1,
                        help="target network update frequency")
    parser.add_argument("--alpha", type=float, default=0.2,
                        help="entropy regularization coefficient")
    parser.add_argument("--no-autotune", action="store_false",
                        dest="autotune",
                        help="disable automatic entropy tuning")
    parser.add_argument("--gamma", type=float, default=0.92,
                        help="discount factor")
    parser.add_argument("--gamma_bandit", action="store_true",
                        help="pick the per-second gamma by an epsilon-greedy bandit over --bandit_gammas (--gamma ignored)")
    parser.add_argument("--bandit_gammas", type=str, default="0.1913,0.3133,0.4992,0.7758,0.9197",
                        help="per second; = MPO per-step 0.82, 0.87, 0.92, 0.97, 0.99 (g^(1/0.12))")
    parser.add_argument("--bandit_epsilon", type=float, default=0.1)
    parser.add_argument("--bandit_alpha", type=float, default=0.0,
                        help="step size max(alpha, 1/n): 0 = sample average (Sutton 2.3)")
    parser.add_argument("--bandit_hold_steps", type=int, default=5000, help="env steps per pull")
    parser.add_argument("--bandit_burnin_steps", type=int, default=2000,
                        help="first env steps of each pull not counted in its reward")
    parser.add_argument("--bandit_q_init", type=float, default=5.0,
                        help="initial arm value; above any reachable pull reward = every arm tried once first")
    parser.add_argument("--bandit_type", type=str, default="egreedy", choices=["egreedy", "gradient"],
                        help="egreedy: epsilon-greedy on arm values (Sutton 2.2-2.5); gradient: softmax preferences, "
                             "gradient bandit rule (Sutton 2.8, eq. 2.12)")
    parser.add_argument("--bandit_lr", type=float, default=50.0,
                        help="gradient bandit: step size of H (rewards are per env step, ~0.01)")
    parser.add_argument("--bandit_baseline_alpha", type=float, default=0.1,
                        help="gradient bandit: step size max(a, 1/n) of the reward baseline Rbar; 0 = sample average")
    parser.add_argument("--gamma_embed", type=int, default=0,
                        help="> 0: critics conditioned on the per-step gamma^dt in use, Q([s; W gamma], a), W of this "
                             "size (Xu et al. 2018: 16); needs --gamma_bandit")
    parser.add_argument("--no-use_layer_norm", action="store_false",
                        dest="use_layer_norm",
                        help="disable layer normalization in networks")

    # Environment.
    parser.add_argument("--dt", type=float, default=0.12,
                        help="environment timestep")
    parser.add_argument("--hw_config", type=str, default=None,
                        help="hardware config file")
    parser.add_argument("--render_mode", type=str, default="rgb_array",
                        help="render mode")
    parser.add_argument("--no-terminate_on_upside_down", action="store_false",
                        dest="terminate_on_upside_down",
                        help="do not terminate episode when upside down")
    parser.add_argument("--weights_path", type=str, default=None,
                        help="load previous weights")
    parser.add_argument("--task_type", type=str, default="back_and_forth",
                        choices=["forward", "back_and_forth"],
                        help="type of task")
    parser.add_argument("--radius_back_and_forth", type=float, default=0.3,
                        help="radius of the back and forth task")
    parser.add_argument("--origin_back_and_forth", type=float, nargs=2, default=[0.75, -0.3],
                        help="origin of the back and forth task")
    parser.add_argument("--reward_scale", type=float, default=100.0,
                        help="reward scale factor")
    parser.add_argument("--model_path", type=str, default="../../sim/assets/ant_with_camera_after_sys_id.xml",
                        help="XML file to use for the environment")
    parser.add_argument("--buffer_path", type=str, default=None,
                        help="replay_buffer.npz to start from (buffer-only warm start: fresh nets / alpha / optimizers, "
                             "steps from 0). Not with --weights_path, which already loads the buffer.")
    parser.add_argument("--no_load_buffer", action="store_true", default=False,
                        help="with --weights_path: load nets / alpha / optimizers / global step but start with an "
                             "empty replay buffer. --learning_starts then counts from the loaded step.")
    parser.add_argument("--resume_in_place", action="store_true", default=False,
                        help="continue the run in --weights_path (its own folder) exactly where it stopped: nets, "
                             "optimizers, alpha, buffer, step, RNG, env / episode state; appends to its CSVs. "
                             "Run with the original flags and a larger --total_timesteps.")
    parser.add_argument("--log_every_n_steps", type=int, default=4000,
                        help="write the TD terms of every transition of that step's batch to td_terms.csv")

    parser.set_defaults(
        torch_deterministic=True,
        autotune=True,
        use_layer_norm=True,
        terminate_on_upside_down=True,
    )

    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = parse_args()
    if args.n_step_bandit and args.n_step != 1:
        raise ValueError("--n_step_bandit picks n itself: leave --n_step at 1")
    if args.td_lambda is not None and (args.n_step_bandit or args.n_step_entropy or args.n_step < 2
                                       or not 0.0 <= args.td_lambda <= 1.0):
        raise ValueError("--td_lambda: 0 <= lambda <= 1, fixed --n_step >= 2 (the horizon), no --n_step_bandit / "
                         "--n_step_entropy")
    if args.td_lambda_bandit and (args.td_lambda is None or not args.gamma_bandit or args.n_step_bandit):
        raise ValueError("--td_lambda_bandit: needs --td_lambda (any value; the bandit sets lambda) and --gamma_bandit, "
                         "not with --n_step_bandit")
    if args.td_lambda_entropy and args.td_lambda is None:
        raise ValueError("--td_lambda_entropy needs --td_lambda")
    if args.n_step_entropy and (args.n_step_bandit or args.n_step < 2):
        raise ValueError("--n_step_entropy: fixed --n_step >= 2 only (not with --n_step_bandit)")
    if args.buffer_path is not None and args.weights_path is not None:
        raise ValueError("--buffer_path is for buffer-only warm starts; --weights_path already loads the buffer")
    if args.no_load_buffer and args.weights_path is None:
        raise ValueError("--no_load_buffer is for warm starts: needs --weights_path")
    if args.resume_in_place and (args.weights_path is None or args.no_load_buffer or args.eval):
        raise ValueError("--resume_in_place needs --weights_path (the run folder), not --no_load_buffer / --eval")

    # Set up folders for environment creation.
    date = datetime.now().strftime("%Y%m%d-%H%M%S")
    disk_folder = ''
    if args.resume_in_place:   # the run's own folder
        run_dir = os.path.abspath(args.weights_path.rstrip("/"))
        args.runs_directory, run_name = os.path.dirname(run_dir), os.path.basename(run_dir)
        print(f"[√] Resuming in existing run directory: {run_dir}")
    else:
        os.makedirs(args.runs_directory, exist_ok=True)
        run_name = f"{args.exp_name}_{date}_seed_{args.seed}"
        os.makedirs(os.path.join(args.runs_directory, run_name), exist_ok=True)

    # Save the args. A resume keeps the original args.json (it names the Sim1 run this one loaded).
    args_file = f"args_resume_{date}.json" if args.resume_in_place else "args.json"
    with open(os.path.join(args.runs_directory, run_name, args_file), "w") as f:
        json.dump(args.__dict__, f)

    # Create task.
    if args.task_type == "forward":
        task = ForwardTask()
    elif args.task_type == "back_and_forth":
        RADIUS = args.radius_back_and_forth
        ORIGIN = np.array(args.origin_back_and_forth) # Measured in the environment.
        task = BackAndForthTask(
            radius=RADIUS,
            origin=ORIGIN,
        )
        print(f"BackAndForthTask initialized for radius: {RADIUS}, origin: {ORIGIN}")
    else:
        raise ValueError(f"Invalid task type: {args.task_type}")

    # Create environment.
    envs = make_ant_envs(args=args,
                         task=task,
                         disk_folder=disk_folder,
                         run_name=run_name,
                         runs_directory=args.runs_directory)
    # Setup device.
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # Create SAC agent.
    agent = SAC(envs=envs,
                device=device,
                q_lr=1e-3 if args.q_lr is None else args.q_lr,
                alpha_lr=args.alpha_lr,
                policy_lr=args.policy_lr,
                autotune=args.autotune,
                alpha=args.alpha,
                buffer_size=args.buffer_size,
                batch_size=args.batch_size,
                learning_starts=args.learning_starts,
                policy_frequency=args.policy_frequency,
                target_network_frequency=args.target_network_frequency,
                tau=args.tau,
                gamma=args.gamma,
                use_layer_norm=args.use_layer_norm,
                seed=args.seed,
                dt=args.dt,
                source_name=os.path.basename(args.model_path).removesuffix(".xml"),   # tag transitions with their XML
                log_dir=os.path.join(args.runs_directory, run_name),
                log_every_n_steps=args.log_every_n_steps,
                save_every_n_steps=args.save_every_n_steps,
                cuda_graph=args.cuda_graph,
                bandit_gammas=([float(g) for g in args.bandit_gammas.split(",")] if args.gamma_bandit else None),
                bandit_epsilon=args.bandit_epsilon,
                bandit_alpha=args.bandit_alpha,
                bandit_hold_steps=args.bandit_hold_steps,
                bandit_burnin_steps=args.bandit_burnin_steps,
                bandit_q_init=args.bandit_q_init,
                bandit_type=args.bandit_type,
                bandit_lr=args.bandit_lr,
                bandit_baseline_alpha=args.bandit_baseline_alpha,
                gamma_embed=args.gamma_embed,
                n_step=args.n_step,
                n_step_entropy=args.n_step_entropy,
                td_lambda=args.td_lambda,
                td_lambda_entropy=args.td_lambda_entropy,
                td_lambda_arms=([float(v) for v in args.td_lambda_arms.split(",")] if args.td_lambda_bandit else None),
                n_step_arms=([int(v) for v in args.n_step_arms.split(",")] if args.n_step_bandit else None),
                n_step_bandit_lr=args.n_step_bandit_lr,
                cond_baseline=args.bandit_cond_baseline)

    step = 0
    # Load the model.
    if args.weights_path is not None:
        state = torch.load(os.path.join(args.weights_path, f"weights.pth"), weights_only=False)   # has numpy run state
        agent.load_state(state)
        if args.q_lr is not None:   # --q_lr passed: it wins over the lr the checkpoint's q_optimizer carried
            for group in agent.q_optimizer.param_groups:
                group["lr"] = args.q_lr
            print(f"[√] --q_lr: critic lr set to {args.q_lr} after loading the checkpoint")
        step = state["global_step"]
        if args.no_load_buffer:   # empty buffer: random actions and no learning for learning_starts steps from here
            agent.learning_starts += step
            print(f"[i] --no_load_buffer: replay buffer not loaded; learning starts after global_step {agent.learning_starts}")
        else:
            agent.load_replay_buffer(os.path.join(args.weights_path, "replay_buffer.npz"))
    if args.buffer_path is not None:   # buffer only: fresh nets, steps from 0
        agent.load_replay_buffer(args.buffer_path)

    if args.eval:
        step = 0 # Reset the step to 0 when eval.

    agent.set_global_step(step)
    print(f"Step: {step}")
    if not args.eval:   # --eval: no learning, nothing of the agent / buffer saved (as in MPO)
        agent.open_logs(append=args.resume_in_place)

    # Reward tracker.
    env_dt = args.dt
    env_id = args.env_id
    reward_tracker = RewardTracker(env_dt=env_dt,
                                   env_id=env_id,
                                   time_window=120.0,
                                   log_folder=os.path.join(args.runs_directory, run_name),
                                   )

    info_sac_logs = []
    info_sac = None

    obs, info = envs.reset(seed=args.seed)
    if args.resume_in_place:   # after the reset, so the saved episode / RNG replace what it just set
        agent.restore_run_state(state)
        for k in REWARD_TRACKER_FIELDS:
            setattr(reward_tracker, k, state["reward_tracker"][k])
        print(f"[√] Restored RNG, env / episode and reward tracker state at global_step {agent.global_step}")

    for step in tqdm(range(step, args.total_timesteps), initial=step):

        # Get action.
        selected_actions = agent.get_action(obs, args.eval)

        # Step env.
        next_obs, rewards, terminations, truncations, infos = envs.step(selected_actions)
        if args.eval == True:
            agent.agent_step_eval(next_obs)
        else:
            # Learn.
            info_sac = agent.agent_step(next_obs, selected_actions, rewards, terminations, truncations, infos)

        reward_tracker.update(infos['original_reward'][0])

        if info_sac is not None:
            info_sac_logs.append(info_sac)

        if any(truncations) or any(terminations):
            envs.reset()

        # Save the model. On the global step (env steps taken), so a run of total_timesteps = k * save_every_n_steps
        # saves weights.pth / replay_buffer.npz exactly at its last step (e.g. Sim1 at 100000), like MPO's checkpoints.
        if agent.global_step % args.save_every_n_steps == 0:
            if not args.eval:
                state = agent.get_state()
                state["reward_tracker"] = {k: getattr(reward_tracker, k) for k in REWARD_TRACKER_FIELDS}
                torch.save(state, os.path.join(args.runs_directory, run_name, f"weights.pth"))
                if args.keep_checkpoints:   # every save kept, as MPO's checkpoint_<step>.pth
                    torch.save(state, os.path.join(args.runs_directory, run_name,
                                                   f"checkpoint_{agent.global_step}.pth"))
                agent.save_buffer()    # replay_buffer.npz + overwritten_buffer.npz
                agent.flush_logs()     # batch_sources.csv + td_terms.csv
            # Reward tracker.
            reward_tracker.log()

            # Save to csv: append the rows since the last save (same file as rewriting it all each time).
            info_path = os.path.join(args.runs_directory, run_name, "info_sac_logs.csv")
            if info_sac_logs:
                pd.DataFrame(materialize_info_sac(info_sac_logs)).to_csv(info_path, mode="a", index=False,
                                                   header=not os.path.exists(info_path))
                info_sac_logs = []

    agent.close_logs()

