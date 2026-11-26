import os
import sys
import json
import copy
import shutil
import argparse
import subprocess
import csv
import time
import math
import random
import numpy as np
from tqdm import tqdm
from datetime import datetime

from typing import Tuple
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.distributions as dist

from skrl.utils import set_seed
try:
    from .buffer_acme import ReplayBuffer  # imported as package
except ImportError:
    from buffer_acme import ReplayBuffer   # run standalone
try:
    from .envs.envs import is_gymnasium_env, make_envs
except ImportError:
    from envs.envs import is_gymnasium_env, make_envs
try:
    from .resume_state import get_rng_state, set_rng_state, snapshot_envs, restore_envs
except ImportError:
    from resume_state import get_rng_state, set_rng_state, snapshot_envs, restore_envs
try:
    from .dormant import DormantLogger, add_dormant_args
except ImportError:
    from dormant import DormantLogger, add_dormant_args

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../embodied_ant_env')))
from embodied_ant_env import ForwardTask, BackAndForthTask
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))
from reward import RewardTracker
from early_stopping import StopTrainingOnNoImprovement, StopTrainingOnRewardThreshold
from sb3_eval import Evaluator

try:
    from .nn import (AcmeActor, AcmeCritic, DiscreteValuedDistribution,  # imported as package
                     Actor, Critic, ScalarAcmeCritic, QuantileCritic, categorical, td_learning,huber_td_learning,
                     quantile_huber_loss)
except ImportError:
    from nn import (AcmeActor, AcmeCritic, DiscreteValuedDistribution,   # run standalone
                    Actor, Critic, ScalarAcmeCritic, QuantileCritic, categorical, td_learning, huber_td_learning,
                    quantile_huber_loss)

def arr_to_str(x):
    if isinstance(x, np.ndarray):
        return "[" + " ".join(map(str, x.tolist())) + "]"
    return x
# import crane
# from crane import tile_images, save_video
_MPO_FLOAT_EPSILON = 1e-8
# Distribution arg checks call .all() on GPU tensors, a hidden sync per distribution
dist.Distribution.set_default_validate_args(False)


class MPO:
    def __init__(self, args, envs, disk_folder='', run_name=None, runs_directory='runs'):
        self.args = args
        self.envs = envs
        self.device = envs.device
        print(f"[√] Using device: {self.device}")
        self.dt = args.dt

        self.disk_folder = disk_folder
        self.run_name = run_name
        self.runs_directory = runs_directory
        self.run_dir = os.path.join(disk_folder,runs_directory,run_name)
        self.weights_folder = os.path.join(self.run_dir, "weights_and_args")
        self.video_dir = os.path.join(self.run_dir,"videos",)
        self.log_dir = os.path.join(self.run_dir, "tensorboard")
        for directory in (self.run_dir,self.weights_folder,self.video_dir,self.log_dir):
            os.makedirs(directory, exist_ok=True)
        with open(os.path.join(self.weights_folder, "args.json"), 'w') as f:
            json.dump(args.__dict__, f)

        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        # NVIDIA cuDNN library uses deterministic convolution algo; if false can use FFT based or Winograd convolutions; slower but mathematically more sound
        torch.backends.cudnn.deterministic = args.torch_deterministic 
        torch.backends.cudnn.benchmark = not args.torch_deterministic #if not deterministic, find and use fastest one
        print(f"[√] Torch deterministic: {torch.backends.cudnn.deterministic}")
        print(f"[√] Torch benchmark: {torch.backends.cudnn.benchmark}")

        policy_layer_sizes = tuple(args.policy_layer_sizes)
        critic_layer_sizes = tuple(args.critic_layer_sizes)

        self.obs_dim = int(np.array(self.envs.single_observation_space.shape).prod())
        self.act_dim = int(np.prod(self.envs.single_action_space.shape))
        self.envs.single_observation_space.dtype = np.float32
        self.action_low = envs.single_action_space.low.astype(np.float32)
        self.action_high = envs.single_action_space.high.astype(np.float32)
        assert np.all(np.isfinite(envs.single_action_space.low)) and np.all(np.isfinite(envs.single_action_space.high))

        # 'acme': Acme LayerNormMLP torso + near-zero-init head.
        # 'default': ReLU (+ optional LayerNorm) torso, same mean/stddev head math, PyTorch default init.
        if args.actor_net == "acme":
            actor_cls, actor_kwargs = AcmeActor, {}
        else:
            actor_cls, actor_kwargs = Actor, dict(use_layer_norm=args.use_layer_norm)

        def make_actor():
            return actor_cls(
                obs_dim=self.obs_dim,
                act_dim=self.act_dim,
                act_low=self.action_low,
                act_high=self.action_high,
                layer_sizes=policy_layer_sizes,
                init_scale=args.policy_init_scale,
                min_scale=args.policy_min_scale,
                **actor_kwargs,
            ).to(self.device)

        self.actor = make_actor()
        self.actor_target = make_actor() # q(a|s) in the main MPO paper.
        self.actor_target.load_state_dict(self.actor.state_dict())
        for p in self.actor_target.parameters():
            p.requires_grad = False

        if self.args.critic_type == "categorical":
            critic_cls = AcmeCritic
            critic_kwargs = dict(
                vmin=args.vmin,
                vmax=args.vmax,
                num_atoms=args.num_atoms,
            )
        elif self.args.critic_type == "quantile":
            if self.args.ensemble != 1:
                raise ValueError("Quantile critic currently supports --ensemble 1 only.")
            critic_cls = QuantileCritic
            critic_kwargs = dict(num_quantiles=args.num_quantiles)
        elif self.args.critic_net == "default":
            critic_cls = Critic
            critic_kwargs = dict(use_layer_norm=args.use_layer_norm)
        else:
            critic_cls = ScalarAcmeCritic
            critic_kwargs = {}
        if self.args.critic_net == "default" and self.args.critic_type != "scalar":
            raise ValueError("--critic_net default only supports --critic_type scalar.")

        self.critics = nn.ModuleList([
            critic_cls(
                obs_dim=self.obs_dim,
                act_dim=self.act_dim,
                action_low=self.action_low,
                action_high=self.action_high,
                layer_sizes=critic_layer_sizes,
                clip_action=args.clip_action_critic,
                **critic_kwargs,
            ) for _ in range(self.args.ensemble)
        ]).to(self.device)

        self.target_critics = copy.deepcopy(self.critics)
        for p in self.target_critics.parameters():
            p.requires_grad = False

        # The whole learner update is captured once as a CUDA graph and replayed every step
        self._use_cuda_graph = args.cuda_graph and torch.device(self.device).type == "cuda"
        self._graph = None
        self._graph_warmup_left = 3
        self._static_inputs = None
        self._static_stats = None
        cap = self._use_cuda_graph
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=args.policy_lr, capturable=cap)
        self.critic_optimizers = [
            optim.Adam(critic.parameters(), lr=args.q_lr, capturable=cap)
            for critic in self.critics
        ]

        # learn bootstrap weight w = sigmoid(meta_w_logit).only for z-score-flagged rows
        self._meta = args.meta_bootstrap
        if self._meta:
            assert (args.critic_type == "scalar" and args.critic_loss == "mse" and args.ensemble == 1
                    and args.num_envs == 1 and args.sim1_detect == "zscore" and args.sim1_loss_weight == 1.0
                    and not args.freeze_buffer and 0.0 < args.sim1_bootstrap_weight < 1.0), \
                "--meta_bootstrap: scalar MSE critic, ensemble 1, num_envs 1, --sim1_detect zscore, 0 < w0 < 1"
            w0 = args.sim1_bootstrap_weight   # initial w
            self.meta_w_logit = torch.tensor(math.log(w0 / (1.0 - w0)), device=self.device)
            self.meta_m = torch.zeros((), device=self.device)   # adam 1st moment of w_logit
            self.meta_v = torch.zeros((), device=self.device)   # adam 2nd moment
            self.meta_k = torch.zeros((), device=self.device)   # adam step count
            self._meta_val, self._meta_val_block = None, None   # validation set, rebuilt every 100 env steps
            # meta_momentum_trace: dm/dw and dv/dw of the critic's Adam moments
            self.meta_tm = [torch.zeros_like(p) for p in self.critics[0].parameters()]
            self.meta_tv = [torch.zeros_like(p) for p in self.critics[0].parameters()]

        self._init_log_eta = args.init_log_temperature
        self._init_log_alpha_mean = args.init_log_alpha_mean
        self._init_log_alpha_stddev = args.init_log_alpha_stddev

        # Whether to penalize out-of-bound actions via MO-MPO and its corresponding
        # constraint threshold.
        self._action_penalization = args.action_penalization
        self._epsilon_penalty = args.epsilon_penalty

        self.log_eta = nn.Parameter(
            torch.full((1,), self._init_log_eta, dtype=torch.float32, device=self.device))
        self.log_alpha_mean = nn.Parameter(
            torch.full((self.act_dim,), self._init_log_alpha_mean, dtype=torch.float32, device=self.device))
        self.log_alpha_stddev = nn.Parameter(
            torch.full((self.act_dim,), self._init_log_alpha_stddev, dtype=torch.float32, device=self.device))
        # Per-dim dual for the joint (full-policy) KL constraint, used only with --kl_constraint joint.
        self.log_alpha = nn.Parameter(
            torch.full((self.act_dim,), args.init_log_alpha, dtype=torch.float32, device=self.device))
        # Scalar dual for the L2 parameter-space constraint, used only with --kl_constraint l2.
        self.log_beta = nn.Parameter(
            torch.full((1,), args.init_log_beta, dtype=torch.float32, device=self.device))
        self.log_penalty_eta = nn.Parameter(torch.full((1,),self._init_log_eta,dtype=torch.float32,device=self.device))
        self.dual_optimizer = optim.Adam(
            [
                self.log_eta,
                self.log_alpha_mean,
                self.log_alpha_stddev,
                self.log_penalty_eta,
                # only when M-step KL is NOT decoupled between mean & std dev 
                *([self.log_alpha] if args.kl_constraint == "joint" else []),
            ],
            lr=args.dual_lr,
            capturable=cap,
        )
        # Separate optimizer for the L2 dual so dual_optimizer keeps the same layout across
        # modes (e.g. a decoupled sim1 checkpoint can be loaded into an l2 sim2 run).
        self.l2_dual_optimizer = (
            optim.Adam([self.log_beta], lr=args.dual_lr, capturable=cap) if args.kl_constraint == "l2" else None)

        # Independent per-dim E-step KL multipliers for parametric Gaussian q.
        # The existing nonparametric temperature and M-step dual optimizer are untouched.
        self._variational = args.variational_distribution
        if self._variational == "parametric":
            self.param_log_eta_mu = nn.Parameter(torch.full(
                (self.act_dim,), args.parametric_init_log_eta_mu, dtype=torch.float32, device=self.device))
            self.param_log_eta_sigma = nn.Parameter(torch.full(
                (self.act_dim,), args.parametric_init_log_eta_sigma, dtype=torch.float32, device=self.device))
            self.parametric_dual_optimizer = (optim.Adam(
                [
                    self.param_log_eta_mu, 
                    self.param_log_eta_sigma
                ],
                    lr=args.dual_lr, 
                    capturable=cap
            ))
        self.rb = ReplayBuffer(
            args.buffer_size,
            envs.single_observation_space,
            envs.single_action_space,
            self.device,
            n_envs=args.num_envs,
        )
        self.rb.set_source(os.path.basename(args.model_path).removesuffix(".xml"))   # tag transitions with their XML
        # Dormant neurons of the online actor / critic(s), every --dormant_every steps (dormant.py)
        self.dormant = (DormantLogger(os.path.join(self.run_dir, "dormant_neurons.csv"),
                                      args.dormant_batch, args.dormant_taus, args.seed)
                        if args.dormant_every > 0 and not args.eval else None)
        # --record_zero_neurons: dead ReLU neurons per layer and per data source (XML), see record_zero_neurons()
        self.zero_neurons_path = os.path.join(self.run_dir, "zero_neurons_by_source.csv")
        if args.record_zero_neurons and not args.eval and not os.path.exists(self.zero_neurons_path):
            with open(self.zero_neurons_path, "w", newline="") as f:   # a resumed run appends to its CSV
                csv.writer(f).writerow(["global_step", "net", "layer", "source", "neurons", "dead_neurons",
                                        "transitions"])

        self.batch_size = self.args.batch_size
        self.trajectory_length = self.args.td_horizon

        self.samples_per_insert = self.args.samples_per_insert
        self.learner_update_budget = 0.0

        self.global_step = 0
        self.learner_step = 0
        self.target_policy_update_period = self.args.target_policy_update_period
        self.target_critic_update_period = self.args.target_critic_update_period

        self.obs = None
        self.last_actions = None
        #self.last_log_probs = None

        # Logging state.
        self.start_time = None
        self.reward_tracker = None
        self.csv_file_info = None
        self.csv_file_agent_vars = None
        self.csv_file_batch_sources = None
        self.batch_source_rows = []
        self.dyn_mu = self.dyn_sd = None   # --sim1_detect zscore; None = nothing flagged yet
        self.csv_file_td_terms = None
        self.writer_td_terms = None
        self.td_terms_rows = []          # CPU rows for td_terms.csv, written every save_every_n_steps
        self._last_batch_sources = None  # data.sources of the most recent learner update
        self.csv_file_raw_actions = None
        self.writer_raw_actions = None
        self.raw_action_buffer = []
        self.writer_info = None
        self.writer_agent_vars = None
        self.keys_info = None
        self.keys_agent_vars = [
            "critic_loss",
            *([f"critic_loss_{idx}" for idx in range(self.args.ensemble)]
              if self.args.ensemble > 1 else []),
            "policy_loss","dual_alpha_mean","dual_alpha_stddev",
            "dual_temperature","loss_alpha","loss_temperature","loss_policy_cross_entropy",
            "loss_kl_penalty","kl_q_rel","kl_mean_rel","kl_stddev_rel","q_min",
            "q_max","pi_stddev_min","pi_stddev_max","pi_stddev_cond","utd",
            "SPS","average_reward_per_second","reward","mean_return"]

        for idx in range(self.act_dim):
            self.keys_agent_vars.extend(
                [
                    f"dual_alpha_mean_{idx}",
                    f"dual_alpha_stddev_{idx}",
                    f"pi_stddev_{idx}",
                ]
            )
        if args.kl_constraint == "joint":
            self.keys_agent_vars.extend(["dual_alpha", "kl_joint_rel"])
            self.keys_agent_vars.extend([f"dual_alpha_{idx}" for idx in range(self.act_dim)])
        if args.kl_constraint == "l2":
            self.keys_agent_vars.extend(["dual_beta", "l2_dist", "l2_rel"])
        if args.meta_bootstrap:
            self.keys_agent_vars.extend(["meta_on", "meta_w", "meta_grad_w", "meta_val_loss", "meta_val_q_minus_G",
                                         "meta_val_rows", "meta_flagged_frac"])
        self.info_log_buffer = []
        self.agent_vars_buffer = []

        self._epsilon = args.epsilon_eta
        self._epsilon_mean = args.epsilon_mu_kl
        self._epsilon_stddev = args.epsilon_sigma_kl
        
        self._kl_constraint = args.kl_constraint
        self._epsilon_kl = args.epsilon_kl
        self._epsilon_l2 = args.epsilon_l2
        self._ce_coupling = args.ce_coupling
        self._param_epsilon_mu = args.parametric_epsilon_mu
        self._param_epsilon_sigma = args.parametric_epsilon_sigma
        self._epsilon_clip = args.epsilon_clip

        # a variable that tracks when reset happens - the transition after boundary = true is
        # when transitioning from terminal state to reset state - this is when pending_autoreset=1,
        # to inform agent to not use this transition during training.
        self.pending_autoreset = torch.zeros(self.envs.num_envs,dtype=torch.bool,device=self.device)
        self._ep_returns = np.zeros(self.envs.num_envs, dtype=np.float64)
        print("Agent initialized and compiled")
    
    def _random_action(self):
        low, high = self.actor.action_low, self.actor.action_high
        rand_actions = low + (high - low) * torch.rand(self.envs.num_envs, self.act_dim, device=self.device)
        return rand_actions
    
    def get_action(self, obs, evaluate=False):
        if not isinstance(obs, torch.Tensor):
            obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)

        if self.obs is None:
            self.obs = obs
            return self._random_action()

        if evaluate or self.global_step > self.args.learning_starts:
            with torch.no_grad():
                d = self.actor.forward(self.obs)
                action = d.mean if (evaluate and not self.args.stochastic_action) else d.sample()
                actions = action
                actions = actions.squeeze(1) # (n_envs, act_dim)

                log_probs = d.log_prob(actions).unsqueeze(-1)
                self.last_actions = actions
                self.last_log_probs = log_probs
                return actions
        return self._random_action()

    def _step_rewards_np(self, infos, rewards):
        if "original_reward" in infos:
            return np.asarray(infos["original_reward"], dtype=np.float64).reshape(-1)
        if isinstance(rewards, torch.Tensor):
            return rewards.detach().cpu().numpy().reshape(-1).astype(np.float64)
        return np.asarray(rewards, dtype=np.float64).reshape(-1)

    def _update_episode_returns(self, infos, rewards, boundaries, autoreset_now):
        if self.reward_tracker is None:
            return
        step_rewards = self._step_rewards_np(infos, rewards)
        done_np = boundaries.detach().cpu().numpy().reshape(-1).astype(bool)
        autoreset_np = autoreset_now.detach().cpu().numpy().reshape(-1).astype(bool)
        n = min(self.envs.num_envs, len(step_rewards))
        for i in range(n):
            if autoreset_np[i]:
                self._ep_returns[i] = step_rewards[i]
            else:
                self._ep_returns[i] += step_rewards[i]
                if done_np[i]:
                    self.reward_tracker.record_episode_return(self._ep_returns[i])

    def measure_dormant(self):
        """Log dormant neurons of the online actor and critic(s) on a fresh replay batch (no_grad, no updates)."""
        if self.dormant is None or self.global_step % self.args.dormant_every != 0:
            return
        nets = {"actor": (self.actor, "actor")}
        for i, critic in enumerate(self.critics):
            nets["critic" if len(self.critics) == 1 else f"critic{i}"] = (critic, "critic")
        self.dormant.measure(self.global_step, self.rb, nets)

    @torch.no_grad()
    def record_zero_neurons(self, chunk=65536):
        """Every --zero_neurons_every steps: run EVERY transition in the replay buffer through the online actor and
        critic(s), and for each ReLU layer and each source XML in the buffer (e.g. Sim1, Sim2) write one row to
        zero_neurons_by_source.csv with its number of dead neurons w.r.t. that source: neurons whose ReLU output is
        exactly 0 for every buffer transition that came from that XML. `transitions` = how many there are.
        Read-only: no gradients, nothing in the nets, optimizers or random state changes."""
        if not self.args.record_zero_neurons or self.args.eval or self.global_step % self.args.zero_neurons_every != 0:
            return
        if self.rb.size() == 0:
            return
        rows = self.rb.buffer_size if self.rb.full else self.rb.pos
        stored = self.rb.valid[:rows]                    # (rows, n_envs): which slots hold a transition
        obs = self.rb.observations[:rows][stored]        # (transitions, obs_dim)
        act = self.rb.actions[:rows][stored]             # (transitions, act_dim)
        src = self.rb.source[:rows][stored]              # (transitions,): index into rb.source_names
        src_ids = sorted(src.unique().tolist())          # the XMLs (Sim1, Sim2, ...) in the buffer right now
        src_counts = {s: int((src == s).sum()) for s in src_ids}

        nets = {"actor": self.actor}
        for i, critic in enumerate(self.critics):
            nets["critic" if len(self.critics) == 1 else f"critic{i}"] = critic
        csv_rows = []
        for name, net in nets.items():
            relus = [m for m in net.modules() if isinstance(m, nn.ReLU)]   # hidden layers 1, 2, ... in forward order
            if not relus:
                raise ValueError(f"--record_zero_neurons: the {name} has no nn.ReLU (use the default, ReLU nets)")
            # (layer, source) -> (neurons,) bool: True once the neuron's output was > 0 for some transition from source
            ever_fired = {}
            chunk_src = [None]   # source ids of the chunk being forwarded (a list so the hook sees the update)

            def make_hook(layer):
                def hook(_module, _input, out):
                    pos = out > 0
                    for s in src_ids:
                        m = chunk_src[0] == s
                        if not m.any():
                            continue
                        fired = pos[m].any(dim=0)
                        key = (layer, s)
                        ever_fired[key] = fired if key not in ever_fired else ever_fired[key] | fired
                return hook

            hooks = [relu.register_forward_hook(make_hook(layer)) for layer, relu in enumerate(relus, start=1)]
            for start in range(0, len(obs), chunk):   # in chunks, so a 1M buffer fits in GPU memory
                o, a = obs[start:start + chunk], act[start:start + chunk]
                chunk_src[0] = src[start:start + chunk]
                net(o) if name == "actor" else net(o, a)
            for hook in hooks:
                hook.remove()
            for (layer, s), fired in sorted(ever_fired.items()):
                csv_rows.append([self.global_step, name, layer, self.rb.source_names[s],
                                 fired.numel(), int((~fired).sum()), src_counts[s]])
        with open(self.zero_neurons_path, "a", newline="") as f:
            csv.writer(f).writerows(csv_rows)

    def agent_step(self, next_obs, actions, rewards, terminations, truncations, infos):
        terminations = terminations.bool()
        truncations = truncations.bool()

        # either flag will end the sampled trajectory
        # only terminations disable bootstrapping in the replay buffer though
        boundaries = terminations | truncations

        if "autoreset" in infos:
            autoreset_now = torch.as_tensor(infos["autoreset"],dtype=torch.bool,device=self.device)
        else:
            autoreset_now = self.pending_autoreset
        valid = ~autoreset_now

        self._update_episode_returns(infos, rewards, boundaries, autoreset_now)

        num_inserts = int(valid.sum().item())
        # --freeze_buffer: keep training on the loaded (Sim1) buffer only. num_inserts still
        # counts env transitions so the update rate (samples_per_insert) is unchanged.
        if not self.args.freeze_buffer:
            self.rb.add(
                obs=self.obs,
                next_obs=next_obs,
                action=actions,
                reward=rewards,
                terminated=terminations,
                truncated=truncations,
                valid=valid,
            )

        self.global_step += 1
        # --sim1_detect zscore: every 100 env steps, mean / std of ds = s' - s over the newest buffer rows (env 0).
        # dyn_zscore.csv: rows flagged per source tag, a check only; the tag is never used for the flag.
        if self.args.sim1_detect == "zscore" and self.global_step % 100 == 0 and self.rb.size() >= self.args.dyn_zscore_window:
            rb = self.rb
            win = (rb.pos - 1 - torch.arange(self.args.dyn_zscore_window, device=self.device)) % rb.buffer_size
            ds = (rb.next_observations[win, 0] - rb.observations[win, 0])[rb.valid[win, 0]]
            self.dyn_mu, self.dyn_sd = ds.mean(0), ds.std(0)
            n = rb.size()
            z = ((rb.next_observations[:n, 0] - rb.observations[:n, 0] - self.dyn_mu).abs() / (self.dyn_sd + 1e-8)).amax(-1)
            v, src = rb.valid[:n, 0], rb.source[:n, 0].long()
            k = len(rb.source_names)
            tot = torch.bincount(src[v], minlength=k).tolist()
            hit = torch.bincount(src[v & (z > self.args.dyn_zscore_threshold)], minlength=k).tolist()
            path = os.path.join(self.run_dir, "dyn_zscore.csv")
            new = not os.path.exists(path)
            with open(path, "a", newline="") as f:
                if new:
                    f.write("step,source,rows,flagged\n")
                f.writelines(f"{self.global_step},{rb.source_names[s]},{tot[s]},{hit[s]}\n" for s in range(k) if tot[s])
        self.obs = next_obs
        self.pending_autoreset = boundaries.detach().clone()
        metrics = None

        if self.global_step > self.args.learning_starts and self.rb.size() >= self.batch_size:
            # Count actual environment transitions inserted.
            # Reset-only rows have valid=False and should not count.
    
            self.learner_update_budget += (self.samples_per_insert * num_inserts / self.batch_size)
            num_updates = int(self.learner_update_budget)
            if num_updates > 0:
                self.learner_update_budget -= (num_updates)
                # Stats stay on the GPU; they are only copied to the CPU on logging steps
                need_stats = self.global_step % self.args.log_every_n_steps == 0
                results = []
                for _ in range(num_updates):
                    stats = self._learn()
                    if need_stats:
                        # clone: CUDA graph outputs are overwritten by the next replay
                        results.append({k: v.clone() for k, v in stats.items()})
                if not need_stats:
                    return None
                # Per-transition TD terms of the LAST update of this step -> td_terms.csv (not averaged)
                td = {k: results[-1][k] for k in list(results[-1]) if k.startswith("td_")}
                for r in results:
                    for k in td:
                        r.pop(k)
                if td:
                    self._collect_td_terms(td, self._last_batch_sources, self._last_batch_slots)
                metrics = _stats_to_floats(
                    {k: sum(r[k] for r in results) / len(results) for k in results[0]})

                # Actual learner updates performed during this vector-environment step.
                metrics["utd"] = num_updates
        return metrics

    def agent_step_eval(self, next_obs, rewards, terminations, truncations, infos):
        terminations = terminations.bool()
        truncations = truncations.bool()
        boundaries = terminations | truncations

        if "autoreset" in infos:
            autoreset_now = torch.as_tensor(infos["autoreset"], dtype=torch.bool, device=self.device)
        else:
            autoreset_now = self.pending_autoreset

        self._update_episode_returns(infos, rewards, boundaries, autoreset_now)

        self.global_step += 1
        self.obs = next_obs
        self.pending_autoreset = boundaries.detach().clone()

    def _learn(self):
        with torch.no_grad():
            if (self.learner_step % self.target_policy_update_period== 0):
                self.actor_target.load_state_dict(self.actor.state_dict())

            if (self.learner_step % self.target_critic_update_period == 0):
                for critic, target_critic in zip(self.critics, self.target_critics):
                    target_critic.load_state_dict(critic.state_dict())
        self.learner_step += 1

        data = self.rb.sample_nstep(
            batch_size=self.batch_size,
            n_step=self.trajectory_length,
            gamma=self.args.gamma,
        )
        # Random draws happen outside the graph and are passed in as inputs
        noise = torch.randn(self.args.sample_action_num, data.observations.shape[0], self.act_dim,
                            device=data.observations.device)
        subset_idx = (torch.randperm(len(self.critics), device=self.device)[:2]
                      if len(self.critics) > 1 else torch.zeros(0, dtype=torch.long, device=self.device))
        # --sim1_bootstrap_weight: scale the bootstrap coefficient of Sim1 transitions (pcont_t = gamma * discounts in
        # _update, so it applies to the TD target only). Done here, outside the CUDA graph; the source index is looked
        # up every update because loading a buffer replaces rb.source_names. Default 1.0: discounts untouched.
        discounts = data.discounts
        is_old = None
        rewards, next_obs = data.rewards, data.next_observations
        if (self.args.sim1_bootstrap_weight == 1.0 and self.args.sim1_loss_weight == 1.0
                and self.args.flagged_td_horizon == 0 and not self._meta):
            pass
        elif self.args.sim1_detect == "source" and self.args.sim1_source_name in self.rb.source_names:
            is_old = data.sources == self.rb.source_names.index(self.args.sim1_source_name)
        elif self.args.sim1_detect == "zscore" and self.dyn_mu is not None:   # uses s, s' only, never the tag
            ds = self.rb.next_observations[data.slots, 0] - self.rb.observations[data.slots, 0]
            is_old = ((ds - self.dyn_mu).abs() / (self.dyn_sd + 1e-8)).amax(-1) > self.args.dyn_zscore_threshold
        # --flagged_td_horizon m: flagged (Sim1) rows get an m-step target instead of the --td_horizon one: m-step reward
        # sum, gamma^m bootstrap, s_{t+m}. Same rows as sampled; computed for the whole batch and kept only on flagged
        # rows that have m stored steps ahead (newer rows than the buffer head would read unwritten slots). No CPU sync.
        if is_old is not None and self.args.flagged_td_horizon > 0:
            rb, m = self.rb, self.args.flagged_td_horizon
            long_n = rb._get_nstep_samples(data.slots, torch.zeros_like(data.slots), m, self.args.gamma)
            ahead = (rb.pos - data.slots - 1) % rb.buffer_size + 1   # stored rows from this slot to the newest
            use = (is_old.reshape(-1) & (ahead >= m)).reshape(-1, 1)
            rewards = torch.where(use, long_n.rewards, rewards)
            discounts = torch.where(use, long_n.discounts, discounts)
            next_obs = torch.where(use, long_n.next_observations, next_obs)
        if is_old is not None and self.args.sim1_bootstrap_weight != 1.0 and not self._meta:   # meta: w in _update
            discounts = torch.where(is_old.reshape(discounts.shape), discounts * self.args.sim1_bootstrap_weight, discounts)
        # --sim1_loss_weight: per-row weight of the critic TD loss, lambda for flagged (Sim1) rows and 1 otherwise;
        # the critic loss becomes sum_i w_i * l_i / sum_i w_i (_update). Targets and the actor are untouched.
        row_w = torch.ones(data.observations.shape[0], device=data.observations.device, dtype=data.rewards.dtype)
        if is_old is not None and self.args.sim1_loss_weight != 1.0:
            row_w = torch.where(is_old.reshape(-1), torch.full_like(row_w, self.args.sim1_loss_weight), row_w)
        inputs = (data.observations, data.actions, rewards,
                  discounts, next_obs, noise, subset_idx, row_w)
        if self._meta:
            # validation set = buffer rows aged H-1 .. H+W-2 (699-1698) 
            #  compute G_val, Monte carlo discounted return across H steps in buffer
            # G_val = sum_{k<H} gamma^k r_{j+k},
            # Rebuilt on the first update of every 100-env-step block after recomputing z-score mu / sd 
            rb, H, W = self.rb, self.args.meta_mc_horizon, self.args.meta_val_window
            if self.global_step // 100 != self._meta_val_block:
                self._meta_val_block, self._meta_val_pos = self.global_step // 100, rb.pos
                val_obs = torch.zeros(W, self.obs_dim, device=self.device)
                val_act = torch.zeros(W, self.act_dim, device=self.device)
                val_G = torch.zeros(W, device=self.device)
                val_wt = torch.zeros(W, device=self.device)
                if self.dyn_mu is not None and rb.size() >= H + W - 1:
                    rows = (rb.pos - (H + W - 1) + torch.arange(H + W - 1, device=self.device)) % rb.buffer_size  # oldest first
                    gammas = self.args.gamma ** torch.arange(H, dtype=torch.float64, device=self.device)
                    val_G = F.conv1d(rb.rewards[rows, 0].double().view(1, 1, -1), gammas.view(1, 1, -1)).view(-1).float()

                    # discard any G_vals at boundary / env reset / flagged as OOD by z-score
                    
                    ends = (rb.terminations[rows, 0] | rb.truncations[rows, 0] | ~rb.valid[rows, 0]).double()
                    crosses_end = F.conv1d(ends.view(1, 1, -1), torch.ones(1, 1, H, dtype=torch.float64,
                                                                           device=self.device)).view(-1) > 0
                    j = rows[:W]
                    ds = rb.next_observations[j, 0] - rb.observations[j, 0]
                    flagged = ((ds - self.dyn_mu).abs() / (self.dyn_sd + 1e-8)).amax(-1) > self.args.dyn_zscore_threshold
                    val_obs, val_act = rb.observations[j, 0], rb.actions[j, 0]
                    val_wt = (~flagged & ~crosses_end).float()
                self._meta_val = (val_obs, val_act, val_G, val_wt)
            sim1_mask = torch.zeros(data.observations.shape[0], device=self.device) if is_old is None \
                else is_old.reshape(-1).float()
            inputs = inputs + (sim1_mask, *self._meta_val)
        # record # transitions in a batch from sim 1 vs sim2.
        self.batch_source_rows.append((self.learner_step, self.global_step,
                                       torch.bincount(data.sources.long(), minlength=len(self.rb.source_names))))
        self._last_batch_sources = data.sources  # per-row source labels for td_terms.csv
        self._last_batch_slots = data.slots      # per-row buffer slot for td_terms.csv
        if not self._use_cuda_graph:
            return self._update(*inputs)

        if self._graph is None:
            if self._graph_warmup_left > 0:
                # CUDA graphs need a few eager iterations on a side stream before capture
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    stats = self._update(*inputs)
                torch.cuda.current_stream().wait_stream(side)
                self._graph_warmup_left -= 1
                return stats
            self._static_inputs = [x.clone() for x in inputs]
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                self._static_stats = self._update(*self._static_inputs)
            # capture only records the kernels; the replay below runs this step's update

        for static, x in zip(self._static_inputs, inputs):
            static.copy_(x)
        self._graph.replay()
        return self._static_stats

    def _batch_mean(self, loss_rows, row_w):
        """Mean of the per-row critic loss [n_critics, B] over the batch; weighted by row_w [B] (sum w l / sum w) when
        --sim1_loss_weight != 1, else the plain mean (so default runs are unchanged bit for bit)."""
        if self.args.sim1_loss_weight == 1.0:
            return loss_rows.mean(dim=1)
        return (loss_rows * row_w).sum(dim=1) / row_w.sum()

    def _update(self, s_tm1, a_tm1, rewards, discounts, s_t, noise, subset_idx, row_w, *meta_inputs):
        """One learner update on a sampled batch. No CPU syncs, so it can be captured as a CUDA graph.
        meta_inputs (--meta_bootstrap): sim1_mask (flagged rows), val_obs, val_act, val_G, val_wt (see _learn)."""
        with torch.no_grad():
            # Randomized critic subset in case of ensemble
            if len(self.critics) == 1:
                subset_idx = None

            B = s_tm1.shape[0]
            if B == 0:
                raise RuntimeError("Replay buffer returned an empty batch")
            # the same samples are used to average the target categorical 
            # critic distributions & obtain scalar Q vals for MPO.
            N = self.args.sample_action_num
            D = self.act_dim

            # the collapsed n-step discounted return
            r_t = rewards.squeeze(-1)
            
            target_policy = self.actor_target.forward(s_t)
            # Shape: (N, B, D)
            sampled_actions = target_policy.base_dist.loc + target_policy.base_dist.scale * noise

            tiled_states = (
                s_t.unsqueeze(0)
                .expand(N, -1, -1)
                .reshape(N * B, self.obs_dim)
            )

            flat_actions = sampled_actions.reshape(N * B, D)

        online_policy = self.actor.forward(s_t)

        # bootstrapping coefficient
        pcont_t = (self.args.gamma * discounts).squeeze(-1)
        if self._meta:   # flagged rows: bootstrap coefficient gamma^n * w; the others gamma^n
            sim1_mask, val_obs, val_act, val_G, val_wt = meta_inputs
            meta_w = torch.sigmoid(self.meta_w_logit).detach()
            pcont_orig = pcont_t
            pcont_t = pcont_orig * (1.0 - sim1_mask * (1.0 - meta_w))

        if self.args.critic_type == "categorical":
            # Sample from the target critic(s) and compute the average target distribution
            with torch.no_grad():
                sampled_q_t_distributions = [
                    critic(tiled_states, flat_actions)
                    for critic in self.target_critics
                ]
                num_atoms = sampled_q_t_distributions[0].logits.shape[-1]
                sampled_q_logits = torch.stack([
                    d.logits.reshape(N, B, num_atoms)
                    for d in sampled_q_t_distributions], dim=0)

                # Average the target over the sampled distributions from a subset of critics
                if subset_idx is None:
                    subset_logits = sampled_q_logits
                    subset_atom_values = self.target_critics[0].atom_values
                else:
                    subset_logits = sampled_q_logits[subset_idx]
                    subset_atom_values = self.target_critics[0].atom_values
                sampled_q_logprobs = torch.log_softmax(subset_logits, dim=-1)
                averaged_target_logits = torch.logsumexp(sampled_q_logprobs, dim=(0, 1))

                target_q_distribution = DiscreteValuedDistribution(
                    values=subset_atom_values,
                    logits=averaged_target_logits,
                )
                q_values = torch.stack([
                    d.mean().reshape(N, B)
                    for d in sampled_q_t_distributions], dim=0).mean(dim=0)

            # Cross-entropy loss per critic
            critic_loss_per_critic = torch.stack([
                categorical(
                    q_tm1=critic(s_tm1, a_tm1),
                    r_t=r_t,
                    d_t=pcont_t,
                    q_t=target_q_distribution,
                ).mean()
                for critic in self.critics], dim=0)
        elif self.args.critic_type == "quantile":
            with torch.no_grad():
                num_quantiles = self.args.num_quantiles
                next_quantiles = self.target_critics[0](
                    tiled_states, flat_actions).reshape(N, B, num_quantiles)
                #  for nonparametric q(a|s) in E step of MPO. get q_value for each of N actions
                q_values = next_quantiles.mean(dim=-1) # [N, B]

                # find loss for each of M next actions separately, then average 
                # the losses by multiplying each with the corresponding action's
                # probability
                M = self.args.quantile_target_action_num
                target_quantiles = r_t.unsqueeze(0).unsqueeze(-1) + pcont_t.unsqueeze(0).unsqueeze(-1) * next_quantiles[:M]
            losses = []
            current_quantiles = self.critics[0](s_tm1, a_tm1)
            for n in range(M):                
                loss_n = quantile_huber_loss(
                    current_quantiles,
                    target_quantiles[n],
                    sum_over_quantiles=self.args.sum_over_quantiles,
                    huber_param=self.args.quantile_huber_param,
                )
                losses.append(loss_n)
                # just use one of the sampled a_t+1 from pi_target(s_t+1) to compute target?
                # [B, 201]  -> for 1 action, has 201 quantiles.
                # target_quantiles = r_t.unsqueeze(-1) + pcont_t.unsqueeze(-1) * best_target_quantiles #next_quantiles[0]
            critic_loss_per_critic = torch.stack(losses).mean()
            # critic_loss_per_critic = quantile_huber_loss(
            #     current_quantiles,
            #     target_quantiles,
            #     sum_over_quantiles=self.args.sum_over_quantiles,
            #     huber_param=self.args.quantile_huber_param,
            # )

        else:
            with torch.no_grad():
                sampled_q_t = torch.stack([
                    critic(tiled_states, flat_actions).squeeze(-1).reshape(N, B)
                    for critic in self.target_critics], dim=0)

                # Min over the sampled subset of critics
                if subset_idx is None:
                    q_values_target_calc = sampled_q_t.min(dim=0).values
                else:
                    q_values_target_calc = sampled_q_t[subset_idx].min(dim=0).values

                # Mean over all critics for the Q values in the E-step
                q_values = sampled_q_t.mean(dim=0)

                # Average Q value across the sampled actions
                averaged_q_t = q_values_target_calc.mean(dim=0)

            # Q(s_t, a_t) for EACH online critic in the ensemble
            online_q = torch.stack([
                critic(s_tm1, a_tm1).squeeze(-1) for critic in self.critics], dim=0)

            if self._meta:
                # t = d(critic gradient)/dw. 
                # loss mean 0.5 (Q_i - y_i)^2:  t = -grad_phi mean_i (s_i p_i B_i) Q_i   (one extra backward pass)
                c = (sim1_mask * pcont_orig * averaged_q_t).detach()
                meta_t = torch.autograd.grad(-(c * online_q[0]).mean(), list(self.critics[0].parameters()),
                                             retain_graph=True)
            if self.args.critic_loss == "mse":
                # TD loss: 0.5 * (target - online_q)^2, target = r_t + pcont_t * averaged_q_t
                critic_loss_per_critic, _target, _td_error = td_learning(online_q, r_t, pcont_t, averaged_q_t)
                critic_loss_per_critic = self._batch_mean(critic_loss_per_critic, row_w)
            elif self.args.critic_loss == "huber":
                critic_loss_per_critic, _target, _td_error = huber_td_learning(
                    online_q, r_t, pcont_t, averaged_q_t, huber_param=self.args.huber_param)
                critic_loss_per_critic = self._batch_mean(critic_loss_per_critic, row_w)
        # Scalar objective as a sum over the ensemble of critics
        critic_loss = critic_loss_per_critic.sum()

        with torch.no_grad():
            self.log_eta.clamp_(min=-18.0)
            self.log_alpha_mean.clamp_(min=-18.0)
            self.log_alpha_stddev.clamp_(min=-18.0)
            self.log_alpha.clamp_(min=-18.0)  # if M-step KL is coupled instead
            self.log_beta.clamp_(min=-18.0)  # if M-step uses the L2 constraint instead
            if self._variational == "parametric":
                self.param_log_eta_mu.clamp_(min=-18.0)
                self.param_log_eta_sigma.clamp_(min=-18.0)
        # Transform dual variables from log-space.
        # using softplus instead of exponential for numerical stability
        temperature = F.softplus(self.log_eta) + _MPO_FLOAT_EPSILON
        alpha_mean = F.softplus(self.log_alpha_mean) + _MPO_FLOAT_EPSILON
        alpha_stddev = F.softplus(self.log_alpha_stddev) + _MPO_FLOAT_EPSILON
        alpha = F.softplus(self.log_alpha) + _MPO_FLOAT_EPSILON
        beta = F.softplus(self.log_beta) + _MPO_FLOAT_EPSILON
        if self._variational == "parametric":
            param_eta_mu = F.softplus(self.param_log_eta_mu) + _MPO_FLOAT_EPSILON
            param_eta_sigma = F.softplus(self.param_log_eta_sigma) + _MPO_FLOAT_EPSILON

        # Get online and target means and stddevs in preparation for decomposition.
        target_mu = target_policy.base_dist.loc
        target_sigma = target_policy.base_dist.scale
        online_mu = online_policy.base_dist.loc
        online_sigma = online_policy.base_dist.scale

        if self._variational == "parametric":
            adv = q_values - q_values.mean(dim=0, keepdim=True)                # [N, B]
            log_q = online_policy.log_prob(sampled_actions)                    # [N, B], grad -> theta
            log_p = target_policy.log_prob(sampled_actions)                    # [N, B], no grad
            ratio = torch.exp(log_q - log_p)
            # PPO clipped surrogate (target policy plays the role of pi_old)
            clipped_ratio = torch.clamp(ratio, 1.0 - self._epsilon_clip, 1.0 + self._epsilon_clip)
            loss_policy = -torch.min(ratio * adv, clipped_ratio * adv).mean()
            clip_frac = ((ratio - 1.0).abs() > self._epsilon_clip).float().mean().detach()

            fixed_stddev_distribution = dist.Independent(dist.Normal(online_mu, target_sigma), 1)
            fixed_mean_distribution = dist.Independent(dist.Normal(target_mu, online_sigma), 1)
            
            kl_mean = torch.distributions.kl_divergence(target_policy.base_dist,
                fixed_stddev_distribution.base_dist)  # Shape [B, D].
            kl_stddev = torch.distributions.kl_divergence(target_policy.base_dist,
                fixed_mean_distribution.base_dist)  # Shape [B, D]
            # coupled per-dim KL
            kl_joint = torch.distributions.kl_divergence(target_policy.base_dist,
                online_policy.base_dist)  # Shape [B, D]

            loss_kl_mu, loss_eta_mu = compute_parametric_kl_penalty_and_dual_loss(
                kl_mean, param_eta_mu, self._param_epsilon_mu)
            loss_kl_sigma, loss_eta_sigma = compute_parametric_kl_penalty_and_dual_loss(
                kl_stddev, param_eta_sigma, self._param_epsilon_sigma)
            loss_kl_penalty = loss_kl_mu + loss_kl_sigma
            loss_dual = loss_eta_mu + loss_eta_sigma        # no MPO temperature / M-step alpha
            total_mpo_loss = loss_policy + loss_kl_penalty + loss_dual

        else:
            
            # Compute normalized importance weights, used to compute expectations with
            # respect to the non-parametric policy; and the temperature loss, used to
            # adapt the tempering of Q-values.
            normalized_weights, loss_temperature = compute_weights_and_temperature_loss(
                q_values, self._epsilon, temperature)
        
            # Only for diagnostics: Compute estimated actualized KL between the
            # non-parametric and current target policies. 
            kl_nonparametric = compute_nonparametric_kl_from_normalized_weights(
                normalized_weights)
        
            if self._action_penalization:
                # Project and transform action penalization temperature.
                with torch.no_grad():
                    self.log_penalty_eta.clamp_(min=-18.0)
                penalty_temperature = F.softplus(self.log_penalty_eta) + _MPO_FLOAT_EPSILON
           
                # Compute action penalization cost
                # the cost is zero in the specified action range (but NOT quadratic beyond)
                diff_out_of_bound = sampled_actions - torch.clamp(sampled_actions,self.actor_target.action_low,self.actor_target.action_high)
            
                cost_out_of_bound = -torch.linalg.vector_norm(diff_out_of_bound, dim=-1)

                penalty_normalized_weights, loss_penalty_temperature = compute_weights_and_temperature_loss(
                    cost_out_of_bound, self._epsilon_penalty, penalty_temperature)

                # Only needed for diagnostics: Compute estimated actualized KL between the
                # non-parametric and current target policies.
                penalty_kl_nonparametric = compute_nonparametric_kl_from_normalized_weights(
                    penalty_normalized_weights)

                # Combine normalized weights.
                normalized_weights += penalty_normalized_weights  # pyrefly: ignore[unsupported-operation]
                loss_temperature += loss_penalty_temperature  # pyrefly: ignore[unsupported-operation]
    
            # Decompose the online policy into fixed-mean & fixed-stddev distributions
            # https://arxiv.org/pdf/1812.02256.pdf.
            fixed_stddev_distribution = dist.Independent(dist.Normal(online_mu, target_sigma), 1)
            fixed_mean_distribution = dist.Independent(dist.Normal(target_mu, online_sigma), 1)

            # Compute the decomposed policy losses.
            loss_policy_mean = compute_cross_entropy_loss(
                sampled_actions, normalized_weights, fixed_stddev_distribution)
            loss_policy_stddev = compute_cross_entropy_loss(
                sampled_actions, normalized_weights, fixed_mean_distribution)
        
            kl_mean = torch.distributions.kl_divergence(target_policy.base_dist,
                fixed_stddev_distribution.base_dist)  # Shape [B, D].
            kl_stddev = torch.distributions.kl_divergence(target_policy.base_dist,
                fixed_mean_distribution.base_dist)  # Shape [B, D]
            # Full, coupled per-dim KL between target and online policy
            kl_joint = torch.distributions.kl_divergence(target_policy.base_dist,
                online_policy.base_dist)  # Shape [B, D]

            # M-step cross-entropy, chosen independently of the KL / L2 regularizer below.
            if self._ce_coupling == "decoupled":
                loss_policy = loss_policy_mean + loss_policy_stddev
            else:
                loss_policy = compute_cross_entropy_loss(
                    sampled_actions, normalized_weights, online_policy)

            if self._kl_constraint == "decoupled":
                # Compute mean & stddev separately: alpha-weighted KL-penalty and dual losses
                loss_kl_mean, loss_alpha_mean = compute_parametric_kl_penalty_and_dual_loss(
                    kl_mean, alpha_mean, self._epsilon_mean)
                loss_kl_stddev, loss_alpha_stddev = compute_parametric_kl_penalty_and_dual_loss(
                    kl_stddev, alpha_stddev, self._epsilon_stddev)
                loss_kl_penalty = loss_kl_mean + loss_kl_stddev
                loss_alpha_total = loss_alpha_mean + loss_alpha_stddev
            elif self._kl_constraint == "soft":
                # Soft constraint: decoupled Cross entropy & fixed (non-dual) KL coefficients.
                # "dual_alpha_*"" logs show fixed values
                alpha_mean = F.softplus(torch.full_like(
                    self.log_alpha_mean, self.args.log_alpha_mean_fixed)) + _MPO_FLOAT_EPSILON
                alpha_stddev = F.softplus(torch.full_like(
                    self.log_alpha_stddev, self.args.log_alpha_stddev_fixed)) + _MPO_FLOAT_EPSILON
            
                # Only the KL penalty is used; the dual losses are dropped
                loss_kl_mean, _ = compute_parametric_kl_penalty_and_dual_loss(
                    kl_mean, alpha_mean, self._epsilon_mean)
                loss_kl_stddev, _ = compute_parametric_kl_penalty_and_dual_loss(
                    kl_stddev, alpha_stddev, self._epsilon_stddev)
                loss_kl_penalty = loss_kl_mean + loss_kl_stddev
                loss_alpha_total = torch.zeros((), device=self.device)
            elif self._kl_constraint == "l2":
                # L2 M-step: Gaussian prior N(theta_target, beta^-1 I) on the actor params, i.e. the
                # Fisher in KL ~= 0.5 dtheta^T F dtheta replaced by identity. Constraint
                # 0.5 ||theta - theta_target||^2 <= epsilon_l2 with dual beta.
                l2_dist = 0.5 * sum(
                    torch.sum((p - p_t.detach()) ** 2)
                    for p, p_t in zip(self.actor.parameters(), self.actor_target.parameters()))
                # no separate mean / std dev KL or alpha for l2 regularization
                loss_kl_penalty, loss_alpha_total = compute_parametric_kl_penalty_and_dual_loss(
                    l2_dist.reshape(1, 1), beta, self._epsilon_l2)
            elif self._kl_constraint == "none":
                # Unregularized M-step: cross-entropy only, no KL / L2 trust region and no M-step dual.
                loss_kl_penalty = torch.zeros((), device=self.device)
                loss_alpha_total = torch.zeros((), device=self.device)
            else: # COUPLED mean and stddev KL constraint. 1 dual alpha for each dim.
                # Joint M-step: one per-dim dual alpha constraining the full per-dim KL.
                loss_kl_penalty, loss_alpha_total = compute_parametric_kl_penalty_and_dual_loss(
                    kl_joint, alpha, self._epsilon_kl)

            # Combine losses.
            loss_dual = loss_alpha_total + loss_temperature
            total_mpo_loss = (loss_policy + loss_kl_penalty + loss_dual)
                # DO i i need to do requires grad=True here or anywhere else..
            # critic_trainable_variables = self.__critic_network.trainable_variables

        # record stats
        mean_kl_mean_per_dim = kl_mean.mean(dim=0)
        mean_kl_stddev_per_dim = kl_stddev.mean(dim=0)

        pi_stddev = online_sigma
        pi_stddev_min_per_state = pi_stddev.min(dim=-1).values
        pi_stddev_max_per_state = pi_stddev.max(dim=-1).values

        # Kept as GPU tensors: .item() would sync the GPU on every update.
        # Keys ending in "_" are per-action-dim vectors, expanded by _stats_to_floats.
        policy_stats = {
            # ACME's loss_policy statistic is the complete MPO loss
            "total_mpo_loss": total_mpo_loss.detach().mean(),
            "loss_kl_penalty": loss_kl_penalty.detach().mean(),

            # Q-values: min/max over actions for each state, then average states.
            "q_min": q_values.detach().min(dim=0).values.mean(),
            "q_max": q_values.detach().max(dim=0).values.mean(),

            # Policy exploration
            "pi_stddev_min": pi_stddev_min_per_state.detach().mean(),
            "pi_stddev_max": pi_stddev_max_per_state.detach().mean(),
            "pi_stddev_cond": (pi_stddev_max_per_state / pi_stddev_min_per_state.clamp_min(_MPO_FLOAT_EPSILON)).detach().mean(),
            "pi_stddev_": pi_stddev.detach().mean(dim=0),
        }
        if self._variational == "parametric":
            # Only the parametric E-step duals are used; MPO temperature / M-step alphas are not logged
            policy_stats.update({
                "loss_policy_surrogate": loss_policy.detach().mean(),
                "loss_param_dual": loss_dual.detach().mean(),
                "param_eta_mu": param_eta_mu.detach().mean(),  # pyrefly: ignore[unbound-name]
                "param_eta_sigma": param_eta_sigma.detach().mean(),  # pyrefly: ignore[unbound-name]
                "param_kl_mean_rel": kl_mean.detach().mean() / self._param_epsilon_mu,
                "param_kl_stddev_rel": kl_stddev.detach().mean() / self._param_epsilon_sigma,
                "kl_joint": kl_joint.detach().mean(),
                "ratio_clip_frac": clip_frac,  # pyrefly: ignore[unbound-name]
                "param_eta_mu_": param_eta_mu.detach(),  # pyrefly: ignore[unbound-name]
                "param_eta_sigma_": param_eta_sigma.detach(),  # pyrefly: ignore[unbound-name]
            })
        else:
            policy_stats.update({
                "dual_alpha_mean": alpha_mean.detach().mean(),
                "dual_alpha_stddev": alpha_stddev.detach().mean(),
                "dual_temperature": temperature.detach().mean(),
                "loss_alpha": loss_alpha_total.detach().mean(),  # pyrefly: ignore[unbound-name]
                "loss_temperature": loss_temperature.detach().mean(),  # pyrefly: ignore[unbound-name]
                "loss_policy_cross_entropy": loss_policy.detach().mean(),

                # Relative KL measurements
                "kl_q_rel": kl_nonparametric.detach().mean() / self._epsilon,  # pyrefly: ignore[unbound-name]
                "kl_mean_rel": kl_mean.detach().mean() / self._epsilon_mean,
                "kl_stddev_rel": kl_stddev.detach().mean() / self._epsilon_stddev,

                # per dim vals
                "dual_alpha_mean_": alpha_mean.detach(),
                "dual_alpha_stddev_": alpha_stddev.detach(),
            })
            if self._kl_constraint == "joint":
                policy_stats["dual_alpha"] = alpha.detach().mean()
                policy_stats["kl_joint_rel"] = kl_joint.detach().mean() / self._epsilon_kl
                policy_stats["dual_alpha_"] = alpha.detach()
            if self._kl_constraint == "l2":
                policy_stats["dual_beta"] = beta.detach().mean()
                policy_stats["l2_dist"] = l2_dist.detach()  # pyrefly: ignore[unbound-name]
                policy_stats["l2_rel"] = l2_dist.detach() / self._epsilon_l2  # pyrefly: ignore[unbound-name]
            if self._action_penalization:
                policy_stats["penalty_kl_q_rel"] = (
                    penalty_kl_nonparametric.detach().mean() / self._epsilon_penalty)  # pyrefly: ignore[unbound-name]

        # Compute gradients 
        for optimizer in self.critic_optimizers:
            optimizer.zero_grad()
        self.actor_optimizer.zero_grad()
        self.dual_optimizer.zero_grad()
        if self._variational == "parametric":
            self.parametric_dual_optimizer.zero_grad()

        if self.l2_dual_optimizer is not None:
            self.l2_dual_optimizer.zero_grad()

        critic_loss.backward()   # retain because actor loss shares obs/critic graph? 
        total_mpo_loss.backward()               # policy + KL penalty + dual, one backward
        
        # clip
        for critic, optimizer in zip(self.critics, self.critic_optimizers):
            if self._meta:   
                # <g, t> before clip_grad_norm_ rescales p.grad in place
                meta_dot = sum((p.grad * t).sum() for p, t in zip(critic.parameters(), meta_t))
            if self.args.grad_clip:
                grad_norm = nn.utils.clip_grad_norm_(critic.parameters(), self.args.max_grad_norm)
            optimizer.step()

        meta_stats = {}
        if self._meta:
            # dJ'/dw, J' = weighted mean 0.5 (Q_new(s_j, a_j) - G_j)^2 over the validation rows, Q_new = the critic
            # after the step just taken. Chain rule: dJ'/dw = <dJ'/dphi_new, dphi_new/dw>, and dphi_new/dw = t pushed
            # through clip_grad_norm_ and the Adam step (old params held fixed). Adam moments: by default this step's
            # gradient only (m = b1 m_old + (1-b1) g_c, m_old held fixed); --meta_momentum_trace also carries how the
            # earlier gradients in m_old, v_old depended on w: dm/dw = b1 dm_old/dw + (1-b1) dg_c/dw (same for v).
            critic, opt = self.critics[0], self.critic_optimizers[0]
            params = list(critic.parameters())
            lr, eps, (b1, b2) = opt.param_groups[0]["lr"], opt.param_groups[0]["eps"], opt.param_groups[0]["betas"]
            k = opt.state[params[0]]["step"]
            bc1, sbc2 = 1.0 - b1 ** k, torch.sqrt(1.0 - b2 ** k)
            dphi = []
            for i, (p, t) in enumerate(zip(params, meta_t)):
                gc, m, v = p.grad, opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"]   # after the step
                if self.args.grad_clip:   # g_c = c g, c = M / (|g| + 1e-6) when that is < 1
                    coef = self.args.max_grad_norm / (grad_norm + 1e-6)
                    t = torch.where(coef < 1.0,
                                    coef * t - gc * meta_dot / (grad_norm * (grad_norm + 1e-6)).clamp_min(1e-30), t)
                # Adam: phi_new = phi - lr/bc1 * m / D, D = sqrt(v)/sbc2 + eps; m, v depend on g_c
                u = v.sqrt()
                D = u / sbc2 + eps
                if self.args.meta_momentum_trace:   # d(m/D)/dw = (dm/dw) / D - m (dv/dw) / (2 sbc2 u D^2)
                    tm, tv = self.meta_tm[i], self.meta_tv[i]
                    tm.mul_(b1).add_((1.0 - b1) * t)
                    tv.mul_(b2).add_(2.0 * (1.0 - b2) * gc * t)
                    second = torch.where(u > 0, m * tv / (2.0 * sbc2 * u.clamp_min(1e-30) * D * D), 0.0)
                    dphi.append(-(lr / bc1) * (tm / D - second))
                else:
                    second = torch.where(u > 0, m * (1.0 - b2) * gc / (sbc2 * u.clamp_min(1e-30) * D * D), 0.0)
                    dphi.append(-(lr / bc1) * ((1.0 - b1) / D - second) * t)
            q_val = critic(val_obs, val_act).squeeze(-1)
            val_loss = (val_wt * 0.5 * (q_val - val_G).square()).sum() / val_wt.sum().clamp_min(1.0)
            h = torch.autograd.grad(val_loss, params)
            dJ_dw = sum((hi * di).sum() for hi, di in zip(h, dphi))
            grad = dJ_dw * meta_w * (1.0 - meta_w)   # w.r.t. w_logit
            on = (val_wt.sum() > 0) & (sim1_mask.sum() > 0) & torch.isfinite(grad)
            # Adam step on w_logit (beta1 0.9, beta2 0.999, eps 1e-8); nothing changes when on is False
            k1 = self.meta_k + 1.0
            m1 = 0.9 * self.meta_m + 0.1 * grad
            v1 = 0.999 * self.meta_v + 0.001 * grad * grad
            x1 = self.meta_w_logit - self.args.meta_lr * (m1 / (1.0 - 0.9 ** k1)) / ((v1 / (1.0 - 0.999 ** k1)).sqrt() + 1e-8)
            for old, new in ((self.meta_w_logit, x1), (self.meta_m, m1), (self.meta_v, v1), (self.meta_k, k1)):
                old.copy_(torch.where(on, new, old))
            meta_stats = {"meta_on": on.float(), "meta_w": torch.sigmoid(self.meta_w_logit),
                          "meta_grad_w": torch.where(on, dJ_dw, 0.0).detach(), "meta_val_loss": val_loss.detach(),
                          "meta_val_q_minus_G": ((val_wt * (q_val - val_G)).sum() / val_wt.sum().clamp_min(1.0)).detach(),
                          "meta_val_rows": val_wt.sum(), "meta_flagged_frac": sim1_mask.mean()}

        if self.args.grad_clip:
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.args.max_grad_norm)

        self.actor_optimizer.step()
        self.dual_optimizer.step()
        if self._variational == "parametric":
            self.parametric_dual_optimizer.step()
        if self.l2_dual_optimizer is not None:
            self.l2_dual_optimizer.step()

        # Losses to track.
        fetches = {
            'critic_loss': critic_loss_per_critic.detach().mean(),
            'policy_loss': total_mpo_loss.detach().mean(),

            **policy_stats,
            **meta_stats,
        }
        if self.args.ensemble > 1:
            fetches["critic_loss_"] = critic_loss_per_critic.detach()
        if self.args.critic_type == "scalar":
            # Per-transition TD terms (td_terms.csv): (B,) each, online_q / td_error (E, B)
            fetches.update({
                "td_r_t": r_t.detach(),
                "td_pcont_t": pcont_t.detach(),
                "td_bootstrap": averaged_q_t.detach(),
                "td_online_q": online_q.detach(),
                "td_target": _target.detach(),
                "td_error": _td_error.detach(),
            })
        return fetches

    def _collect_td_terms(self, td, sources, slots=None):
        """One batch of TD terms -> CPU rows for td_terms.csv (only on log_every_n_steps steps)."""
        td = {k: v.float().cpu() for k, v in td.items()}
        src = sources.reshape(-1).long().cpu().tolist()
        # slot + age of each sampled transition, taken now, while the slot still holds it. age = writes since it was
        # added (0 = newest), so it was collected at env step `step - age` no matter what overwrites that slot later:
        # its true return comes from the reward log. Left out when resuming a td_terms.csv started without them.
        extra = [[] for _ in src]
        if getattr(self, "_td_log_slots", False) and slots is not None:
            slot = slots.reshape(-1).long().cpu().tolist()
            extra = [[s, (self.rb.pos - 1 - s) % self.rb.buffer_size] for s in slot]
        r_t = td["td_r_t"].tolist()
        pcont = td["td_pcont_t"].tolist()
        boot = td["td_bootstrap"].tolist()
        q = td["td_online_q"].reshape(-1, len(r_t)).tolist()        # (E, B)
        target = td["td_target"].reshape(-1, len(r_t))[0].tolist()  # same target for every critic
        err = td["td_error"].reshape(-1, len(r_t)).tolist()         # (E, B)
        for i in range(len(r_t)):
            self.td_terms_rows.append(
                [self.global_step, self.learner_step, i, self.rb.source_names[src[i]], r_t[i], pcont[i], boot[i],
                 *(qe[i] for qe in q), target[i], *(ee[i] for ee in err), *extra[i]])

    def _flush_td_terms(self):
        if self.csv_file_td_terms is None or not self.td_terms_rows:
            return
        self.writer_td_terms.writerows(self.td_terms_rows)
        self.csv_file_td_terms.flush()
        self.td_terms_rows = []

    def initialize_logging(self, info, append=False):
        self.start_time = time.time()

        log_dir = os.path.join(self.disk_folder, self.runs_directory, self.run_name)
        
        mode = "a" if append else "w"

        def _check_existing_header(path, fieldnames):
            with open(path, "r", newline="") as f:
                existing = next(csv.reader(f), None)
            if existing is None or existing == list(fieldnames):
                return
            raise ValueError(
                f"Cannot append to {path}: the run is being resumed with different settings than it was started with"
            )

        info_path = os.path.join(log_dir, "info_logs.csv")
        info_has_header = (
            append
            and os.path.exists(info_path)
            and os.path.getsize(info_path) > 0
        )
        self.keys_info = [k for k in info.keys() if not (k.startswith("bodies") or k.startswith("_"))]
        if info_has_header:
            _check_existing_header(info_path, ["step"] + self.keys_info)
        self.csv_file_info = open(os.path.join(log_dir, "info_logs.csv"), mode, newline="")
        self.writer_info = csv.DictWriter(self.csv_file_info, fieldnames=["step"] + self.keys_info)
        if not info_has_header:
            self.writer_info.writeheader()
        
        raw_action_path = os.path.join(log_dir,"raw_actions.csv")
        raw_action_has_header = (
            append
            and os.path.exists(raw_action_path)
            and os.path.getsize(raw_action_path) > 0)
        if raw_action_has_header:
            _check_existing_header(
                raw_action_path,
                ["step"] + [f"action_{i}" for i in range(self.act_dim)],
            )
        self.csv_file_raw_actions = open(raw_action_path,mode,newline="")
        self.writer_raw_actions = csv.writer(self.csv_file_raw_actions)
        if not raw_action_has_header:
            self.writer_raw_actions.writerow(
                ["step"]
                + [f"action_{i}" for i in range(self.act_dim)]
            )
        self.raw_action_buffer = []
        reward_log_env_id = self.args.env_id.replace("/", "_")
        self.reward_tracker = RewardTracker(
            env_dt=self.args.dt,
            env_id=reward_log_env_id,
            log_folder=log_dir,
            time_window=120.0,
        )
        performance_path = os.path.join(log_dir,"performance_variables.csv")
        performance_has_header = (
            append
            and os.path.exists(performance_path)
            and os.path.getsize(performance_path) > 0
        )
        if performance_has_header:
            _check_existing_header(performance_path, ["step"] + self.keys_agent_vars)
        self.csv_file_agent_vars = open(performance_path, mode, newline="")
        self.writer_agent_vars = csv.DictWriter(self.csv_file_agent_vars, fieldnames=["step"] + self.keys_agent_vars)
        if not performance_has_header:
            self.writer_agent_vars.writeheader()

        # batch_sources.csv: one row per learner update, how many of its batch_size sampled transitions came from
        # each XML. Columns: the XMLs the buffer holds (fixed once it is loaded) plus this run's own.
        rows = self.rb.buffer_size if self.rb.full else self.rb.pos
        stored = set(self.rb.source[:rows][self.rb.valid[:rows]].unique().tolist())
        self.batch_source_idx = [i for i in range(len(self.rb.source_names)) if i == self.rb.current_source or i in stored]
        batch_sources_path = os.path.join(log_dir, "batch_sources.csv")
        batch_sources_has_header = (append and os.path.exists(batch_sources_path)
                                    and os.path.getsize(batch_sources_path) > 0)
        if batch_sources_has_header:   # resume: keep the file's columns (a source may have left the buffer since)
            with open(batch_sources_path, newline="") as f:
                existing = next(csv.reader(f))[2:]
            if all(n in self.rb.source_names for n in existing):
                self.batch_source_idx = [self.rb.source_names.index(n) for n in existing]
        batch_sources_header = ["learner_step", "global_step"] + [self.rb.source_names[i] for i in self.batch_source_idx]
        if batch_sources_has_header:
            _check_existing_header(batch_sources_path, batch_sources_header)
        self.csv_file_batch_sources = open(batch_sources_path, mode, newline="")
        self.writer_batch_sources = csv.writer(self.csv_file_batch_sources)
        if not batch_sources_has_header:
            self.writer_batch_sources.writerow(batch_sources_header)
        self.batch_source_rows = []

        # td_terms.csv: every transition of the last learner update on each log_every_n_steps step (scalar critic).
        # target = r_t + pcont_t * bootstrap ; td_error = target - online_q ; critic_loss = mean(0.5 * td_error^2)
        E = self.args.ensemble
        sfx = (lambda n: [n]) if E == 1 else (lambda n: [f"{n}_{e}" for e in range(E)])
        td_header = (["step", "learner_step", "idx", "source", "r_t", "pcont_t", "bootstrap"]
                     + sfx("online_q") + ["target"] + sfx("td_error"))
        td_path = os.path.join(log_dir, "td_terms.csv")
        td_has_header = append and os.path.exists(td_path) and os.path.getsize(td_path) > 0
        self._td_log_slots = True
        if td_has_header:
            with open(td_path, "r", newline="") as f:
                existing = next(csv.reader(f), None)
            # a run started before slot/age were logged keeps its columns when resumed
            self._td_log_slots = existing != td_header
        if self._td_log_slots:
            td_header = td_header + ["slot", "age"]
        if td_has_header:
            _check_existing_header(td_path, td_header)
        self.csv_file_td_terms = open(td_path, mode, newline="")
        self.writer_td_terms = csv.writer(self.csv_file_td_terms)
        if not td_has_header:
            self.writer_td_terms.writerow(td_header)
        self.td_terms_rows = []

        self.info_log_buffer = []
        self.agent_vars_buffer = []

    def log_step(self, global_step, infos, rewards, metrics=None, raw_action=None):
        if self.writer_info is None:
            return

        if "original_reward" in infos:
            tracked_reward = infos["original_reward"][0]
        else:
            tracked_reward = float(rewards.reshape(-1)[0].item())
        self.reward_tracker.update(tracked_reward)
        if raw_action is not None:
            if torch.is_tensor(raw_action):
                raw_action_np = (raw_action.detach().cpu().numpy())
            else:
                raw_action_np = np.asarray(raw_action)
            action_0 = raw_action_np[0]
            self.raw_action_buffer.append([global_step, *action_0.tolist()])
        # Write the accumulated actions only once every save interval.
        if (global_step % self.args.save_every_n_steps == 0
            and self.raw_action_buffer
        ):
            self.writer_raw_actions.writerows(self.raw_action_buffer)
            self.csv_file_raw_actions.flush()
            self.raw_action_buffer.clear()
        if global_step % self.args.log_every_n_steps != 0:
            return

        row = {"step": global_step}
        
        for k in self.keys_info:
            if k in infos:
                row[k] = arr_to_str(infos[k][0])
        
        self.info_log_buffer.append(row)


        if metrics is not None or self.args.eval:
            m = metrics if metrics is not None else {}
            elapsed_time = max(time.time() - self.start_time,1e-8)
            # global_step counts vector-environment steps, so multiply
            # by num_envs to obtain total environment transitions.
            sps = int(global_step * self.envs.num_envs / elapsed_time)
            reward_value = float(rewards.reshape(-1)[0].item())
            agent_vars_row = {
                "step": global_step,
                "critic_loss": m.get("critic_loss"),
                "policy_loss": m.get("policy_loss"),
                "dual_alpha_mean": m.get("dual_alpha_mean"),
                "dual_alpha_stddev": m.get("dual_alpha_stddev"),
                "dual_temperature": m.get("dual_temperature"),
                "loss_alpha": m.get("loss_alpha"),
                "loss_temperature": m.get("loss_temperature"),
                "loss_policy_cross_entropy": m.get("loss_policy_cross_entropy"),
                "loss_kl_penalty": m.get("loss_kl_penalty"),
                "kl_q_rel": m.get("kl_q_rel"),
                "kl_mean_rel": m.get("kl_mean_rel"),
                "kl_stddev_rel": m.get("kl_stddev_rel"),
                "q_min": m.get("q_min"),
                "q_max": m.get("q_max"),
                "pi_stddev_min": m.get("pi_stddev_min"),
                "pi_stddev_max": m.get("pi_stddev_max"),
                "pi_stddev_cond": m.get("pi_stddev_cond"),
                "utd": m.get("utd"),
                "SPS": sps,
                "average_reward_per_second": (self.reward_tracker.average_reward_per_second),
                "reward": reward_value,
                "mean_return": self.reward_tracker.mean_return,
            }
            for idx in range(self.act_dim):
                agent_vars_row[f"dual_alpha_mean_{idx}"] = m.get(f"dual_alpha_mean_{idx}")
                agent_vars_row[f"dual_alpha_stddev_{idx}"] = m.get(f"dual_alpha_stddev_{idx}")
                agent_vars_row[f"pi_stddev_{idx}"] = m.get(f"pi_stddev_{idx}")
            if self._kl_constraint == "joint":
                agent_vars_row["dual_alpha"] = m.get("dual_alpha")
                agent_vars_row["kl_joint_rel"] = m.get("kl_joint_rel")
                for idx in range(self.act_dim):
                    agent_vars_row[f"dual_alpha_{idx}"] = m.get(f"dual_alpha_{idx}")
            if self._kl_constraint == "l2":
                agent_vars_row["dual_beta"] = m.get("dual_beta")
                agent_vars_row["l2_dist"] = m.get("l2_dist")
                agent_vars_row["l2_rel"] = m.get("l2_rel")
            for k in self.keys_agent_vars:
                if k.startswith("meta_"):
                    agent_vars_row[k] = m.get(k)
            
            self.agent_vars_buffer.append(agent_vars_row)

        if global_step % self.args.save_every_n_steps == 0:
            self.reward_tracker.log()
            for row in self.info_log_buffer:
                self.writer_info.writerow(row)
            self.csv_file_info.flush()
            self.info_log_buffer = []

            for row in self.agent_vars_buffer:
                self.writer_agent_vars.writerow(row)
            self.csv_file_agent_vars.flush()
            self.agent_vars_buffer = []
            self._flush_batch_sources()
            self._flush_td_terms()

    def _flush_batch_sources(self):
        """Write the per-update source counts collected since the last flush to batch_sources.csv (one GPU sync)."""
        if self.csv_file_batch_sources is None or not self.batch_source_rows:
            return
        counts = torch.stack([c for _, _, c in self.batch_source_rows]).cpu()[:, self.batch_source_idx].tolist()
        self.writer_batch_sources.writerows(
            [[learner_step, global_step, *c] for (learner_step, global_step, _), c in zip(self.batch_source_rows, counts)])
        self.csv_file_batch_sources.flush()
        self.batch_source_rows = []
    
    def _split_eta_group(self):
        """Move log_eta out of dual_optimizer's first param group into a group of its own (last). Adam's state is
        kept per parameter, so its moments and step count carry over."""
        group = next(g for g in self.dual_optimizer.param_groups if any(p is self.log_eta for p in g["params"]))
        if len(group["params"]) == 1:
            return
        group["params"] = [p for p in group["params"] if p is not self.log_eta]
        self.dual_optimizer.add_param_group({"params": [self.log_eta], "lr": group["lr"]})

    def apply_eta_lr(self):
        """--eta_lr: log_eta gets its own lr; the M-step duals keep --dual_lr (or the lr their checkpoint saved)."""
        if self.args.eta_lr is None:
            return
        if self._graph is not None:
            raise RuntimeError("--eta_lr must be applied before the learner update is captured as a CUDA graph")
        self._split_eta_group()
        for g in self.dual_optimizer.param_groups:
            if any(p is self.log_eta for p in g["params"]):
                g["lr"] = self.args.eta_lr
        for g in self.dual_optimizer.param_groups:
            names = "log_eta" if any(p is self.log_eta for p in g["params"]) else f"{len(g['params'])} M-step duals"
            print(f"[i] dual_optimizer: {names} lr {g['lr']:g}")

    def save_checkpoint(self):
        checkpoint = {
            "actor": self.actor.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "critics": [critic.state_dict() for critic in self.critics],
            "target_critics": [critic.state_dict() for critic in self.target_critics],

            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizers": [optimizer.state_dict() for optimizer in self.critic_optimizers],
            "dual_optimizer": self.dual_optimizer.state_dict(),

            "log_eta": self.log_eta.detach().cpu().clone(),
            "log_alpha_mean": (self.log_alpha_mean.detach().cpu().clone()),
            "log_alpha_stddev": (self.log_alpha_stddev.detach().cpu().clone()),
            "log_alpha": (self.log_alpha.detach().cpu().clone()),
            "log_beta": (self.log_beta.detach().cpu().clone()),
            "log_penalty_eta": (self.log_penalty_eta.detach().cpu().clone()),
            "global_step": self.global_step,
            "learner_step": self.learner_step,
            "target_policy_update_period": (self.target_policy_update_period),
            "target_critic_update_period": (self.target_critic_update_period),
        }
        if self.l2_dual_optimizer is not None:
            checkpoint["l2_dual_optimizer"] = self.l2_dual_optimizer.state_dict()
        if self._variational == "parametric":
            checkpoint["parametric_dual_optimizer"] = self.parametric_dual_optimizer.state_dict()
            checkpoint["param_log_eta_mu"] = self.param_log_eta_mu.detach().cpu().clone()
            checkpoint["param_log_eta_sigma"] = self.param_log_eta_sigma.detach().cpu().clone()
        if len(self.critics) == 1:
            checkpoint["critic"] = checkpoint["critics"][0]
            checkpoint["target_critic"] = checkpoint["target_critics"][0]
            checkpoint["critic_optimizer"] = checkpoint["critic_optimizers"][0]
        # Random generators, simulator/task state and the in-flight episode, so a
        # resume continues exactly where this step left off.
        checkpoint["rng"] = get_rng_state()
        checkpoint["envs"] = snapshot_envs(self.envs._env)
        checkpoint["obs"] = None if self.obs is None else self.obs.detach().cpu()
        checkpoint["pending_autoreset"] = self.pending_autoreset.detach().cpu()
        checkpoint["ep_returns"] = self._ep_returns.copy()
        checkpoint["learner_update_budget"] = self.learner_update_budget
        if self._meta:
            checkpoint["meta"] = {k: getattr(self, f"meta_{k}").detach().cpu().clone() for k in ("w_logit", "m", "v", "k")}
            checkpoint["meta"].update({k: [t.detach().cpu().clone() for t in getattr(self, f"meta_{k}")] for k in ("tm", "tv")})
            # validation set of the current 100-step block, so a resume does not rebuild it one row later
            checkpoint["meta"]["val_block"] = self._meta_val_block
            checkpoint["meta"]["val"] = None if self._meta_val is None else [t.detach().cpu().clone() for t in self._meta_val]
        # z-score stats (refreshed every 100 env steps): without them a resume flags nothing until the next refresh
        checkpoint["dyn_zscore"] = None if self.dyn_mu is None else (self.dyn_mu.detach().cpu().clone(),
                                                                      self.dyn_sd.detach().cpu().clone())
        torch.save(checkpoint, os.path.join(self.weights_folder, f"checkpoint_{self.global_step}.pth"))
        rb_path = os.path.join(self.weights_folder, "replay_buffer.npz")
        if self.args.freeze_buffer:
            # Frozen buffer never changes: save it once (so --resume_in_place still finds it), then skip.
            if not os.path.exists(rb_path):
                self.rb.save(rb_path)
        else:
            self.rb.save(rb_path)
        if self.args.save_rb_ckpt and not self.args.freeze_buffer:
            self.rb.save(os.path.join(self.weights_folder, f"replay_buffer_{self.global_step}.npz"))
        if not self.args.freeze_buffer:
            self.save_overwritten()

    def save_overwritten(self):
        """Append the slots the next save_every_n_steps writes will overwrite to overwritten_buffer.npz, so every
        transition of the run survives somewhere (this file + replay_buffer.npz). step = env step it was collected at."""
        path = os.path.join(self.weights_folder, "overwritten_buffer.npz")
        if getattr(self, "_overwritten", None) is None:   # first call; a resumed run continues its file
            self._overwritten = [dict(np.load(path))] if os.path.exists(path) else []
        rb = self.rb
        idx = (rb.pos + np.arange(self.args.save_every_n_steps)) % rb.buffer_size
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

    def load_checkpoint(self, weights_path, checkpoint_step=None, load_buffer=True):
        weights_path = os.path.abspath(weights_path.rstrip("/"))
        if os.path.basename(weights_path) != "weights_and_args":
            nested = os.path.join(weights_path, "weights_and_args")
            if os.path.isdir(nested):
                weights_path = nested
        checkpoint_files = [f for f in os.listdir(weights_path) if f.endswith(".pth")]
        checkpoint_files.sort(key=lambda x: int(x.split("_")[-1].split(".")[0]))

        if not checkpoint_files:
            raise FileNotFoundError(
                f"No .pth checkpoints in {weights_path}. "
                "--weights_path must be a weights_and_args directory."
            )

        if checkpoint_step is None:
            checkpoint_file = checkpoint_files[-1]
        else:
            checkpoint_file = f"checkpoint_{checkpoint_step}.pth"
            if checkpoint_file not in checkpoint_files:
                available = ", ".join(checkpoint_files)
                raise FileNotFoundError(
                    f"Requested {checkpoint_file}, but it was not found in {weights_path}.\n"
                    f"Available checkpoints: {available}"
                )

        checkpoint_path = os.path.join(weights_path, checkpoint_file)
        print(f"[√] Loading checkpoint file: {checkpoint_path}", flush=True)
        # weights_only=False: the checkpoint also holds numpy RNG and simulator state.
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        
        self.actor.load_state_dict(checkpoint["actor"])
        self.actor_target.load_state_dict(checkpoint["actor_target"])

        def _checked_list(plural, singular, live, what):
            saved = checkpoint[plural] if plural in checkpoint else [checkpoint[singular]]
            if len(saved) != len(live):
                raise ValueError(
                    f"Ensemble size mismatch for {what}: the checkpoint at {checkpoint_path} stores {len(saved)} but this run was saved with --ensemble {len(live)}."
                )
            return saved

        for critic, state_dict in zip(
            self.critics, _checked_list("critics", "critic", self.critics, "critics")
        ):
            critic.load_state_dict(state_dict)
        for target_critic, state_dict in zip(
            self.target_critics,
            _checked_list("target_critics", "target_critic", self.target_critics, "target critics"),
        ):
            target_critic.load_state_dict(state_dict)
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        for optimizer, state_dict in zip(
            self.critic_optimizers,
            _checked_list(
                "critic_optimizers", "critic_optimizer", self.critic_optimizers, "critic optimizers"
            ),
        ):
            optimizer.load_state_dict(state_dict)
        if len(checkpoint["dual_optimizer"]["param_groups"]) == len(self.dual_optimizer.param_groups) + 1:
            self._split_eta_group()   # saved by an --eta_lr run: log_eta already had its own group
        self.dual_optimizer.load_state_dict(checkpoint["dual_optimizer"])
        if self.l2_dual_optimizer is not None and "l2_dual_optimizer" in checkpoint:
            self.l2_dual_optimizer.load_state_dict(checkpoint["l2_dual_optimizer"])
        if self._variational == "parametric" and "parametric_dual_optimizer" in checkpoint:
            self.parametric_dual_optimizer.load_state_dict(checkpoint["parametric_dual_optimizer"])

        with torch.no_grad():
            if "log_eta" in checkpoint:
                self.log_eta.copy_(torch.as_tensor(checkpoint["log_eta"],dtype=self.log_eta.dtype,device=self.device).reshape_as(self.log_eta))
            if "log_alpha_mean" in checkpoint:
                self.log_alpha_mean.copy_(torch.as_tensor(checkpoint["log_alpha_mean"],dtype=self.log_alpha_mean.dtype,device=self.device).reshape_as(self.log_alpha_mean))
            if "log_alpha_stddev" in checkpoint:
                self.log_alpha_stddev.copy_(torch.as_tensor(checkpoint["log_alpha_stddev"],dtype=self.log_alpha_stddev.dtype,device=self.device).reshape_as(self.log_alpha_stddev))
            if "log_alpha" in checkpoint:
                self.log_alpha.copy_(torch.as_tensor(checkpoint["log_alpha"],dtype=self.log_alpha.dtype,device=self.device).reshape_as(self.log_alpha))
            if "log_beta" in checkpoint:
                self.log_beta.copy_(torch.as_tensor(checkpoint["log_beta"],dtype=self.log_beta.dtype,device=self.device).reshape_as(self.log_beta))
            if "log_penalty_eta" in checkpoint:
                self.log_penalty_eta.copy_(torch.as_tensor(checkpoint["log_penalty_eta"],dtype=self.log_penalty_eta.dtype,device=self.device,).reshape_as(self.log_penalty_eta))
            if self._variational == "parametric":
                if "param_log_eta_mu" in checkpoint:
                    self.param_log_eta_mu.copy_(torch.as_tensor(checkpoint["param_log_eta_mu"],dtype=self.param_log_eta_mu.dtype,device=self.device).reshape_as(self.param_log_eta_mu))
                if "param_log_eta_sigma" in checkpoint:
                    self.param_log_eta_sigma.copy_(torch.as_tensor(checkpoint["param_log_eta_sigma"],dtype=self.param_log_eta_sigma.dtype,device=self.device).reshape_as(self.param_log_eta_sigma))
        if self.args.reset_decoupled_kl_duals:
            # Fresh M-step duals: init values, and Adam state zeroed in place (same as a never-stepped
            # Adam; in place so it is safe with capturable / CUDA-graph optimizers).
            with torch.no_grad():
                self.log_alpha_mean.fill_(self._init_log_alpha_mean)
                self.log_alpha_stddev.fill_(self._init_log_alpha_stddev)
            for p in (self.log_alpha_mean, self.log_alpha_stddev):
                for v in self.dual_optimizer.state.get(p, {}).values():
                    if torch.is_tensor(v):
                        v.zero_()
            print(f"[√] Reset decoupled KL duals to init (log_alpha_mean={self._init_log_alpha_mean}, "
                  f"log_alpha_stddev={self._init_log_alpha_stddev}) and cleared their Adam state")
        if self._meta and "meta" in checkpoint:   # a meta run's checkpoint (e.g. its Sim1 phase): w carries over
            with torch.no_grad():
                for k in ("w_logit", "m", "v", "k"):
                    getattr(self, f"meta_{k}").copy_(checkpoint["meta"][k].to(self.device))
                for k in ("tm", "tv"):   # load traces of critic gradients due to adam
                    for t, c in zip(getattr(self, f"meta_{k}"), checkpoint["meta"].get(k, [])):
                        t.copy_(c.to(self.device))
            if checkpoint["meta"].get("val") is not None:   #  load same validation set from the end of sim 1 run. 
                self._meta_val_block = checkpoint["meta"]["val_block"]
                self._meta_val = tuple(t.to(self.device) for t in checkpoint["meta"]["val"])
            print(f"[√] Restored meta state: w = {torch.sigmoid(self.meta_w_logit).item():.6f}")
        if checkpoint.get("dyn_zscore") is not None:   # load z score from sim 1 run.
            self.dyn_mu, self.dyn_sd = (t.to(self.device) for t in checkpoint["dyn_zscore"])
            print("[√] Restored z-score dynamics stats (dyn_mu, dyn_sd)")
        self.global_step = int(checkpoint.get("global_step", 0))
        self.learner_step = int(checkpoint.get("learner_step", 0))
        print(f"[√] Loaded checkpoint from {weights_path}, global_step={self.global_step}")
        self.apply_eta_lr()   # after load_state_dict, which restores the saved lr

        step_buffer_path = os.path.join(weights_path, f"replay_buffer_{self.global_step}.npz")
        buffer_path = (step_buffer_path if os.path.exists(step_buffer_path)
                       else os.path.join(weights_path, "replay_buffer.npz"))
        if not load_buffer:
            print("[i] --no_load_buffer: replay buffer not loaded, starting empty")
        elif os.path.exists(buffer_path):
            self.rb.load(buffer_path, self.device, untagged_source=_xml_of_run(weights_path))
            print(f"[√] Loaded replay buffer {os.path.basename(buffer_path)}")

        # Continue the saved episode. Runs after envs.reset(), so the reset is overwritten.
        if checkpoint.get("envs") is not None and restore_envs(self.envs._env, checkpoint["envs"]):
            self.obs = checkpoint["obs"].to(self.device)
            self.pending_autoreset = checkpoint["pending_autoreset"].to(self.device)
            self._ep_returns = checkpoint["ep_returns"]
            print("[√] Restored simulator and task state")
        if "rng" in checkpoint:
            self.learner_update_budget = checkpoint["learner_update_budget"]
            set_rng_state(checkpoint["rng"])
            print("[√] Restored Python, NumPy, torch and CUDA random states")

    def cleanup(self):
        if self.writer_raw_actions is not None and self.raw_action_buffer:
            self.writer_raw_actions.writerows(self.raw_action_buffer)
            self.csv_file_raw_actions.flush()
            self.raw_action_buffer.clear()
        if self.writer_info is not None and self.info_log_buffer:
            for row in self.info_log_buffer:
                self.writer_info.writerow(row)
            self.csv_file_info.flush()
        if self.writer_agent_vars is not None and self.agent_vars_buffer:
            for row in self.agent_vars_buffer:
                self.writer_agent_vars.writerow(row)
            self.csv_file_agent_vars.flush()
        if self.csv_file_info:
            self.csv_file_info.close()
        if self.csv_file_raw_actions is not None:
            self.csv_file_raw_actions.close()
        if self.csv_file_agent_vars:
            self.csv_file_agent_vars.close()
        self._flush_batch_sources()
        if self.csv_file_batch_sources is not None:
            self.csv_file_batch_sources.close()
        self._flush_td_terms()
        if self.csv_file_td_terms is not None:
            self.csv_file_td_terms.close()
        if self.envs:
            self.envs.close()

def _xml_of_run(folder):
    """The model XML name (no .xml) in folder/args.json, or None: names the transitions of an old, untagged buffer."""
    try:
        with open(os.path.join(folder, "args.json")) as f:
            return os.path.basename(json.load(f)["model_path"]).removesuffix(".xml")
    except (OSError, KeyError, ValueError):
        return None

def _stats_to_floats(stats):
    """GPU stat tensors -> floats; keys ending in "_" become one entry per action dim."""
    out = {}
    for k, v in stats.items():
        v = v.detach().float().cpu()
        if k.endswith("_"):
            for j, x in enumerate(v.reshape(-1).tolist()):
                out[f"{k}{j}"] = x
        else:
            out[k] = v.item()
    return out

def compute_weights_and_temperature_loss(q_values: torch.Tensor, epsilon: float, temperature: nn.Parameter,) -> Tuple[torch.Tensor, torch.Tensor]:
  """Computes normalized importance weights for the policy optimization.

  Args:
    q_values: Q-values associated with the actions sampled from the target
      policy; expected shape [N, B].
    epsilon: Desired constraint on the KL between the target and non-parametric
      policies.
    temperature: Scalar used to temper the Q-values before computing normalized
      importance weights from them. This is really the Lagrange dual variable
      in the constrained optimization problem, the solution of which is the
      non-parametric policy targeted by the policy loss.
  Returns:
    Normalized importance weights, used for policy optimization.
    Temperature loss, used to adapt the temperature.
  """

  # divide Q-values by temp
  tempered_q_values = q_values.detach() / temperature

  # Compute the normalized importance weights (weights of actions that online policy should update toward)
  normalized_weights = F.softmax(tempered_q_values, dim=0).detach()

  # Compute the temperature loss (dual of the E-step optimization problem).
  q_logsumexp = torch.logsumexp(tempered_q_values, dim=0)
  log_num_actions = math.log(q_values.shape[0])
  loss_temperature = epsilon + q_logsumexp.mean() - log_num_actions
  loss_temperature = temperature * loss_temperature

  return normalized_weights, loss_temperature

def compute_cross_entropy_loss(
    sampled_actions: torch.Tensor,
    normalized_weights: torch.Tensor,
    online_policy: dist.Distribution,) -> torch.Tensor:
  """Compute cross-entropy online and the reweighted target policy.

  Args:
    sampled_actions: samples used in the Monte Carlo integration in the policy
      loss. Expected shape is [N, B, ...], where N is the number of sampled
      actions and B is the number of sampled states.
    normalized_weights: target policy multiplied by the exponentiated Q values
      and normalized; expected shape is [N, B].
    online_action_distribution: policy to be optimized.

  Returns:
    loss_policy_gradient: the cross-entropy loss that, when differentiated,
      produces the policy gradient.
  """

  # Compute the M-step loss.
  log_prob = online_policy.log_prob(sampled_actions)

  # Compute the weighted average log-prob using the normalized weights.
  loss_policy_gradient = -torch.sum(log_prob * normalized_weights, dim=0,) #(B,)

  # return the mean loss over batch of states = b
  return loss_policy_gradient.mean(dim=0)

def compute_parametric_kl_penalty_and_dual_loss(
    kl: torch.Tensor,
    alpha: nn.Parameter,
    epsilon: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
  """Computes the KL cost to be added to the Lagragian and its dual loss.

  The KL cost is simply the alpha-weighted KL divergence and it is added as a
  regularizer to the policy loss. The dual variable alpha itself has a loss that
  can be minimized to adapt the strength of the regularizer to keep the KL
  between consecutive updates at the desired target value of epsilon.

  Args:
    kl: KL divergence between the target and online policies.
    alpha: Lagrange multipliers (dual variables) for the KL constraints.
    epsilon: Desired value for the KL.

  Returns:
    loss_kl: alpha-weighted KL regularization to be added to the policy loss.
    loss_alpha: The Lagrange dual loss minimized to adapt alpha.
  """

  # Compute the mean KL over the batch.
  mean_kl = kl.mean(dim=0)  # (D,)

  # actor sees gradients through KL, not alpha
  loss_kl = torch.sum(alpha.detach() * mean_kl)

  # Compute the dual loss.
  loss_alpha = torch.sum(alpha * (epsilon - mean_kl.detach()))

  return loss_kl, loss_alpha

def compute_nonparametric_kl_from_normalized_weights(
    normalized_weights: torch.Tensor) -> torch.Tensor:
    """Returns estimated KL(q || target_policy), shape (B,)
    Estimate the actualized KL between the non-parametric and target policies."""
    num_actions = normalized_weights.shape[0]

    integrand = torch.log(
        num_actions * normalized_weights + _MPO_FLOAT_EPSILON)
    # Return the expectation with respect to the non-parametric policy.
    return torch.sum(normalized_weights * integrand,dim=0,)

def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", type=str, default="mpo_ant")
    parser.add_argument("--runs_directory", type=str, default="runs")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--torch_deterministic", action="store_true", default=False)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--cuda_graph", action=argparse.BooleanOptionalAction, default=True,
                        help="Capture the learner update as a CUDA graph (GPU only)")
    parser.add_argument("--capture_video", action="store_true")
    parser.add_argument("--capture_video_steps", type=int, default=None,
                        help="If set, record capture_video_steps-long clips (see --capture_video_every) "
                             "instead of the recurring save_every_n_steps clips.")
    parser.add_argument("--capture_video_every", type=int, default=None,
                        help="Start a capture_video_steps-long clip every N env steps (default: only at step 0)")
    parser.add_argument("--eval", action="store_true", default=False)
    parser.add_argument("--stochastic_action", "--stochastic-action", action="store_true", default=False,
                        help="Only with --eval: sample actions from the policy instead of taking its mean")
    parser.add_argument("--save_every_n_steps", type=int, default=4000)
    add_dormant_args(parser)   # --dormant_every, --dormant_batch, --dormant_taus
    parser.set_defaults(dormant_every=0)   # dormant logging off by default here; pass --dormant_every N to enable
    parser.add_argument("--record_zero_neurons", action="store_true", default=False,
                        help="every --zero_neurons_every steps, log the dead ReLU neurons of each layer of the online "
                             "actor and critic(s), separately for each source XML in the replay buffer (output 0 on every "
                             "buffer transition from that XML, e.g. Sim1 vs Sim2) to <run>/zero_neurons_by_source.csv")
    parser.add_argument("--zero_neurons_every", type=int, default=4000)
    parser.add_argument("--save_rb_ckpt", action="store_true", default=False,
                        help="Also save replay_buffer_{step}.npz alongside every checkpoint_{step}.pth")
    parser.add_argument("--log_every_n_steps", type=int, default=4000)
    parser.add_argument("--critic_type", type=str, default="scalar", choices=["scalar", "categorical", "quantile"], help="Critic type: scalar MPO, categorical/C51 DMPO, or quantile-regression distributional critic")
    parser.add_argument("--ensemble", type=int, default=1, help="Number of critics in the ensemble, where 1 reproduces the single-critic agent")
    parser.add_argument("--critic_loss", type=str, default="mse", choices=["mse", "huber"],
                        help="Scalar critic TD loss: 0.5*td^2, or Huber with threshold --huber_param")
    parser.add_argument("--huber_param", type=float, default=1.0,
                        help="Huber threshold kappa for --critic_loss huber (scalar critic only)")
    parser.add_argument("--sim1_bootstrap_weight", type=float, default=1.0,
                        help="Multiply the TD bootstrap coefficient (gamma^n * discounts) of sampled transitions from "
                             "--sim1_source_name by this; 1.0 = unchanged, 0.0 = n-step reward only. Sim2 runs only")
    parser.add_argument("--sim1_loss_weight", type=float, default=1.0,
                        help="Weight lambda of flagged (Sim1, see --sim1_detect) rows in the scalar critic TD loss: "
                             "loss = sum_i w_i l_i / sum_i w_i, w_i = lambda for Sim1 rows, 1 otherwise. Targets and actor "
                             "unchanged; 1.0 = plain batch mean. Sim2 runs only")
    parser.add_argument("--sim1_source_name", type=str, default="ant_sim_1",
                        help="Replay-buffer source tag (model XML name) that --sim1_bootstrap_weight applies to")
    parser.add_argument("--sim1_detect", type=str, default="source", choices=["source", "zscore"],
                        help="Which transitions get --sim1_bootstrap_weight. source: the buffer's source tag. zscore: "
                             "no tag; flagged if max_d |ds_d - mu_d| / sd_d > --dyn_zscore_threshold, ds = s' - s, "
                             "mu / sd over the newest --dyn_zscore_window buffer rows (refreshed every 100 env steps)")
    parser.add_argument("--dyn_zscore_threshold", type=float, default=4.0)
    parser.add_argument("--dyn_zscore_window", type=int, default=1000)

    parser.add_argument("--meta_bootstrap", action="store_true")
    parser.add_argument("--meta_lr", type=float, default=1e-4, help="Adam lr of w_logit")
    parser.add_argument("--meta_momentum_trace", action="store_true",
                        help="dJ'/dw also through the critic Adam's moments of earlier updates (decays b1, b2)")
    parser.add_argument("--meta_val_window", type=int, default=1000, help="W: validation rows (before z-score drops)")
    parser.add_argument("--meta_mc_horizon", type=int, default=700,
                        help="H: G = sum_{k<H} gamma^k r_{t+k}; 0.99^700 ~ 9e-4")
    parser.add_argument("--flagged_td_horizon", type=int, default=0,
                        help="If > 0: flagged (Sim1, see --sim1_detect) transitions use this n-step horizon for their "
                             "TD target instead of --td_horizon; unflagged rows keep --td_horizon. 0 = off")

    parser.add_argument(
        "--env_id",
        type=str,
        default="EAnt",
        help="Embodied Ant id (EAnt / SimEmbodiedAnt / HwEmbodiedAnt) or Gymnasium "
             "MuJoCo id (Hopper-v5, Walker2d-v5, Humanoid-v5, Ant-v5, ...)",
    )
    parser.add_argument("--total_timesteps", type=int, default=120_000)
    parser.add_argument("--num_envs", type=int, default=1)

    parser.add_argument("--buffer_size", type=int, default=int(1e6))
    parser.add_argument("--batch_size", type=int, default=256)

    # Categorical distributional critic
    parser.add_argument("--vmin", type=float, default=-500.0,
                        help="Minimum atom value for distributional critic")
    parser.add_argument("--vmax", type=float, default=50.0,
                        help="Maximum atom value for distributional critic")
    parser.add_argument("--num_atoms", type=int, default=101,
                        help="Number of categorical atoms for distributional critic")

    # Quantile-regression distributional critic
    parser.add_argument("--num_quantiles", type=int, default=201,
                        help="Number of learned return quantiles for quantile critic")
    parser.add_argument("--quantile_target_action_num", type=int, default=4,
                        help="Number of sampled next-actions (M) averaged over when computing the quantile critic TD-target loss")
    parser.add_argument("--quantile_huber_param", type=float, default=1.0,
                        help="Huber threshold for quantile regression; 0 uses absolute loss")
    parser.add_argument("--sum_over_quantiles", action=argparse.BooleanOptionalAction, default=True,
                        help="Sum the quantile-huber loss over quantiles before averaging over batch, vs. averaging over both")

    parser.add_argument("--log_interval", type=int, default=100,
                        help="env steps between TensorBoard scalar writes")
    # MPO
    parser.add_argument("--epsilon_eta", type=float, default=1e-1,
                        help="epsilon for E-step temperature dual")
    parser.add_argument("--epsilon_mu_kl", type=float, default=2.5e-3,
                        help="epsilon_mu for M-step mean KL")
    parser.add_argument("--epsilon_sigma_kl", type=float, default=1e-6,
                        help="epsilon_sigma for M-step covariance KL")
    parser.add_argument("--kl_constraint", type=str, default="decoupled", choices=["decoupled", "joint", "soft", "l2", "none"],
                        help="M-step regularizer (CE is set separately by --ce_coupling). 'decoupled': separate per-dim alpha_mu/alpha_sigma; "
                             "'joint': one per-dim alpha on the full per-dim KL; "
                             "'soft': fixed alpha_mu/alpha_sigma (no dual update); "
                             "'l2': one dual beta on 0.5*||theta - theta_target||^2 over actor params; "
                             "'none': CE only, no M-step trust region")
    parser.add_argument("--ce_coupling", type=str, default="decoupled", choices=["decoupled", "coupled"],
                        help="M-step cross-entropy, independent of --kl_constraint: 'decoupled' (mean fit with target stddev, "
                             "stddev fit with target mean) or 'coupled' (full online policy)")

    # if solving soft KL constraint in M-step, dual variables log alpha are fixed. 
    parser.add_argument("--log_alpha_mean_fixed", type=float, default=-17.0,
                        help="fixed log KL coefficient on the mean (only with --kl_constraint soft)")
    parser.add_argument("--log_alpha_stddev_fixed", type=float, default=935.0,
                        help="fixed log KL coefficient on the stddev (only with --kl_constraint soft)")
    # if solving coupled mean & stddev KL constraint in M-step:
    parser.add_argument("--epsilon_kl", type=float, default=2.5e-3,
                        help="per-dim epsilon for the joint M-step KL (only with --kl_constraint joint)")

    # E-step variational distribution: nonparametric (sample weights) or parametric Gaussian q.
    parser.add_argument("--variational_distribution", type=str, default="nonparametric",
                        choices=["nonparametric", "parametric"],
                        help="'nonparametric': softmax(Q/eta) sample weights + M-step fit; "
                             "'parametric': online actor is q, trained with KL(pi_target || q) duals")
    parser.add_argument("--parametric_init_log_eta_mu", type=float, default=10.0,
                        help="init per-dim log eta_mu for the parametric E-step mean KL")
    parser.add_argument("--parametric_init_log_eta_sigma", type=float, default=1000.0,
                        help="init per-dim log eta_sigma for the parametric E-step stddev KL")
    parser.add_argument("--parametric_epsilon_mu", type=float, default=2.5e-3,
                        help="per-dim epsilon_mu for the parametric E-step mean KL")
    parser.add_argument("--parametric_epsilon_sigma", type=float, default=1e-6,
                        help="per-dim epsilon_sigma for the parametric E-step stddev KL")
    parser.add_argument("--epsilon_clip", type=float, default=0.2,
                        help="PPO-style clip on the parametric E-step ratio q/pi_target to [1-eps, 1+eps]")
  
    parser.add_argument("--sample_action_num", type=int, default=64,
                        help="actions sampled per state in E-step")
    # parser.add_argument("--mstep_iteration_num", type=int, default=4,
    #                     help="actor gradient steps per learn() call")
    parser.add_argument("--dual_lr", type=float, default=1e-3)
    parser.add_argument("--eta_lr", type=float, default=None,
                        help="Adam lr for the E-step temperature log_eta only (its own param group of dual_optimizer); "
                             "None: log_eta shares --dual_lr with the M-step duals. Overrides the lr restored from a "
                             "loaded checkpoint (Adam's load_state_dict would otherwise bring back the saved lr)")
   
    parser.add_argument("--grad_clip", action=argparse.BooleanOptionalAction, default=True,
                        help="Clip actor and critic gradient norms to --max_grad_norm (duals are never clipped)")
    parser.add_argument("--max_grad_norm", type=float, default=40.0)

    # true learning start = learning start // num_envs (floor division)
    parser.add_argument("--learning_starts", type=int, default=200)
    parser.add_argument("--policy_lr", type=float, default=3e-4)
    parser.add_argument("--q_lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--actor_net", type=str, default="acme", choices=["acme", "default"],
                        help="'acme': AcmeActor; 'default': Actor (ReLU torso, PyTorch default init, same mean/stddev head math)")
    parser.add_argument("--critic_net", type=str, default="acme", choices=["acme", "default"],
                        help="'acme': Acme critics; 'default': Critic (ReLU torso, PyTorch default init). 'default' needs --critic_type scalar")
    # layer norm arg is only effective with --actor_net default / --critic_net default
    parser.add_argument("--use_layer_norm", action=argparse.BooleanOptionalAction, default=True) 
    parser.add_argument("--clip_action_critic", action=argparse.BooleanOptionalAction, default=True,
                        help="Clamp actions to the action bounds before feeding them to the critic")

    parser.add_argument("--policy_layer_sizes",type=int,nargs="+",default=[256, 256, 256])
    parser.add_argument("--critic_layer_sizes",type=int,nargs="+",default=[512, 512, 256])
    parser.add_argument("--td_horizon", type=int, default=5,
                        help="number of steps collapsed into each replay transition")
    
    parser.add_argument("--checkpoint_step",type=int,default=None,
                            help="Specific checkpoint step to load, e.g. 95000. If omitted, loads latest.")

    parser.add_argument("--target_policy_update_period",type=int,default=100,
                        help="Hard-copy online actor to target actor every N learner updates")
    parser.add_argument("--target_critic_update_period",type=int,default=100,
                        help="Hard-copy online critic to target critic every N learner updates",)
    parser.add_argument("--init_log_temperature", type=float, default=10.0)
    parser.add_argument("--init_log_alpha_mean", type=float, default=10.0)
    parser.add_argument("--init_log_alpha_stddev", type=float, default=1000.0)
    parser.add_argument("--init_log_alpha", type=float, default=10.0,
                        help="init log dual for the coupled mean stddev KL (only with --kl_constraint joint)")
    # if solving the L2 (parameter-space) constraint in M-step:
    parser.add_argument("--epsilon_l2", type=float, default=5e-2,
                        help="bound on 0.5*||theta - theta_target||^2 over actor params (only with --kl_constraint l2)")
    parser.add_argument("--init_log_beta", type=float, default=0.0,
                        help="init log dual for the L2 M-step constraint (only with --kl_constraint l2)")
    parser.add_argument("--reset_decoupled_kl_duals", action="store_true", default=False,
                        help="With --weights_path and --kl_constraint decoupled: after loading, set log_alpha_mean / "
                             "log_alpha_stddev back to --init_log_alpha_mean / --init_log_alpha_stddev and clear their "
                             "Adam state, as an l2 run warm-started from a decoupled checkpoint gets for log_beta. "
                             "Everything else (log_eta included) is still loaded.")

    # Environment.
    parser.add_argument("--dt", type=float, default=0.12)
    parser.add_argument("--hw_config", type=str, default=None)
    parser.add_argument("--render_mode", type=str, default=None)
    parser.add_argument("--terminate_on_upside_down", type=bool, default=True)
    parser.add_argument("--weights_path", type=str, default=None)
    parser.add_argument("--buffer_path", type=str, default=None,
                        help="Start with this replay_buffer.npz preloaded; nothing else is loaded "
                             "(fresh nets/duals/optimizers, global_step 0). Not with --weights_path.")
    parser.add_argument("--no_load_buffer", action="store_true", default=False,
                        help="With --weights_path: load nets, duals, optimizers, step and env state, but start with an "
                             "empty replay buffer. --learning_starts then counts from the loaded step.")
    parser.add_argument("--freeze_buffer", action="store_true", default=False,
                        help="Never add new transitions to the replay buffer; keep training on the buffer "
                             "loaded via --weights_path / --buffer_path (e.g. Sim2 trained on Sim1 data only). "
                             "The buffer is saved once, not at every checkpoint.")
    parser.add_argument("--resume_in_place", action="store_true", default=False)
    parser.add_argument("--task_type", type=str, default="back_and_forth",
                        choices=["forward", "back_and_forth"])
    parser.add_argument("--radius_back_and_forth", type=float, default=0.3)
    parser.add_argument("--origin_back_and_forth", type=float, nargs=2, default=[0.7, -0.25])
    parser.add_argument(
        "--reward_scale",
        type=float,
        default=None,
        help="Reward multiplier (default: 100 for embodied Ant, 1 for Gymnasium envs)",
    )
    parser.add_argument("--model_path", type=str,
                        default="../../sim/assets/open-ant/ant_sim_1.xml")

    parser.add_argument("--samples_per_insert",type=float,default=1536.0,
                        help="Replay samples consumed per valid environment transition")

    parser.add_argument("--action_penalization",action=argparse.BooleanOptionalAction,default=True,
                        help="MO-MPO action penalization for pi-target samples outside bounds")
    parser.add_argument("--epsilon_penalty",type=float,default=1e-3,
                        help="KL constraint for action penalization")

    # actor and critic network initializations
    parser.add_argument("--policy_init_scale", type=float, default=0.7)
    parser.add_argument("--policy_min_scale", type=float, default=1e-4)

    args = parser.parse_args(argv)

    assert args.ensemble >= 1

    return args

def _try_run_git_command(args, cwd):
    try:
        result = subprocess.run(args, cwd=cwd, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, check=True)
        return result.stdout.strip()
    except Exception as e:
        return f"Error: {e}"
 

def save_git_info(output_dir, cwd):
    os.makedirs(output_dir, exist_ok=True)
    # Save git hash
    git_hash = _try_run_git_command(['git', 'rev-parse', 'HEAD'], cwd)
    with open(os.path.join(output_dir, "git_hash.txt"), "w") as f:
        f.write(git_hash + "\n")
    # Save branch name
    git_branch = _try_run_git_command(['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd)
    with open(os.path.join(output_dir, "git_branch.txt"), "w") as f:
        f.write(git_branch + "\n")
    # Save diffs
    git_diff = _try_run_git_command(['git', 'diff'], cwd)
    with open(os.path.join(output_dir, "git_diff.patch"), "w") as f:
        f.write(git_diff)

def scalar_value(value):
    if torch.is_tensor(value):
        return value.detach().reshape(-1)[0].item()
    array = np.asarray(value)
    if array.size == 0:
        return None
    return array.reshape(-1)[0].item()

def main():
    args = parse_args()
    assert args.sim1_loss_weight == 1.0 or args.critic_type == "scalar", "--sim1_loss_weight: scalar critic only"
    assert args.flagged_td_horizon == 0 or args.num_envs == 1, "--flagged_td_horizon: num_envs 1 only"
    set_seed(args.seed,deterministic=args.torch_deterministic)
    seed = args.seed
    args.learning_starts = args.learning_starts//args.num_envs #integer div takes floor

    date = datetime.now().strftime("%Y%m%d-%H%M%S")
    disk_folder = ""
    if args.buffer_path is not None and args.weights_path is not None:
        raise ValueError("--buffer_path is for buffer-only warm starts; --weights_path already loads the buffer")
    if args.no_load_buffer and (args.weights_path is None or args.resume_in_place):
        raise ValueError("--no_load_buffer is for warm starts: needs --weights_path, not --resume_in_place")
    if args.freeze_buffer:
        if args.weights_path is None and args.buffer_path is None:
            raise ValueError("--freeze_buffer needs a loaded buffer: pass --weights_path or --buffer_path")
        if args.no_load_buffer:
            raise ValueError("--freeze_buffer with --no_load_buffer would train on an empty buffer")
    if args.reset_decoupled_kl_duals:
        if args.kl_constraint != "decoupled":
            raise ValueError("--reset_decoupled_kl_duals is only for --kl_constraint decoupled")
        if args.weights_path is None or args.resume_in_place:
            # Resuming a run would reset its duals again mid-training.
            raise ValueError("--reset_decoupled_kl_duals is for warm starts: needs --weights_path, not --resume_in_place")
    if args.resume_in_place:
        if args.weights_path is None:
            raise ValueError("--resume_in_place requires --weights_path")

        weights_path = os.path.abspath(args.weights_path.rstrip("/"))
        if os.path.basename(weights_path) != "weights_and_args":
            raise ValueError("--weights_path must point to the weights_and_args directory ")
        run_dir = os.path.dirname(weights_path)

        args.runs_directory = os.path.dirname(run_dir)
        run_name = os.path.basename(run_dir)

        print(f"[√] Resuming in existing run directory: {run_dir}")
    else:
        os.makedirs(args.runs_directory, exist_ok=True)
        run_name = f"{args.exp_name}_{date}_seed_{args.seed}"
        os.makedirs(os.path.join(args.runs_directory, run_name), exist_ok=True)

    task = None
    print(f"args.env_id: {args.env_id}")
    if args.task_type == "forward":
        task = ForwardTask()
    elif args.task_type == "back_and_forth":
        RADIUS = args.radius_back_and_forth
        ORIGIN = np.array(args.origin_back_and_forth)
        task = BackAndForthTask(radius=RADIUS, origin=ORIGIN)
        print(f"BackAndForthTask: radius={RADIUS}, origin={ORIGIN}")
    else:
        raise ValueError(f"Invalid task type: {args.task_type}")

    raw_env, envs = make_envs(args, task, disk_folder, run_name, runs_directory=args.runs_directory)
    
    print("\n========== LOADED ENVIRONMENT ==========")
    print("env_id:", args.env_id)
    print("observation space:", raw_env.single_observation_space)
    print("action space:", raw_env.single_action_space)
    print("dt:", args.dt)
    agent = MPO(args=args,envs=envs,disk_folder=disk_folder,run_name=run_name,runs_directory=args.runs_directory)
    
    save_git_info(
        os.path.join(args.runs_directory, run_name),
        os.path.dirname(__file__),
    )
    # Reset before loading, so load_checkpoint can restore the saved episode over it.
    obs, info = envs.reset()
    if args.weights_path is not None:
        agent.load_checkpoint(args.weights_path,
            checkpoint_step=args.checkpoint_step,
            load_buffer=not args.no_load_buffer,
        )
        if args.no_load_buffer:   # empty buffer: random actions and no learning for learning_starts steps from here
            args.learning_starts += agent.global_step
            print(f"[i] learning starts after global_step {args.learning_starts}")
        if args.eval:
            agent.global_step = 0
    else:
        agent.apply_eta_lr()   # no checkpoint loaded (load_checkpoint applies it otherwise)
    if args.buffer_path is not None:
        agent.rb.load(args.buffer_path, agent.device, untagged_source=_xml_of_run(os.path.dirname(args.buffer_path)))
        # The env was just reset, so the last Sim1 transition must not chain into the first Sim2 one in n-step returns.
        agent.rb.truncations[(agent.rb.pos - 1) % agent.rb.buffer_size].fill_(True)
        print(f"[√] Loaded replay buffer only: {args.buffer_path} (size {agent.rb.size()})")
    if args.freeze_buffer:
        if agent.rb.size() < agent.batch_size:
            raise RuntimeError(f"--freeze_buffer: loaded buffer has {agent.rb.size()} rows (< batch_size "
                               f"{agent.batch_size}); was replay_buffer.npz missing?")
        print(f"[i] --freeze_buffer: training only on the loaded buffer ({agent.rb.size()} rows), no new inserts")
    print(f"obs space: {envs.observation_space}")
    print(f"act space: {envs.action_space}")
    print(f"device: {envs.device}")
    print(f"num_envs: {envs.num_envs}")

    agent.initialize_logging(info, append=args.resume_in_place)
    
    if args.resume_in_place:
        # RewardTracker has its own counter. Continue it from the last row already
        # written to its CSV (not from agent.global_step) because global_step can
        # include an offset inherited from an earlier phase (e.g. sim1 weights
        # loaded before a continual-learning run), while the CSV's own "step"
        # column is always local to this run.
        reward_csv_path = agent.reward_tracker.csv_path
        last_local_step = 0.0
        if os.path.exists(reward_csv_path):
            with open(reward_csv_path, "r", newline="") as f:
                rows = list(csv.reader(f))
            if len(rows) > 1:
                last_local_step = float(rows[-1][0])
        agent.reward_tracker.step = last_local_step

    # try:
    #     from torch.utils.tensorboard import SummaryWriter
    #     os.makedirs(agent.log_dir, exist_ok=True)
    #     writer = SummaryWriter(agent.log_dir)
    # except ImportError:
    #     writer = None
    #     print("[!] tensorboard not available, printing only")
    writer = None

    #time_start_learning = time.time()
    step_times = []

    try:
        for step in tqdm(range(agent.global_step, args.total_timesteps)):
            time_now = time.time()
            selected_actions = agent.get_action(obs, args.eval)
            next_obs, rewards, terminations, truncations, infos = envs.step(selected_actions)

            if args.eval:
                agent.agent_step_eval(next_obs, rewards, terminations, truncations, infos)
                metrics = None
            else:
                metrics = agent.agent_step(next_obs, selected_actions, rewards, terminations, truncations, infos)
                agent.measure_dormant()   # after this step's learner updates
                agent.record_zero_neurons()

            current_step = agent.global_step
            agent.log_step(current_step, infos, rewards, metrics, raw_action=selected_actions)

            # TENSORBOARD THINGS
            # if writer is not None and current_step % args.log_interval == 0:
            #     writer.add_scalar("reward/mean", float(rewards.mean()), current_step)
            #     if "benchmark_reward" in infos:
            #         writer.add_scalar("reward/benchmark",
            #                             float(np.asarray(infos["benchmark_reward"]).mean()), current_step)
            #     writer.add_scalar("perf/buffer_size", agent.rb.size(), current_step)
            # if metrics is not None:
            #     for k, v in metrics.items():
            #         if isinstance(v, (int, float)):
            #             writer.add_scalar(f"agent/{k}", v, agent.learner_step)
    
            # checkpoints (<run_dir>/weights_and_args) 
            if (not args.eval and current_step % args.save_every_n_steps == 0):
                agent.save_checkpoint()
                if writer is not None:
                    writer.flush()
            step_times.append(f"{current_step},{time.time() - time_now}\n")

        # with open(os.path.join(args.runs_directory, run_name, "step_times.csv"), "w") as f:
        #     f.writelines(step_times)
    finally:
        step_times_mode = "a" if args.resume_in_place else "w"

        with open(os.path.join(args.runs_directory,run_name,"step_times.csv"),step_times_mode) as f:
            f.writelines(step_times)

        if not args.eval:
            agent.save_checkpoint()

        if writer is not None:
            writer.close()
    
    agent.cleanup()
if __name__ == "__main__":
    main()
