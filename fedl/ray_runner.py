"""Part 1.2: client updates in parallel with Ray Core actors.

One ClientActor per client selected in a round. The actors are created at the start of the round and
killed after their update has been collected, so only m actors exist at any time.
Each actor gets 1 CPU and 1/m of the single visible GPU (m = 4 -> 0.25 GPU each).
A client's data goes into the object store once at start-up; an actor only ever receives the
references of its own client's data (no data sharing between clients).
"""
import os
import time

import numpy as np
import ray
import torch

from .common import ROOT, sub_seed


@ray.remote
class ClientActor:
    def __init__(self, k, X, y, use_gpu):
        from .common import set_deterministic, make_model
        set_deterministic()
        if use_gpu and not torch.cuda.is_available():
            raise RuntimeError("actor was given a GPU but CUDA is not available inside the actor")
        self.device = torch.device("cuda:0" if use_gpu else "cpu")
        self.k = k
        self.X = torch.as_tensor(np.array(X), device=self.device)
        self.y = torch.as_tensor(np.array(y), dtype=torch.long, device=self.device)
        self.model = make_model(self.device)
        self.t_created = time.time()

    def train(self, w, rnd, cfg):
        from .fedavg import local_update
        t0 = time.time()
        fresh = cfg.get("noise_mode") == "fresh"
        wk, l0, l1 = local_update(self.model, torch.as_tensor(w, device=self.device), self.X, self.y,
                                  cfg["E"], cfg["B"], cfg["lr"], sub_seed(cfg["seed"], rnd, self.k),
                                  fresh_b=cfg["b"] if fresh else 0.0)
        return dict(k=self.k, w=wk.cpu(), n=len(self.y), loss_first=l0, loss_last=l1,
                    t_created=self.t_created, t0=t0, t1=time.time(), pid=os.getpid(),
                    gpu_ids=[str(g) for g in ray.get_gpu_ids()])


class RayExecutor:
    def __init__(self, split, cfg, use_gpu, m, num_cpus=None, count_actors=False):
        if not ray.is_initialized():
            ray.init(num_cpus=num_cpus or max(m, 4), num_gpus=1 if use_gpu else 0,
                     include_dashboard=False, log_to_driver=True,
                     runtime_env={"env_vars": {"PYTHONPATH": ROOT, "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                                               "OMP_NUM_THREADS": "1"}})
        self.cfg, self.use_gpu, self.m = cfg, use_gpu, m
        self.gpu_frac = (1.0 / m) if use_gpu else 0
        key = "Xtr_clean" if cfg.get("noise_mode") == "fresh" else "Xtr"
        # each client's data is put in the object store once; actor k only receives refs to client k's data
        self.refs = [(ray.put(c[key]), ray.put(c["ytr"])) for c in split]
        self.count_actors = count_actors
        self.log = []   # per round: timings, pids, live actor counts

    def _alive(self):
        # GCS actor table (no dashboard needed): number of ClientActor instances currently ALIVE
        from ray._private.state import actors
        return sum(1 for a in actors().values()
                   if a.get("State") == "ALIVE" and "ClientActor" in str(a.get("ActorClassName", "")))

    def __call__(self, w, selected, rnd):
        t_round = time.time()
        alive_before = self._alive() if self.count_actors else None
        w_ref = ray.put(w.detach().cpu())
        actors = [ClientActor.options(num_cpus=1, num_gpus=self.gpu_frac).remote(int(k), *self.refs[k], self.use_gpu)
                  for k in selected]
        futs = [a.train.remote(w_ref, rnd, self.cfg) for a in actors]
        out = ray.get(futs)   # order of `out` = order of submission; aggregation sorts by client id anyway
        alive_during = self._alive() if self.count_actors else None
        for a in actors:
            ray.kill(a)
        del actors
        self.log.append(dict(round=rnd, t_round0=t_round, t_round1=time.time(), alive_before=alive_before,
                             alive_during=alive_during,
                             clients=[dict(k=o["k"], pid=o["pid"], gpu=o["gpu_ids"], t_created=o["t_created"],
                                           t0=o["t0"], t1=o["t1"]) for o in out]))
        return out

    def close(self):
        ray.shutdown()
