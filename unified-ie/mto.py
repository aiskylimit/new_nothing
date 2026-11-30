"""Task weighting for the multi-task students (--mto). The batch loss is split by task (the rows' "task"
field: ee, ner, re). Each task's loss is computed on that task's rows alone, so it is a token mean over
those rows only, and the task losses are combined:
  equal: plain mean over the tasks present in the micro-batch
  famo:  FAMO (Liu et al., NeurIPS 2023), after the authors' code (github.com/Cranial-XIX/FAMO,
         methods/weight_methods.py): one logit per task, loss = sum_k z_k log L_k / c with z = softmax and
         c = sum_k z_k / L_k, so task k's gradient is scaled by z_k / (c L_k). After each optimizer step the
         same batch is scored again and the logits move toward the tasks whose log loss fell least.
  nashmtl: Nash-MTL (Navon et al., ICML 2022), after the authors' code (github.com/AvivNavon/nash-mtl,
         methods/weight_methods.py, NashMTL): the gradient g_k of each task's loss over all trained
         parameters, Gram matrix G = [g_i . g_j] scaled to unit Frobenius norm, weights alpha > 0 with
         G alpha = 1 / alpha, loss = sum_k alpha_k L_k. The authors reach that point with up to 20 convex
         sub-problems in cvxpy, warm-started from the last weights; cvxpy is not in the venv, so scipy's
         least_squares solves the same equation here, also warm-started from each task's last weight.
  fairgrad: FairGrad (Ban and Ji, ICML 2024), after the authors' code (github.com/OptMN-Lab/fairgrad,
         FairGrad): same task gradients, unscaled Gram matrix, w > 0 with G w = w^(-1/alpha) by
         least_squares from w = 1/K (alpha = --fairgrad-alpha; alpha 1 is the Nash-MTL condition).
  nashmtl and fairgrad take one backward pass per task present in the micro-batch on top of the usual one,
  and set new weights every micro-batch (the authors: every batch).
--mto none (default) leaves the old loss alone: one token mean over the whole batch, so a task's weight is
its share of the batch's answer tokens."""
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from scipy.optimize import least_squares

GRAD_MODES = ("nashmtl", "fairgrad")


def task_rows(tasks, device):
    """{task: LongTensor of the micro-batch rows of that task}, tasks in sorted order"""
    rows = {}
    for i, t in enumerate(tasks):
        rows.setdefault(t, []).append(i)
    return {t: torch.tensor(r, device=device) for t, r in sorted(rows.items())}


def gram(losses, params):
    """[g_i . g_j] of the gradients of the losses over params (float64 numpy); the graph is kept for the
    backward pass of the weighted loss"""
    grads = [torch.autograd.grad(l, params, retain_graph=True, allow_unused=True) for l in losses]
    G = np.zeros((len(losses), len(losses)))
    for i in range(len(losses)):
        for j in range(i, len(losses)):
            G[i, j] = G[j, i] = sum(float(torch.dot(a.float().flatten(), b.float().flatten()))
                                    for a, b in zip(grads[i], grads[j]) if a is not None and b is not None)
    return G


class TaskWeighting:
    def __init__(self, args, tasks, device, params=None):
        """params: the trained parameters, for the task gradients of nashmtl and fairgrad"""
        assert args.mto in ("equal", "famo") + GRAD_MODES, args.mto
        assert len(tasks) > 1, f"--mto {args.mto} needs rows of several tasks, the train rows have {tasks}"
        self.mode = args.mto
        self.tasks = sorted(tasks)
        self.prev = {}     # this optimizer step's task losses before the update, one per micro-batch
        self.cache = []    # this step's micro-batches, scored again after the update (FAMO)
        self.logged = {}   # task losses since the last log line
        if self.mode == "famo":
            # the logits would drift apart across processes: every run here uses one GPU
            assert dist.get_world_size() == 1, "--mto famo runs on one GPU"
            self.logits = torch.zeros(len(self.tasks), device=device, requires_grad=True)
            self.opt = torch.optim.Adam([self.logits], lr=args.famo_lr, weight_decay=args.famo_gamma)
        if self.mode in GRAD_MODES:
            # each process would solve for its own weights: every run here uses one GPU
            assert dist.get_world_size() == 1, f"--mto {self.mode} runs on one GPU"
            self.params = [p for p in params if p.requires_grad]
            self.fair_alpha = args.fairgrad_alpha
            self.last = {t: 1.0 for t in self.tasks}   # Nash-MTL warm start (the authors start at 1)
            self.wlog = {}                              # weights since the last log line

    def solve(self, G, present):
        """task weights from the Gram matrix of the present tasks' gradients"""
        if self.mode == "nashmtl":
            norm = np.linalg.norm(G)
            if not np.isfinite(norm) or norm == 0:
                return np.array([self.last[t] for t in present])
            A, power, x0 = G / norm, 1.0, np.array([self.last[t] for t in present])
        else:
            A, power, x0 = G, 1 / self.fair_alpha, np.ones(len(present)) / len(present)
        x = least_squares(lambda x: A @ x - np.power(1 / x, power), x0, bounds=(0, np.inf)).x
        if not np.all(np.isfinite(x)):   # the authors keep the last weights when the solver fails
            x = np.array([self.last[t] for t in present])
        if self.mode == "nashmtl":
            self.last.update(zip(present, x.tolist()))
        return x

    def weights(self, present):
        """{task: weight} over the tasks present in a micro-batch, summing to 1 (equal, famo); nashmtl and
        fairgrad: the mean weight of each task since the last log line"""
        if self.mode == "equal":
            return {t: 1 / len(present) for t in present}
        if self.mode in GRAD_MODES:
            return {t: float(np.mean(self.wlog[t])) if self.wlog.get(t) else float("nan") for t in present}
        idx = torch.tensor([self.tasks.index(t) for t in present], device=self.logits.device)
        z = F.softmax(self.logits.detach()[idx], -1)
        return dict(zip(present, z))

    def combine(self, losses):
        """losses = {task: loss of that task's rows}; returns the micro-batch loss to backpropagate"""
        for t, l in losses.items():
            self.prev.setdefault(t, []).append(l.detach())
            self.logged.setdefault(t, []).append(l.detach())
        if self.mode in GRAD_MODES:
            present = sorted(losses)
            w = self.solve(gram([losses[t] for t in present], self.params), present)
            for t, x in zip(present, w):
                self.wlog.setdefault(t, []).append(float(x))
            return sum(float(x) * losses[t] for t, x in zip(present, w))
        z = self.weights(sorted(losses))
        if self.mode == "equal":
            return sum(z[t] * losses[t] for t in losses)
        D = {t: losses[t] + 1e-8 for t in losses}
        c = sum(z[t] / D[t].detach() for t in losses)
        return sum(z[t] * D[t].log() for t in losses) / c

    def update(self, curr):
        """FAMO, after the optimizer step: curr = {task: [loss of each of this step's micro-batches, scored
        again with the updated model]}. Tasks missing from the step are left out of the softmax."""
        present = [t for t in self.tasks if t in self.prev and t in curr]
        delta = torch.stack([(torch.stack(self.prev[t]).mean() + 1e-8).log() - (torch.stack(curr[t]).mean() + 1e-8).log()
                             for t in present])
        idx = torch.tensor([self.tasks.index(t) for t in present], device=self.logits.device)
        with torch.enable_grad():
            d = torch.autograd.grad(F.softmax(self.logits[idx], -1), self.logits, grad_outputs=delta.detach())[0]
        self.opt.zero_grad()
        self.logits.grad = d
        self.opt.step()
        self.prev = {}

    def end_step(self):
        """equal, nashmtl, fairgrad: nothing to learn after the step, only drop the step's losses"""
        self.prev = {}

    def log_line(self):
        """mean task losses since the last call and the current weights over all tasks"""
        z = self.weights(self.tasks)
        parts = []
        for t in self.tasks:
            loss = torch.stack(self.logged[t]).mean().item() if t in self.logged else float("nan")
            parts.append(f"{t} loss {loss:.4f} w {float(z[t]):.3f}")
        self.logged = {}
        if self.mode in GRAD_MODES:
            self.wlog = {}
        return f"mto {self.mode} | " + " | ".join(parts)
