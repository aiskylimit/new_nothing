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
  amtl:  Achievement-based MTL (Yun and Cho, ICCV 2023), after the authors' code (github.com/samsung/
         Achievement-based-MTL, core/losses/multi_task/accuracy_based.py, AMTLG = their "amtl"): potential
         P_k = the single-task (here: teacher) dev score of task k times 1 + margin; after every dev
         evaluation the task's dev score goes into an EMA a_k (momentum 0.1, the first score taken as is),
         w = softmax_k((1 - a_k / P_k) ** focusing) over all tasks, uniform before the first evaluation;
         loss = prod_k L_k ** w_k, a weighted geometric mean. Two changes: the authors take the score of
         the test loader, here the dev split; and 1 - a_k / P_k is clamped at 0 (the authors square a
         negative base once a task beats P_k, so that task would get a larger weight). The product runs
         over the tasks present in the micro-batch, with their weights rescaled to sum to 1.
--mto none (default) leaves the old loss alone: one token mean over the whole batch, so a task's weight is
its share of the batch's answer tokens."""
import os
import re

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


def teacher_potential(args, task_of):
    """amtl potentials {task: teacher dev score in [0, 1]}: --amtl-potential "ee=76.2,ner=89.4,re=45.0"
    (dev scores in %, as the logs print them), else read from the teachers' logs: each --teacher-peft-paths
    LoRA dir is <settings>/<step>, and the last "BEST dev ... | score s" line of <settings>/log.txt (after
    its last "EXP at" header) is the score tools/best_lora.py picked that LoRA by. A task with several
    teachers (general_domain) gets their mean, as the task's dev score is the mean of its datasets' scores.
    task_of: {source dataset: task} of the train rows."""
    if args.amtl_potential is not None:
        pot = {}
        for item in args.amtl_potential.split(","):
            t, s = item.split("=", 1)
            pot[t.strip()] = float(s) / 100
        return pot
    assert args.teacher_peft_paths is not None, "--mto amtl without teachers needs --amtl-potential"
    scores = {}
    for name, path in (item.split("=", 1) for item in args.teacher_peft_paths.split(",")):
        log = os.path.join(os.path.dirname(path.strip().rstrip("/")), "log.txt")
        text = open(log, encoding="utf-8").read()
        text = text[text.rfind(" EXP at "):]
        best = re.findall(r"^BEST dev epoch \d+ \| score ([\d.]+)", text, re.M)
        assert best, f"{log}: no BEST dev line, give --amtl-potential"
        scores.setdefault(task_of[name.strip()], []).append(float(best[-1]) / 100)
    return {t: sum(s) / len(s) for t, s in scores.items()}


def teacher_dataset_scores(args, split):
    """{source dataset: its teacher's F1 on split (dev or test), in [0, 1]}, for --kd-gap. Each --teacher-peft-paths
    LoRA dir is <settings>/<step>; in <settings>/log.txt (after its last "EXP at" header) the epoch of the last
    "BEST dev" line is the one tools/best_lora.py picked, and that epoch's "RESULT <split> epoch e | <dataset> |"
    line holds the score. Its first metric is the one the dev score uses: trigger (EE), entity (NER), triple (RE)."""
    scores = {}
    for name, path in (item.split("=", 1) for item in args.teacher_peft_paths.split(",")):
        name = name.strip()
        log = os.path.join(os.path.dirname(path.strip().rstrip("/")), "log.txt")
        text = open(log, encoding="utf-8").read()
        text = text[text.rfind(" EXP at "):]
        best = re.findall(r"^BEST dev epoch (\d+) \|", text, re.M)
        assert best, f"{log}: no BEST dev line"
        f1 = re.findall(rf"^RESULT {split} epoch {best[-1]} \| {re.escape(name)}\s*\| \w+ P [\d.]+ R [\d.]+ F1 ([\d.]+)",
                        text, re.M)
        assert f1, f"{log}: no {split} result of {name} at epoch {best[-1]}"
        scores[name] = float(f1[-1]) / 100
    return scores


class GapKD:
    """--kd-gap: one KD ratio per source dataset (= per teacher) instead of --kd-ratio for every row. Until the first
    evaluation every dataset has --kd-ratio. After each evaluation, with S_k the student's F1 on dataset k and T_k
    its teacher's, both on the --kd-gap split:
        g_k = max(0, (T_k - S_k) / T_k),   kd_k = min + (max - min) * min(1, g_k / ref)
    so a dataset the student is still far from gets the teacher's distribution more, one it has caught up with
    leans on the gold labels. Row i's loss is (1 - kd_k) CE + kd_k KD (span_finetune.py, as token weights)."""

    def __init__(self, args, datasets):
        self.split = args.kd_gap
        self.lo, self.hi, self.ref = args.kd_gap_min, args.kd_gap_max, args.kd_gap_ref
        self.teacher = teacher_dataset_scores(args, self.split)
        self.kd = {d: args.kd_ratio for d in sorted(datasets)}

    def update(self, scores):
        """scores = {dataset: the student's F1 in [0, 1]} on the --kd-gap split; returns a log line. A split cut
        to a few rows (SMOKE=1) can miss datasets: their KD ratio stays."""
        parts = []
        for d in self.kd:
            if d not in scores:
                parts.append(f"{d} no score, kd {self.kd[d]:.3f}")
                continue
            gap = max(0.0, (self.teacher[d] - scores[d]) / self.teacher[d])
            self.kd[d] = self.lo + (self.hi - self.lo) * min(1.0, gap / self.ref)
            parts.append(f"{d} {self.split} {100 * scores[d]:.2f} teacher {100 * self.teacher[d]:.2f} "
                         f"gap {gap:.3f} kd {self.kd[d]:.3f}")
        return "kd gap | " + " | ".join(parts)

    def token_weights(self, datasets, label):
        """each label token's KD weight: the KD ratio of its row's dataset, 0 where the label is -100"""
        w = torch.tensor([self.kd[d] for d in datasets], device=label.device, dtype=torch.float)
        return w.unsqueeze(1) * (label != -100)


class TaskWeighting:
    def __init__(self, args, tasks, device, params=None, potential=None):
        """params: the trained parameters, for the task gradients of nashmtl and fairgrad;
        potential: {task: teacher dev score in [0, 1]}, for amtl"""
        assert args.mto in ("equal", "famo", "amtl") + GRAD_MODES, args.mto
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
        if self.mode == "amtl":
            # the dev scores come from rank 0's scoring only: every run here uses one GPU
            assert dist.get_world_size() == 1, "--mto amtl runs on one GPU"
            assert potential is not None, "--mto amtl is in span_finetune.py only"
            assert set(potential) == set(self.tasks), f"amtl potentials {potential} for tasks {self.tasks}"
            self.potential = {t: potential[t] * (1 + args.amtl_margin) for t in self.tasks}
            self.focusing = args.amtl_focusing
            self.kpi = {}                                       # EMA of each task's dev score
            self.w = {t: 1 / len(self.tasks) for t in self.tasks}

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
        if self.mode == "amtl":
            s = sum(self.w[t] for t in present)
            return {t: self.w[t] / s for t in present}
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
        if self.mode == "amtl":
            loss = 1.0
            for t in losses:
                loss = loss * losses[t] ** z[t]
            return loss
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
        """equal, nashmtl, fairgrad, amtl: nothing to learn after the step, only drop the step's losses"""
        self.prev = {}

    def update_achievement(self, scores):
        """amtl, after a dev evaluation: scores = {task: dev score in [0, 1]}; returns a log line. A dev split
        cut to a few rows (SMOKE=1, --dev-num 16) can miss tasks: their EMA stays, and the weights stay until
        every task has a score."""
        for t in scores:
            self.kpi[t] = scores[t] if t not in self.kpi else 0.1 * scores[t] + 0.9 * self.kpi[t]
        if set(self.kpi) != set(self.tasks):
            return f"amtl | dev scores only for {sorted(scores)}, weights unchanged"
        raw = torch.tensor([max(0.0, 1 - self.kpi[t] / self.potential[t]) ** self.focusing for t in self.tasks])
        self.w = dict(zip(self.tasks, F.softmax(raw, -1).tolist()))
        return "amtl | " + " | ".join(f"{t} dev {100 * scores.get(t, float('nan')):.2f} ema {100 * self.kpi[t]:.2f} "
                                      f"potential {100 * self.potential[t]:.2f} w {self.w[t]:.3f}" for t in self.tasks)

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
