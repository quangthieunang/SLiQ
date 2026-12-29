import logging
import numpy as np
import torch
from torch import nn
from tqdm import tqdm
from torch import optim
from torch.nn import functional as F
from torch.utils.data import DataLoader
from utils.inc_net import QuanAdapterNet
from models.base import BaseLearner
from utils.toolkit import tensor2numpy, count_parameters_breakdown, make_loader
from torch.distributions.multivariate_normal import MultivariateNormal
from backbone.paper_qkd import TaskInteractionDistillation, sparsity_regularization
from backbone.stiefel_adapter import stiefel_param_filter
import os
import time
num_workers = 8

# where save_full_checkpoint puts the CA class statistics (cls_/ref_cls_ mean + cov)
CA_STATS_MODES = ("inline", "separate", "none")


def ca_stats_mode(value):
    """``save_ca_stats``: "inline" (default: inside the checkpoint, as before), "separate"
    (``ca_stats_<name>.pt`` next to it) or "none"; ``True`` / ``False`` = inline / none."""
    if value is None or value is True:
        return "inline"
    if value is False:
        return "none"
    mode = str(value).lower()
    if mode not in CA_STATS_MODES:
        raise ValueError(f"save_ca_stats must be one of {CA_STATS_MODES} or a bool, got {value!r}")
    return mode


def ca_stats_path(ckpt_path):
    """``.../final_seed1993.pt`` -> ``.../ca_stats_seed1993.pt``."""
    folder, name = os.path.split(ckpt_path)
    if name.startswith("final_"):
        name = name[len("final_"):]
    return os.path.join(folder, "ca_stats_" + name)


class OffloadedGaussian:
    """``N(mean, L L^T)`` whose ``[d, d]`` Cholesky factor stays in CPU RAM.

    ``sample`` copies ``L`` to the mean's device for that draw only.  ``L`` is the
    ``torch.linalg.cholesky`` of the covariance computed on that device, so the
    draws equal ``MultivariateNormal(mean, cov).sample`` bit for bit (same RNG use).
    """
    __slots__ = ("mean", "scale_tril")

    def __init__(self, mean, cov):
        self.mean = mean
        self.scale_tril = torch.linalg.cholesky(cov).cpu()

    def sample(self, sample_shape=torch.Size()):
        L = self.scale_tril.to(self.mean.device)
        return MultivariateNormal(self.mean, scale_tril=L, validate_args=False).sample(sample_shape)


def _head_param_groups(named_params, lr, weight_decay):
    """One group for the classifier, plus one without weight decay for the learnable scale of
    a cosine head (decay would pull it towards 0).  A linear head has no scale: one group."""
    scale, rest = [], []
    for name, p in named_params:
        (scale if name == 'head.scale' or name.endswith('.head.scale') else rest).append(p)
    groups = [{'params': rest, 'lr': lr, 'weight_decay': weight_decay}]
    if scale:
        groups.append({'params': scale, 'lr': lr, 'weight_decay': 0.0})
    return groups


def prototype_push_loss(features, old_means_norm, margin):
    """Hinge on the cosine between a feature and its nearest old class mean.

    ``features`` [B, d]; ``old_means_norm`` [C_old, d], L2-normalised, no gradient.
    Returns (loss, max_cos_old [B]).
    """
    f_norm = F.normalize(features.float(), p=2, dim=-1, eps=1e-8)
    sim_old = torch.matmul(f_norm, old_means_norm.float().T)
    max_sim_old = sim_old.max(dim=-1).values
    return F.relu(max_sim_old - margin).mean(), max_sim_old


class CompositeOptimizer(optim.Optimizer):
    """Drives several optimizers through one ``param_groups`` view so a single
    LR scheduler / ``step`` / ``zero_grad`` call works for all of them."""

    def __init__(self, optimizers):
        self.optimizers = list(optimizers)
        self.param_groups = [g for o in self.optimizers for g in o.param_groups]
        self.defaults = {}
        self.state = {}

    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for o in self.optimizers:
            o.step()
        return loss

    def zero_grad(self, set_to_none=True):
        for o in self.optimizers:
            o.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return {"optimizers": [o.state_dict() for o in self.optimizers]}

    def load_state_dict(self, state_dict):
        for o, sd in zip(self.optimizers, state_dict["optimizers"]):
            o.load_state_dict(sd)


class Learner(BaseLearner):
    def __init__(self, args):
        super().__init__(args)
        self._network = QuanAdapterNet(args, True)

        self.args = args
        self.batch_size = args["batch_size"]
        self.init_lr = args["init_lr"]
        self.weight_decay = args["weight_decay"] if args["weight_decay"] is not None else 0.0005
        self.min_lr = args["min_lr"]
        self.init_cls = args["init_cls"]
        self.inc = args["increment"]

        self.quantum_epochs = args["quantum_epochs"]
        self.method_variant = args.get("method_variant", "anchor_router")
        self.paper_qkd = self.method_variant == "paper_qkd"
        self.lambda_kd = args.get("lambda_kd", 1.0)
        self.lambda_sparse = args.get("lambda_sparse", 0.05)
        self.lambda_route = args.get("lambda_route", 0.0)
        self.lambda_route_replay = args.get("lambda_route_replay", 1.0)
        self.sparsity_mode = args.get("sparsity_mode", "paper_exact")
        self.use_svd_free_qgtm = args.get("use_svd_free_qgtm", False)
        if self.use_svd_free_qgtm and self.sparsity_mode == "paper_exact":
            # ||softmax||_1 is constant (zero gradient); SVD-free QGTM uses H(alpha).
            self.sparsity_mode = "entropy"
        self.classifier_alignment = args.get("classifier_alignment", True)
        # Where classifier alignment takes its class statistics from:
        #   "trained_adapter": adapter_list[-1] (the adapter just trained and frozen)
        #   "legacy":          model(x, test=False) -> at that point cur_adapter is the NEW
        #                      zero-init adapter (~ raw backbone features)
        #   "auto" (default):  trained_adapter for paper_qkd, legacy for anchor_router so the
        #                      released baseline keeps its exact behaviour.
        ca_src = args.get("ca_feature_source", "auto")
        if ca_src not in ("auto", "trained_adapter", "legacy"):
            raise ValueError(f"unknown ca_feature_source: {ca_src}")
        self.ca_feature_source = ("trained_adapter" if self.paper_qkd else "legacy") \
            if ca_src == "auto" else ca_src
        # Prototype push: keep the features of a new task at cosine <= margin from every old
        # class mean (0 = off).
        self.lambda_proto_push = float(args.get("lambda_proto_push", 0.0))
        self.proto_push_margin = float(args.get("proto_push_margin", 0.5))
        if self.lambda_proto_push > 0 and self.ca_feature_source != "trained_adapter":
            raise ValueError("lambda_proto_push > 0 requires ca_feature_source='trained_adapter': "
                             "'legacy' class means do not come from the trained adapters")
        self.use_amp = bool(args.get("use_amp", False))
        self.use_lie_algebra_fusion = args.get("use_lie_algebra_fusion", False)
        self.task_interaction_kd = TaskInteractionDistillation(
            temperature=args.get("kd_temperature", 1.0),
            # fused teacher must stay differentiable w.r.t. alpha (router)
            detach_teacher=not (self.use_lie_algebra_fusion
                                and not args.get("lie_detach_alpha", False)),
        )

        self.ca_lr = args["ca_lr"]
        self.crct_epochs = args["crct_epochs"]
        self.cls_mean = dict()
        self.cls_cov = dict()
        self.cls2task = dict()
        # ---- exemplar-free router alignment (SVD-free QGTM only; default off)
        self.router_alignment = bool(args.get("router_alignment", False))
        self.router_align_epochs = int(args.get("router_align_epochs", 10))
        self.router_align_lr = float(args.get("router_align_lr", 0.01))
        self.router_align_samples_per_class = int(args.get("router_align_samples_per_class", 16))
        self.router_align_batch_size = int(args.get("router_align_batch_size", 64))
        # With lie_detach_alpha the KD term gives the router no gradient, so adapter training
        # updates it with lambda_sparse * H(alpha) alone: confident, whatever the task.
        # True keeps the aligned router untouched until the next RouterAlign.
        self.router_freeze_in_adapter_training = bool(
            args.get("router_freeze_in_adapter_training", False))
        if self.router_freeze_in_adapter_training and not (
                self.router_alignment and self.use_svd_free_qgtm):
            raise ValueError("router_freeze_in_adapter_training=True requires router_alignment=True "
                             "and use_svd_free_qgtm=True (nothing else would train the router)")
        # KD teacher: "soft" = alpha-weighted Lie fusion, "argmax" = the router's top-1 frozen
        # adapter, as inference_routing="argmax".  A hard choice has no gradient, so the router
        # must be the aligned one, kept fixed.
        self.teacher_routing = args.get("teacher_routing", "soft")
        if self.teacher_routing == "argmax" and not self.router_freeze_in_adapter_training:
            raise ValueError("teacher_routing='argmax' requires router_freeze_in_adapter_training=True")
        uses_ref = bool(args.get("router_center_features", False)
                        or args.get("router_use_proto_affinity", False))
        if (self.router_alignment or uses_ref) and not self.use_svd_free_qgtm:
            raise ValueError("router_alignment / router_center_features / router_use_proto_affinity "
                             "require use_svd_free_qgtm=True")
        # class Gaussians of the router's reference feature h_ref (adapter_list[0])
        self.need_ref_stats = self.router_alignment or uses_ref
        self.ref_cls_mean = dict()
        self.ref_cls_cov = dict()
        # [d, d] class covariances (cls_cov / ref_cls_cov) live in CPU RAM; CA and router
        # alignment copy one class at a time to the GPU (same numbers, same draws)
        self.ca_cov_offload = bool(args.get("ca_cov_offload", True))
        self.save_ca_stats = ca_stats_mode(args.get("save_ca_stats", "inline"))

        for n, p in self._network.backbone.named_parameters():
            if (
                'adapter' not in n
                and 'head' not in n
                and 'quantum' not in n
                and 'qgtm' not in n
            ):
                p.requires_grad = False
        
        total_params = sum(p.numel() for p in self._network.backbone.parameters())
        logging.info(f'{total_params:,} model total parameters.')
        total_trainable_params = sum(p.numel() for p in self._network.backbone.parameters() if p.requires_grad)
        logging.info(f'{total_trainable_params:,} model training parameters.')

        if total_params != total_trainable_params:
            for name, param in self._network.backbone.named_parameters():
                if param.requires_grad:
                    logging.info("{}: {}".format(name, param.numel()))

    def after_task(self):
        self._known_classes = self._total_classes

    def _store_cov(self, cov):
        """Where a [d, d] class covariance is kept between tasks."""
        offload = getattr(self, "ca_cov_offload", True)      # stubs built without __init__
        return cov.cpu() if offload and torch.is_tensor(cov) else cov

    def save_full_checkpoint(self, path, include_backbone=True, save_ca_stats=None):
        """Post-hoc-analysis checkpoint (separate from ``save_checkpoint``).

        ``save_ca_stats`` (default: the ``save_ca_stats`` config key, "inline"): "inline"
        writes the CA statistics into the checkpoint exactly as before; "separate" writes
        them to ``ca_stats_path(path)`` and leaves an eval/deploy-only checkpoint; "none"
        drops them (the checkpoint still evaluates, but cannot resume CA / router alignment).
        """
        mode = self.save_ca_stats if save_ca_stats is None else ca_stats_mode(save_ca_stats)
        if mode == "inline":
            extra = {"known_classes": self._known_classes, "total_classes": self._total_classes,
                     "cur_task": self._cur_task, "cls_mean": self.cls_mean,
                     "cls_cov": self.cls_cov, "cls2task": self.cls2task,
                     "ref_cls_mean": self.ref_cls_mean, "ref_cls_cov": self.ref_cls_cov}
        else:
            extra = {"known_classes": self._known_classes, "total_classes": self._total_classes,
                     "cur_task": self._cur_task, "cls2task": self.cls2task,
                     "ca_stats": {"storage": mode}}
            if mode == "separate":
                side = ca_stats_path(path)
                # one torch.save: tensors shared by cls_* and ref_cls_* (task 0) stay shared
                torch.save({"cls_mean": self.cls_mean, "cls_cov": self.cls_cov,
                            "ref_cls_mean": self.ref_cls_mean, "ref_cls_cov": self.ref_cls_cov}, side)
                extra["ca_stats"]["file"] = os.path.basename(side)
        self._network.backbone.save_full_checkpoint(path, extra=extra, include_backbone=include_backbone)

    def load_full_checkpoint(self, path, map_location="cpu", load_ca_stats=True):
        """Loads every checkpoint written so far: CA statistics inline (older files and
        ``save_ca_stats="inline"``), in the ``ca_stats_*.pt`` side file, or absent."""
        extra = self._network.backbone.load_full_checkpoint(path, map_location)
        if extra:
            self._known_classes = extra["known_classes"]
            self._total_classes = extra["total_classes"]
            self._cur_task = extra["cur_task"]
            self.cls2task = extra["cls2task"]
            stats = extra if "cls_cov" in extra else {}
            info = extra.get("ca_stats") or {}
            if not stats and load_ca_stats and info.get("file"):
                side = os.path.join(os.path.dirname(path), info["file"])
                if os.path.isfile(side):
                    stats = torch.load(side, map_location=map_location, weights_only=False)
                else:
                    logging.warning("CA statistics file %s not found: cls_mean / cls_cov stay empty "
                                    "(evaluation is unaffected)", side)
            self.cls_mean = stats.get("cls_mean") or {}
            self.cls_cov = stats.get("cls_cov") or {}
            # older checkpoints carry no reference statistics
            self.ref_cls_mean = stats.get("ref_cls_mean") or {}
            self.ref_cls_cov = stats.get("ref_cls_cov") or {}
            if self.ca_cov_offload:
                self.cls_cov = {c: self._store_cov(v) for c, v in self.cls_cov.items()}
                self.ref_cls_cov = {c: self._store_cov(v) for c, v in self.ref_cls_cov.items()}
        return extra

    def get_cls_range(self, task_id):
        if task_id == 0:
            start_cls = 0
            end_cls = self.init_cls
        else:
            start_cls = self.init_cls + (task_id - 1) * self.inc
            end_cls = start_cls + self.inc
        return start_cls, end_cls

    def get_task_id_from_class(self, class_id):
        if class_id < self.init_cls:
            return 0
        else:
            return 1 + (class_id - self.init_cls) // self.inc

    def incremental_train(self, data_manager):
        self._cur_task += 1
        self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)
        logging.info(f"Learning on {self._known_classes}-{self._total_classes}")

        # 准备数据
        self.train_dataset = data_manager.get_dataset(np.arange(self._known_classes, self._total_classes), source="train", mode="train")
        self.data_manager = data_manager
        nw = self.args.get("num_workers", num_workers)
        self.train_loader = make_loader(self.train_dataset, self.batch_size, True, nw, self.args)
        test_dataset = data_manager.get_dataset(np.arange(0, self._total_classes), source="test", mode="test" )
        self.test_loader = make_loader(test_dataset, self.batch_size, False, nw, self.args)

        if len(self._multiple_gpus) > 1:
            logging.info('Using Multiple GPUs')
            self._network = nn.DataParallel(self._network, self._multiple_gpus)

        # 两阶段训练
        self._train(self.train_loader, self.test_loader)
        if len(self._multiple_gpus) > 1:
            self._network = self._network.module
        

    def _train(self, train_loader, test_loader):
        self._network.backbone.to(self._device)

        # ========== 性能统计：训练阶段 ==========
        torch.cuda.reset_peak_memory_stats(self._device)
        train_start_time = time.time()

        if self.args.get("use_dynamic_k", False):
            sim, k = self._network.backbone.allocate_intrinsic_rank(train_loader)
            info = getattr(self._network.backbone, 'last_probe_info', {}) or {}
            fmt = lambda v: 'n/a' if v is None else format(v, '.4f')
            logging.info(f"[Task {self._cur_task}] probe_similarity={fmt(sim)}, allocated K'={k}")
            if info:
                logging.info(f"[Task {self._cur_task}] raw_g_max={fmt(info.get('raw_g_max'))} "
                             f"matched_g_self={fmt(info.get('matched_g_self'))} "
                             f"calibrated_similarity={fmt(info.get('calibrated_similarity'))} "
                             f"selected_K'={info.get('selected_k')}")
        # 阶段1: 训练adapter
        logging.info(f"Stage 1: Training Adapter for Task {self._cur_task}")
        frozen_router = self._freeze_router_for_adapter_training()   # before the optimizer groups
        optimizer = self.get_optimizer(self._network.backbone)
        scheduler = self.get_scheduler(optimizer)
        if self.paper_qkd:
            logging.info(f"training_routing={self._network.backbone.training_routing} "
                         f"use_svd_free_qgtm={self.use_svd_free_qgtm} "
                         f"teacher_routing={self.teacher_routing}")
            audit = count_parameters_breakdown(self._network.backbone, optimizer)
            router = getattr(self._network.backbone, "svd_free_qgtm", None)
            if router is not None:
                logging.info(f"[Task {self._cur_task}] router_backend={router.router_backend} "
                             f"router_use_spectral={router.router_use_spectral} "
                             f"router_use_proto_affinity={router.router_use_proto_affinity} "
                             f"router_params={audit['router_params']}")
            logging.info("Parameter audit: {}".format(audit))

        adapter_start_time = time.time()
        self._init_train(train_loader, test_loader, optimizer, scheduler)
        for p in frozen_router:
            p.requires_grad_(True)
        adapter_end_time = time.time()
        adapter_time = adapter_end_time - adapter_start_time

        self._network.backbone.add_adapter_to_list()
        if self.args.get("use_dynamic_k", False) and self.args.get("dynamic_k_self_calibrate", True):
            g_self = self._network.backbone.record_task_self_energy(train_loader)
            logging.info(f"[Task {self._cur_task}] g_self={g_self:.6f}")

        # 阶段2: 训练量子识别器
        if self.paper_qkd:
            # QGTM is optimized jointly with the current adapter.  In the
            # paper-exact mode its signal is QKD; the ablation also uses CE.
            quantum_time = 0.0
        else:
            logging.info(f"Stage 2: Training Quantum Task Identifier for Task {self._cur_task}")
            quantum_start_time = time.time()
            self._train_quantum_identifier(train_loader)
            quantum_end_time = time.time()
            quantum_time = quantum_end_time - quantum_start_time

        self._post_task_alignment()

        train_end_time = time.time()
        total_train_time = train_end_time - train_start_time
        peak_memory_train = torch.cuda.max_memory_allocated(self._device) / (1024**3)  # GB

        # 记录训练性能统计
        logging.info("=" * 60)
        logging.info(f"[TRAINING PERFORMANCE] Task {self._cur_task}")
        logging.info(f"  Adapter Training Time: {adapter_time:.2f}s")
        logging.info(f"  Quantum Training Time: {quantum_time:.2f}s")
        logging.info(f"  Total Training Time: {total_train_time:.2f}s")
        logging.info(f"  Peak Memory (Training): {peak_memory_train:.3f} GB")
        logging.info("=" * 60)
    
    def _freeze_router_for_adapter_training(self):
        """Exclude the SVD-free router from adapter training; returns the parameters whose
        ``requires_grad`` the caller restores (empty with the flag off)."""
        if not self.router_freeze_in_adapter_training:
            return []
        params = [p for p in self._network.backbone.svd_free_qgtm.parameters() if p.requires_grad]
        for p in params:
            p.requires_grad_(False)
            p.grad = None                  # left over from RouterAlign; QGTM_grad then logs 0
        logging.info("[Task %d] router frozen during adapter training (%d parameters)",
                     self._cur_task, sum(p.numel() for p in params))
        return params

    def _post_task_alignment(self):
        """After the adapter is frozen: class statistics, router references, router
        alignment (T >= 2), then classifier alignment (T >= 2)."""
        if not (self.classifier_alignment or self.need_ref_stats):
            return
        self._compute_mean(self._network)
        if self.need_ref_stats:
            self._update_router_references()
        # the router is aligned first: classifier alignment trains only the head
        if self.router_alignment and self._cur_task > 0:
            self._align_router(self._network)
        if self.classifier_alignment and self._cur_task > 0:
            self.classifer_align(self._network)

    def _get_stiefel_optimizer(self, model):
        """SGD/Adam(W) (baseline settings) for the head; AdamW for Stiefel/QGTM."""
        stiefel_lr = self.args.get('stiefel_lr', 5e-3)
        stiefel_wd = self.args.get('stiefel_wd', 0.01)
        b_mult = self.args.get('stiefel_B_lr_mult', 1.0)
        lie, lie_B, head, router = [], [], [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if 'adapter' in name and name.endswith('B_K'):
                lie_B.append(p)
            elif 'qgtm' in name and 'qgtm_lr' in self.args:
                router.append(p)
            elif ('adapter' in name and stiefel_param_filter(name)) or 'qgtm' in name:
                lie.append(p)
            else:
                head.append((name, p))
        head_group = _head_param_groups(head, self.init_lr * 0.1, self.weight_decay)
        kind = self.args['optimizer']
        head_cls = {'sgd': None, 'adam': optim.Adam, 'adamw': optim.AdamW}[kind]
        head_opt = (optim.SGD(head_group, momentum=0.9) if head_cls is None
                    else head_cls(head_group))
        # Adam moves every B_K entry by ~lr per step regardless of gradient scale,
        # which inflates ||A|| and breaks the truncated-Taylor orthogonality;
        # stiefel_B_lr_mult < 1 damps only the Lie coordinates (default 1.0).
        groups = [{'params': lie, 'lr': stiefel_lr, 'weight_decay': stiefel_wd}]
        if lie_B:
            groups.append({'params': lie_B, 'lr': stiefel_lr * b_mult, 'weight_decay': stiefel_wd})
        if router:   # a parameter-free router (router_backend='proto_cosine') adds no group
            groups.append({'params': router, 'lr': self.args['qgtm_lr'], 'weight_decay': stiefel_wd})
        lie_opt = optim.AdamW([g for g in groups if g['params']])
        return CompositeOptimizer([head_opt, lie_opt])

    def get_optimizer(self, model):
        if self.args.get('adapter_type', 'bottleneck') == 'stiefel_taylor':
            return self._get_stiefel_optimizer(model)
        base_params = [p for name, p in model.named_parameters() if 'adapter' in name and p.requires_grad]
        base_fc_params = [(name, p) for name, p in model.named_parameters() if 'adapter' not in name and p.requires_grad]
        base_params = {'params': base_params, 'lr': self.init_lr, 'weight_decay': self.weight_decay}
        network_params = [base_params] + _head_param_groups(base_fc_params, self.init_lr * 0.1, self.weight_decay)
        
        if self.args['optimizer'] == 'sgd':
            optimizer = optim.SGD(
                network_params, 
                momentum=0.9,
            )
        elif self.args['optimizer'] == 'adam':
            optimizer = optim.Adam(
                network_params,
            )
            
        elif self.args['optimizer'] == 'adamw':
            optimizer = optim.AdamW(
                network_params,
            )
        return optimizer
    
    def get_scheduler(self, optimizer):
        if self.args["scheduler"] == 'cosine':
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=self.args['epochs'], eta_min=self.min_lr)
        elif self.args["scheduler"] == 'steplr':
            scheduler = optim.lr_scheduler.MultiStepLR(optimizer=optimizer, milestones=self.args["init_milestones"], gamma=self.args["init_lr_decay"])
        elif self.args["scheduler"] == 'constant':
            scheduler = None

        return scheduler
    
    def _train_quantum_identifier(self, train_loader):
        # 检查是否有可训练参数
        quantum_params = list(self._network.backbone.quantum_identifier.parameters())
        has_trainable_params = len(quantum_params) > 0 and any(p.requires_grad for p in quantum_params)

        # 设置当前任务ID
        self._network.backbone.quantum_identifier.set_task_id(self._cur_task)

        # 如果没有可训练参数（如cosine/mlp/attention），只进行锚点更新，不训练
        if not has_trainable_params:
            logging.info(f"Task Identifier has no trainable parameters, only updating anchors...")

            # 记录时间
            quantum_start_time = time.time()

            self._network.eval()  # 设置为eval模式
            with torch.no_grad():
                for _, (_, inputs, targets) in enumerate(train_loader):
                    inputs = inputs.to(self._device)
                    features = self._extract_backbone_features(inputs)['features']

                    # 只更新锚点，不计算损失
                    _ = self._network.backbone.quantum_identifier(
                        features, task_id=self._cur_task, mode='training'
                    )

            quantum_end_time = time.time()
            quantum_time = quantum_end_time - quantum_start_time

            # 获取锚点信息
            task_info = self._network.backbone.quantum_identifier.get_task_info()
            logging.info(f"Anchor update completed in {quantum_time:.2f}s")
            logging.info(f"Task {self._cur_task} anchor info: {task_info}")
            return

        # 如果有可训练参数（如quantum），进行正常训练
        optimizer = optim.Adam(quantum_params, lr=self.init_lr, weight_decay=self.weight_decay)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.quantum_epochs, eta_min=self.min_lr
        )

        # 记录每个epoch的时间和吞吐量
        quantum_epoch_times = []
        quantum_epoch_throughputs = []

        # ========== 组件级 Runtime Breakdown ==========
        routing_component_times = {
            'backbone_forward': [],
            'routing_forward': [],
            'loss_computation': [],
            'backward': [],
            'optimizer_step': []
        }

        prog_bar = tqdm(range(self.quantum_epochs), desc="Training Quantum Identifier")
        for epoch in prog_bar:
            epoch_start_time = time.time()
            self._network.train()

            # 在每个epoch开始时重置样本计数
            self._network.backbone.quantum_identifier.reset_epoch_counts(self._cur_task)

            losses = 0.0
            separation_losses = 0.0
            total_samples = 0
            samples_processed = 0

            # 每个epoch的组件时间累计
            epoch_routing_times = {
                'backbone_forward': 0.0,
                'routing_forward': 0.0,
                'loss_computation': 0.0,
                'backward': 0.0,
                'optimizer_step': 0.0
            }

            for i, (_, inputs, targets) in enumerate(train_loader):
                inputs = inputs.to(self._device)

                # Backbone Forward (无梯度)
                t0 = time.time()
                with torch.no_grad():
                    features = self._extract_backbone_features(inputs)['features']
                torch.cuda.synchronize(self._device)
                t1 = time.time()
                epoch_routing_times['backbone_forward'] += (t1 - t0)

                # Routing (Task Identifier) Forward
                t2 = time.time()
                quantum_states = self._network.backbone.quantum_identifier(
                    features, task_id=self._cur_task, mode='training'
                )
                torch.cuda.synchronize(self._device)
                t3 = time.time()
                epoch_routing_times['routing_forward'] += (t3 - t2)

                # Loss Computation
                t4 = time.time()
                intra_task_loss = self._compute_clustering_loss(quantum_states)
                torch.cuda.synchronize(self._device)
                t5 = time.time()
                epoch_routing_times['loss_computation'] += (t5 - t4)

                # Backward
                t6 = time.time()
                optimizer.zero_grad()
                intra_task_loss.backward()
                torch.cuda.synchronize(self._device)
                t7 = time.time()
                epoch_routing_times['backward'] += (t7 - t6)

                # Optimizer Step
                t8 = time.time()
                optimizer.step()
                torch.cuda.synchronize(self._device)
                t9 = time.time()
                epoch_routing_times['optimizer_step'] += (t9 - t8)

                # EMA参数更新 - 在每次训练步骤后
                self._network.backbone.quantum_identifier.update_ema()

                losses += intra_task_loss.item()
                total_samples += inputs.size(0)
                samples_processed += inputs.size(0)

                # 记录分离损失（仅用于监控）
                if self._cur_task > 0:
                    with torch.no_grad():
                        sep_loss = self._compute_anchor_separation_loss(quantum_states)
                        separation_losses += sep_loss.item()

            # 记录每个epoch的组件时间
            for key in routing_component_times:
                routing_component_times[key].append(epoch_routing_times[key])

            scheduler.step()

            epoch_end_time = time.time()
            epoch_time = epoch_end_time - epoch_start_time
            epoch_throughput = samples_processed / epoch_time

            quantum_epoch_times.append(epoch_time)
            quantum_epoch_throughputs.append(epoch_throughput)

            avg_loss = losses / len(train_loader)
            avg_separation = separation_losses / len(train_loader) if self._cur_task > 0 else 0.0

            # 获取锚点信息
            task_info = self._network.backbone.quantum_identifier.get_task_info()
            current_task_info = task_info.get(f'task_{self._cur_task}', {'active_anchors': 0, 'total_samples': 0})

            info = f"Quantum Epoch {epoch + 1}/{self.quantum_epochs} => Loss {avg_loss:.3f}, Sep {avg_separation:.3f}, Anchors {current_task_info['active_anchors']}, Samples {current_task_info['total_samples']}, Time {epoch_time:.2f}s, Throughput {epoch_throughput:.2f} imgs/s"
            prog_bar.set_description(info)

        logging.info(info)
        logging.info(f"Task {self._cur_task} final anchor info: {task_info}")

        # 记录平均量子训练性能
        avg_quantum_epoch_time = np.mean(quantum_epoch_times)
        avg_quantum_epoch_throughput = np.mean(quantum_epoch_throughputs)
        logging.info(f"[QUANTUM TRAINING] Avg Epoch Time: {avg_quantum_epoch_time:.2f}s, Avg Throughput: {avg_quantum_epoch_throughput:.2f} imgs/s")

        # ========== 组件级 Runtime Breakdown 统计 ==========
        logging.info("=" * 80)
        logging.info(f"[COMPONENT-LEVEL RUNTIME BREAKDOWN] Task {self._cur_task} - Routing Training")
        logging.info("-" * 80)
        total_routing_time = 0.0
        for component, times in routing_component_times.items():
            avg_time = np.mean(times)
            total_routing_time += avg_time
            logging.info(f"  {component:25s}: {avg_time:8.3f}s per epoch")

        logging.info("-" * 80)
        for component, times in routing_component_times.items():
            avg_time = np.mean(times)
            percentage = (avg_time / total_routing_time * 100) if total_routing_time > 0 else 0
            logging.info(f"  {component:25s}: {percentage:6.2f}%")
        logging.info("=" * 80)

        # 任务完成后，重新初始化EMA参数以反映当前状态
        self._network.backbone.quantum_identifier._init_ema_params()
        logging.info(f"EMA parameters reinitialized for Task {self._cur_task}")

    def _compute_clustering_loss(self, quantum_states):
        """计算聚类损失 - 鼓励量子态分布紧凑 + 任务间锚点分离"""
        # 检查是否为复数（量子态）还是实数（其他方法）
        if torch.is_complex(quantum_states):
            # 将复数量子态转换为实数表示（使用概率幅度）
            # 在量子计算中，我们关心的是 |ψ|² 概率分布
            quantum_probs = torch.abs(quantum_states) ** 2  # [B, state_dim]
        else:
            # 对于非量子方法，直接使用特征
            quantum_probs = quantum_states

        # 1. 计算批次内的方差损失，鼓励紧凑聚类
        batch_mean = torch.mean(quantum_probs, dim=0)
        distances = torch.norm(quantum_probs - batch_mean.unsqueeze(0), dim=-1)
        variance_loss = torch.mean(distances)

        # 2. 正则化损失：防止量子态塌缩到同一点
        pairwise_distances = torch.cdist(quantum_probs, quantum_probs, p=2)
        mask = torch.eye(quantum_probs.size(0), device=quantum_probs.device).bool()
        pairwise_distances = pairwise_distances.masked_fill(mask, float('inf'))
        min_distance = torch.min(pairwise_distances)
        diversity_loss = torch.max(
            torch.tensor(0.1, device=quantum_probs.device) - min_distance,
            torch.tensor(0.0, device=quantum_probs.device)
        )

        # 3. 任务间锚点分离损失 - 防止灾难性遗忘
        separation_loss = self._compute_anchor_separation_loss(quantum_states)

        # 总损失：平衡聚类紧凑性、多样性和任务分离
        total_loss = variance_loss + 0.1 * diversity_loss + 0.5 * separation_loss

        return total_loss

    def _compute_anchor_separation_loss(self, current_quantum_states):
        """计算任务间锚点分离损失"""
        if self._cur_task == 0:
            # 第一个任务没有需要分离的旧锚点
            return torch.tensor(0.0, device=current_quantum_states.device)

        quantum_identifier = self._network.backbone.quantum_identifier
        separation_loss = torch.tensor(0.0, device=current_quantum_states.device)

        # 检查是否为复数（量子态）还是实数（其他方法）
        if torch.is_complex(current_quantum_states):
            # 将当前量子态转换为概率分布
            current_probs = torch.abs(current_quantum_states) ** 2
        else:
            current_probs = current_quantum_states

        # 计算与所有旧任务锚点的分离损失
        for old_task_id in range(self._cur_task):
            if not quantum_identifier.task_active[old_task_id]:
                continue

            # 获取旧任务的锚点
            for anchor_idx in range(quantum_identifier.anchors_per_task):
                if quantum_identifier.anchor_counts[old_task_id, anchor_idx] > 0:
                    old_anchor = quantum_identifier.task_anchors[old_task_id, anchor_idx]

                    # 检查旧锚点是否为复数
                    if torch.is_complex(old_anchor):
                        old_anchor_probs = torch.abs(old_anchor) ** 2  # [state_dim]
                    else:
                        old_anchor_probs = old_anchor

                    # 计算当前样本与旧锚点的距离
                    # 我们希望最小化相似度，即最大化距离
                    batch_size = current_probs.size(0)
                    old_anchor_expanded = old_anchor_probs.unsqueeze(0).expand(batch_size, -1)

                    # 使用负数的余弦相似度作为分离损失
                    # 余弦相似度越高，分离损失越大
                    similarities = torch.cosine_similarity(current_probs, old_anchor_expanded, dim=1)

                    # 将相似度转换为分离损失：相似度高时损失大
                    anchor_separation = torch.mean(torch.clamp(similarities, min=0.0))
                    separation_loss += anchor_separation

        return separation_loss

    @torch.no_grad()
    def _old_class_means_for_push(self):
        """L2-normalised means of the old classes [C_old, d]; None when the push is inactive."""
        if self.lambda_proto_push <= 0 or self._cur_task <= 0 or self._known_classes <= 0:
            return None
        missing = [c for c in range(self._known_classes) if c not in self.cls_mean]
        if missing:
            logging.warning("[ProtoPush] Task %d: no class mean for %d old classes "
                            "(classifier_alignment=%s), push disabled for this task",
                            self._cur_task, len(missing), self.classifier_alignment)
            return None
        means = []
        for c in range(self._known_classes):
            mean = self.cls_mean[c]
            # 'multi-centroid' stores a list of centroids: each one is an old centre
            mean = torch.stack(list(mean)) if isinstance(mean, (list, tuple)) else mean.unsqueeze(0)
            means.append(mean.detach().to(self._device).float())
        return F.normalize(torch.cat(means), p=2, dim=-1, eps=1e-8)

    def _init_train(self, train_loader, test_loader, optimizer, scheduler):
        epochs = self.args["epochs"]
        prog_bar = tqdm(range(epochs))

        # 记录每个epoch的时间和吞吐量
        epoch_times = []
        epoch_throughputs = []

        # ========== 组件级 Runtime Breakdown ==========
        component_times = {
            'backbone_forward': [],
            'adapter_forward': [],
            'loss_computation': [],
            'backward': [],
            'optimizer_step': []
        }
        routing_feature_sum = None
        routing_feature_count = 0
        # identity when AMP is off (enabled=False): FP32 behaviour is unchanged
        scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp and self._device.type == 'cuda')
        old_means_norm = self._old_class_means_for_push()

        for _, epoch in enumerate(prog_bar):
            epoch_start_time = time.time()
            self._network.backbone.train()
            if self.paper_qkd:
                self._network.backbone.refresh_current_task_representation()

            losses = 0.0
            ce_losses = 0.0
            kd_losses = 0.0
            sparse_losses = 0.0
            route_losses = 0.0
            push_losses = 0.0
            max_cos_old = 0.0
            alpha_sum = None
            alpha_count = 0
            qgtm_grad_norm_sum = 0.0
            qgtm_grad_steps = 0
            correct, total = 0, 0
            samples_processed = 0

            # 每个epoch的组件时间累计
            epoch_component_times = {
                'backbone_forward': 0.0,
                'adapter_forward': 0.0,
                'loss_computation': 0.0,
                'backward': 0.0,
                'optimizer_step': 0.0
            }

            for i, (_, inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self._device), targets.to(self._device)

                # Backbone + Adapter Forward
                t0 = time.time()
                outputs = self._network(inputs, test=False)
                if epoch == epochs - 1 and 'routing_features' in outputs:
                    batch_features = outputs['routing_features'].detach()
                    batch_sum = batch_features.sum(dim=0)
                    routing_feature_sum = (
                        batch_sum
                        if routing_feature_sum is None
                        else routing_feature_sum + batch_sum
                    )
                    routing_feature_count += batch_features.shape[0]
                torch.cuda.synchronize(self._device)
                t1 = time.time()
                epoch_component_times['adapter_forward'] += (t1 - t0)

                # Loss Computation
                t2 = time.time()
                raw_logits = outputs["logits"][:, :self._total_classes]
                logits = raw_logits.clone()
                logits[:, :self._known_classes] = float('-inf')
                loss_ce = F.cross_entropy(logits, targets.long())
                loss_kd = raw_logits.new_zeros(())
                loss_sparse = raw_logits.new_zeros(())
                loss_route = raw_logits.new_zeros(())
                if self.paper_qkd and 'teacher_logits' in outputs:
                    # Distill only previously learned classes.  Including the
                    # current classes makes frozen teachers supervise logits for
                    # classes they never learned and directly conflicts with CE.
                    teacher_logits = outputs['teacher_logits'][
                        :, :, :self._known_classes
                    ]
                    teacher_alpha = outputs['teacher_alpha']
                    loss_kd = self.task_interaction_kd(
                        outputs['student_logits'][:, :self._known_classes],
                        teacher_logits,
                        teacher_alpha,
                    )
                    alpha = outputs['task_alpha']
                    loss_sparse = sparsity_regularization(
                        alpha, self.sparsity_mode
                    )
                    batch_alpha_sum = alpha.detach().sum(dim=0)
                    alpha_sum = (
                        batch_alpha_sum
                        if alpha_sum is None
                        else alpha_sum + batch_alpha_sum
                    )
                    alpha_count += alpha.shape[0]
                    if self.lambda_route > 0 and 'task_scores' in outputs:
                        task_scores = outputs['task_scores']
                        if self._cur_task >= task_scores.shape[1]:
                            raise RuntimeError(
                                "route supervision requires the current task in "
                                "the routing pool"
                            )
                        route_targets = torch.full(
                            (task_scores.shape[0],),
                            self._cur_task,
                            dtype=torch.long,
                            device=task_scores.device,
                        )
                        loss_route = F.cross_entropy(task_scores, route_targets)
                        if 'replay_task_scores' in outputs:
                            replay_route = F.cross_entropy(
                                outputs['replay_task_scores'],
                                outputs['replay_task_targets'],
                            )
                            loss_route = (
                                loss_route
                                + self.lambda_route_replay * replay_route
                            )
                loss = (
                    loss_ce
                    + self.lambda_kd * loss_kd
                    + self.lambda_sparse * loss_sparse
                    + self.lambda_route * loss_route
                )
                if old_means_norm is not None:
                    # the current adapter's own feature, also when CE uses the fused one
                    loss_push, max_sim_old = prototype_push_loss(
                        outputs.get('student_features', outputs['features']),
                        old_means_norm, self.proto_push_margin)
                    loss = loss + self.lambda_proto_push * loss_push
                    push_losses += loss_push.item()
                    max_cos_old += max_sim_old.detach().mean().item()
                torch.cuda.synchronize(self._device)
                t3 = time.time()
                epoch_component_times['loss_computation'] += (t3 - t2)

                # Backward
                t4 = time.time()
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                inv_scale = 1.0 / scaler.get_scale()
                router_module = getattr(self._network.backbone, 'svd_free_qgtm', None)
                if router_module is None:
                    router_module = getattr(self._network.backbone, 'qgtm', None)
                if self.paper_qkd and router_module is not None:
                    squared_norm = 0.0
                    has_qgtm_grad = False
                    for parameter in router_module.parameters():
                        if parameter.grad is not None:
                            squared_norm += (parameter.grad.detach().norm().item() * inv_scale) ** 2
                            has_qgtm_grad = True
                    if has_qgtm_grad:
                        qgtm_grad_norm_sum += squared_norm ** 0.5
                        qgtm_grad_steps += 1
                torch.cuda.synchronize(self._device)
                t5 = time.time()
                epoch_component_times['backward'] += (t5 - t4)

                # Optimizer Step
                t6 = time.time()
                scaler.step(optimizer)
                scaler.update()
                torch.cuda.synchronize(self._device)
                t7 = time.time()
                epoch_component_times['optimizer_step'] += (t7 - t6)

                losses += loss.item()
                ce_losses += loss_ce.item()
                kd_losses += loss_kd.item()
                sparse_losses += loss_sparse.item()
                route_losses += loss_route.item()

                _, preds = torch.max(logits, dim=1)
                correct += preds.eq(targets.expand_as(preds)).cpu().sum()
                total += len(targets)
                samples_processed += inputs.size(0)

            # 记录每个epoch的组件时间
            for key in component_times:
                component_times[key].append(epoch_component_times[key])

            if scheduler:
                scheduler.step()
            train_acc = np.around(tensor2numpy(correct) * 100 / total, decimals=2)

            epoch_end_time = time.time()
            epoch_time = epoch_end_time - epoch_start_time
            epoch_throughput = samples_processed / epoch_time

            epoch_times.append(epoch_time)
            epoch_throughputs.append(epoch_throughput)

            info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}, Time {:.2f}s, Throughput {:.2f} imgs/s".format(
                    self._cur_task,
                    epoch + 1,
                    epochs,
                    losses / len(train_loader),
                    train_acc,
                    epoch_time,
                    epoch_throughput,
                )
            if self.paper_qkd:
                info += " [CE {:.3f}, QKD {:.3f}, Sparse {:.3f}, Route {:.3f}]".format(
                    ce_losses / len(train_loader),
                    kd_losses / len(train_loader),
                    sparse_losses / len(train_loader),
                    route_losses / len(train_loader),
                )
                if alpha_sum is not None and alpha_count > 0:
                    alpha_mean = (alpha_sum / alpha_count).cpu().tolist()
                    mean_grad_norm = qgtm_grad_norm_sum / max(qgtm_grad_steps, 1)
                    info += " [Alpha_mean {}, QGTM_grad {:.3e}]".format(
                        [round(value, 4) for value in alpha_mean],
                        mean_grad_norm,
                    )

            prog_bar.set_description(info)
            if old_means_norm is not None:
                logging.info("[ProtoPush] Task {}, Epoch {}/{} => Push {:.4f}, max_cos_old {:.4f}".format(
                    self._cur_task, epoch + 1, epochs,
                    push_losses / len(train_loader), max_cos_old / len(train_loader)))

        logging.info(info)
        if (
            self.paper_qkd
            and routing_feature_sum is not None
            and routing_feature_count > 0
        ):
            routing_prototype = routing_feature_sum / routing_feature_count
            self._network.backbone.append_routing_prototype(routing_prototype)
            logging.info(
                "Stored routing prototype for task %d (total=%d)",
                self._cur_task,
                self._network.backbone.routing_prototypes.shape[0],
            )

        # 记录平均epoch性能
        avg_epoch_time = np.mean(epoch_times)
        avg_epoch_throughput = np.mean(epoch_throughputs)
        logging.info(f"[ADAPTER TRAINING] Avg Epoch Time: {avg_epoch_time:.2f}s, Avg Throughput: {avg_epoch_throughput:.2f} imgs/s")

        # ========== 组件级 Runtime Breakdown 统计 ==========
        logging.info("=" * 80)
        logging.info(f"[COMPONENT-LEVEL RUNTIME BREAKDOWN] Task {self._cur_task} - Adapter Training")
        logging.info("-" * 80)
        total_component_time = 0.0
        for component, times in component_times.items():
            avg_time = np.mean(times)
            total_component_time += avg_time
            logging.info(f"  {component:25s}: {avg_time:8.3f}s per epoch")

        logging.info("-" * 80)
        for component, times in component_times.items():
            avg_time = np.mean(times)
            percentage = (avg_time / total_component_time * 100) if total_component_time > 0 else 0
            logging.info(f"  {component:25s}: {percentage:6.2f}%")
        logging.info("=" * 80)

    def _extract_backbone_features(self, x):
        """提取backbone特征（使用第一个adapter）"""
        # 简化版本：直接通过当前backbone
        # 在实际实现中，这里应该调用backbone的无adapter版本
        return self._network.backbone.forward(x, test=False, quan=True)

    def _benchmark_this_task(self):
        """``benchmark_inference``: true (default, every task) | false | "final" (last task only).

        The in-loop benchmark runs 2 x 200 timed forwards per task; on 10 tasks it costs
        about 1.6 h of a 5.5 h CUB baseline run on a T4, so long runs can keep only the last one.
        """
        mode = self.args.get("benchmark_inference", True)
        if isinstance(mode, str):
            m = mode.strip().lower()
            if m == "final":
                n_tasks = self.args.get("nb_tasks")
                cap = self.args.get("max_tasks_to_run")
                if n_tasks is None:
                    return True
                last = min(n_tasks, cap) if cap else n_tasks
                return self._cur_task >= last - 1
            if m in ("true", "every", "all"):
                return True
            if m in ("false", "never", "none", "off"):
                return False
            raise ValueError(f"unknown benchmark_inference: {mode!r} (true | false | 'final')")
        return bool(mode)

    def _eval_cnn(self, loader):
        calc_task_acc = True

        if calc_task_acc:
            task_correct, task_acc, total = 0, 0, 0
        qgtm_correct = 0
        qgtm_total = 0
        qgtm_confusion = None
        qgtm_alpha_sums = None
        qgtm_task_counts = None
        self._network.eval()
        y_pred, y_true = [], []

        # ========== 性能统计：推理阶段 ==========
        # 准备性能测试数据
        warmup_iterations = 20
        test_iterations = 200
        batch_1_times = []
        batch_bs_times = []

        # 获取一个batch用于性能测试
        test_batch = None
        for _, (_, inputs, targets) in enumerate(loader):
            test_batch = inputs.to(self._device)
            break

        if test_batch is not None and self._benchmark_this_task():
            # Warm-up (batch=1)
            single_input = test_batch[0:1]
            for _ in range(warmup_iterations):
                with torch.no_grad():
                    _ = self._network(single_input, test=True)

            # 测试 batch=1 的 latency
            torch.cuda.synchronize(self._device)
            for _ in range(test_iterations):
                start = time.time()
                with torch.no_grad():
                    _ = self._network(single_input, test=True)
                torch.cuda.synchronize(self._device)
                batch_1_times.append(time.time() - start)

            # Warm-up (batch=bs)
            for _ in range(warmup_iterations):
                with torch.no_grad():
                    _ = self._network(test_batch, test=True)

            # 测试 batch=bs 的 latency
            torch.cuda.synchronize(self._device)
            for _ in range(test_iterations):
                start = time.time()
                with torch.no_grad():
                    _ = self._network(test_batch, test=True)
                torch.cuda.synchronize(self._device)
                batch_bs_times.append(time.time() - start)

            # 计算统计量
            avg_latency_batch1 = np.mean(batch_1_times) * 1000  # ms
            avg_latency_batchbs = np.mean(batch_bs_times) * 1000  # ms
            throughput_batch1 = 1.0 / np.mean(batch_1_times)  # images/sec
            throughput_batchbs = test_batch.size(0) / np.mean(batch_bs_times)  # images/sec

            # 测量推理峰值显存
            torch.cuda.reset_peak_memory_stats(self._device)
            with torch.no_grad():
                _ = self._network(test_batch, test=True)
            peak_memory_inference = torch.cuda.max_memory_allocated(self._device) / (1024**3)  # GB

            # 记录推理性能统计
            logging.info("=" * 60)
            logging.info(f"[INFERENCE PERFORMANCE] Task {self._cur_task}")
            logging.info(f"  Latency (batch=1): {avg_latency_batch1:.3f} ms/image")
            logging.info(f"  Latency (batch={test_batch.size(0)}): {avg_latency_batchbs:.3f} ms/batch")
            logging.info(f"  Throughput (batch=1): {throughput_batch1:.2f} images/sec")
            logging.info(f"  Throughput (batch={test_batch.size(0)}): {throughput_batchbs:.2f} images/sec")
            logging.info(f"  Peak Memory (Inference): {peak_memory_inference:.3f} GB")
            logging.info("=" * 60)

        # 正常的评估流程
        with torch.no_grad():
            for _, (_, inputs, targets) in enumerate(loader):
                inputs = inputs.to(self._device)
                outputs = self._network(inputs, test=True)
                logits = outputs['logits']
                predicts = torch.topk(logits, k=self.topk, dim=1, largest=True, sorted=True)[1]
                y_pred.append(predicts.cpu().numpy())
                y_true.append(targets.cpu().numpy())
                if self.paper_qkd and 'predicted_tasks' in outputs:
                    true_task_ids = torch.where(
                        targets < self.init_cls,
                        torch.zeros_like(targets),
                        1 + (targets - self.init_cls) // self.inc,
                    ).long().to(self._device)
                    predicted_tasks = outputs['predicted_tasks']
                    num_seen_tasks = self._cur_task + 1
                    if qgtm_confusion is None:
                        qgtm_confusion = torch.zeros(
                            num_seen_tasks,
                            num_seen_tasks,
                            dtype=torch.long,
                            device=self._device,
                        )
                        qgtm_alpha_sums = torch.zeros(
                            num_seen_tasks,
                            num_seen_tasks,
                            device=self._device,
                        )
                        qgtm_task_counts = torch.zeros(
                            num_seen_tasks,
                            device=self._device,
                        )
                    qgtm_correct += (predicted_tasks == true_task_ids).sum().item()
                    qgtm_total += len(true_task_ids)
                    alpha = outputs['task_alpha']
                    for true_id in range(num_seen_tasks):
                        mask = true_task_ids == true_id
                        if mask.any():
                            qgtm_task_counts[true_id] += mask.sum()
                            qgtm_alpha_sums[true_id] += alpha[mask].sum(dim=0)
                            for predicted_id in range(num_seen_tasks):
                                qgtm_confusion[true_id, predicted_id] += (
                                    predicted_tasks[mask] == predicted_id
                                ).sum()
                if calc_task_acc:
                    task_ids = (targets - self.init_cls) // self.inc + 1
                    task_logits = torch.zeros(logits.shape).to(self._device)
                    for i, task_id in enumerate(task_ids):
                        if task_id == 0:
                            start_cls = 0
                            end_cls = self.init_cls
                        else:
                            start_cls = self.init_cls + (task_id-1)*self.inc
                            end_cls = self.init_cls + task_id*self.inc
                        task_logits[i, start_cls:end_cls] += logits[i, start_cls:end_cls]
                    # calculate the accuracy of task_id
                    pred_task_ids = (torch.max(logits, dim=1)[1] - self.init_cls) // self.inc + 1
                    task_correct += (pred_task_ids.cpu() == task_ids).sum()

                    pred_task_y = torch.max(task_logits, dim=1)[1]
                    task_acc += (pred_task_y.cpu() == targets).sum()
                    total += len(targets)



        if calc_task_acc:
            logging.info("Task correct: {}".format(tensor2numpy(task_correct) * 100 / total))
            logging.info("Task acc: {}".format(tensor2numpy(task_acc) * 100 / total))
        if self.paper_qkd and qgtm_total > 0:
            mean_alpha_by_task = qgtm_alpha_sums / qgtm_task_counts.clamp_min(1).unsqueeze(1)
            logging.info("QGTM routing accuracy: {:.2f}".format(
                100.0 * qgtm_correct / qgtm_total
            ))
            logging.info("QGTM routing confusion (rows=true, cols=pred):\n{}".format(
                qgtm_confusion.cpu().numpy()
            ))
            logging.info("QGTM mean alpha by true task:\n{}".format(
                mean_alpha_by_task.cpu().numpy()
            ))
            router = getattr(self._network.backbone, "svd_free_qgtm", None)
            if router is not None and router.router_learnable_temp:
                logging.info("QGTM learned temperature: {:.4f}".format(
                    float(router.current_temperature())))
        return np.concatenate(y_pred), np.concatenate(y_true)
    
    @torch.no_grad()
    def _extract_ca_features(self, model, inputs):
        """Features whose per-class Gaussian is stored for classifier alignment."""
        if self.ca_feature_source == "trained_adapter":
            return model.backbone.extract_adapter_features(inputs, adapter_index=-1)
        return model(inputs, test=False)["features"]

    @torch.no_grad()
    def _compute_mean(self, model):
        model.eval()
        for class_idx in range(self._known_classes, self._total_classes):
            data, targets, idx_dataset = self.data_manager.get_dataset(
                np.arange(class_idx, class_idx + 1),
                source="train",
                mode="test",
                ret_data=True,
            )
            idx_loader = make_loader(
                idx_dataset, self.batch_size*3, False, self.args.get("num_workers", 4), self.args
            )

            vectors = []
            ref_vectors = []
            reuse_ca = self._ref_equals_ca_features()
            for _, _inputs, _targets in idx_loader:
                _inputs = _inputs.to(self._device)
                if self.classifier_alignment:
                    _vectors = self._extract_ca_features(model, _inputs)

                    # 检查特征是否有效
                    if torch.isnan(_vectors).any() or torch.isinf(_vectors).any():
                        logging.warning(f"[_compute_mean] Class {class_idx}: features contain NaN/Inf, skipping batch")
                        continue

                    vectors.append(_vectors)
                if self.need_ref_stats:
                    _ref = _vectors if reuse_ca else model.backbone.extract_router_features(_inputs)
                    if torch.isfinite(_ref).all():
                        ref_vectors.append(_ref.float())

            if self.need_ref_stats:
                self._store_ref_stats(class_idx, ref_vectors)
            if not self.classifier_alignment:
                continue

            if len(vectors) == 0:
                logging.error(f"[_compute_mean] Class {class_idx}: No valid features, cannot compute mean/cov")
                # 使用随机初始化作为fallback
                feature_dim = model.backbone.embed_dim
                self.cls_mean[class_idx] = torch.randn(feature_dim).to(self._device) * 0.01
                if self.args["ca_storage_efficient_method"] == 'covariance':
                    self.cls_cov[class_idx] = self._store_cov(torch.eye(feature_dim).to(self._device))
                elif self.args["ca_storage_efficient_method"] == 'variance':
                    self.cls_cov[class_idx] = torch.eye(feature_dim).to(self._device)
                continue

            vectors = torch.cat(vectors, dim=0)

            if self.args["ca_storage_efficient_method"] == 'covariance':
                features_per_cls = vectors
                mean = features_per_cls.mean(dim=0)

                # 检查均值是否有效
                if torch.isnan(mean).any() or torch.isinf(mean).any():
                    logging.error(f"[_compute_mean] Class {class_idx}: computed mean contains NaN/Inf")
                    mean = torch.zeros_like(mean)

                self.cls_mean[class_idx] = mean.to(self._device)

                # 计算协方差并添加正则化
                try:
                    cov = torch.cov(features_per_cls.T) + (torch.eye(mean.shape[-1]) * 1e-3).to(self._device)

                    # 检查协方差是否有效
                    if torch.isnan(cov).any() or torch.isinf(cov).any():
                        logging.error(f"[_compute_mean] Class {class_idx}: computed cov contains NaN/Inf, using identity")
                        cov = torch.eye(mean.shape[-1]).to(self._device)

                    self.cls_cov[class_idx] = self._store_cov(cov)
                except Exception as e:
                    logging.error(f"[_compute_mean] Class {class_idx}: cov computation failed: {e}, using identity")
                    self.cls_cov[class_idx] = self._store_cov(torch.eye(mean.shape[-1]).to(self._device))

            elif self.args["ca_storage_efficient_method"] == 'variance':
                features_per_cls = vectors
                mean = features_per_cls.mean(dim=0)

                # 检查均值是否有效
                if torch.isnan(mean).any() or torch.isinf(mean).any():
                    logging.error(f"[_compute_mean] Class {class_idx}: computed mean contains NaN/Inf")
                    mean = torch.zeros_like(mean)

                self.cls_mean[class_idx] = mean.to(self._device)

                # 计算方差并添加正则化
                try:
                    cov = torch.cov(features_per_cls.T) + (torch.eye(mean.shape[-1]) * 1e-3).to(self._device)
                    var = torch.diag(cov)

                    # 检查方差是否有效
                    if torch.isnan(var).any() or torch.isinf(var).any():
                        logging.error(f"[_compute_mean] Class {class_idx}: computed var contains NaN/Inf, using ones")
                        var = torch.ones(mean.shape[-1]).to(self._device)

                    self.cls_cov[class_idx] = var
                except Exception as e:
                    logging.error(f"[_compute_mean] Class {class_idx}: var computation failed: {e}, using ones")
                    self.cls_cov[class_idx] = torch.ones(mean.shape[-1]).to(self._device)

            elif self.args["ca_storage_efficient_method"] == 'multi-centroid':
                from sklearn.cluster import KMeans
                n_clusters = self.args["n_centroids"]  # 10
                features_per_cls = vectors.cpu().numpy()

                try:
                    kmeans = KMeans(n_clusters=n_clusters, n_init='auto', random_state=42)
                    kmeans.fit(features_per_cls)
                    cluster_labels = kmeans.labels_
                    cluster_means = []
                    cluster_vars = []

                    for i in range(n_clusters):
                        cluster_data = features_per_cls[cluster_labels == i]

                        if len(cluster_data) == 0:
                            logging.warning(f"[_compute_mean] Class {class_idx} cluster {i}: empty cluster, skipping")
                            continue

                        cluster_mean = torch.tensor(np.mean(cluster_data, axis=0), dtype=torch.float64).to(self._device)
                        cluster_var = torch.tensor(np.var(cluster_data, axis=0), dtype=torch.float64).to(self._device)

                        # 检查是否有效
                        if torch.isnan(cluster_mean).any() or torch.isinf(cluster_mean).any():
                            logging.warning(f"[_compute_mean] Class {class_idx} cluster {i}: mean contains NaN/Inf, skipping")
                            continue

                        if torch.isnan(cluster_var).any() or torch.isinf(cluster_var).any():
                            logging.warning(f"[_compute_mean] Class {class_idx} cluster {i}: var contains NaN/Inf, skipping")
                            continue

                        # 添加小的正则化项避免零方差
                        cluster_var = cluster_var + 1e-6

                        cluster_means.append(cluster_mean)
                        cluster_vars.append(cluster_var)

                    if len(cluster_means) == 0:
                        logging.error(f"[_compute_mean] Class {class_idx}: all clusters invalid, using fallback")
                        # Fallback: 使用整体均值和方差
                        cluster_means = [torch.tensor(np.mean(features_per_cls, axis=0), dtype=torch.float64).to(self._device)]
                        cluster_vars = [torch.tensor(np.var(features_per_cls, axis=0), dtype=torch.float64).to(self._device) + 1e-6]

                    self.cls_mean[class_idx] = cluster_means
                    self.cls_cov[class_idx] = cluster_vars

                except Exception as e:
                    logging.error(f"[_compute_mean] Class {class_idx}: clustering failed: {e}, using fallback")
                    # Fallback: 使用整体均值和方差
                    cluster_means = [torch.tensor(np.mean(features_per_cls, axis=0), dtype=torch.float64).to(self._device)]
                    cluster_vars = [torch.tensor(np.var(features_per_cls, axis=0), dtype=torch.float64).to(self._device) + 1e-6]
                    self.cls_mean[class_idx] = cluster_means
                    self.cls_cov[class_idx] = cluster_vars


    # ------------------------------------------------------------------
    # Exemplar-free router alignment (SVD-free QGTM)
    # ------------------------------------------------------------------
    def _ref_equals_ca_features(self):
        """At task 0 the router's h_ref (adapter_list[0]) is exactly the CA feature of the
        adapter just trained: reuse it (no second pass, shared storage)."""
        bb = self._network.backbone
        return (self.classifier_alignment and self._cur_task == 0
                and self.ca_feature_source == "trained_adapter"
                and self.args["ca_storage_efficient_method"] == "covariance"
                and getattr(bb, "router_feature_source", "first_adapter") == "first_adapter")

    @torch.no_grad()
    def _store_ref_stats(self, class_idx, ref_vectors):
        if not ref_vectors:
            logging.error(f"[router-ref] class {class_idx}: no valid h_ref features")
            dim = self._network.backbone.embed_dim
            self.ref_cls_mean[class_idx] = torch.zeros(dim, device=self._device)
            self.ref_cls_cov[class_idx] = self._store_cov(torch.eye(dim, device=self._device))
            return
        v = torch.cat(ref_vectors, 0)
        self.ref_cls_mean[class_idx] = v.mean(0)
        # same shrinkage as the classifier-alignment covariance
        self.ref_cls_cov[class_idx] = self._store_cov(
            torch.cov(v.T) + 1e-3 * torch.eye(v.shape[1], device=v.device))

    def _share_ref_stats_with_ca(self):
        """Task 0: point the reference statistics at the identical CA tensors (stored once)."""
        if not self._ref_equals_ca_features():
            return
        for c in range(self._known_classes, self._total_classes):
            if c in self.cls_mean and c in self.cls_cov and c in self.ref_cls_mean:
                if torch.allclose(self.cls_mean[c].float(), self.ref_cls_mean[c], atol=1e-5):
                    self.ref_cls_mean[c] = self.cls_mean[c]
                    self.ref_cls_cov[c] = self.cls_cov[c]

    def _ref_class_means_by_task(self):
        out = []
        for t in range(self._cur_task + 1):
            lo, hi = self.get_cls_range(t)
            out.append(torch.stack([self.ref_cls_mean[c].float() for c in range(lo, hi)]))
        return out

    @torch.no_grad()
    def _update_router_references(self):
        """Centring mean + per-task prototypes of the router from the h_ref class means."""
        self._share_ref_stats_with_ca()
        router = getattr(self._network.backbone, "svd_free_qgtm", None)
        if router is None or not router.uses_reference_stats:
            return
        router.set_reference_statistics(self._ref_class_means_by_task())
        logging.info("[router-ref] %d classes / %d tasks: prototypes=%s centred=%s",
                     len(self.ref_cls_mean), self._cur_task + 1,
                     tuple(router.task_ref_prototypes.shape) if router.router_use_proto_affinity else None,
                     router.router_center_features)

    def _sample_router_alignment_set(self, n_tasks):
        """Task-balanced Gaussian replay in h_ref space -> (x [N, d], task ids [N])."""
        per_task = [list(range(*self.get_cls_range(t))) for t in range(n_tasks)]
        max_c = max(len(c) for c in per_task)
        xs, ys = [], []
        for t, classes in enumerate(per_task):
            n_per_class = int(np.ceil(self.router_align_samples_per_class * max_c / len(classes)))
            for c in classes:
                xs.append(self._ref_dists[c].sample((n_per_class,)))
                ys.append(torch.full((n_per_class,), t, dtype=torch.long, device=self._device))
        return torch.cat(xs, 0), torch.cat(ys, 0)

    def _align_router(self, model):
        """Fit only the SVD-free QGTM to task identity on Gaussian replay of the
        reference features (exemplar-free; 768-d vectors, no ViT pass)."""
        bb = model.backbone
        router = bb.svd_free_qgtm
        if sum(p.numel() for p in router.parameters()) == 0:
            # e.g. router_backend='proto_cosine': nothing to fit, no (empty) optimizer
            logging.info("RouterAlign skipped: router has 0 trainable parameters "
                         "(router_backend=%s)", getattr(router, "router_backend", "?"))
            return
        # a tau left at the clamp floor by earlier tasks saturates the softmax as soon as
        # a new task is added: every alignment starts again from router_init_temp
        router.reset_temperature()
        n_tasks = len(bb.adapter_list)
        factors = tuple(f.detach() for f in bb._historical_pool(n_tasks))
        start = time.time()
        self._ref_dists = {}
        for t in range(n_tasks):
            for c in range(*self.get_cls_range(t)):
                mean = self.ref_cls_mean[c].to(self._device).float()
                cov = self.ref_cls_cov[c].to(self._device).float()
                cov = cov + 1e-4 * torch.eye(cov.shape[0], device=self._device)
                # offload: only the Cholesky factor is kept, in CPU RAM (identical draws)
                self._ref_dists[c] = (OffloadedGaussian(mean, cov) if getattr(self, "ca_cov_offload", True)
                                      else MultivariateNormal(mean, cov))
                del cov
        flags = {p: p.requires_grad for p in model.parameters()}
        for p in model.parameters():
            p.requires_grad_(False)
        params = list(router.parameters())
        for p in params:
            p.requires_grad_(True)
        optimizer = optim.AdamW(params, lr=self.router_align_lr, weight_decay=0.0)
        criterion = nn.CrossEntropyLoss()
        bs = self.router_align_batch_size
        try:
            for epoch in range(self.router_align_epochs):
                with torch.no_grad():
                    x, y = self._sample_router_alignment_set(n_tasks)
                perm = torch.randperm(x.shape[0], device=x.device)
                x, y = x[perm], y[perm]
                tot_loss, correct = 0.0, 0
                for i in range(0, x.shape[0], bs):
                    xb, yb = x[i:i + bs], y[i:i + bs]
                    logits, _ = router.compute_logits(xb, factors)
                    loss = criterion(logits, yb)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    tot_loss += loss.item() * xb.shape[0]
                    correct += (logits.argmax(-1) == yb).sum().item()
                logging.info("RouterAlign task %d epoch %d/%d loss %.4f synth_acc %.2f tau %.4f",
                             self._cur_task, epoch + 1, self.router_align_epochs,
                             tot_loss / x.shape[0], 100.0 * correct / x.shape[0],
                             float(router.current_temperature()))
        finally:
            for p, f in flags.items():
                p.requires_grad_(f)
            del self._ref_dists
        logging.info("[ROUTER ALIGNMENT] Task %d: %d tasks, %.2fs", self._cur_task, n_tasks,
                     time.time() - start)

    def classifer_align(self, model):
        model.train()

        run_epochs = self.crct_epochs
        # only the classifier: the Gaussian replay is fed through ``fc_only=True``, so the
        # adapters / routers must neither be handed to the optimizer nor change
        param_list = [(n, p) for n, p in model.named_parameters()
                      if p.requires_grad and (n.startswith('backbone.head.') or n.startswith('head.'))]
        if not param_list:
            raise RuntimeError("classifier alignment found no trainable head parameters")
        network_params = _head_param_groups(param_list, self.ca_lr, self.weight_decay)
        optimizer = optim.SGD(network_params, lr=self.ca_lr, momentum=0.9, weight_decay=5e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=run_epochs)

        # 记录分类器对齐的时间
        ca_epoch_times = []

        # ========== 组件级 Runtime Breakdown ==========
        kd_component_times = {
            'data_sampling': [],
            'forward': [],
            'kd_loss': [],
            'backward': [],
            'optimizer_step': []
        }

        prog_bar = tqdm(range(run_epochs))
        for epoch in prog_bar:
            epoch_start_time = time.time()

            # 每个epoch的组件时间累计
            epoch_kd_times = {
                'data_sampling': 0.0,
                'forward': 0.0,
                'kd_loss': 0.0,
                'backward': 0.0,
                'optimizer_step': 0.0
            }

            # Data Sampling (Knowledge Distillation)
            t0 = time.time()
            sampled_data = []
            sampled_label = []
            num_sampled_pcls = self.batch_size * 5

            if self.args["ca_storage_efficient_method"] in ['covariance', 'variance']:
                for class_idx in range(self._total_classes):
                    mean = self.cls_mean[class_idx].to(self._device)
                    cov = self.cls_cov[class_idx].to(self._device)

                    # 检查均值是否有效
                    if torch.isnan(mean).any() or torch.isinf(mean).any():
                        logging.warning(f"[CA] Class {class_idx}: mean contains NaN/Inf, skipping")
                        continue

                    if self.args["ca_storage_efficient_method"] == 'variance':
                        cov = torch.diag(cov)

                    # 检查协方差是否有效
                    if torch.isnan(cov).any() or torch.isinf(cov).any():
                        logging.warning(f"[CA] Class {class_idx}: cov contains NaN/Inf, skipping")
                        continue

                    # 添加正则化确保协方差矩阵正定
                    cov = cov + torch.eye(cov.shape[0]).to(self._device) * 1e-3

                    try:
                        m = MultivariateNormal(mean.float(), cov.float())
                        sampled_data_single = m.sample(sample_shape=(num_sampled_pcls,))

                        # 检查采样数据是否有效
                        if torch.isnan(sampled_data_single).any() or torch.isinf(sampled_data_single).any():
                            logging.warning(f"[CA] Class {class_idx}: sampled data contains NaN/Inf, skipping")
                            continue

                        sampled_data.append(sampled_data_single)
                        sampled_label.extend([class_idx] * num_sampled_pcls)
                    except Exception as e:
                        logging.warning(f"[CA] Class {class_idx}: sampling failed with error {e}, skipping")
                        continue

            elif self.args["ca_storage_efficient_method"] == 'multi-centroid':
                for class_idx in range(self._total_classes):
                    for cluster in range(len(self.cls_mean[class_idx])):
                        mean = self.cls_mean[class_idx][cluster]
                        var = self.cls_cov[class_idx][cluster]

                        # 检查均值和方差是否有效
                        if torch.isnan(mean).any() or torch.isinf(mean).any():
                            logging.warning(f"[CA] Class {class_idx} cluster {cluster}: mean contains NaN/Inf, skipping")
                            continue

                        if torch.isnan(var).any() or torch.isinf(var).any():
                            logging.warning(f"[CA] Class {class_idx} cluster {cluster}: var contains NaN/Inf, skipping")
                            continue

                        if var.mean() == 0:
                            continue

                        # 增强正则化
                        try:
                            m = MultivariateNormal(mean.float(), (torch.diag(var) + 1e-3 * torch.eye(mean.shape[0]).to(mean.device)).float())
                            sampled_data_single = m.sample(sample_shape=(num_sampled_pcls,))

                            # 检查采样数据是否有效
                            if torch.isnan(sampled_data_single).any() or torch.isinf(sampled_data_single).any():
                                logging.warning(f"[CA] Class {class_idx} cluster {cluster}: sampled data contains NaN/Inf, skipping")
                                continue

                            sampled_data.append(sampled_data_single)
                            sampled_label.extend([class_idx] * num_sampled_pcls)
                        except Exception as e:
                            logging.warning(f"[CA] Class {class_idx} cluster {cluster}: sampling failed with error {e}, skipping")
                            continue
            else:
                raise NotImplementedError

            # 检查是否有有效的采样数据
            if len(sampled_data) == 0:
                logging.warning(f"[CA] Epoch {epoch}: No valid sampled data, skipping this epoch")
                continue

            sampled_data = torch.cat(sampled_data, dim=0).float().to(self._device)
            sampled_label = torch.tensor(sampled_label).long().to(self._device)
            torch.cuda.synchronize(self._device)
            t1 = time.time()
            epoch_kd_times['data_sampling'] += (t1 - t0)

            if epoch == 0:
                print("sampled data shape: ", sampled_data.shape)

            inputs = sampled_data
            targets = sampled_label

            sf_indexes = torch.randperm(inputs.size(0))
            inputs = inputs[sf_indexes]
            targets = targets[sf_indexes]

            losses = 0.0
            correct, total = 0, 0
            num_valid_batches = 0

            # 动态计算batch数量
            num_batches = inputs.size(0) // num_sampled_pcls

            for _iter in range(num_batches):
                inp = inputs[_iter * num_sampled_pcls:(_iter + 1) * num_sampled_pcls]
                tgt = targets[_iter * num_sampled_pcls:(_iter + 1) * num_sampled_pcls]

                # 再次检查输入是否有效
                if torch.isnan(inp).any() or torch.isinf(inp).any():
                    logging.warning(f"[CA] Epoch {epoch} batch {_iter}: input contains NaN/Inf, skipping")
                    continue

                # Forward
                t2 = time.time()
                outputs = model(inp, fc_only=True)
                logits = outputs['logits'][:, :self._total_classes]
                torch.cuda.synchronize(self._device)
                t3 = time.time()
                epoch_kd_times['forward'] += (t3 - t2)

                # KD Loss Computation
                t4 = time.time()
                loss = F.cross_entropy(logits, tgt)
                torch.cuda.synchronize(self._device)
                t5 = time.time()
                epoch_kd_times['kd_loss'] += (t5 - t4)

                # 检查loss是否有效
                if torch.isnan(loss) or torch.isinf(loss):
                    logging.warning(f"[CA] Epoch {epoch} batch {_iter}: loss is NaN/Inf, skipping")
                    continue

                _, preds = torch.max(logits, dim=1)

                correct += preds.eq(tgt.expand_as(preds)).cpu().sum()
                total += len(tgt)

                # Backward
                t6 = time.time()
                optimizer.zero_grad()
                loss.backward()
                # 添加梯度裁剪防止梯度爆炸
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                torch.cuda.synchronize(self._device)
                t7 = time.time()
                epoch_kd_times['backward'] += (t7 - t6)

                # Optimizer Step
                t8 = time.time()
                optimizer.step()
                torch.cuda.synchronize(self._device)
                t9 = time.time()
                epoch_kd_times['optimizer_step'] += (t9 - t8)

                losses += loss.item()
                num_valid_batches += 1

            # 记录每个epoch的组件时间
            for key in kd_component_times:
                kd_component_times[key].append(epoch_kd_times[key])

            scheduler.step()

            epoch_end_time = time.time()
            epoch_time = epoch_end_time - epoch_start_time
            ca_epoch_times.append(epoch_time)

            # 避免除以0
            if num_valid_batches > 0 and total > 0:
                ca_acc = np.round(tensor2numpy(correct) * 100 / total, decimals=2)
                avg_loss = losses / num_valid_batches
            else:
                ca_acc = 0.0
                avg_loss = 0.0

            info = "Task {}, Epoch {}/{} => Loss {:.3f}, CA_accy {:.2f}, Time {:.2f}s".format(
                self._cur_task,
                epoch + 1,
                self.crct_epochs,
                avg_loss,
                ca_acc,
                epoch_time,
            )
            prog_bar.set_description(info)

        logging.info(info)

        # 记录平均分类器对齐性能
        if len(ca_epoch_times) > 0:
            avg_ca_epoch_time = np.mean(ca_epoch_times)
            logging.info(f"[CLASSIFIER ALIGNMENT] Avg Epoch Time: {avg_ca_epoch_time:.2f}s")

        # ========== 组件级 Runtime Breakdown 统计 ==========
        if len(ca_epoch_times) > 0:
            logging.info("=" * 80)
            logging.info(f"[COMPONENT-LEVEL RUNTIME BREAKDOWN] Task {self._cur_task} - KD Training")
            logging.info("-" * 80)
            total_kd_time = 0.0
            for component, times in kd_component_times.items():
                if len(times) > 0:
                    avg_time = np.mean(times)
                    total_kd_time += avg_time
                    logging.info(f"  {component:25s}: {avg_time:8.3f}s per epoch")

            logging.info("-" * 80)
            for component, times in kd_component_times.items():
                if len(times) > 0:
                    avg_time = np.mean(times)
                    percentage = (avg_time / total_kd_time * 100) if total_kd_time > 0 else 0
                    logging.info(f"  {component:25s}: {percentage:6.2f}%")
            logging.info("=" * 80)
