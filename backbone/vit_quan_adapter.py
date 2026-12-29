# --------------------------------------------------------
# Quantum Task Identification with Adapter for Class-Incremental Learning
# --------------------------------------------------------

import math
import os
import torch
import torch.nn as nn
from timm.models.layers import DropPath
import timm
from functools import partial
from collections import OrderedDict
from timm.models.vision_transformer import PatchEmbed
import copy

from backbone.paper_qkd import (
    QuantumGatedTaskModulation,
    TaskRepresentationBank,
    weighted_adapter_fusion,
)
from backbone.quanta_adapter import QuanTAAdapter
from backbone.stiefel_adapter import (StiefelSVDAdapter, LieFusionPool, FusedStiefelLayer,
                                      CompressedStiefelAdapter, SelectedStiefelLayer)
from backbone.amp_utils import fp32_region, cast_outputs_fp32
from backbone.cosine_head import CosineHead, cosine_logits
from backbone.lie_quantizer import AdaptiveLieQuantizer, PackedLieTensor, pack_lie_tensor, to_groups
from backbone.svd_free_qgtm import (SVDFreeQGTM, ROUTER_FLAGS, ROUTER_DEFAULTS,
                                    ROUTER_BACKEND_DEFAULTS, normalize_backend_config)


def _resolve_checkpoint(path):
    expanded = os.path.expanduser(path)
    if os.path.isfile(expanded):
        return expanded
    base = os.path.basename(expanded)
    for root in (os.environ.get('PRETRAIN_DIR'),
                 os.path.join(os.environ['TORCH_HOME'], 'hub', 'checkpoints')
                 if os.environ.get('TORCH_HOME') else None):
        if root and os.path.isfile(os.path.join(root, base)):
            return os.path.join(root, base)
    cached = os.path.expanduser(
        os.path.join("~/.cache/torch/hub/checkpoints", os.path.basename(expanded))
    )
    return cached if os.path.isfile(cached) else expanded

# ============ Quantum Circuit Components ============

class QuantumGate(nn.Module):
    """基础量子门"""
    def __init__(self, n_qubits: int):
        super().__init__()
        self.n_qubits = n_qubits
        self.dim = 2 ** n_qubits

class ParameterizedQuantumGate(QuantumGate):
    """参数化量子旋转门"""
    def __init__(self, n_qubits: int, qubit_idx: int, gate_type: str = 'RY'):
        super().__init__(n_qubits)
        self.qubit_idx = qubit_idx
        self.gate_type = gate_type
        self.theta = nn.Parameter(torch.randn(1) * 0.1)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        batch_size = state.size(0)
        device = state.device

        if self.gate_type == 'RY':
            cos_half = torch.cos(self.theta / 2)
            sin_half = torch.sin(self.theta / 2)
            # torch.tensor([...]) copies tensor values and detaches them from the
            # autograd graph.  Stack the entries instead so theta is trainable.
            gate_matrix = torch.stack(
                (
                    torch.stack((cos_half, -sin_half)),
                    torch.stack((sin_half, cos_half)),
                )
            ).squeeze(-1).to(device=device, dtype=state.dtype)
        elif self.gate_type == 'RZ':
            exp_pos = torch.exp(1j * self.theta / 2)
            exp_neg = torch.exp(-1j * self.theta / 2)
            zero = torch.zeros_like(exp_pos)
            gate_matrix = torch.stack(
                (
                    torch.stack((exp_neg, zero)),
                    torch.stack((zero, exp_pos)),
                )
            ).squeeze(-1).to(device=device, dtype=state.dtype)
        else:
            raise ValueError(f"Unsupported gate type: {self.gate_type}")

        full_gate = self._construct_full_gate(gate_matrix, device, state.dtype)
        return torch.matmul(full_gate, state.unsqueeze(-1)).squeeze(-1)

    def _construct_full_gate(self, gate_matrix: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.n_qubits == 1:
            return gate_matrix
        ops = [torch.eye(2, device=device, dtype=dtype) for _ in range(self.n_qubits)]
        ops[self.qubit_idx] = gate_matrix
        result = ops[0]
        for op in ops[1:]:
            result = torch.kron(result, op)
        return result

class CNOTGate(QuantumGate):
    """CNOT门"""
    def __init__(self, n_qubits: int, control_qubit: int, target_qubit: int):
        super().__init__(n_qubits)
        self.control_qubit = control_qubit
        self.target_qubit = target_qubit

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        device = state.device
        cnot_matrix = self._construct_cnot_matrix(device, state.dtype)
        return torch.matmul(cnot_matrix, state.unsqueeze(-1)).squeeze(-1)

    def _construct_cnot_matrix(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        dim = 2 ** self.n_qubits
        cnot_matrix = torch.zeros((dim, dim), device=device, dtype=dtype)
        for i in range(dim):
            control_bit = (i >> (self.n_qubits - 1 - self.control_qubit)) & 1
            if control_bit == 1:
                target_flipped = i ^ (1 << (self.n_qubits - 1 - self.target_qubit))
                cnot_matrix[target_flipped, i] = 1
            else:
                cnot_matrix[i, i] = 1
        return cnot_matrix

class QuantumFeatureEncoder(nn.Module):
    """量子特征编码器"""
    def __init__(self, feature_dim: int, n_qubits: int):
        super().__init__()
        self.feature_dim = feature_dim
        self.n_qubits = n_qubits
        self.state_dim = 2 ** n_qubits
        self.feature_proj = nn.Linear(feature_dim, self.state_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        projected = self.feature_proj(features)
        angles = projected * math.pi
        amplitudes = torch.cos(angles) + 1j * torch.sin(angles)
        norm = torch.sqrt(torch.sum(torch.abs(amplitudes) ** 2, dim=-1, keepdim=True))
        quantum_state = amplitudes / (norm + 1e-8)
        return quantum_state

class QuantumTaskIdentifier(nn.Module):
    """量子任务识别器 - 基于锚点的自监督聚类，支持EMA和锚点分离损失，支持PQK"""
    def __init__(self, feature_dim: int = 768, n_qubits: int = 6, n_layers: int = 3, max_tasks: int = 10,
                 anchors_per_task: int = 3, ema_decay: float = 0.999, use_pqk: bool = False, n_projectors: int = 4):
        super().__init__()
        self.feature_dim = feature_dim
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.max_tasks = max_tasks
        self.anchors_per_task = anchors_per_task
        self.state_dim = 2 ** n_qubits
        self.ema_decay = ema_decay
        self.use_pqk = use_pqk
        self.n_projectors = n_projectors

        self.encoder = QuantumFeatureEncoder(feature_dim, n_qubits)

        self.quantum_layers = nn.ModuleList()
        for layer in range(n_layers):
            layer_gates = nn.ModuleList()
            for qubit in range(n_qubits):
                layer_gates.append(ParameterizedQuantumGate(n_qubits, qubit, 'RY'))
                layer_gates.append(ParameterizedQuantumGate(n_qubits, qubit, 'RZ'))
            for qubit in range(n_qubits - 1):
                layer_gates.append(CNOTGate(n_qubits, qubit, qubit + 1))
            self.quantum_layers.append(layer_gates)

        self.ema_quantum_layers = nn.ModuleList()
        for layer in range(n_layers):
            ema_layer_gates = nn.ModuleList()
            for qubit in range(n_qubits):
                ema_layer_gates.append(ParameterizedQuantumGate(n_qubits, qubit, 'RY'))
                ema_layer_gates.append(ParameterizedQuantumGate(n_qubits, qubit, 'RZ'))
            for qubit in range(n_qubits - 1):
                ema_layer_gates.append(CNOTGate(n_qubits, qubit, qubit + 1))
            self.ema_quantum_layers.append(ema_layer_gates)

        # 初始化EMA参数
        self._init_ema_params()

        # EMA参数不参与梯度计算
        for ema_layer in self.ema_quantum_layers:
            for gate in ema_layer:
                for param in gate.parameters():
                    param.requires_grad = False

        # ========== PQK 相关组件 ==========
        if self.use_pqk:
            # 可学习的投影算子（测量基）
            # 每个投影算子是一个 state_dim x state_dim 的复数矩阵
            self.projectors = nn.ParameterList([
                nn.Parameter(torch.randn(self.state_dim, self.state_dim, dtype=torch.complex64) * 0.1)
                for _ in range(n_projectors)
            ])

            # 投影算子的权重
            self.projector_weights = nn.Parameter(torch.ones(n_projectors) / n_projectors)

            print(f"Using PQK with {n_projectors} projectors")
        else:
            print("Using standard fidelity-based quantum identifier")

        # 任务锚点存储 [task_id][anchor_id] -> quantum_state
        self.register_buffer('task_anchors', torch.zeros(max_tasks, anchors_per_task, self.state_dim, dtype=torch.complex64))
        self.register_buffer('anchor_counts', torch.zeros(max_tasks, anchors_per_task))
        self.register_buffer('task_active', torch.zeros(max_tasks, dtype=torch.bool))

        # 训练期间的样本统计（每个epoch重置）
        self.register_buffer('epoch_sample_counts', torch.zeros(max_tasks, anchors_per_task))

        # 当前活跃任务ID
        self.current_task_id = -1

    def _init_ema_params(self):
        """初始化EMA参数，复制当前参数到EMA模块"""
        with torch.no_grad():
            for layer_idx in range(self.n_layers):
                for gate_idx in range(len(self.quantum_layers[layer_idx])):
                    current_gate = self.quantum_layers[layer_idx][gate_idx]
                    ema_gate = self.ema_quantum_layers[layer_idx][gate_idx]

                    # 复制参数
                    if hasattr(current_gate, 'theta') and hasattr(ema_gate, 'theta'):
                        ema_gate.theta.data.copy_(current_gate.theta.data)

    def update_ema(self):
        """更新EMA参数，在每次训练步骤后调用"""
        with torch.no_grad():
            for layer_idx in range(self.n_layers):
                for gate_idx in range(len(self.quantum_layers[layer_idx])):
                    current_gate = self.quantum_layers[layer_idx][gate_idx]
                    ema_gate = self.ema_quantum_layers[layer_idx][gate_idx]

                    # EMA更新公式: ema_param = ema_decay * ema_param + (1 - ema_decay) * current_param
                    if hasattr(current_gate, 'theta') and hasattr(ema_gate, 'theta'):
                        ema_gate.theta.data.mul_(self.ema_decay).add_(
                            current_gate.theta.data, alpha=1 - self.ema_decay
                        )

    def set_task_id(self, task_id: int):
        """设置当前任务ID"""
        self.current_task_id = task_id

    def forward_with_ema(self, features, use_ema: bool = False):
        """使用EMA参数进行前向传播，用于评估旧任务性能"""
        quantum_state = self.encoder(features['features'])
        current_state = quantum_state

        # 选择使用当前参数还是EMA参数
        layers_to_use = self.ema_quantum_layers if use_ema else self.quantum_layers

        # 通过量子层
        for layer_gates in layers_to_use:
            for gate in layer_gates:
                current_state = gate(current_state)

        return current_state

    def forward(self, features, task_id, mode):
        """
        前向传播
        Args:
            features: 输入特征 [B, feature_dim]
            task_id: 当前任务ID（训练时使用）
            mode: 'training' 或 'inference'
        """
        quantum_state = self.encoder(features)
        current_state = quantum_state

        # 通过量子层
        for layer_gates in self.quantum_layers:
            for gate in layer_gates:
                current_state = gate(current_state)

        if mode == 'training' and task_id is not None:
            # 训练模式：更新当前任务的锚点
            self._update_task_anchors(current_state, task_id)
            return current_state

        elif mode == 'inference':
            # 推理模式：计算与所有锚点的保真度
            predicted_tasks, confidences = self._compute_anchor_fidelity(current_state)
            return predicted_tasks, confidences

        return current_state

    def _update_task_anchors(self, quantum_states: torch.Tensor, task_id: int):
        """更新任务锚点 - 自监督聚类"""
        with torch.no_grad():
            self.task_active[task_id] = True

            batch_size = quantum_states.size(0)

            for sample_idx in range(batch_size):
                sample_state = quantum_states[sample_idx]

                # 找到最接近的锚点进行更新
                if self.anchor_counts[task_id].sum() == 0:
                    # 初始化第一个锚点
                    self.task_anchors[task_id, 0] = sample_state
                    self.anchor_counts[task_id, 0] = 1
                    self.epoch_sample_counts[task_id, 0] += 1
                else:
                    # 计算与现有锚点的保真度
                    fidelities = []
                    for anchor_idx in range(self.anchors_per_task):
                        if self.anchor_counts[task_id, anchor_idx] > 0:
                            anchor = self.task_anchors[task_id, anchor_idx]
                            fidelity = self._compute_fidelity(sample_state.unsqueeze(0), anchor.unsqueeze(0))
                            fidelities.append(fidelity.item())
                        else:
                            fidelities.append(-1)  # 未使用的锚点

                    max_fidelity = max([f for f in fidelities if f >= 0], default=0)

                    # 如果保真度较低，创建新锚点；否则更新现有锚点
                    if max_fidelity < 0.7 and (self.anchor_counts[task_id] == 0).any():
                        # 创建新锚点
                        empty_anchor_indices = (self.anchor_counts[task_id] == 0).nonzero(as_tuple=True)[0]
                        if len(empty_anchor_indices) > 0:
                            empty_anchor_idx = empty_anchor_indices[0].item()
                            self.task_anchors[task_id, empty_anchor_idx] = sample_state
                            self.anchor_counts[task_id, empty_anchor_idx] = 1
                            self.epoch_sample_counts[task_id, empty_anchor_idx] += 1
                    else:
                        # 更新最接近的锚点 - 使用EMA更新
                        valid_fidelities = [f for f in fidelities if f >= 0]
                        if len(valid_fidelities) > 0:
                            best_anchor_idx = fidelities.index(max(valid_fidelities))
                            alpha = 0.1  # 学习率
                            updated_anchor = (
                                (1 - alpha) * self.task_anchors[task_id, best_anchor_idx] +
                                alpha * sample_state
                            )
                            norm = torch.norm(updated_anchor) + 1e-8  # 防止除零
                            self.task_anchors[task_id, best_anchor_idx] = updated_anchor / norm
                            # self.task_anchors[task_id, best_anchor_idx] = (
                            #     (1 - alpha) * self.task_anchors[task_id, best_anchor_idx] +
                            #     alpha * sample_state
                            # )
                            # 只在epoch级别统计样本数
                            self.epoch_sample_counts[task_id, best_anchor_idx] += 1

    def reset_epoch_counts(self, task_id: int):
        """重置指定任务的epoch样本计数"""
        self.epoch_sample_counts[task_id] = 0

    def reset_anchor_counts_for_task(self, task_id: int):
        """重置指定任务的锚点计数 - 在每个epoch开始时调用"""
        # 只重置计数，不重置锚点位置
        active_anchors = (self.anchor_counts[task_id] > 0).sum().item()
        if active_anchors > 0:
            # 保持活跃锚点的状态，但重置计数为1（表示该锚点存在）
            for anchor_idx in range(self.anchors_per_task):
                if self.anchor_counts[task_id, anchor_idx] > 0:
                    self.anchor_counts[task_id, anchor_idx] = 1

    def _compute_anchor_fidelity(self, quantum_states: torch.Tensor):
        """计算与所有任务锚点的保真度"""
        batch_size = quantum_states.size(0)
        predicted_tasks = torch.zeros(batch_size, dtype=torch.long, device=quantum_states.device)
        confidences = torch.zeros(batch_size, device=quantum_states.device)

        # 如果只有一个任务或没有任务，直接返回任务0和高置信度
        active_tasks = torch.sum(self.task_active).item()
        if active_tasks <= 1:
            predicted_tasks.fill_(0)
            confidences.fill_(0.9)  # 给一个较高的默认置信度
            return predicted_tasks, confidences

        for sample_idx in range(batch_size):
            sample_state = quantum_states[sample_idx:sample_idx+1]
            max_fidelity = -1
            best_task = 0

            # 遍历所有活跃任务的锚点
            for task_id in range(self.max_tasks):
                if not self.task_active[task_id]:
                    continue

                # 计算与该任务所有锚点的最大保真度
                task_max_fidelity = 0
                for anchor_idx in range(self.anchors_per_task):
                    if self.anchor_counts[task_id, anchor_idx] > 0:
                        anchor = self.task_anchors[task_id, anchor_idx:anchor_idx+1]
                        fidelity = self._compute_fidelity(sample_state, anchor)
                        task_max_fidelity = max(task_max_fidelity, fidelity.item())

                if task_max_fidelity > max_fidelity:
                    max_fidelity = task_max_fidelity
                    best_task = task_id

            predicted_tasks[sample_idx] = best_task
            confidences[sample_idx] = max(max_fidelity, 0.1)  # 确保最小置信度

        return predicted_tasks, confidences

    def _compute_fidelity(self, state1: torch.Tensor, state2: torch.Tensor):
        """计算两个量子态的保真度或PQK核"""
        if self.use_pqk:
            return self._compute_pqk_kernel(state1, state2)
        else:
            return self._compute_standard_fidelity(state1, state2)

    def _compute_standard_fidelity(self, state1: torch.Tensor, state2: torch.Tensor):
        """标准保真度计算：|<ψ1|ψ2>|²"""
        # 归一化
        state1 = state1 / (torch.norm(state1, dim=-1, keepdim=True) + 1e-8)
        state2 = state2 / (torch.norm(state2, dim=-1, keepdim=True) + 1e-8)

        # 计算保真度 |<ψ1|ψ2>|²
        overlap = torch.sum(torch.conj(state1) * state2, dim=-1)
        fidelity = torch.abs(overlap) ** 2
        return torch.mean(fidelity)

    def _compute_pqk_kernel(self, state1: torch.Tensor, state2: torch.Tensor):
        """PQK (Projected Quantum Kernel) 计算

        K(ψ1, ψ2) = Σ_i w_i * |<ψ1|P_i|ψ2>|²

        其中 P_i 是可学习的投影算子，w_i 是权重
        """
        # 归一化
        state1 = state1 / (torch.norm(state1, dim=-1, keepdim=True) + 1e-8)
        state2 = state2 / (torch.norm(state2, dim=-1, keepdim=True) + 1e-8)

        # Softmax归一化权重
        weights = torch.softmax(self.projector_weights, dim=0)

        kernel_value = 0.0
        for i, projector in enumerate(self.projectors):
            # 确保投影算子是厄米的（Hermitian）
            P = (projector + torch.conj(projector.T)) / 2

            # 计算 <ψ1|P|ψ2>
            # state1: [B, state_dim], P: [state_dim, state_dim], state2: [B, state_dim]
            # 先计算 P|ψ2>
            P_state2 = torch.matmul(state2, P.T)  # [B, state_dim]

            # 然后计算 <ψ1|P|ψ2>
            overlap = torch.sum(torch.conj(state1) * P_state2, dim=-1)  # [B]

            # 取模平方并加权
            projected_fidelity = torch.abs(overlap) ** 2
            kernel_value += weights[i] * projected_fidelity

        return torch.mean(kernel_value)

    def predict_task(self, features: torch.Tensor, threshold: float = 0.5):
        """预测任务ID"""
        predicted_tasks, confidences = self.forward(features, task_id=None, mode='inference')
        # 降低阈值，并且在只有一个任务时直接返回任务0
        if self.task_active.sum() <= 1:
            # 如果只有一个或没有活跃任务，直接预测为任务0
            predicted_tasks.fill_(0)
        else:
            # 低置信度的设为当前最新任务
            unknown_mask = confidences < threshold
            latest_task = torch.sum(self.task_active).item() - 1
            predicted_tasks[unknown_mask] = max(0, latest_task)
        return predicted_tasks, confidences

    def get_task_info(self):
        """获取任务信息统计"""
        info = {}
        for task_id in range(self.max_tasks):
            if self.task_active[task_id]:
                anchor_counts = self.anchor_counts[task_id].cpu().numpy()
                epoch_counts = self.epoch_sample_counts[task_id].cpu().numpy()
                info[f'task_{task_id}'] = {
                    'active_anchors': (anchor_counts > 0).sum(),
                    'total_samples': int(epoch_counts.sum())  # 当前epoch的样本数
                }
        return info

# ============ Adapter Components ============

class Adapter(nn.Module):
    def __init__(self,
                 config=None,
                 d_model=None,
                 bottleneck=None,
                 dropout=0.0,
                 init_option="bert",
                 adapter_scalar="1.0",
                 adapter_layernorm_option="in"):
        super().__init__()
        self.n_embd = config.d_model if d_model is None else d_model
        self.down_size = config.attn_bn if bottleneck is None else bottleneck

        #_before
        self.adapter_layernorm_option = adapter_layernorm_option

        self.adapter_layer_norm_before = None
        if adapter_layernorm_option == "in" or adapter_layernorm_option == "out":
            self.adapter_layer_norm_before = nn.LayerNorm(self.n_embd)

        if adapter_scalar == "learnable_scalar":
            self.scale = nn.Parameter(torch.ones(1))
        else:
            self.scale = float(adapter_scalar)

        self.down_proj = nn.Linear(self.n_embd, self.down_size)
        self.non_linear_func = nn.ReLU()
        self.up_proj = nn.Linear(self.down_size, self.n_embd)

        self.dropout = dropout
        if init_option == "bert":
            raise NotImplementedError
        elif init_option == "lora":
            with torch.no_grad():
                nn.init.kaiming_uniform_(self.down_proj.weight, a=math.sqrt(5))
                nn.init.zeros_(self.up_proj.weight)
                nn.init.zeros_(self.down_proj.bias)
                nn.init.zeros_(self.up_proj.bias)

    def forward(self, x, add_residual=True, residual=None):
        residual = x if residual is None else residual
        if self.adapter_layernorm_option == 'in':
            x = self.adapter_layer_norm_before(x)

        down = self.down_proj(x)
        # down = self.non_linear_func(down) # lora
        down = nn.functional.dropout(down, p=self.dropout, training=self.training)
        up = self.up_proj(down)

        up = up * self.scale

        if self.adapter_layernorm_option == 'out':
            up = self.adapter_layer_norm_before(up)

        if add_residual:
            output = up + residual
        else:
            output = up

        return output

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.,):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return tensor.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def forward(self, x):
        B, N, C = x.shape

        q = self.q_proj(x)
        k = self._shape(self.k_proj(x), -1, B).view(B * self.num_heads, -1, self.head_dim)
        v = self._shape(self.v_proj(x), -1, B).view(B * self.num_heads, -1, self.head_dim)
        q = self._shape(q, N, B).view(B * self.num_heads, -1, self.head_dim)

        # attn = (q @ k.transpose(-2, -1)) * self.scale
        attn_weights = torch.bmm(q, k.transpose(1, 2)) * self.scale

        attn_weights = nn.functional.softmax(attn_weights, dim=-1)
        attn_probs = self.attn_drop(attn_weights)
        attn_output = torch.bmm(attn_probs, v)

        attn_output = attn_output.view(B, self.num_heads, N, self.head_dim)
        attn_output = attn_output.transpose(1, 2)
        attn_output = attn_output.reshape(B, N, C)

        x = self.proj(attn_output)
        x = self.proj_drop(x)

        return x

class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, config=None, layer_id=None):
        super().__init__()
        self.config = config
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)

        self.fc1 = nn.Linear(dim, mlp_hidden_dim)
        self.fc2 = nn.Linear(mlp_hidden_dim, dim)
        self.act = act_layer()
        self.mlp_drop = nn.Dropout(drop)

    def forward(self, x, adapt=None):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        if adapt is not None:
            adapt_x = adapt(x, add_residual=False)
        else:
            adapt_x = None

        residual = x
        x = self.mlp_drop(self.act(self.fc1(self.norm2(x))))
        x = self.drop_path(self.mlp_drop(self.fc2(x)))

        if adapt_x is not None:
            if self.config.ffn_adapt:
                if self.config.ffn_option == 'sequential':
                    x = adapt(x)
                elif self.config.ffn_option == 'parallel':
                    x = x + adapt_x
                else:
                    raise ValueError(self.config.ffn_option)

        x = residual + x
        return x

class VisionTransformer(nn.Module):
    """ViT with Quantum Task Identifier and Adapters"""
    def __init__(self, global_pool=False, img_size=224, patch_size=16, in_chans=3, num_classes=1000,
                 embed_dim=768, depth=12, num_heads=12, mlp_ratio=4., qkv_bias=True,
                 representation_size=None, distilled=False, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0., embed_layer=PatchEmbed, norm_layer=None, act_layer=None,
                 weight_init='', tuning_config=None):
        super().__init__()

        print("I'm using ViT with Quantum Task Identifier and Adapters.")
        self.tuning_config = tuning_config
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim
        self.num_tokens = 2 if distilled else 1
        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        act_layer = act_layer or nn.GELU

        self.patch_embed = embed_layer(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.dist_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if distilled else None
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + self.num_tokens, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.Sequential(*[
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, drop=drop_rate,
                attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer, act_layer=act_layer, 
                config=tuning_config, layer_id=i
                )
                for i in range(depth)])
        self.norm = norm_layer(embed_dim)

        if representation_size and not distilled:
            self.num_features = representation_size
            self.pre_logits = nn.Sequential(OrderedDict([
                ('fc', nn.Linear(embed_dim, representation_size)),
                ('act', nn.Tanh())
            ]))
        else:
            self.pre_logits = nn.Identity()

        self.head = nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity()
        self.use_cosine_head = bool(tuning_config.get('use_cosine_head', False))
        self.cosine_head_scale = float(tuning_config.get('cosine_head_scale', 20.0))
        if self.use_cosine_head:
            # built from the linear head's draw: adapters / routers created below start from
            # the same random numbers with either head
            self.head = CosineHead(self.num_features, num_classes, self.cosine_head_scale,
                                   init_weight=self.head.weight)
        self.head_dist = None
        if distilled:
            self.head_dist = nn.Linear(self.embed_dim, self.num_classes) if num_classes > 0 else nn.Identity()

        self.global_pool = global_pool
        if self.global_pool:
            self.fc_norm = norm_layer(embed_dim)
            del self.norm

        # ====== Task Identifier (支持多种类型) ======
        self.method_variant = tuning_config.get('method_variant', 'anchor_router')
        identifier_type = tuning_config.get('identifier_type', 'quantum')  # quantum/cosine/mlp/attention/rbf

        self.use_svd_free_qgtm = bool(tuning_config.get('use_svd_free_qgtm', False))
        # thin-QR re-orthonormalisation of every Taylor Stiefel factor (default off)
        self.stiefel_qr_reorth = bool(tuning_config.get('stiefel_qr_reorth', False))
        # SVD-free QGTM upgrades (all default off -> original router)
        self.router_config = {k: bool(tuning_config.get(k, False)) for k in ROUTER_FLAGS}
        self.router_config['router_init_temp'] = float(tuning_config.get('router_init_temp', 0.1))
        # quantum-vs-classical router ablation (defaults: the quantum router with spectral scores)
        self.router_config.update(normalize_backend_config(tuning_config))
        if any(self.router_config[k] for k in ROUTER_FLAGS) and not self.use_svd_free_qgtm:
            raise ValueError(f"{', '.join(ROUTER_FLAGS)} require use_svd_free_qgtm=True")
        non_default = (self.router_config['router_backend'] != ROUTER_BACKEND_DEFAULTS['router_backend']
                       or not self.router_config['router_use_spectral'])
        if non_default and not self.use_svd_free_qgtm:
            raise ValueError("router_backend / router_use_spectral require use_svd_free_qgtm=True")
        if self.stiefel_qr_reorth and tuning_config.get('adapter_type', 'bottleneck') != 'stiefel_taylor':
            raise ValueError("stiefel_qr_reorth=True requires adapter_type='stiefel_taylor'")
        if self.use_svd_free_qgtm:
            if tuning_config.get('adapter_type', 'bottleneck') != 'stiefel_taylor':
                raise ValueError(
                    "use_svd_free_qgtm=True requires adapter_type='stiefel_taylor' "
                    f"(got {tuning_config.get('adapter_type', 'bottleneck')!r})"
                )
            if self.method_variant != 'paper_qkd':
                raise ValueError("use_svd_free_qgtm=True requires method_variant='paper_qkd'")
        # ---- Step 4: dynamic intrinsic rank + adaptive bit loading
        is_stiefel = tuning_config.get('adapter_type', 'bottleneck') == 'stiefel_taylor'
        self.use_amp = bool(tuning_config.get('use_amp', False))
        self.use_dynamic_k = bool(tuning_config.get('use_dynamic_k', False))
        self.use_bit_loading = bool(tuning_config.get('use_adaptive_bit_loading', False))
        if (self.use_dynamic_k or self.use_bit_loading) and not is_stiefel:
            raise ValueError("use_dynamic_k / use_adaptive_bit_loading require adapter_type='stiefel_taylor'")
        if self.use_dynamic_k:
            if self.method_variant != 'paper_qkd' or not self.use_svd_free_qgtm:
                raise ValueError("use_dynamic_k requires method_variant='paper_qkd' and use_svd_free_qgtm=True")
            if tuning_config.get('dynamic_k_metric', 'spectral_energy') not in (
                    'spectral_energy', 'alpha_max', 'normalized_entropy'):
                raise ValueError("unknown dynamic_k_metric")
            self.dynamic_k_levels = sorted(
                l for l in tuning_config.get('dynamic_k_levels', [1, 2, 4, 8])
                if l <= tuning_config.get('stiefel_rank', 8))
            if len(tuning_config.get('dynamic_k_thresholds', [0.65, 0.40, 0.20])) < len(self.dynamic_k_levels) - 1:
                raise ValueError("dynamic_k_thresholds must have len(levels)-1 entries")
        self.quant_mode = tuning_config.get('quant_mode', 'qat')
        self.quantizer = None
        if self.use_bit_loading:
            if self.quant_mode not in ('qat', 'post_task'):
                raise ValueError("quant_mode must be 'qat' or 'post_task'")
            self.quantizer = AdaptiveLieQuantizer(
                bits=tuning_config.get('quant_bits', 2), kappa=tuning_config.get('quant_kappa', 1.0),
                group_size=tuning_config.get('quant_group_size', 128),
                max_bits=tuning_config.get('quant_max_bits', 4),
                zero_bit_mode=tuning_config.get('zero_bit_mode', 'zero'))
        self.qat_active = self.use_bit_loading and self.quant_mode == 'qat'
        self.task_intrinsic_ranks = []
        self.cur_intrinsic_rank = None
        self.task_self_energies = []
        self.last_probe_info = {}
        self.dynamic_k_self_calibrate = bool(tuning_config.get('dynamic_k_self_calibrate', True))
        self.use_lie_algebra_fusion = bool(tuning_config.get('use_lie_algebra_fusion', False))
        self.use_lie_fusion_eval = tuning_config.get('use_lie_fusion_eval', False)
        self.use_lie_fusion_eval = bool(
            self.use_lie_algebra_fusion if self.use_lie_fusion_eval is None
            else self.use_lie_fusion_eval)
        self.lie_detach_alpha = bool(tuning_config.get('lie_detach_alpha', False))
        self.teacher_routing = tuning_config.get('teacher_routing', 'soft')
        if self.teacher_routing not in ('soft', 'argmax'):
            raise ValueError(f"unknown teacher_routing: {self.teacher_routing!r} (soft | argmax)")
        if self.teacher_routing == 'argmax' and not self.use_lie_algebra_fusion:
            raise ValueError("teacher_routing='argmax' requires use_lie_algebra_fusion=True")
        self.use_lie_fusion = self.use_lie_algebra_fusion or self.use_lie_fusion_eval
        # eval + inference_routing='argmax' on the Lie-fusion path: read the cached (U, V, lam)
        # of the selected task instead of Lie-fusing a one-hot alpha (Taylor + QR per layer)
        self.argmax_fast_path = bool(tuning_config.get('argmax_fast_path', True))
        self._argmax_cache = {}          # (n_tasks, device) -> per-layer [T, d, K] factors
        if self.use_lie_fusion:
            if tuning_config.get('adapter_type', 'bottleneck') != 'stiefel_taylor':
                raise ValueError(
                    "Lie-algebra fusion requires adapter_type='stiefel_taylor' "
                    f"(got {tuning_config.get('adapter_type', 'bottleneck')!r})")
            if self.method_variant != 'paper_qkd':
                raise ValueError("Lie-algebra fusion requires method_variant='paper_qkd'")
            if (self.use_lie_algebra_fusion
                    and tuning_config.get('training_routing', 'historical_only') != 'historical_only'):
                raise ValueError(
                    "use_lie_algebra_fusion=True supports training_routing='historical_only' "
                    "only (include_current_fused needs a separate teacher/student split)")
            self.lie_pool = LieFusionPool(depth, embed_dim, tuning_config.get('stiefel_rank', 8),
                                          persistent=not self.use_bit_loading,
                                          stiefel_qr_reorth=self.stiefel_qr_reorth)
        if self.method_variant == 'paper_qkd':
            self.quantum_identifier = None
            self.task_representation_bank = TaskRepresentationBank(
                feature_dim=embed_dim,
                svd_dim=tuning_config.get('svd_dim', 12),
            )
            # exactly one router is instantiated; the other attribute is None
            self.qgtm = None
            self.svd_free_qgtm = None
            if not self.use_svd_free_qgtm:
                self.qgtm = QuantumGatedTaskModulation(
                    feature_dim=embed_dim,
                    n_qubits=tuning_config.n_qubits,
                    n_layers=tuning_config.quantum_layers,
                    temperature=tuning_config.get('qgtm_temperature', 1.0),
                )
            self.inference_routing = tuning_config.get(
                'inference_routing', 'weighted_fusion'
            )
            self.routing_controller = tuning_config.get(
                'routing_controller', 'quantum'
            )
            if self.routing_controller not in {'quantum', 'uniform'}:
                raise ValueError(
                    f"unknown routing_controller: {self.routing_controller}"
                )
            self.training_routing = tuning_config.get(
                'training_routing', 'historical_only'
            )
            if self.training_routing not in {
                'historical_only', 'include_current_fused'
            }:
                raise ValueError(
                    f"unknown training_routing: {self.training_routing}"
                )
            self.current_task_representation = None
            self.register_buffer(
                'routing_prototypes',
                torch.empty(0, embed_dim),
                persistent=True,
            )
            self.refresh_current_task_representation_each_forward = tuning_config.get(
                'refresh_current_task_representation_each_forward', False
            )
            self.router_feature_source = tuning_config.get(
                'router_feature_source', 'first_adapter'
            )
            self.route_supervision = tuning_config.get('lambda_route', 0.0) > 0
            if self.router_feature_source not in {'first_adapter', 'backbone'}:
                raise ValueError(
                    f"unknown router_feature_source: {self.router_feature_source}"
                )
            if self.use_svd_free_qgtm:
                rank = tuning_config.get('stiefel_rank', 8)
                self.svd_free_qgtm = SVDFreeQGTM(
                    n_layers_adapter=depth,
                    n_qubits=tuning_config.n_qubits,
                    n_circuit_layers=tuning_config.quantum_layers,
                    temperature=tuning_config.get('qgtm_temperature', 1.0),
                    feature_dim=embed_dim,
                    **self.router_config,
                )
                # cached frozen (U, lam) of every learned task: [T, L, d, K], [T, L, K]
                persist = not self.use_bit_loading  # with packed history the dense cache is rebuilt on load
                self.register_buffer('factor_U', torch.empty(0, depth, embed_dim, rank), persistent=persist)
                self.register_buffer('factor_lam', torch.empty(0, depth, rank), persistent=persist)
                if self.router_config['router_fix_spectral']:
                    # input-side factor V of every learned task (only with the fixed spectral score)
                    self.register_buffer('factor_V', torch.empty(0, depth, embed_dim, rank),
                                         persistent=persist)
                print("Using SVD-free QGTM (router_backend={router_backend}, "
                      "router_use_spectral={router_use_spectral})".format(**self.router_config))
            else:
                print("Using paper-faithful QGTM with SVD task representations")
        elif identifier_type == 'quantum':
            self.quantum_identifier = QuantumTaskIdentifier(
                feature_dim=embed_dim,
                n_qubits=tuning_config.n_qubits,
                n_layers=tuning_config.quantum_layers,
                max_tasks=tuning_config.max_tasks,
                anchors_per_task=tuning_config.get('anchors_per_task', 3),
                ema_decay=tuning_config.get('ema_decay', 0.999),
                use_pqk=tuning_config.get('use_pqk', False),
                n_projectors=tuning_config.get('n_projectors', 4)
            )
        elif identifier_type == 'cosine':
            from backbone.task_identifiers import CosineTaskIdentifier
            self.quantum_identifier = CosineTaskIdentifier(
                feature_dim=embed_dim,
                max_tasks=tuning_config.max_tasks,
                anchors_per_task=tuning_config.get('anchors_per_task', 3),
                ema_decay=tuning_config.get('ema_decay', 0.999)
            )
        elif identifier_type == 'mlp':
            from backbone.task_identifiers import MLPTaskIdentifier
            self.quantum_identifier = MLPTaskIdentifier(
                feature_dim=embed_dim,
                hidden_dim=tuning_config.get('hidden_dim', 256),
                n_layers=tuning_config.get('identifier_layers', 3),
                max_tasks=tuning_config.max_tasks,
                anchors_per_task=tuning_config.get('anchors_per_task', 3),
                ema_decay=tuning_config.get('ema_decay', 0.999)
            )
        elif identifier_type == 'attention':
            from backbone.task_identifiers import AttentionTaskIdentifier
            self.quantum_identifier = AttentionTaskIdentifier(
                feature_dim=embed_dim,
                num_heads=tuning_config.get('num_heads', 8),
                n_layers=tuning_config.get('identifier_layers', 3),
                max_tasks=tuning_config.max_tasks,
                anchors_per_task=tuning_config.get('anchors_per_task', 3),
                ema_decay=tuning_config.get('ema_decay', 0.999)
            )
        elif identifier_type == 'rbf':
            from backbone.task_identifiers import RBFTaskIdentifier
            self.quantum_identifier = RBFTaskIdentifier(
                feature_dim=embed_dim,
                max_tasks=tuning_config.max_tasks,
                anchors_per_task=tuning_config.get('anchors_per_task', 3),
                ema_decay=tuning_config.get('ema_decay', 0.999),
                gamma=tuning_config.get('rbf_gamma', 1.0),
                learnable_gamma=tuning_config.get('learnable_gamma', True)
            )
        else:
            raise ValueError(f"Unknown identifier_type: {identifier_type}")

        if self.method_variant != 'paper_qkd':
            print(f"Using {identifier_type.upper()} Task Identifier")

        # ====== Adapter Management ======
        self.config = tuning_config
        self._device = tuning_config._device
        self.adapter_list = nn.ModuleList()
        self.cur_adapter = nn.ModuleList()
        self.cur_task_id = 0  # 当前任务ID
        self.get_new_adapter()

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed', 'cls_token', 'dist_token'}

    def freeze(self):
        """冻结backbone，只保留adapter和量子电路可训练"""
        for param in self.parameters():
            param.requires_grad = False

        # adapter可训练
        for i in range(len(self.cur_adapter)):
            for param in self.cur_adapter[i].parameters():
                param.requires_grad = True

        # 量子电路可训练 (paper_qkd builds exactly one of qgtm / svd_free_qgtm)
        routing_modules = (
            (self.qgtm, self.svd_free_qgtm)
            if self.method_variant == 'paper_qkd'
            else (self.quantum_identifier,)
        )
        for routing_module in routing_modules:
            if routing_module is None:
                continue
            for param in routing_module.parameters():
                param.requires_grad = True

    def _build_adapter_set(self, intrinsic_rank=None):
        config = self.config
        adapters = nn.ModuleList()
        for i in range(len(self.blocks)):
            if config.get('adapter_type', 'bottleneck') == 'quanta':
                adapter = QuanTAAdapter(
                    hidden_dim=config.d_model,
                    tensor_dims=config.get('quanta_tensor_dims', (8, 8, 12)),
                    gate_pairs=config.get(
                        'quanta_gate_pairs', ((0, 1), (1, 2), (0, 2))
                    ),
                    dropout=config.get('quanta_dropout', 0.1),
                    scale=config.ffn_adapter_scalar,
                    layernorm_option=config.ffn_adapter_layernorm_option,
                    init_std=config.get('quanta_init_std', 0.02),
                ).to(self._device)
            elif config.get('adapter_type', 'bottleneck') == 'stiefel_taylor':
                if config.get('adapter_placement', 'parallel_mlp') != 'parallel_mlp':
                    raise NotImplementedError(
                        "stiefel_taylor currently supports adapter_placement='parallel_mlp' only"
                    )
                adapter = StiefelSVDAdapter(
                    d_in=config.d_model,
                    rank=config.get('stiefel_rank', 8),
                    intrinsic_rank=intrinsic_rank or config.get('stiefel_intrinsic_rank', 4),
                    order=config.get('taylor_order', 3),
                    init_scale=config.get('stiefel_init_scale', 0.005),
                    use_nonlinearity=config.get('stiefel_use_nonlinearity', False),
                    scale=config.get('stiefel_scale', 1.0),
                    stiefel_qr_reorth=self.stiefel_qr_reorth,
                ).to(self._device)
            else:
                adapter = Adapter(
                    self.config,
                    dropout=0.1,
                    bottleneck=config.ffn_num,
                    init_option=config.ffn_adapter_init_option,
                    adapter_scalar=config.ffn_adapter_scalar,
                    adapter_layernorm_option=config.ffn_adapter_layernorm_option,
                ).to(self._device)
            adapters.append(adapter)
        return adapters

    def get_new_adapter(self, intrinsic_rank=None):
        self.cur_adapter = self._build_adapter_set(intrinsic_rank)
        self.cur_adapter.requires_grad_(True)
        self.cur_intrinsic_rank = (
            self.cur_adapter[0].U_map.intrinsic_rank
            if self.config.get('adapter_type', 'bottleneck') == 'stiefel_taylor' else None)


    def add_adapter_to_list(self):
        """将当前adapter添加到列表并创建新adapter"""
        frozen_adapter = copy.deepcopy(self.cur_adapter.requires_grad_(False))
        if self.use_bit_loading:
            frozen_adapter = self._compress_adapter_set(frozen_adapter)
        if self.cur_intrinsic_rank is not None:
            self.task_intrinsic_ranks.append(self.cur_intrinsic_rank)
        self.adapter_list.append(frozen_adapter)
        if self.method_variant == 'paper_qkd':
            if self.use_svd_free_qgtm:
                # the SVD-free router reads the (U, lam[, V]) cache only: no SVD bank entry
                self._append_factors(frozen_adapter)
            else:
                self.task_representation_bank.append(frozen_adapter)
            if self.use_lie_fusion:
                self.lie_pool.append(frozen_adapter)
            self.current_task_representation = None
        self._argmax_cache.clear()
        self.cur_task_id += 1
        self.get_new_adapter()

    _DYNAMIC_BUFFERS = ('factor_U', 'factor_lam', 'factor_V', 'routing_prototypes')

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # buffers that grow with the number of tasks: size them to the checkpoint
        names = list(self._DYNAMIC_BUFFERS)
        bank = getattr(self, 'task_representation_bank', None)
        for name in names:
            key = prefix + name
            if key in state_dict and name in self._buffers:
                self._buffers[name] = torch.empty_like(
                    state_dict[key], device=self._buffers[name].device,
                    dtype=self._buffers[name].dtype)
        if bank is not None:
            key = prefix + 'task_representation_bank.representations'
            if key in state_dict:
                bank._buffers['representations'] = torch.empty_like(
                    state_dict[key], device=bank.representations.device,
                    dtype=bank.representations.dtype)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    # ------------------------------------------------------------------
    # Full checkpoint: structure metadata + every dynamic component
    # ------------------------------------------------------------------
    def _adapter_config(self):
        cfg = self.config
        keys = ('adapter_type', 'adapter_placement', 'stiefel_rank',
                'stiefel_intrinsic_rank', 'taylor_order', 'stiefel_use_nonlinearity',
                'ffn_num', 'quanta_tensor_dims', 'use_adaptive_bit_loading', 'quant_mode',
                'quant_bits', 'quant_kappa', 'quant_group_size', 'quant_max_bits', 'zero_bit_mode')
        return {k: cfg.get(k) for k in keys if k in cfg}

    def save_full_checkpoint(self, path, extra=None, include_backbone=True):
        """Saves metadata + state of adapter_list, cur_adapter, head, router and
        the (U, lam) / representation pools.  ``extra`` is stored verbatim."""
        meta = {
            'num_tasks_learned': len(self.adapter_list),
            'cur_task_id': self.cur_task_id,
            'method_variant': self.method_variant,
            'adapter_type': self.config.get('adapter_type', 'bottleneck'),
            'adapter_config': self._adapter_config(),
            'use_svd_free_qgtm': self.use_svd_free_qgtm,
            'use_lie_algebra_fusion': self.use_lie_algebra_fusion,
            'use_lie_fusion_eval': self.use_lie_fusion_eval,
            'use_adaptive_bit_loading': self.use_bit_loading,
            'stiefel_qr_reorth': self.stiefel_qr_reorth,
            'router_config': dict(self.router_config),
            'task_intrinsic_ranks': list(self.task_intrinsic_ranks),
            'task_self_energies': list(self.task_self_energies),
            'dynamic_k_self_calibrate': self.dynamic_k_self_calibrate,
            'cur_intrinsic_rank': self.cur_intrinsic_rank,
            'task_compressed': [isinstance(a[0], CompressedStiefelAdapter) for a in self.adapter_list],
            'include_backbone': include_backbone,
            'classifier_out_features': self.head.out_features,
            'use_cosine_head': self.use_cosine_head,
            'cosine_head_scale': self.cosine_head_scale,    # initial value; the learned one is head.scale
            'embed_dim': self.embed_dim,
        }
        dynamic = ('adapter_list.', 'cur_adapter.', 'head.', 'lie_pool.', 'factor_', 'svd_free_qgtm.',
                   'qgtm.', 'task_representation_bank.', 'routing_prototypes', 'quantum_identifier.')
        state = {k: v.detach().cpu() for k, v in self.state_dict().items()
                 if include_backbone or k.startswith(dynamic)}
        torch.save({'meta': meta, 'extra': extra, 'state_dict': state}, path)

    def load_full_checkpoint(self, path, map_location='cpu'):
        """Rebuilds adapter_list / head / pools from metadata, then strict-loads."""
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        meta = ckpt['meta']
        mine = {'method_variant': self.method_variant,
                'adapter_type': self.config.get('adapter_type', 'bottleneck'),
                'use_svd_free_qgtm': self.use_svd_free_qgtm,
                'use_lie_algebra_fusion': self.use_lie_algebra_fusion,
                'use_lie_fusion_eval': self.use_lie_fusion_eval,
                'use_adaptive_bit_loading': self.use_bit_loading,
                'adapter_config': self._adapter_config()}
        for k, v in mine.items():
            if meta.get(k, False if isinstance(v, bool) else None) != v:
                raise ValueError(f"checkpoint/model mismatch on {k}: {meta[k]!r} != {v!r}")
        # keys added later: a checkpoint without them was written with the defaults
        if bool(meta.get('stiefel_qr_reorth', False)) != self.stiefel_qr_reorth:
            raise ValueError("checkpoint/model mismatch on stiefel_qr_reorth: "
                             f"{meta.get('stiefel_qr_reorth', False)!r} != {self.stiefel_qr_reorth!r}")
        if bool(meta.get('use_cosine_head', False)) != self.use_cosine_head:
            raise ValueError("checkpoint/model mismatch on use_cosine_head: "
                             f"{meta.get('use_cosine_head', False)!r} != {self.use_cosine_head!r}")
        saved_router = {**ROUTER_DEFAULTS, **(meta.get('router_config') or {})}
        for k in ROUTER_FLAGS:
            if bool(saved_router[k]) != self.router_config[k]:
                raise ValueError(f"checkpoint/model mismatch on {k}: "
                                 f"{saved_router[k]!r} != {self.router_config[k]!r}")
        # a checkpoint written before the backend options existed is the quantum router
        saved_backend = normalize_backend_config(meta.get('router_config') or {})
        for k, v in saved_backend.items():
            if v != self.router_config[k]:
                raise ValueError(f"checkpoint/model mismatch on {k}: {v!r} != {self.router_config[k]!r}")
        device = self.head.weight.device
        # 1) classifier head
        if self.head.out_features != meta['classifier_out_features']:
            new_head = CosineHead if self.use_cosine_head else nn.Linear
            self.head = new_head(self.embed_dim, meta['classifier_out_features']).to(device)
        self.cosine_head_scale = float(meta.get('cosine_head_scale', self.cosine_head_scale))
        # 2) rebuild adapters with the saved per-task K'_t and compression state
        if len(self.adapter_list) != 0:
            raise ValueError("load_full_checkpoint expects a freshly constructed model")
        cfg = self.config
        if meta['cur_intrinsic_rank'] is not None:
            self.get_new_adapter(intrinsic_rank=meta['cur_intrinsic_rank'])
        for j in range(meta['num_tasks_learned']):
            if meta['task_compressed'][j]:
                q = self.quantizer
                frozen = nn.ModuleList([
                    CompressedStiefelAdapter(
                        cfg.d_model, cfg.get('stiefel_rank', 8), meta['task_intrinsic_ranks'][j],
                        cfg.get('taylor_order', 3), q.group_size, q.zero_bit_mode,
                        cfg.get('stiefel_use_nonlinearity', False), cfg.get('stiefel_scale', 1.0),
                        cfg.get('quant_cache_unpacked', True), self.stiefel_qr_reorth)
                    for _ in range(len(self.blocks))]).to(device)
            elif meta['task_intrinsic_ranks']:
                frozen = self._build_adapter_set(meta['task_intrinsic_ranks'][j])
            else:
                frozen = copy.deepcopy(self.cur_adapter)
            self.adapter_list.append(frozen.requires_grad_(False))
        self.task_intrinsic_ranks = list(meta['task_intrinsic_ranks'])
        self.task_self_energies = list(meta.get('task_self_energies', []))   # old ckpts: none
        self.dynamic_k_self_calibrate = meta.get('dynamic_k_self_calibrate', self.dynamic_k_self_calibrate)
        self.cur_task_id = meta['cur_task_id']
        self.current_task_representation = None
        # 3) load (dynamic buffers are resized by the pre-load hooks)
        if meta.get('include_backbone', True):
            self.load_state_dict(ckpt['state_dict'], strict=True)
        else:
            res = self.load_state_dict(ckpt['state_dict'], strict=False)
            dyn = ('adapter_list.', 'cur_adapter.', 'head.', 'lie_pool.', 'factor_', 'svd_free_qgtm.',
                   'qgtm.', 'task_representation_bank.', 'routing_prototypes', 'quantum_identifier.')
            bad = [k for k in res.missing_keys if k.startswith(dyn)] + list(res.unexpected_keys)
            if bad:
                raise ValueError(f"incomplete checkpoint: {bad[:5]}")
        self.adapter_list.to(device)
        self.adapter_list.requires_grad_(False)
        self._argmax_cache.clear()
        for adapters in self.adapter_list:
            for ad in adapters:
                if isinstance(ad, CompressedStiefelAdapter):
                    ad.refresh_cache()
        if self.use_bit_loading:
            self._rebuild_caches()
        return ckpt.get('extra')

    # ------------------------------------------------------------------
    # Step 4A: dynamic intrinsic rank K'_t
    # ------------------------------------------------------------------
    def _probe_features(self, loader, n_batches, device):
        """Yield A_1-reference features h = f_ViT(x; A_1) of the first probe batches."""
        for i, batch in enumerate(loader):
            if i >= n_batches:
                break
            x = batch[1] if isinstance(batch, (list, tuple)) and len(batch) >= 2 else batch
            yield self._features_from_embedded(self._embed_input(x.to(device)), self.adapter_list[0])

    @torch.no_grad()
    def _mean_task_energy(self, loader, n_batches, device, task_slice):
        """E_x[(1/L) sum_l g_i^(l)(h~(x))] per task in ``task_slice`` -> [T]."""
        total, count = 0.0, 0
        for h in self._probe_features(loader, n_batches, device):
            g = SVDFreeQGTM.spectral_scores(h, self.factor_U[task_slice],
                                            self.factor_lam[task_slice], rescale=False)
            total = total + g.mean(-1).sum(0)
            count += h.shape[0]
        return total / max(count, 1)

    @torch.no_grad()
    def record_task_self_energy(self, train_loader, n_batches=None, device=None):
        """g_self of the task frozen last, measured on its own probe batches."""
        cfg = self.config
        n_batches = n_batches or cfg.get('dynamic_k_probe_batches', 4)
        device = device or self.head.weight.device
        was_training = self.training
        self.eval()
        t = len(self.adapter_list) - 1
        g_self = float(self._mean_task_energy(train_loader, n_batches, device, slice(t, t + 1))[0])
        self.train(was_training)
        while len(self.task_self_energies) < t:
            self.task_self_energies.append(None)       # unknown (e.g. recorded elsewhere)
        self.task_self_energies = self.task_self_energies[:t] + [g_self]
        return g_self

    @torch.no_grad()
    def estimate_task_novelty_and_select_k(self, train_loader, n_batches=None, device=None):
        """Probe the first batches of a new task -> ``(similarity, K'_t)``.

        ``spectral_energy``: g_i^raw = E_x[(1/L) sum_l g_i^(l)(h~)], with
        g = sum_k lam~_k <u_k, h~>^2 in [0, 1] (valid for any T_old >= 1).  With
        ``dynamic_k_self_calibrate`` it is divided by the task's own energy
        g_i^self (clip to [0, 1]); s = max_i s_i.  ``alpha_max`` /
        ``normalized_entropy`` need T_old >= 2 (alpha == 1 for a single old task)
        and fall back to ``dynamic_k_fallback_task2``.
        Diagnostics of the last call are left in ``self.last_probe_info``.
        """
        cfg = self.config
        levels = self.dynamic_k_levels
        n_old = len(self.adapter_list)
        self.last_probe_info = {}
        if n_old == 0:
            return None, min(cfg.get('dynamic_k_init', cfg.get('stiefel_intrinsic_rank', 4)), levels[-1])
        n_batches = n_batches or cfg.get('dynamic_k_probe_batches', 4)
        device = device or self.head.weight.device
        metric = cfg.get('dynamic_k_metric', 'spectral_energy')
        if metric != 'spectral_energy' and n_old == 1:
            metric = cfg.get('dynamic_k_fallback_task2', 'spectral_energy')
        was_training = self.training
        self.eval()
        if metric == 'spectral_energy':
            raw = self._mean_task_energy(device=device, loader=train_loader,
                                         n_batches=n_batches, task_slice=slice(0, n_old))   # [T_old]
            rel = raw.clone()
            selfs = [None] * n_old
            if self.dynamic_k_self_calibrate:
                for i in range(n_old):
                    g_self = self.task_self_energies[i] if i < len(self.task_self_energies) else None
                    if g_self is not None and g_self > 1e-8:
                        rel[i] = (raw[i] / (g_self + 1e-8)).clamp(0.0, 1.0)
                        selfs[i] = g_self
            best = int(rel.argmax())
            sim = float(rel[best])
            self.last_probe_info = {
                'raw_g_max': float(raw.max()), 'matched_g_self': selfs[best],
                'calibrated_similarity': sim, 'matched_task': best}
        else:
            vals = []
            for h in self._probe_features(train_loader, n_batches, device):
                _, alpha = self._paper_task_weights(h, self._historical_pool(n_old))
                if metric == 'alpha_max':
                    vals.append(alpha.max(dim=-1).values)
                else:
                    ent = -(alpha * torch.log(alpha.clamp_min(1e-8))).sum(-1)
                    vals.append(1.0 - ent / math.log(n_old))
            sim = float(torch.cat(vals).mean())
        self.train(was_training)
        thresholds = cfg.get('dynamic_k_thresholds', [0.65, 0.40, 0.20])
        k = levels[-1]
        for lvl, thr in zip(levels[:-1], thresholds):
            if sim >= thr:
                k = lvl
                break
        self.last_probe_info['selected_k'] = k
        return sim, k

    def allocate_intrinsic_rank(self, train_loader, n_batches=None):
        """Probe + rebuild ``cur_adapter`` with the selected K'_t (before training)."""
        sim, k = self.estimate_task_novelty_and_select_k(train_loader, n_batches)
        self.get_new_adapter(intrinsic_rank=k)
        return sim, k

    # ------------------------------------------------------------------
    # Step 4B: adaptive bit loading
    # ------------------------------------------------------------------
    def _refresh_qat_bits(self):
        maps = [m for ad in self.cur_adapter for m in (ad.U_map, ad.V_map)]
        with torch.no_grad():
            groups = [to_groups(m.B_K * m.tril_mask, self.quantizer.group_size)[0] for m in maps]
            bits = self.quantizer.allocate_bits(groups)
        for m, b in zip(maps, bits):
            m.set_qat(self.quantizer, b)

    @torch.no_grad()
    def _compress_adapter_set(self, adapters):
        """FP32 master weights -> packed uint8 Lie tensors (task-wide bit loading)."""
        q, cfg = self.quantizer, self.config
        for ad in adapters:
            ad.U_map.clear_qat()
            ad.V_map.clear_qat()
        tensors = [m.get_strict_B().detach() for ad in adapters for m in (ad.U_map, ad.V_map)]
        bits = q.allocate_bits([to_groups(t, q.group_size)[0] for t in tensors])
        out = nn.ModuleList()
        for i, ad in enumerate(adapters):
            pu, _ = pack_lie_tensor(tensors[2 * i], bits[2 * i], q.group_size, q.zero_bit_mode, q)
            pv, _ = pack_lie_tensor(tensors[2 * i + 1], bits[2 * i + 1], q.group_size, q.zero_bit_mode, q)
            out.append(CompressedStiefelAdapter.from_packed(
                ad, pu, pv, q.group_size, q.zero_bit_mode,
                cache_unpacked=cfg.get('quant_cache_unpacked', True)))
        self.last_compression_stats = AdaptiveLieQuantizer.stats(bits)
        return out.requires_grad_(False)

    def _rebuild_caches(self):
        """Dense (U, lam) / Lie pools are not stored when history is packed."""
        if self.use_svd_free_qgtm:
            self.factor_U = self.factor_U[:0]
            self.factor_lam = self.factor_lam[:0]
            if self._with_factor_v:
                self.factor_V = self.factor_V[:0]
        if self.use_lie_fusion:
            self.lie_pool.reset()
        self._argmax_cache.clear()
        for adapters in self.adapter_list:
            if self.use_svd_free_qgtm:
                self._append_factors(adapters)
            if self.use_lie_fusion:
                self.lie_pool.append(adapters)

    def _fused_adapters(self, alpha):
        """One callable per ViT layer applying the Lie-fused adapter."""
        cfg = self.config
        act = nn.GELU()
        return [
            FusedStiefelLayer(
                self.lie_pool, layer, alpha,
                order=cfg.get('taylor_order', 3),
                use_nonlinearity=cfg.get('stiefel_use_nonlinearity', False),
                activation=act, scale=cfg.get('stiefel_scale', 1.0))
            for layer in range(len(self.blocks))
        ]

    def forward_with_lie_fusion(self, embedded, alpha):
        """Exactly one ViT pass with per-sample Lie-fused adapters."""
        return self._features_from_embedded(embedded, self._fused_adapters(alpha))

    @torch.no_grad()
    def _selected_task_factors(self):
        """Per layer ``(U [T, d, K], V [T, d, K], lam [T, K])`` of every frozen task.

        Built once from ``adapter_list`` (same Taylor [+ QR] map the adapters run) and
        reused until a task is added / the checkpoint is reloaded / the model moves.
        Kept out of ``state_dict``: a pure function of the stored adapters.
        """
        device = self.head.weight.device
        key = (len(self.adapter_list), device)
        hit = self._argmax_cache.get(key)
        if hit is None:
            us, lams, vs = zip(*(self._adapter_factors(a, with_v=True) for a in self.adapter_list))
            U = torch.stack(us).to(device=device, dtype=torch.float32)     # [T, L, d, K]
            V = torch.stack(vs).to(device=device, dtype=torch.float32)
            lam = torch.stack(lams).to(device=device, dtype=torch.float32)  # [T, L, K]
            hit = tuple((U[:, l].contiguous(), V[:, l].contiguous(), lam[:, l].contiguous())
                        for l in range(U.shape[1]))
            self._argmax_cache.clear()          # one live entry per (T, device)
            self._argmax_cache[key] = hit
        return hit

    def forward_with_selected_task(self, embedded, task_idx):
        """One ViT pass where sample ``b`` runs frozen adapter ``task_idx[b]`` from cached
        factors: equal to ``forward_with_lie_fusion(embedded, one_hot(task_idx))`` without
        the per-layer Lie mixing, Taylor map and QR."""
        cfg = self.config
        act = nn.GELU()
        idx = task_idx.to(self.head.weight.device).long()
        layers = [
            SelectedStiefelLayer(U, V, lam, idx,
                                 use_nonlinearity=cfg.get('stiefel_use_nonlinearity', False),
                                 activation=act, scale=cfg.get('stiefel_scale', 1.0))
            for U, V, lam in self._selected_task_factors()
        ]
        return self._features_from_embedded(embedded, layers)

    @torch.no_grad()
    def _argmax_teacher(self, embedded, routing_features):
        """TIKD teacher = the one frozen adapter the router ranks first, per sample.

        Same ``h_ref``, scores and cached (U, V, lam) as ``inference_routing='argmax'``;
        ``argmax_fast_path=False`` Lie-fuses the one-hot alpha instead (reference path).
        Returns (scores, one-hot alpha, teacher features), all without a graph.
        """
        n_old = len(self.adapter_list)
        if self.router_feature_source == 'backbone':
            sample_features = routing_features
        elif self.argmax_fast_path:
            sample_features = self.forward_with_selected_task(
                embedded, torch.zeros(embedded.shape[0], dtype=torch.long))
        else:
            sample_features = self._features_from_embedded(embedded, self.adapter_list[0])
        scores, alpha = self._paper_task_weights(sample_features, self._historical_pool(n_old))
        selected = alpha.argmax(dim=-1)
        one_hot = torch.nn.functional.one_hot(selected, n_old).to(alpha.dtype)
        z_teacher = (self.forward_with_selected_task(embedded, selected) if self.argmax_fast_path
                     else self.forward_with_lie_fusion(embedded, one_hot))
        return scores, one_hot, z_teacher

    def _frozen_head_logits(self, features):
        """Head with its parameters detached: gradient reaches ``features`` only."""
        if self.use_cosine_head:
            return cosine_logits(features, self.head.weight.detach(), self.head.scale.detach())
        return torch.nn.functional.linear(
            features, self.head.weight.detach(), self.head.bias.detach())

    def _lie_train_tail(self, embedded, result, routing_features):
        """TIKD teacher branch via a single fused ViT pass (T_old -> O(1))."""
        if self.teacher_routing == 'argmax':
            scores, alpha, z_teacher = self._argmax_teacher(embedded, routing_features)
            with torch.no_grad():
                teacher_logits = self.head(z_teacher)
            result.update({
                'task_scores': scores,
                'task_alpha': alpha,                   # one-hot: H(alpha) = 0, no gradient
                'teacher_alpha': alpha.new_ones(alpha.shape[0], 1),
                'teacher_logits': teacher_logits.unsqueeze(1),
                'teacher_features': z_teacher,
            })
            return result
        n_old = len(self.adapter_list)
        if self.router_feature_source == 'backbone':
            sample_features = routing_features
        else:
            with torch.no_grad():
                sample_features = self._features_from_embedded(
                    embedded, self.adapter_list[0]).detach()
        scores, alpha = self._paper_task_weights(
            sample_features, self._historical_pool(n_old))
        if self.lie_detach_alpha:
            # alpha is a constant for the teacher: no activations kept through the 12 layers
            with torch.no_grad():
                z_teacher = self.forward_with_lie_fusion(embedded, alpha.detach())
                teacher_logits = self._frozen_head_logits(z_teacher)
        else:
            z_teacher = self.forward_with_lie_fusion(embedded, alpha)  # grad -> alpha
            # teacher head is frozen for this path: gradient reaches alpha only
            teacher_logits = self._frozen_head_logits(z_teacher)
        result.update({
            'task_scores': scores,
            'task_alpha': alpha,
            'teacher_alpha': torch.ones(alpha.shape[0], 1, device=alpha.device, dtype=alpha.dtype),
            'teacher_logits': teacher_logits.unsqueeze(1),
            'teacher_features': z_teacher,
        })
        return result

    @property
    def _with_factor_v(self):
        return getattr(self, 'router_config', {}).get('router_fix_spectral', False)

    @staticmethod
    @torch.no_grad()
    def _adapter_factors(adapters, with_v=False):
        """Run the Taylor map once per layer -> (U [L,d,K], lam [L,K]) (+ V [L,d,K])."""
        if with_v:
            us, lams, vs = zip(*(a.get_stiefel_factors_uv() for a in adapters))
            return (torch.stack([u.detach() for u in us]),
                    torch.stack([l.detach() for l in lams]),
                    torch.stack([v.detach() for v in vs]))
        us, lams = zip(*(a.get_stiefel_factors() for a in adapters))
        return (torch.stack([u.detach() for u in us]),
                torch.stack([l.detach() for l in lams]))

    @torch.no_grad()
    def _append_factors(self, adapters):
        f = self._adapter_factors(adapters, with_v=self._with_factor_v)
        self.factor_U = torch.cat((self.factor_U, f[0].to(self.factor_U).unsqueeze(0)), 0)
        self.factor_lam = torch.cat((self.factor_lam, f[1].to(self.factor_lam).unsqueeze(0)), 0)
        if self._with_factor_v:
            self.factor_V = torch.cat((self.factor_V, f[2].to(self.factor_V).unsqueeze(0)), 0)

    def _historical_pool(self, n):
        if self.use_svd_free_qgtm:
            if self._with_factor_v:
                return (self.factor_U[:n], self.factor_lam[:n], self.factor_V[:n])
            return (self.factor_U[:n], self.factor_lam[:n])
        return self.task_representation_bank.get(n)

    def _pool_with_current(self, old):
        if self.use_svd_free_qgtm:
            # no cache: adapter is training
            cur = self._adapter_factors(self.cur_adapter, with_v=self._with_factor_v)
            return tuple(torch.cat((o, c.to(o).unsqueeze(0)), 0) for o, c in zip(old, cur))
        if (
            self.current_task_representation is None
            or self.refresh_current_task_representation_each_forward
        ):
            self.refresh_current_task_representation()
        return torch.cat((old, self.current_task_representation.unsqueeze(0)), dim=0)

    @torch.no_grad()
    def refresh_current_task_representation(self):
        # the SVD-free router never reads the SVD representation: skip the redundant SVD
        if self.method_variant != 'paper_qkd' or self.use_svd_free_qgtm:
            return None
        self.current_task_representation = self.task_representation_bank.encode_adapters(
            self.cur_adapter
        ).to(self._device)
        return self.current_task_representation

    @torch.no_grad()
    def append_routing_prototype(self, prototype):
        if self.method_variant != 'paper_qkd':
            return
        prototype = prototype.detach().to(
            device=self.routing_prototypes.device,
            dtype=self.routing_prototypes.dtype,
        )
        if prototype.ndim != 1 or prototype.shape[0] != self.embed_dim:
            raise ValueError(
                f"expected routing prototype shape ({self.embed_dim},), "
                f"got {tuple(prototype.shape)}"
            )
        self.routing_prototypes = torch.cat(
            (self.routing_prototypes, prototype.unsqueeze(0)), dim=0
        )
    
    def _embed_input(self, x):
        batch_size = x.shape[0]
        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        return self.pos_drop(x + self.pos_embed)

    def _features_from_embedded(self, embedded, adapters=None):
        x = embedded
        for index, block in enumerate(self.blocks):
            adapter = None if adapters is None else adapters[index]
            x = block(x, adapter)
        if self.global_pool:
            x = x[:, 1:, :].mean(dim=1)
            return self.fc_norm(x)
        return self.norm(x)[:, 0]

    @torch.no_grad()
    def extract_adapter_features(self, x, adapter_index=-1):
        """Pre-head CLS feature through ONE frozen adapter set of ``adapter_list``.

        Used by classifier alignment: a single ViT pass, no router, no teacher /
        Lie-fusion branch.  ``adapter_index=-1`` is the adapter that was just trained
        (``add_adapter_to_list`` has already frozen -- and, with bit loading,
        compressed -- it, i.e. exactly what inference will run).
        """
        if len(self.adapter_list) == 0:
            raise RuntimeError("no frozen adapter to extract features from")
        adapters = self.adapter_list[adapter_index]
        if self.use_amp and x.is_cuda:
            with torch.autocast('cuda', dtype=torch.float16):
                feats = self._features_from_embedded(self._embed_input(x), adapters)
            return feats.float()
        return self._features_from_embedded(self._embed_input(x), adapters)

    @torch.no_grad()
    def extract_router_features(self, x):
        """The reference feature ``h_ref`` the paper-QKD router receives at inference
        (``adapter_list[0]``, or the plain backbone with ``router_feature_source='backbone'``)."""
        if self.router_feature_source == 'backbone':
            adapters = None
        elif len(self.adapter_list) == 0:
            raise RuntimeError("no frozen adapter to extract router features from")
        else:
            adapters = self.adapter_list[0]
        if self.use_amp and x.is_cuda:
            with torch.autocast('cuda', dtype=torch.float16):
                feats = self._features_from_embedded(self._embed_input(x), adapters)
            return feats.float()
        return self._features_from_embedded(self._embed_input(x), adapters)

    @fp32_region
    def _paper_task_weights(self, sample_features, task_representations):
        """Return task scores and weights for the selected ablation controller."""
        if self.routing_controller == 'quantum' and self.use_svd_free_qgtm:
            alpha, scores, _ = self.svd_free_qgtm(sample_features, task_representations)
            return scores, alpha
        if self.routing_controller == 'quantum':
            if self.qgtm is None:
                raise RuntimeError("QGTM router is not initialised")
            return self.qgtm(sample_features, task_representations)
        batch_size = sample_features.shape[0]
        num_tasks = (task_representations[0] if isinstance(task_representations, tuple)
                     else task_representations).shape[0]
        scores = sample_features.new_zeros(batch_size, num_tasks)
        alpha = scores.new_full(scores.shape, 1.0 / num_tasks)
        return scores, alpha

    def forward_train_paper_qkd(self, x):
        """Train the paper objective or the explicit fused-CE ablation."""
        embedded = self._embed_input(x)
        student_features = self._features_from_embedded(embedded, self.cur_adapter)

        use_lie = self.use_lie_algebra_fusion and len(self.adapter_list) > 0
        old_features = []
        if not use_lie:
            with torch.no_grad():
                for adapters in self.adapter_list:
                    old_features.append(self._features_from_embedded(embedded, adapters))

        result = {
            'x': student_features,
            'pre_logits': student_features,
            'features': student_features,
            'logits': self.head(student_features),
            'student_logits': self.head(student_features),
        }

        if self.router_feature_source == 'backbone':
            routing_features = self._features_from_embedded(embedded, None).detach()
        else:
            routing_features = student_features.detach()
        result['routing_features'] = routing_features

        if use_lie:
            return self._lie_train_tail(embedded, result, routing_features)

        if not old_features:
            return result

        if self.router_feature_source == 'backbone':
            sample_features = routing_features
        else:
            sample_features = old_features[0].detach()
        old_task_representations = self._historical_pool(len(self.adapter_list))

        if self.training_routing == 'historical_only':
            # Equations (12)--(15): alpha covers historical adapters only and
            # CE is computed from the new adapter, not from fused features.
            scores, alpha = self._paper_task_weights(
                sample_features, old_task_representations
            )
            teacher_alpha = alpha
        else:
            # Stabilized ablation: include the current adapter in the routing
            # pool so fused CE supplies a direct learning signal to QGTM.
            task_representations = self._pool_with_current(old_task_representations)
            scores, alpha = self._paper_task_weights(
                sample_features, task_representations
            )
            if self.route_supervision and self.routing_prototypes.shape[0] > 0:
                replay_scores, _ = self._paper_task_weights(
                    self.routing_prototypes, task_representations
                )
                result['replay_task_scores'] = replay_scores
                result['replay_task_targets'] = torch.arange(
                    self.routing_prototypes.shape[0],
                    device=replay_scores.device,
                    dtype=torch.long,
                )
            all_features = torch.stack(old_features + [student_features], dim=1)
            fused_features = weighted_adapter_fusion(all_features, alpha)
            result.update(
                {
                    'x': fused_features,
                    'pre_logits': fused_features,
                    'features': fused_features,
                    'student_features': student_features,
                    'logits': self.head(fused_features),
                }
            )
            teacher_alpha = alpha[:, :len(old_features)]
            teacher_alpha = teacher_alpha / teacher_alpha.sum(
                dim=-1, keepdim=True
            ).clamp_min(1e-8)

        result.update(
            {
                'task_scores': scores,
                'task_alpha': alpha,
                'teacher_alpha': teacher_alpha,
            }
        )
        with torch.no_grad():
            result['teacher_logits'] = torch.stack(
                [self.head(features) for features in old_features], dim=1
            )
        return result

    def forward_test_with_paper_qkd(self, x):
        if len(self.adapter_list) == 0:
            raise RuntimeError("paper QKD inference requires a trained adapter")
        embedded = self._embed_input(x)
        # eval-only shortcut (see forward_with_selected_task); weighted_fusion, training and
        # T = 1 keep their original paths
        fast_argmax = (self.use_lie_fusion_eval and len(self.adapter_list) >= 2
                       and self.inference_routing == 'argmax' and self.argmax_fast_path
                       and not self.training)
        if self.router_feature_source == 'backbone':
            sample_features = self._features_from_embedded(embedded, None)
        elif fast_argmax:
            # h_ref through adapter_list[0], read from the same factor cache
            with torch.no_grad():
                sample_features = self.forward_with_selected_task(
                    embedded, torch.zeros(embedded.shape[0], dtype=torch.long))
        else:
            sample_features = self._features_from_embedded(
                embedded, self.adapter_list[0]
            )
        task_representations = self._historical_pool(len(self.adapter_list))
        scores, alpha = self._paper_task_weights(
            sample_features, task_representations
        )
        if self.use_lie_fusion_eval and len(self.adapter_list) >= 2:
            if fast_argmax:
                with torch.no_grad():
                    outcome = self.forward_with_selected_task(embedded, alpha.argmax(dim=-1))
                return {
                    'x': outcome,
                    'features': outcome,
                    'task_scores': scores,
                    'task_alpha': alpha,
                    'predicted_tasks': alpha.argmax(dim=-1),
                }
            if self.inference_routing == 'weighted_fusion':
                alpha_used = alpha
            elif self.inference_routing == 'argmax':
                alpha_used = torch.nn.functional.one_hot(
                    alpha.argmax(dim=-1), alpha.shape[-1]).to(alpha.dtype)
            else:
                raise ValueError(f"unknown inference routing: {self.inference_routing}")
            with torch.no_grad():
                outcome = self.forward_with_lie_fusion(embedded, alpha_used.detach())
            return {
                'x': outcome,
                'features': outcome,
                'task_scores': scores,
                'task_alpha': alpha,
                'predicted_tasks': alpha.argmax(dim=-1),
            }
        adapter_features = torch.stack(
            [
                self._features_from_embedded(embedded, adapters)
                for adapters in self.adapter_list
            ],
            dim=1,
        )
        if self.inference_routing == 'weighted_fusion':
            outcome = weighted_adapter_fusion(adapter_features, alpha)
        elif self.inference_routing == 'argmax':
            selected = alpha.argmax(dim=-1)
            outcome = adapter_features[
                torch.arange(adapter_features.shape[0], device=selected.device),
                selected,
            ]
        else:
            raise ValueError(f"unknown inference routing: {self.inference_routing}")
        return {
            'x': outcome,
            'features': outcome,
            'task_scores': scores,
            'task_alpha': alpha,
            'predicted_tasks': alpha.argmax(dim=-1),
        }

    def forward_head(self, res):
        x = res['x']

        res['logits'] = self.head(x)
        return res
    
    def forward_train(self, x, quan=False):
        """训练阶段前向传播"""
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        # 通过transformer blocks with current adapter
        if quan:
            x = self.blocks(x)
        else:
            for idx, blk in enumerate(self.blocks):
                x = blk(x, self.cur_adapter[idx])

        if self.global_pool:
            x = x[:, 1:, :].mean(dim=1)
            outcome = self.fc_norm(x)
        else:
            x = self.norm(x)
            outcome = x[:, 0]
        res = dict()
        res['x'] = outcome
        res['pre_logits'] = outcome
        res['features'] = outcome
        return res

    def forward_train_quan(self, x):
        """训练阶段前向传播"""
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        for idx, blk in enumerate(self.blocks):

            x = blk(x, self.adapter_list[0][idx])

        if self.global_pool:
            x = x[:, 1:, :].mean(dim=1)
            outcome = self.fc_norm(x)
        else:
            x = self.norm(x)
            outcome = x[:, 0]
        res = dict()
        res['features'] = outcome
        return res

    def forward_test_with_quantum(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x_init = self.pos_drop(x)

        # 先通过backbone获取特征用于量子识别
        x_temp = copy.deepcopy(x_init)
        for blk in self.blocks:
            x_temp = blk(x_temp, adapt=None)  # 不使用adapter
        x_temp = self.norm(x_temp)
        features_for_quantum = x_temp[:, 0]  # [B, embed_dim]
        # 量子任务识别：锚点保真度计算
        with torch.no_grad():
            predicted_tasks, confidence = self.quantum_identifier.predict_task(features_for_quantum)

        # 根据预测的任务使用对应的adapter
        outputs = []
        for b in range(B):
            task_id = predicted_tasks[b].item()

            # 处理未知任务：使用当前任务
            if task_id < 0 or task_id >= len(self.adapter_list) + 1:
                task_id = self.cur_task_id - 1 if self.cur_task_id > 0 else 0

            x_single = x_init[b:b+1]

            # 选择对应的adapter
            if task_id < len(self.adapter_list):
                adapters = self.adapter_list[task_id]
            else:
                adapters = self.cur_adapter

            # 通过blocks with selected adapter
            for i, blk in enumerate(self.blocks):
                x_single = blk(x_single, adapters[i])

            x_single = self.norm(x_single)
            outputs.append(x_single[:, 0])

        outcome = torch.cat(outputs, dim=0)

        res = dict()
        res['x'] = outcome
        res['predicted_tasks'] = predicted_tasks
        res['features'] = outcome
        return res

    def forward(self, x, test=False, fc_only=False, quan=False):
        if self.use_amp and x.is_cuda and not fc_only:
            # fp16 ViT blocks; adapters / routers / fusion / quantizer are fp32 islands
            with torch.autocast('cuda', dtype=torch.float16):
                res = self._forward_impl(x, test, fc_only, quan)
            return cast_outputs_fp32(res)
        return self._forward_impl(x, test, fc_only, quan)

    def _forward_impl(self, x, test=False, fc_only=False, quan=False):
        if fc_only:
            res = dict()
            res['logits'] = self.head(x)
            return res
        if self.qat_active and self.training and not test:
            self._refresh_qat_bits()
        if quan:
            res = self.forward_train_quan(x)
            return res
        if self.method_variant == 'paper_qkd' and not test:
            return self.forward_train_paper_qkd(x)
        if self.method_variant == 'paper_qkd' and test:
            res = self.forward_test_with_paper_qkd(x)
            return self.forward_head(res)
        if not test:
            res = self.forward_train(x)
            res = self.forward_head(res)
            return res
        else:
            res = self.forward_test_with_quantum(x)
            res = self.forward_head(res)
            return res

def vit_base_patch16_224_quan_adapter(pretrained=False, **kwargs):
    checkpoint_path = _resolve_checkpoint(kwargs.pop(
        'checkpoint_path',
        '/pretrains/B_16-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.0-sd_0.0--imagenet2012-steps_20k-lr_0.01-res_224.npz',
    ))
    model = VisionTransformer(patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)

    # checkpoint_model = torch.load('./pretrained_models/B_16-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.0-sd_0.0.npz')
    checkpoint_model=timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0, checkpoint_path=checkpoint_path)
    state_dict = checkpoint_model.state_dict()
    # modify the checkpoint state dict to match the model
    # first, split qkv weight into q, k, v
    for key in list(state_dict.keys()):
        if 'qkv.weight' in key:
            qkv_weight = state_dict.pop(key)
            q_weight = qkv_weight[:768]
            k_weight = qkv_weight[768:768*2]
            v_weight = qkv_weight[768*2:]
            state_dict[key.replace('qkv.weight', 'q_proj.weight')] = q_weight
            state_dict[key.replace('qkv.weight', 'k_proj.weight')] = k_weight
            state_dict[key.replace('qkv.weight', 'v_proj.weight')] = v_weight
        elif 'qkv.bias' in key:
            qkv_bias = state_dict.pop(key)
            q_bias = qkv_bias[:768]
            k_bias = qkv_bias[768:768*2]
            v_bias = qkv_bias[768*2:]
            state_dict[key.replace('qkv.bias', 'q_proj.bias')] = q_bias
            state_dict[key.replace('qkv.bias', 'k_proj.bias')] = k_bias
            state_dict[key.replace('qkv.bias', 'v_proj.bias')] = v_bias
    # second, modify the mlp.fc.weight to match fc.weight
    for key in list(state_dict.keys()):
        if 'mlp.fc' in key:
            fc_weight = state_dict.pop(key)
            state_dict[key.replace('mlp.', '')] = fc_weight

    msg = model.load_state_dict(state_dict, strict=False)
    print(msg)

    # freeze all but the adapter
    for name, p in model.named_parameters():
        if name in msg.missing_keys:
            p.requires_grad = True
        else:
            p.requires_grad = False 
    return model

def vit_base_patch16_224_in21k_quan_adapter(pretrained=False, **kwargs):
    checkpoint_path = _resolve_checkpoint(kwargs.pop(
        'checkpoint_path',
        '/pretrains/B_16-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.0-sd_0.0.npz',
    ))
    model = VisionTransformer(patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)

    # checkpoint_model = torch.load('./pretrained_models/B_16-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.0-sd_0.0.npz')
    checkpoint_model=timm.create_model("vit_base_patch16_224_in21k", pretrained=False, num_classes=0, checkpoint_path=checkpoint_path)
    state_dict = checkpoint_model.state_dict()
    # modify the checkpoint state dict to match the model
    # first, split qkv weight into q, k, v
    for key in list(state_dict.keys()):
        if 'qkv.weight' in key:
            qkv_weight = state_dict.pop(key)
            q_weight = qkv_weight[:768]
            k_weight = qkv_weight[768:768*2]
            v_weight = qkv_weight[768*2:]
            state_dict[key.replace('qkv.weight', 'q_proj.weight')] = q_weight
            state_dict[key.replace('qkv.weight', 'k_proj.weight')] = k_weight
            state_dict[key.replace('qkv.weight', 'v_proj.weight')] = v_weight
        elif 'qkv.bias' in key:
            qkv_bias = state_dict.pop(key)
            q_bias = qkv_bias[:768]
            k_bias = qkv_bias[768:768*2]
            v_bias = qkv_bias[768*2:]
            state_dict[key.replace('qkv.bias', 'q_proj.bias')] = q_bias
            state_dict[key.replace('qkv.bias', 'k_proj.bias')] = k_bias
            state_dict[key.replace('qkv.bias', 'v_proj.bias')] = v_bias
    # second, modify the mlp.fc.weight to match fc.weight
    for key in list(state_dict.keys()):
        if 'mlp.fc' in key:
            fc_weight = state_dict.pop(key)
            state_dict[key.replace('mlp.', '')] = fc_weight

    msg = model.load_state_dict(state_dict, strict=False)
    print(msg)

    # freeze all but the adapter
    for name, p in model.named_parameters():
        if name in msg.missing_keys:
            p.requires_grad = True
        else:
            p.requires_grad = False 
    return model
