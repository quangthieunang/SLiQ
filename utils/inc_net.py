import copy
import logging
import torch
from torch import nn
import timm

checkpoint_path_in1k = "/pretrains/B_16-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.0-sd_0.0--imagenet2012-steps_20k-lr_0.01-res_224.npz"
checkpoint_path_in21k = "/pretrains/B_16-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.0-sd_0.0.npz"

def get_backbone(args, pretrained=False):
    name = args["backbone_type"].lower()
    if '_quan_adapter' in name:
        ffn_num = args["ffn_num"]
        if args["model_name"] == "quan_adapter":
            from backbone import vit_quan_adapter
            from easydict import EasyDict
            tuning_config = EasyDict(
                # AdaptFormer
                ffn_adapt=True,
                ffn_option="parallel",
                ffn_adapter_layernorm_option="none",
                ffn_adapter_init_option="lora",
                ffn_adapter_scalar="0.1",
                ffn_num=ffn_num,
                d_model=768,
                adapter_type=args.get("adapter_type", "bottleneck"),
                quanta_tensor_dims=args.get("quanta_tensor_dims", [8, 8, 12]),
                quanta_gate_pairs=args.get(
                    "quanta_gate_pairs", [[0, 1], [1, 2], [0, 2]]
                ),
                quanta_dropout=args.get("quanta_dropout", 0.1),
                quanta_init_std=args.get("quanta_init_std", 0.02),
                adapter_placement=args.get("adapter_placement", "parallel_mlp"),
                stiefel_rank=args.get("stiefel_rank", 8),
                stiefel_intrinsic_rank=args.get("stiefel_intrinsic_rank", 4),
                taylor_order=args.get("taylor_order", 3),
                stiefel_init_scale=args.get("stiefel_init_scale", 0.005),
                stiefel_use_nonlinearity=args.get("stiefel_use_nonlinearity", False),
                stiefel_scale=args.get("stiefel_scale", 1.0),
                stiefel_qr_reorth=args.get("stiefel_qr_reorth", False),
                use_svd_free_qgtm=args.get("use_svd_free_qgtm", False),
                router_center_features=args.get("router_center_features", False),
                router_fix_spectral=args.get("router_fix_spectral", False),
                router_use_proto_affinity=args.get("router_use_proto_affinity", False),
                router_learnable_temp=args.get("router_learnable_temp", False),
                router_init_temp=args.get("router_init_temp", 0.1),
                # quantum-vs-classical router ablation (defaults == the quantum router)
                router_backend=args.get("router_backend", "quantum"),
                router_use_spectral=args.get("router_use_spectral", True),
                router_mlp_hidden=args.get("router_mlp_hidden", 4),
                router_attn_dim=args.get("router_attn_dim", 8),
                use_lie_algebra_fusion=args.get("use_lie_algebra_fusion", False),
                use_lie_fusion_eval=args.get("use_lie_fusion_eval", False),
                lie_detach_alpha=args.get("lie_detach_alpha", False),
                # "soft": KD teacher Lie-fused with alpha; "argmax": the router's top-1 adapter
                teacher_routing=args.get("teacher_routing", "soft"),
                use_amp=args.get("use_amp", False),
                use_dynamic_k=args.get("use_dynamic_k", False),
                dynamic_k_metric=args.get("dynamic_k_metric", "spectral_energy"),
                dynamic_k_probe_batches=args.get("dynamic_k_probe_batches", 4),
                dynamic_k_levels=args.get("dynamic_k_levels", [1, 2, 4, 8]),
                dynamic_k_thresholds=args.get("dynamic_k_thresholds", [0.65, 0.40, 0.20]),
                dynamic_k_init=args.get("dynamic_k_init", args.get("stiefel_intrinsic_rank", 4)),
                dynamic_k_self_calibrate=args.get("dynamic_k_self_calibrate", True),
                dynamic_k_fallback_task2=args.get("dynamic_k_fallback_task2", "spectral_energy"),
                use_adaptive_bit_loading=args.get("use_adaptive_bit_loading", False),
                quant_mode=args.get("quant_mode", "qat"),
                quant_bits=args.get("quant_bits", 2),
                quant_kappa=args.get("quant_kappa", 1.0),
                quant_group_size=args.get("quant_group_size", 128),
                quant_max_bits=args.get("quant_max_bits", 4),
                zero_bit_mode=args.get("zero_bit_mode", "zero"),
                quant_cache_unpacked=args.get("quant_cache_unpacked", True),
                # VPT related
                vpt_on=False,
                vpt_num=0,
                # Quantum related
                method_variant=args.get("method_variant", "anchor_router"),
                n_qubits=args.get("n_qubits", 6),
                quantum_layers=args.get("quantum_layers", 3),
                max_tasks=args.get("nb_tasks", 10),
                anchors_per_task=args.get("anchors_per_task", 3),
                ema_decay=args.get("ema_decay", 0.999),
                svd_dim=args.get("svd_dim", 12),
                qgtm_temperature=args.get("qgtm_temperature", 1.0),
                routing_controller=args.get("routing_controller", "quantum"),
                training_routing=args.get("training_routing", "historical_only"),
                inference_routing=args.get("inference_routing", "weighted_fusion"),
                # eval argmax on the Lie-fusion path reads cached (U, V, lam) (default on)
                argmax_fast_path=args.get("argmax_fast_path", True),
                refresh_current_task_representation_each_forward=args.get(
                    "refresh_current_task_representation_each_forward", False
                ),
                router_feature_source=args.get(
                    "router_feature_source", "first_adapter"
                ),
                lambda_route=args.get("lambda_route", 0.0),
                # classifier: nn.Linear (default) or scale * cos(feature, class weight)
                use_cosine_head=args.get("use_cosine_head", False),
                cosine_head_scale=args.get("cosine_head_scale", 20.0),
                pretrained_checkpoint=args.get(
                    "pretrained_checkpoint", checkpoint_path_in21k
                ),
                _device = args["device"][0]
            )
            if name == "vit_base_patch16_224_quan_adapter":
                model = vit_quan_adapter.vit_base_patch16_224_quan_adapter(num_classes=args["nb_classes"],
                    global_pool=False, drop_path_rate=0.0, tuning_config=tuning_config,
                    checkpoint_path=args.get("pretrained_checkpoint", checkpoint_path_in1k))
                model.out_dim=768
            elif name == "vit_base_patch16_224_in21k_quan_adapter":
                model = vit_quan_adapter.vit_base_patch16_224_in21k_quan_adapter(num_classes=args["nb_classes"],
                    global_pool=False, drop_path_rate=0.0, tuning_config=tuning_config,
                    checkpoint_path=tuning_config.pretrained_checkpoint)
                model.out_dim=768
            else:
                raise NotImplementedError("Unknown type {}".format(name))
            return model
    else:
        raise NotImplementedError("Unknown type {}".format(name))

class BaseNet(nn.Module):
    def __init__(self, args, pretrained):
        super(BaseNet, self).__init__()

        print('This is for the BaseNet initialization.')
        self.backbone = get_backbone(args, pretrained)
        print('After BaseNet initialization.')
        self.fc = None
        self._device = args["device"][0]

        if 'resnet' in args['backbone_type']:
            self.model_type = 'cnn'
        else:
            self.model_type = 'vit'

    @property
    def feature_dim(self):
        return self.backbone.out_dim

    def extract_vector(self, x):
        if self.model_type == 'cnn':
            self.backbone(x)['features']
        else:
            return self.backbone(x)

    def forward(self, x):
        if self.model_type == 'cnn':
            x = self.backbone(x)
            out = self.fc(x['features'])
            """
            {
                'fmaps': [x_1, x_2, ..., x_n],
                'features': features
                'logits': logits
            }
            """
            out.update(x)
        else:
            x = self.backbone(x)
            out = self.fc(x)
            out.update({"features": x})

        return out

    def update_fc(self, nb_classes):
        pass

    def generate_fc(self, in_dim, out_dim):
        pass

    def copy(self):
        return copy.deepcopy(self)

    def freeze(self):
        for param in self.parameters():
            param.requires_grad = False
        self.eval()

        return self


class QuanAdapterNet(nn.Module):
    """Quantum Adapter Network - 集成量子任务识别和adapter的网络"""
    def __init__(self, args, pretrained):
        super(QuanAdapterNet,self).__init__()
        self.backbone = get_backbone(args, pretrained)
        self.out_dim = self.backbone.out_dim

    @property
    def feature_dim(self):
        return self.out_dim

    def extract_vector(self, x):
        return self.backbone(x)

    def update_fc(self, nb_classes):
        """Grow a cosine head to ``nb_classes`` rows, keeping the learned rows and scale.

        The learner builds the head with every class of the benchmark, so its task loop never
        needs this; it is for a model built with fewer classes.
        """
        head = self.backbone.head
        if nb_classes <= head.out_features:
            return
        if not self.backbone.use_cosine_head:
            raise NotImplementedError("update_fc only grows the cosine head (use_cosine_head=True)")
        self.backbone.head = head.expanded(nb_classes)

    def forward(self, x, test=False, fc_only=False):
        res = self.backbone(x, test, fc_only)
        return res
