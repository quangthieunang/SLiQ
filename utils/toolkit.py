import os
import numpy as np
import torch


def count_parameters(model, trainable=False):
    if trainable:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def _is_compressed(adapter):
    return hasattr(adapter, "packed_U") and hasattr(adapter, "packed_V")


def _adapter_set_counts(adapters):
    """(nominal, effective) parameter count of one task's adapter set.

    A compressed history adapter holds no ``nn.Parameter``: it is counted from
    its packed metadata (``B_U``/``B_V`` shapes + ``lam``) so it matches the
    FP32 adapter it was packed from.  "Effective" counts only the
    strictly-lower entries of each Stiefel ``B_K`` (the ones the map uses).
    """
    nominal = effective = 0
    for adapter in adapters:
        if _is_compressed(adapter):
            lam = adapter.lam.numel()
            nominal += adapter.packed_U.numel + adapter.packed_V.numel + lam
            effective += lam + sum(
                int(pk.tril_mask(pk.shape).sum().item()) for pk in (adapter.packed_U, adapter.packed_V))
            continue
        for name, p in adapter.named_parameters():
            n = p.numel()
            nominal += n
            if name.endswith("B_K"):
                owner = adapter.get_submodule(name.rsplit(".", 1)[0])
                n = int(owner.tril_mask.sum().item())
            effective += n
    return nominal, effective


def count_parameters_breakdown(network, optimizer=None, include_current=True):
    """Itemised parameter audit for a QuanAdapterNet / VisionTransformer.

    * backbone_params: frozen ViT weights (everything not adapter/router/head)
    * adapter_params_per_task / total_adapter_params: nominal numel and
      "effective" numel (Stiefel ``B_K`` counts only its strictly-lower entries);
      compressed history adapters are counted from their packed metadata
    * adapter_params_per_task_list: one entry per stored task adapter
      (follows ``task_intrinsic_ranks`` when K' differs between tasks)
    * router_params: only the router that is actually instantiated
    * total_trainable_params: unique params handed to ``optimizer`` if given,
      otherwise every ``requires_grad`` parameter

    ``include_current=False`` is for the end-of-run audit: after the final task
    ``cur_adapter`` is the fresh, never-trained adapter built by
    ``add_adapter_to_list``, so it is left out of every count (per-task values
    then describe the last stored task).  During training keep the default.
    """
    model = getattr(network, "backbone", network)

    cur = model.cur_adapter
    olds = list(model.adapter_list)
    router = [m for m in (getattr(model, "qgtm", None), getattr(model, "svd_free_qgtm", None),
                          getattr(model, "quantum_identifier", None)) if m is not None]
    router_ids = {id(p) for m in router for p in m.parameters()}
    cur_ids = {id(p) for p in cur.parameters()}
    adapter_ids = cur_ids | {id(p) for m in olds for p in m.parameters()}
    head_ids = {id(p) for p in model.head.parameters()}
    backbone = sum(p.numel() for p in model.parameters()
                   if id(p) not in router_ids | adapter_ids | head_ids)
    skip = set() if include_current else cur_ids
    if optimizer is not None:
        uniq = {id(p): p for g in optimizer.param_groups for p in g["params"]}
        trainable = sum(p.numel() for k, p in uniq.items() if k not in skip)
    else:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad and id(p) not in skip)
    stored = [_adapter_set_counts(m) for m in olds]
    counted = stored + ([_adapter_set_counts(cur)] if include_current else [])
    if include_current or not stored:
        per_task_nominal, per_task_effective = _adapter_set_counts(cur)
    else:
        per_task_nominal, per_task_effective = stored[-1]
    # ---- real storage of the historical adapter store (bytes -> KB)
    fp32_b = actual_b = packed_b = packed_n = pruned = groups = 0
    for m in olds:
        if all(hasattr(a, "storage_bytes") for a in m):
            fp32_b += sum(a.fp32_equivalent_bytes() for a in m)
            actual_b += sum(a.storage_bytes() for a in m)
            for a in m:
                for pk in (a.packed_U, a.packed_V):
                    packed_b += pk.storage_bytes()
                    packed_n += pk.numel
                    pruned += int((pk.group_bits == 0).sum())
                    groups += pk.group_bits.numel()
        else:
            nb = sum(p.numel() for p in m.parameters()) * 4
            fp32_b += nb
            actual_b += nb
    out = {
        "backbone_params": backbone,
        "adapter_params_per_task": per_task_nominal,
        "adapter_params_per_task_effective": per_task_effective,
        "adapter_params_per_task_list": [n for n, _ in stored],
        "adapter_params_per_task_effective_list": [e for _, e in stored],
        "num_stored_adapters": len(olds),
        "total_adapter_params": sum(n for n, _ in counted),
        "total_adapter_params_effective": sum(e for _, e in counted),
        "router_params": sum(m.numel() for m in (p for mm in router for p in mm.parameters())),
        "classifier_params": sum(p.numel() for p in model.head.parameters()),
        "total_trainable_params": trainable,
    }
    out.update({
        "adapter_storage_fp32_kb": fp32_b / 1024.0,
        "adapter_storage_actual_kb": actual_b / 1024.0,
        "compression_ratio": (fp32_b / actual_b) if actual_b else 1.0,
        "avg_effective_bits_per_param": (8.0 * packed_b / packed_n) if packed_n else 32.0,
        "pruned_group_ratio": (pruned / groups) if groups else 0.0,
        "task_intrinsic_ranks": list(getattr(model, "task_intrinsic_ranks", [])),
    })
    return out


def make_loader(dataset, batch_size, shuffle, num_workers, args=None):
    """DataLoader with pin_memory / persistent_workers defaults suited to CUDA.

    ``args['pin_memory']`` / ``args['persistent_workers']`` override the defaults
    (pin when CUDA is available, persistent when ``num_workers > 0``).
    """
    from torch.utils.data import DataLoader
    args = args or {}
    pin = args.get("pin_memory", torch.cuda.is_available())
    persistent = args.get("persistent_workers", num_workers > 0) and num_workers > 0
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=bool(pin), persistent_workers=bool(persistent))


def tensor2numpy(x):
    return x.cpu().data.numpy() if x.is_cuda else x.data.numpy()


def target2onehot(targets, n_classes):
    onehot = torch.zeros(targets.shape[0], n_classes).to(targets.device)
    onehot.scatter_(dim=1, index=targets.long().view(-1, 1), value=1.0)
    return onehot


def makedirs(path):
    if not os.path.exists(path):
        os.makedirs(path)


def accuracy(y_pred, y_true, nb_old, init_cls=10, increment=10):
    assert len(y_pred) == len(y_true), "Data length error."
    all_acc = {}
    all_acc["total"] = np.around(
        (y_pred == y_true).sum() * 100 / len(y_true), decimals=2
    )

    # Grouped accuracy, for initial classes
    idxes = np.where(
        np.logical_and(y_true >= 0, y_true < init_cls)
    )[0]
    label = "{}-{}".format(
        str(0).rjust(2, "0"), str(init_cls - 1).rjust(2, "0")
    )
    all_acc[label] = np.around(
        (y_pred[idxes] == y_true[idxes]).sum() * 100 / len(idxes), decimals=2
    )
    # for incremental classes
    for class_id in range(init_cls, np.max(y_true), increment):
        idxes = np.where(
            np.logical_and(y_true >= class_id, y_true < class_id + increment)
        )[0]
        label = "{}-{}".format(
            str(class_id).rjust(2, "0"), str(class_id + increment - 1).rjust(2, "0")
        )
        all_acc[label] = np.around(
            (y_pred[idxes] == y_true[idxes]).sum() * 100 / len(idxes), decimals=2
        )

    # Old accuracy
    idxes = np.where(y_true < nb_old)[0]

    all_acc["old"] = (
        0
        if len(idxes) == 0
        else np.around(
            (y_pred[idxes] == y_true[idxes]).sum() * 100 / len(idxes), decimals=2
        )
    )

    # New accuracy
    idxes = np.where(y_true >= nb_old)[0]
    all_acc["new"] = np.around(
        (y_pred[idxes] == y_true[idxes]).sum() * 100 / len(idxes), decimals=2
    )

    return all_acc


def split_images_labels(imgs):
    # split trainset.imgs in ImageFolder
    images = []
    labels = []
    for item in imgs:
        images.append(item[0])
        labels.append(item[1])

    return np.array(images), np.array(labels)
