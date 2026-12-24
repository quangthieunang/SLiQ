"""Helper (not a test): run trainer._train with a stub model/dataset in a subprocess."""
import sys
import torch
from torch import nn

import trainer


class FakeDM:
    nb_classes, nb_tasks = 40, 2


class FakeBackbone(nn.Module):
    pass


class FakeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(2, 2)
        self.backbone = FakeBackbone()


class FakeModel:
    def __init__(self, args):
        self._network = FakeNet()
        self.tag = args["prefix"]

    def incremental_train(self, dm):
        pass

    def eval_task(self):
        acc = {"grouped": {"00-19": 90.0, "20-39": 80.0, "total": 85.0}, "top1": 85.0, "top5": 99.0}
        return acc, None

    def after_task(self):
        pass

    def save_full_checkpoint(self, path, include_backbone=True):
        assert include_backbone is False
        torch.save({"tag": self.tag}, path)


if __name__ == "__main__":
    out, prefix = sys.argv[1], sys.argv[2]
    trainer.DataManager = lambda *a, **k: FakeDM()
    trainer.factory.get_model = lambda name, args: FakeModel(args)
    args = {"seed": [1], "device": [-1], "init_cls": 20, "increment": 20, "model_name": "m",
            "exp": "e", "dataset": "cub", "prefix": prefix, "backbone_type": "b", "shuffle": False,
            "output_dir": out, "config": prefix + ".json"}
    trainer.train(args)
