import sys
import logging
import copy
import torch
from utils import factory
from utils.data_manager import DataManager
from utils.toolkit import count_parameters
import os
import numpy as np


def train(args):
    seed_list = copy.deepcopy(args["seed"])
    device = copy.deepcopy(args["device"])

    for seed in seed_list:
        args["seed"] = seed
        args["device"] = device
        _train(args)


def _train(args):

    init_cls = 0 if args ["init_cls"] == args["increment"] else args["init_cls"]
    output_dir = args.get("output_dir")
    if output_dir:
        # isolated run folder: parallel processes never share files
        logs_name = output_dir
        logfilename = os.path.join(output_dir, "train")
    else:
        logs_name = "logs/{}/{}/{}/{}/{}".format(args["model_name"], args["exp"],args["dataset"], init_cls, args['increment'])
        logfilename = "logs/{}/{}/{}/{}/{}/{}_{}_{}".format(
            args["model_name"],
            args["exp"],
            args["dataset"],
            init_cls,
            args["increment"],
            args["prefix"],
            args["seed"],
            args["backbone_type"],
        )
    if not os.path.exists(logs_name):
        os.makedirs(logs_name)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(filename)s] => %(message)s",
        handlers=[
            logging.FileHandler(filename=logfilename + ".log"),
            logging.StreamHandler(sys.stdout),
        ],
    )

    _set_random(args["seed"])
    _set_device(args)
    print_args(args)

    data_manager = DataManager(
        args["dataset"],
        args["shuffle"],
        args["seed"],
        args["init_cls"],
        args["increment"],
        args,
    )
    
    args["nb_classes"] = data_manager.nb_classes # update args
    args["nb_tasks"] = data_manager.nb_tasks
    model = factory.get_model(args["model_name"], args)

    cnn_curve, nme_curve = {"top1": [], "top5": []}, {"top1": [], "top5": []}
    cnn_matrix, nme_matrix = [], []

    max_tasks_to_run = args.get("max_tasks_to_run", data_manager.nb_tasks)
    tasks_to_run = min(data_manager.nb_tasks, max_tasks_to_run)
    logging.info(
        "Running %d/%d incremental tasks", tasks_to_run, data_manager.nb_tasks
    )

    for task in range(tasks_to_run):
        logging.info("All params: {}".format(count_parameters(model._network)))
        logging.info(
            "Trainable params: {}".format(count_parameters(model._network, True))
        )
        model.incremental_train(data_manager)
        cnn_accy, nme_accy = model.eval_task()
        model.after_task()

        if nme_accy is not None:
            logging.info("CNN: {}".format(cnn_accy["grouped"]))
            logging.info("NME: {}".format(nme_accy["grouped"]))

            cnn_keys = [key for key in cnn_accy["grouped"].keys() if '-' in key]    
            cnn_values = [cnn_accy["grouped"][key] for key in cnn_keys]
            cnn_matrix.append(cnn_values)

            nme_keys = [key for key in nme_accy["grouped"].keys() if '-' in key]
            nme_values = [nme_accy["grouped"][key] for key in nme_keys]
            nme_matrix.append(nme_values)

            cnn_curve["top1"].append(cnn_accy["top1"])
            cnn_curve["top5"].append(cnn_accy["top5"])

            nme_curve["top1"].append(nme_accy["top1"])
            nme_curve["top5"].append(nme_accy["top5"])

            logging.info("CNN top1 curve: {}".format(cnn_curve["top1"]))
            logging.info("CNN top5 curve: {}".format(cnn_curve["top5"]))
            logging.info("NME top1 curve: {}".format(nme_curve["top1"]))
            logging.info("NME top5 curve: {}\n".format(nme_curve["top5"]))

            print('Average Accuracy (CNN):', sum(cnn_curve["top1"])/len(cnn_curve["top1"]))
            print('Average Accuracy (NME):', sum(nme_curve["top1"])/len(nme_curve["top1"]))

            logging.info("Average Accuracy (CNN): {}".format(sum(cnn_curve["top1"])/len(cnn_curve["top1"])))
            logging.info("Average Accuracy (NME): {}".format(sum(nme_curve["top1"])/len(nme_curve["top1"])))
        else:
            logging.info("No NME accuracy.")
            logging.info("CNN: {}".format(cnn_accy["grouped"]))

            cnn_keys = [key for key in cnn_accy["grouped"].keys() if '-' in key]
            cnn_values = [cnn_accy["grouped"][key] for key in cnn_keys]
            cnn_matrix.append(cnn_values)

            cnn_curve["top1"].append(cnn_accy["top1"])
            cnn_curve["top5"].append(cnn_accy["top5"])

            logging.info("CNN top1 curve: {}".format(cnn_curve["top1"]))
            logging.info("CNN top5 curve: {}\n".format(cnn_curve["top5"]))

            print('Average Accuracy (CNN):', sum(cnn_curve["top1"])/len(cnn_curve["top1"]))
            logging.info("Average Accuracy (CNN): {} \n".format(sum(cnn_curve["top1"])/len(cnn_curve["top1"])))

    if len(cnn_matrix) > 0:
        np_acctable = np.zeros([task + 1, task + 1])
        for idxx, line in enumerate(cnn_matrix):
            idxy = len(line)
            np_acctable[idxx, :idxy] = np.array(line)
        np_acctable = np_acctable.T
        forgetting = np.mean((np.max(np_acctable, axis=1) - np_acctable[:, task])[:task])
        print('Accuracy Matrix (CNN):')
        print(np_acctable)
        logging.info('Forgetting (CNN): {}'.format(forgetting))
        if output_dir:
            _save_run_outputs(args, model, cnn_curve, forgetting, output_dir)


def _save_run_outputs(args, model, cnn_curve, forgetting, output_dir):
    """metrics.json + (optional) slim final checkpoint, written only with output_dir."""
    import json
    top1 = [float(v) for v in cnn_curve["top1"]]
    metrics = {
        "prefix": args.get("prefix"), "seed": args["seed"], "top1_curve": top1,
        "final_accuracy": top1[-1], "average_accuracy": sum(top1) / len(top1),
        "forgetting": float(forgetting), "config": args.get("config"),
    }
    try:
        from utils.toolkit import count_parameters_breakdown
        metrics["param_breakdown"] = count_parameters_breakdown(
            model._network.backbone, include_current=False)  # cur_adapter is untrained here
    except Exception as exc:  # diagnostics must never lose the run
        logging.warning("param breakdown unavailable: %s", exc)
    with open(os.path.join(output_dir, "metrics_seed{}.json".format(args["seed"])), "w") as f:
        json.dump(metrics, f, indent=2)
    if args.get("save_final_checkpoint", True):
        try:  # backbone excluded: it is frozen and reconstructible from the pretrained file
            model.save_full_checkpoint(
                os.path.join(output_dir, "final_seed{}.pt".format(args["seed"])),
                include_backbone=False)
        except Exception as exc:
            logging.warning("final checkpoint not saved: %s", exc)


def _set_device(args):
    device_type = args["device"]
    gpus = []

    for device in device_type:
        if device == -1:
            device = torch.device("cpu")
        else:
            device = torch.device("cuda:{}".format(device))

        gpus.append(device)

    args["device"] = gpus


def _set_random(seed=1):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def print_args(args):
    for key, value in args.items():
        logging.info("{}: {}".format(key, value))
