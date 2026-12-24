import json
import argparse
from trainer import train

def main():
    args = setup_parser().parse_args()
    param = load_json(args.config)
    cli = vars(args)
    args = dict(cli) # Converting argparse Namespace to a dict.
    args.update(param) # Add parameters from json
    # explicit CLI overrides win over the JSON (only when actually given)
    if cli.get('output_dir'):
        args['output_dir'] = cli['output_dir']
    if cli.get('amp') and cli.get('no_amp'):
        raise SystemExit('--amp and --no-amp are mutually exclusive')
    if cli.get('amp'):
        args['use_amp'] = True
    if cli.get('no_amp'):
        args['use_amp'] = False   # force FP32 even when the JSON sets use_amp=true
    if cli.get('data_path'):
        args['data_path'] = cli['data_path']
    if cli.get('max_tasks') is not None:
        if cli['max_tasks'] < 1:
            raise SystemExit('--max-tasks must be >= 1')
        args['max_tasks_to_run'] = cli['max_tasks']   # trainer stops early after N tasks
    if cli.get('seed_override') is not None:
        args['seed'] = [cli['seed_override']]         # one seed instead of the JSON list
    if cli.get('save_ca_stats_override') is not None:
        args['save_ca_stats'] = cli['save_ca_stats_override']

    train(args)

def load_json(setting_path):
    with open(setting_path) as data_file:
        param = json.load(data_file)
    return param

def setup_parser():
    parser = argparse.ArgumentParser(description='Reproduce of multiple pre-trained incremental learning algorthms.')
    parser.add_argument('--config', type=str, default='./exps/cub/quan_adapter.json',
                        help='Json file of settings.')
    parser.add_argument('--exp', type=str, default='task1/align-mote/anchor/20',
                        help='exp.')
    parser.add_argument('--output-dir', dest='output_dir', type=str, default=None,
                        help='Isolated output folder (train.log, metrics, checkpoint); '
                             'needed to run several experiments in parallel.')
    parser.add_argument('--amp', action='store_true',
                        help='Enable fp16 autocast + GradScaler (sets use_amp=true).')
    parser.add_argument('--no-amp', dest='no_amp', action='store_true',
                        help='Force FP32 (sets use_amp=false, overriding the JSON).')
    parser.add_argument('--data-path', dest='data_path', type=str, default=None,
                        help='Dataset root override (CUB / ImageNet-R: folder with train/ and test/).')
    parser.add_argument('--max-tasks', dest='max_tasks', type=int, default=None,
                        help='Stop after N incremental tasks (default: run all; same as '
                             'max_tasks_to_run in the JSON).')
    parser.add_argument('--seed', dest='seed_override', type=int, default=None,
                        help='Run this single seed instead of the JSON "seed" list.')
    parser.add_argument('--save-ca-stats', dest='save_ca_stats_override', default=None,
                        choices=('inline', 'separate', 'none'),
                        help='Where the final checkpoint keeps the CA statistics (default: the '
                             'JSON "save_ca_stats", else inline).')
    return parser

if __name__ == '__main__':
    main()

# 用量子电路改成任务识别器。