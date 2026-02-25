"""
Main Training Script

Author: Xiaoyang Wu (xiaoyang.wu.cs@gmail.com)
Please cite our work if the code is helpful to you.
"""
import os

os.chdir('./')
import sys

sys.path.append('./')

from pointcept.engines.defaults import (
    default_argument_parser,
    default_config_parser,
    default_setup,
)
from pointcept.engines.train import TRAINERS
from pointcept.engines.launch import launch

import nni
import time


def flatten_to_nested(params):
    nested = {}
    for flat_key, value in params.items():
        keys = flat_key.split('.')
        current = nested
        for key in keys[:-1]:
            current = current.setdefault(key, {})
        current[keys[-1]] = value
    return nested


def main_worker(cfg):
    cfg = default_setup(cfg)
    trainer = TRAINERS.build(dict(type=cfg.train.type, cfg=cfg))
    trainer.train()


def main():
    args = default_argument_parser().parse_args()
    print(args)

    config = args.config_file
    
    config_name = config.split('/')[-1].split('.')[0]
    
    exp_id = config_name + str(time.strftime("-%Y%m%d-%H%M%S", time.localtime()))

    args.options = {'save_path': './exp/{}'.format(exp_id)}

    cfg = default_config_parser(args.config_file, args.options)
    cfg.exp_id = exp_id

    print('cfg.exp_id : ', cfg.exp_id)

    launch(
        main_worker,
        num_gpus_per_machine=args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        cfg=(cfg,),
    )


if __name__ == "__main__":
    main()
