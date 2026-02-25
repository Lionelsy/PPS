"""
Main Testing Script

Author: Xiaoyang Wu (xiaoyang.wu.cs@gmail.com)
Please cite our work if the code is helpful to you.
"""
import os

import time

os.chdir('./')
import sys

sys.path.append('./')

from pointcept.engines.defaults import (
    default_argument_parser,
    default_config_parser,
    default_setup,
)
from pointcept.engines.test import TESTERS
from pointcept.engines.launch import launch

from pathlib import Path

def main_worker(cfg):
    cfg = default_setup(cfg)
    tester = TESTERS.build(dict(type=cfg.test.type, cfg=cfg))
    tester.test()


def main():
    args = default_argument_parser().parse_args()

    config = args.config_file   
    log_path = Path(config).parent
    print('log_path : ', log_path)

    args.options = {
        'save_path': log_path,
        'weight': os.path.join(log_path, 'model/model_best.pth'),
    }

    cfg = default_config_parser(args.config_file, args.options)


    start_time = time.time()

    launch(
        main_worker,
        num_gpus_per_machine=args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        cfg=(cfg,),
    )

    end_time = time.time()
    final_time = end_time - start_time
    print(f"Final time taken: {final_time} seconds")

if __name__ == "__main__":
    main()
