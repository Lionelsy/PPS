from pathlib import Path
from typing import Union
from tensorboardX import SummaryWriter

from pointcept.utils.config import Config


class ExperimentWriter(object):
    def __init__(
            self,
            save_path: Union[str, Path],
            use_tensorboard: bool = True,
    ):

        assert (
                use_tensorboard
        ), "use_tensorboard must be True."
        self.tb_writer = None
        if use_tensorboard:
            self.tb_writer = SummaryWriter(save_path)

    def add_scalar(self, tag: str, val: float, step: float = None):
        if self.tb_writer:
            self.tb_writer.add_scalar(tag, val, step)

    def close(self):
        if self.tb_writer:
            self.tb_writer.close()
