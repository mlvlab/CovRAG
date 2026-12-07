"""
This repo is forked from [Boyuan Chen](https://boyuan.space/)'s research 
template [repo](https://github.com/buoyancy99/research-template). 
By its MIT license, you must keep the above sentence in `README.md` 
and the `LICENSE` file to credit the author.
"""

from lightning.pytorch.utilities.rank_zero import rank_zero_only
from utils.print_utils import print_once

is_rank_zero = rank_zero_only.rank == 0

rank_zero_print = rank_zero_only(print)
rank_zero_print_once = rank_zero_only(print_once)
