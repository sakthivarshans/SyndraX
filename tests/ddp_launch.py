"""torchrun, with two Windows-only shims:

- Windows PyTorch builds lack libuv, which torchrun's stores request.
- torchrun "kills" Windows workers with Ctrl-C, which a worker blocked in a collective
  ignores. Linux uses SIGTERM then SIGKILL; os.kill(SIGTERM) is the hard kill on Windows.
"""
import functools
import signal
import sys

import torch.distributed as dist
import torch.distributed.elastic.multiprocessing.api as mp_api
import torch.distributed.elastic.rendezvous.c10d_rendezvous_backend as c10d
from torch.distributed.run import main

if sys.platform == "win32":
    c10d.TCPStore = functools.partial(dist.TCPStore, use_libuv=False)
    mp_api._get_default_signal = mp_api._get_kill_signal = lambda: signal.SIGTERM

if __name__ == "__main__":
    main(sys.argv[1:])
