SWARMTR — the Matter Network miner
==================================

1. tar xf swarmtr-linux.tar.gz
2. cd swarmtr
3. ./swarmtr        (paste your MATTER address when asked)

Run this first on any new rig:

    ./swarmtr --selftest

It trains nanos on your GPUs and compares them with the reference trainer. Every
card must print PASS. A card that disagrees must not mine: its blocks would be
rejected by every node.

    ./swarmtr --bench        nanos per second
    ./swarmtr --mine 1024    proof of training against a local target
    ./swarmtr --help         all options

Needs an NVIDIA GPU and driver 525 or newer. No CUDA toolkit required.
libnvrtc* are NVIDIA's runtime compiler (see NVIDIA-NVRTC-LICENSE.txt); keep them here.
