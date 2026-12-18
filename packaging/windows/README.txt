SWARMTR — the Matter Network miner
==================================

1. Extract this folder anywhere.
2. Double-click swarmtr.exe
3. swarmtr.exe       (paste your MATTER address when asked)

Run this first on any new rig:

    swarmtr.exe --selftest

It trains nanos on your GPUs and compares them with the reference trainer. Every
card must print PASS. A card that disagrees must not mine: its blocks would be
rejected by every node.

    swarmtr.exe --bench        nanos per second
    swarmtr.exe --mine 1024    proof of training against a local target
    swarmtr.exe --help         all options

Needs an NVIDIA GPU and driver 525 or newer. No CUDA toolkit required.
The nvrtc*.dll files are NVIDIA's runtime compiler (see NVIDIA-NVRTC-LICENSE.txt); keep them here.
