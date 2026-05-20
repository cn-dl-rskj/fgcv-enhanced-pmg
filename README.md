# Progressive Multi-Granularity Training

This project  for Enhanced Progressive Multi-Granularity Learning Network for Fine-Grained Visual Recognition.

Most of our work based on [Fine-Grained Visual Classiﬁcation via Progressive Multi-Granularity Training of Jigsaw Patches](https://arxiv.org/abs/2003.03836).

Most of our code borrows from job [PRIS-CV/PMG](https://github.com/PRIS-CV/PMG-Progressive-Multi-Granularity-Training)
### Requirement

NVIDIA GeForce RTX 3090 

PRETTY_NAME="Ubuntu 22.04.3 LTS"

NAME="Ubuntu"

VERSION_ID="22.04"

VERSION="22.04.3 LTS (Jammy Jellyfish)"

nvidia-smi

NVIDIA-SMI 550.120                

Driver Version: 550.120        

CUDA Version: 12.4 

pytorch/pytorch:2.6.0-cuda11.8-cudnn9-devel



python 3.10

PyTorch = 2.6.0

torchvision = 0.21.0

### Training

1. Download datatsets for FGVC (e.g. CUB-200-2011, Standford Cars, FGVC-Aircraft, etc) and organize the structure as
   follows:

```
fgcv-enhanced-pmg
../dataset/cub_200/datas
├── train
│   ├── 001.Black_footed_Albatross
|   |      ├── 1.jpg
|   |      ├── 2.jpg
|   |      └── ...
│   ├── 002.Laysan_Albatross
|   |      ├── 1.jpg
|   |      ├── 2.jpg
|   |      └── ...
│   └── ...
└── test
    ├── 001.Black_footed_Albatross
    |      ├── 1.jpg
    |      ├── 2.jpg
    |      └── ...
    ├── 002.Laysan_Albatross
    |      ├── 1.jpg
    |      ├── 2.jpg
    |      └── ...
    └── ...
```

2. Train from scratch with ``train.py``.
3. Train from scratch with ``eval.py``.

##### For CUB200
Combined With SPP module  acc. = 90.14 | 
Combined With SPP + CBAM module acc. = 90.11 | 
Combined With SPP + SE module acc. = 90.24 

No Combined With SPP module acc. = 89.64 | 
No Combined With SPP + CBAM module acc. = 89.15 | 
No Combined With SPP + SE module acc. = 89.85 

 You can get pts from [BaiduNetDisk](https://pan.baidu.com/s/1Luc9r6ucI-EWrtTjZC-QNw?pwd=7777 ) CODE: 7777 

Thanks for this good job


For any  questions, send message to:
dl_rskj@163.com

