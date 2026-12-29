# Pinned runtime

Linux x86_64, Python 3.11 recommended (3.10–3.13 supported), torch 2.7.1 with CUDA 11.8 or 12.6 wheel selected by prepare_ood_env.sh after inspecting the available NVIDIA driver. NumPy 2.2.6 and scikit-learn 1.6.1. No torchvision, pretrained weights or internet connection is needed during training. The compact encoder is trained from scratch; this is an experiment with only 117 verified labels, not a claim that a CNN will generalize.

The script does not load guessed modules. If Python/driver discovery is unavailable on a login node, choose a supported Python using the site's documented facilities and explicitly set V11_CUDA_BUILD=cu118 or cu126. On the actual allocated GPU it verifies torch CUDA availability and logs the device/driver/runtime. BF16 requires CUDA support; otherwise FP32 is used. A100 is requested through your existing OOD application; no SSH or sbatch command is assumed.
