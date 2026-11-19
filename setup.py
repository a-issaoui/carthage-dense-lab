import os
import subprocess

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension, CUDAExtension


def cuda_arch():
    """FOUND_ISSUES #31: the GPU's own architecture, like the Makefile (CUDA_ARCH, else the ONE installed compute
    capability); never a hard-coded sm_75 (the GEMV probe and the PyTorch runtime run this extension)."""
    if os.environ.get("CUDA_ARCH"):
        return os.environ["CUDA_ARCH"]
    ccs = sorted(set(subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                                    capture_output=True, text=True).stdout.split()))
    if len(ccs) != 1:
        raise SystemExit(f"CUDA_ARCH unknown: installed GPUs report compute capabilities {ccs} (need exactly one); "
                         "set CUDA_ARCH=sm_XY")
    return "sm_" + ccs[0].replace(".", "")


ARCH = "-arch=" + cuda_arch()

setup(
    name='carthage_dp4a',
    ext_modules=[
        CUDAExtension(
            name='carthage_dp4a',
            sources=[
                'kernels/carthage_dp4a_ops.cpp',
                'kernels/carthage_dp4a_cuda.cu',
            ],
            extra_compile_args={
                'cxx': ['-O3'],
                'nvcc': ['-O3', ARCH, '--use_fast_math', '-maxrregcount=240', '-Xptxas', '-dlcm=ca'],
            }
        ),
        CUDAExtension(
            name='carthage_qlinear',
            sources=[
                'kernels/carthage_qlinear_ops.cpp',
                'kernels/carthage_qlinear.cu',
                'kernels/carthage_attention.cu',
                'kernels/carthage_prefill_flash.cu',
                'kernels/carthage_norm.cu',
                'kernels/carthage_moe.cu',
                'kernels/carthage_mla.cu',
                'kernels/carthage_deltanet.cu',
            ],
            extra_compile_args={
                'cxx': ['-O3'],
                'nvcc': ['-O3', ARCH],
            }
        ),
        CppExtension(
            name='carthage_cpu',
            sources=['kernels/carthage_cpu.cpp', 'kernels/cpu_moe.cpp'],
            # -ffp-contract=off: cpu_moe.cpp must give the same bits here and in the native build
            extra_compile_args=['-O3', '-mavx2', '-mfma', '-mf16c', '-fopenmp', '-ffp-contract=off'],
            extra_link_args=['-fopenmp'],
        ),
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
