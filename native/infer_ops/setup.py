# SPDX-License-Identifier: Apache-2.0
"""Optional ACLNN bindings for kernels without infer_ops Python exports."""

import os
from importlib.util import find_spec
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

npu = Path(find_spec("torch_npu").origin).parent
cann = Path(os.environ["ASCEND_HOME_PATH"])
setup(
    name="infer-turbo-aclnn",
    version="0.1.0",
    ext_modules=[
        CppExtension(
            "infer_turbo_aclnn",
            ["bridge.cpp"],
            include_dirs=[str(npu / "include"), str(cann / "include")],
            library_dirs=[str(npu / "lib"), str(cann / "lib64")],
            libraries=["torch_npu", "opapi", "dl"],
            extra_compile_args=["-O2", "-g0"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
