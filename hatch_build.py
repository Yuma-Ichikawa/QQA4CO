"""Build hook for the optional native QUBO kernel.

The default wheel stays pure Python. Set ``QQA_BUILD_NATIVE=1`` to compile ``qqa._native`` and
produce a platform wheel, which is what the publishing workflow does through cibuildwheel. pip
prefers a matching platform wheel and uses the pure one everywhere else.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class NativeBuildHook(BuildHookInterface):
    PLUGIN_NAME = "custom"

    def initialize(self, version: str, build_data: dict) -> None:
        if self.target_name != "wheel" or os.getenv("QQA_BUILD_NATIVE", "0") != "1":
            return
        library = self._compile()
        # An editable install loads the package from src, a wheel from its own files.
        if version == "editable":
            target = Path(self.root) / "src" / "qqa" / library.name
            target.write_bytes(library.read_bytes())
            return
        build_data["pure_python"] = False
        build_data["infer_tag"] = True
        build_data["force_include"][str(library)] = f"qqa/{library.name}"

    def _compile(self) -> Path:
        from setuptools import Distribution, Extension
        from setuptools.command.build_ext import build_ext

        if sys.platform == "win32":
            flags = ["/std:c++17", "/O2", "/EHsc"]
        else:
            # The kernel never produces a NaN and uses a finite sentinel for infinity.
            flags = ["-std=c++17", "-O3", "-ffinite-math-only", "-fno-signed-zeros"]
        extension = Extension(
            "_native",
            sources=[str(Path(self.root) / "native" / "qubo.cpp")],
            language="c++",
            extra_compile_args=flags,
        )
        command = build_ext(Distribution({"ext_modules": [extension]}))
        folder = tempfile.mkdtemp(prefix="qqa-native-")
        command.build_lib = command.build_temp = folder
        command.ensure_finalized()
        command.run()
        return Path(command.get_outputs()[0])
