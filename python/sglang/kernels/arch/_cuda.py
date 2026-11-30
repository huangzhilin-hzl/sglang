from __future__ import annotations

import re
from functools import cached_property
from typing import Optional, Tuple

from sglang.kernels.arch.base import DeviceArch

# "H20" is a substring of "H200", so match an explicit SKU boundary:
# "NVIDIA H20" and "NVIDIA H20-3e" match, while "NVIDIA H200" does not.
_H20_NAME = re.compile(r"NVIDIA H20($|[-\s])")


class CudaArch(DeviceArch):
    @property
    def cuda(self) -> CudaArch:
        return self

    @cached_property
    def major(self) -> int:
        return self.props.major

    @cached_property
    def minor(self) -> int:
        return self.props.minor

    @property
    def capability(self) -> Tuple[int, int]:
        return self.major, self.minor

    @property
    def sm_version(self) -> int:
        """`major * 10 + minor`, e.g. 90, 100, 120."""
        return self.major * 10 + self.minor

    @property
    def max_vec_bytes(self) -> int:
        """Widest global load/store the hardware has: 256-bit on Blackwell+, else 128-bit."""
        return 32 if self.major >= 10 else 16

    def is_sm(self, major: int, minor: Optional[int] = None) -> bool:
        return self.major == major and (minor is None or self.minor == minor)

    def is_sm_at_least(self, major: int, minor: int = 0) -> bool:
        return self.capability >= (major, minor)

    @property
    def supports_pdl(self) -> bool:
        return self.major >= 9

    @property
    def supports_cluster(self) -> bool:
        return self.major >= 9

    @cached_property
    def is_h20(self) -> bool:
        """Whether this is an H20-family SM90 GPU (H20 / H20-3e, not H200)."""
        return self.is_sm(9, 0) and bool(_H20_NAME.match(self.name))
