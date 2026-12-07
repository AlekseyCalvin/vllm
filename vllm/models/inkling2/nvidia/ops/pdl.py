# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Programmatic dependent launch (PDL) is a Hopper feature.

Below SM90 the wait/launch pair is a no-op: the kernels run in issue order, as on any pre-Hopper GPU, and the
Triton compiler drops the branch because `PDL` is a compile-time constant.
"""

from vllm.platforms import current_platform

PDL = current_platform.has_device_capability(90)
