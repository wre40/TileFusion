"""CUDA convenience functions for the logical device selected by HostRuntime."""

from ._tilefusion import HardwareProfile, Stream, host


def is_available() -> bool:
    return host.available("cuda")


def create_stream() -> Stream:
    return host.create_stream("cuda")


def hardware_profile() -> HardwareProfile:
    return host.profile("cuda")
