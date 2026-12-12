"""Run the transition trainer with the existing Warp plant on CPU.

The source adaptations apply only to this process. The external simulator
checkout and normal CUDA entry point use their original source files.
"""

from importlib.abc import MetaPathFinder
from importlib.machinery import PathFinder, SourceFileLoader
from importlib.util import spec_from_file_location
from pathlib import Path
import os
import runpy
import sys


MODULES = {
    "board_field_env", "full_env", "supermimic_contact_impulse", "train_board_field", "train_hero_fold_1207",
    "train_hero_grounded_cycle", "train_hero_handoff_policy", "train_support_campaign",
    "train_support_sync", "train_support_transition",
}


def require(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"CPU Warp adaptation could not identify source anchor {old!r}")
    return source.replace(old, new)


def generated_source(name, source):
    if name == "physx_task.py":
        return require(source, 'device="cuda:0"', 'device="cpu"')
    if name != "portable_wheelleg.py":
        return source
    source = require(source, '        if device != "cuda:0":\n            raise ValueError("Use the WSL CUDA device")',
                     '        if device != "cpu":\n            raise ValueError("Use the CPU Warp device")')
    source = require(source, "self.stream = wp.stream_from_torch(torch.cuda.current_stream())", "self.stream = None")
    return source.replace("with wp.ScopedStream(self.stream):", 'with wp.ScopedDevice("cpu"):')


def cpu_source(name, source):
    source = (source.replace('.cuda()', '.cpu()')
              .replace('map_location="cuda"', 'map_location="cpu"')
              .replace('device="cuda"', 'device="cpu"')
              .replace("device='cuda'", "device='cpu'"))
    if name == "board_field_env":
        source = require(source, 'seed, "cuda:0", getup_progress=True)', 'seed, "cpu", getup_progress=True)')
        return require(source, "with wp.ScopedStream(self.e.stream):", 'with wp.ScopedDevice("cpu"):')
    if name == "full_env":
        source = require(source, "def generated(name,source):\n",
                         "def generated(name,source):\n    from cpu_warp_runtime import generated_source\n"
                         "    source = generated_source(name,source)\n")
        source = require(source, "with wp.ScopedStream(self.stream):", 'with wp.ScopedDevice("cpu"):')
        source = require(source, 'if (getattr(self,"capture_contact_impulses",False)',
                         'if (self.stream is not None and getattr(self,"capture_contact_impulses",False)')
        source = require(source, 'if contact_observer is None and not hasattr(self,"v2_graphs"):',
                         'if self.stream is not None and contact_observer is None and not hasattr(self,"v2_graphs"):')
        return require(source, "elif contact_observer is None and self.v2_graphs:",
                       'elif contact_observer is None and getattr(self,"v2_graphs",{}):')
    if name == "train_hero_handoff_policy":
        source = require(source, "rng = torch.cuda.get_rng_state()", "rng = torch.get_rng_state()")
        return require(source, "torch.cuda.set_rng_state(rng)", "torch.set_rng_state(rng)")
    if name == "train_support_campaign":
        return require(source, "cuda_rng=torch.cuda.get_rng_state()", "cuda_rng=None")
    if name == "supermimic_contact_impulse":
        source = require(source, "device=env.stream.device", "device=env.device")
        return require(source, "inputs=self.params, stream=env.stream)", "inputs=self.params, device=env.device)")
    if name == "train_support_transition":
        return require(source, "    with torch.cuda.stream(torch.cuda.Stream()):\n        main()", "    main()")
    return source


class CpuSourceLoader(SourceFileLoader):
    def get_code(self, fullname):
        source = cpu_source(fullname, Path(self.path).read_text(encoding="utf-8"))
        return compile(source, self.path, "exec")


class CpuModuleFinder(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in MODULES:
            return None
        spec = PathFinder.find_spec(fullname, path)
        if spec is None or spec.origin is None:
            raise ImportError(f"CPU Warp adaptation could not locate {fullname}")
        return spec_from_file_location(fullname, spec.origin, loader=CpuSourceLoader(fullname, spec.origin))


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.meta_path.insert(0, CpuModuleFinder())
    runpy.run_module("train_support_transition", run_name="__main__")
