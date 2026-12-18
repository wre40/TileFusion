"""Reference PTX from the installed Triton for the same TTIR files ttn_check compiles.

usage: python reference_ptx.py <out_dir> <ptx_version> <num_warps> <ttir>...
Mirrors triton.compile("x.ttir") (make_ttir skipped) up to the PTX stage, no ptxas.
"""
import json, pathlib, sys
from triton._C.libtriton import ir
from triton.backends.compiler import GPUTarget, Language
from triton.compiler.compiler import make_backend

out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
ptx_version, num_warps = int(sys.argv[2]), int(sys.argv[3])
for path in sys.argv[4:]:
    backend = make_backend(GPUTarget("cuda", 89, 32))
    opts = backend.parse_options({"num_warps": num_warps, "enable_fp_fusion": False, "ptx_version": ptx_version})
    ctx = ir.context(); ir.load_dialects(ctx); backend.load_dialects(ctx)
    mod = ir.parse_mlir_module(path, ctx); mod.context = ctx
    stages = {}; backend.add_stages(stages, opts, Language.TRITON)
    md = {}
    for ext in ("ttgir", "llir", "ptx"):
        mod = stages[ext](mod, md)
    name = pathlib.Path(path).stem
    (out / f"{name}.ref.ptx").write_text(mod)
    print(json.dumps({"file": name, "name": md["name"], "num_warps": md.get("num_warps", num_warps),
                      "shared": md["shared"], "global_scratch_size": md["global_scratch_size"]}))
