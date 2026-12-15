"""Assemble and write Kaggle kernel folders: python kaggle_kernel/build.py <name> <r0> <K> <blocks> [...]"""
import base64, io, json, sys, tarfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tar:
    for f in ["climx/cache.py", "climx/compute_indices.py", "climx/emulate_full.py", "climx/gsat.py",
              "external/ClimX/rnNSE.py", "external/ClimX/src/indices_xclim.py", "external/ClimX/src/index_metadata.py",
              "external/ClimX/LICENSE"]:
        tar.add(ROOT / f, arcname=f)
    tar.add(ROOT / "work/full/analogs_ssp245_all.npz", arcname="analogs.npz")
    from climx.emulate_full import _land_mask
    ref = np.load(ROOT / "work/full/t245_a/block_04.npz")["K1"][:, :, _land_mask()[32:40]]
    np.save(ROOT / "work/tmp/ref_block04_K1_land.npy", ref)
    tar.add(ROOT / "work/tmp/ref_block04_K1_land.npy", arcname="ref_block04_K1_land.npy")
b64 = base64.b64encode(buf.getvalue()).decode()
body = (ROOT / "kaggle_kernel/body.py").read_text()
# args: repeated groups of  <name> <r0> <K> <comma-separated blocks>
args = sys.argv[1:]
for name, r0, K, blocks in zip(args[::4], args[1::4], args[2::4], args[3::4]):
    d = ROOT / f"kaggle_kernel/k_{name}"
    d.mkdir(exist_ok=True)
    (d / "script.py").write_text(f"R0 = {int(r0)}\nK = {int(K)}\nBLOCKS = '{blocks}'\nBUNDLE_B64 = '{b64}'\n" + body)
    meta = dict(id=f"xerneas/climx-emu-{name}", title=f"climx-emu-{name}", code_file="script.py", language="python",
                kernel_type="script", is_private=True, enable_gpu=False, enable_internet=True,
                dataset_sources=[], competition_sources=[], kernel_sources=[], model_sources=[])
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(d, "script KB", (d / "script.py").stat().st_size // 1024, blocks)
