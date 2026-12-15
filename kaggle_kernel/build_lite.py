"""python kaggle_kernel/build_lite.py <slug> <holdout> <n_real> <modes,comma> [...]"""
import base64, io, json, sys, tarfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tar:
    for f in ["climx/compute_indices.py", "climx/gsat.py", "climx/validate_lite.py", "climx/validate_aer.py",
              "external/ClimX/src/indices_xclim.py", "external/ClimX/src/index_metadata.py", "external/ClimX/LICENSE"]:
        tar.add(ROOT / f, arcname=f)
b64 = base64.b64encode(buf.getvalue()).decode()
body = (ROOT / "kaggle_kernel/body_lite.py").read_text()
a = sys.argv[1:]
for slug, holdout, n, modes in zip(a[::4], a[1::4], a[2::4], a[3::4]):
    d = ROOT / f"kaggle_kernel/k_{slug}"
    d.mkdir(exist_ok=True)
    (d / "script.py").write_text(f"HOLDOUT = {holdout!r}\nN_REAL = {int(n)}\nMODES = {modes.split(',')!r}\nBUNDLE_B64 = '{b64}'\n" + body)
    meta = dict(id=f"xerneas/climx-emu-{slug}", title=f"climx-emu-{slug}", code_file="script.py", language="python",
                kernel_type="script", is_private=True, enable_gpu=False, enable_internet=True,
                dataset_sources=[], competition_sources=["climx-main-track"], kernel_sources=[], model_sources=[])
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    import ast; ast.parse((d / "script.py").read_text())
    print(d, "KB", (d / "script.py").stat().st_size // 1024)
