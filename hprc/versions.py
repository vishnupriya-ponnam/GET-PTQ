"""Print the versions that matter for these runs (goes into every job log).

  python hprc/versions.py                 # key packages
  python hprc/versions.py --freeze FILE   # also write the full `pip freeze` to FILE
"""
import importlib
import platform
import subprocess
import sys

KEY = ["torch", "torchvision", "tensorrt", "modelopt", "onnx", "onnxruntime", "numpy", "scipy", "pandas",
       "cv2", "PIL", "einops", "yaml", "blobfile", "skimage", "medpy", "nibabel", "batchgenerators"]
out = [f"python {platform.python_version()}"]
for m in KEY:
    try:
        mod = importlib.import_module(m)
        v = getattr(mod, "__version__", "?")
        if m == "torch":
            v += f" (CUDA {mod.version.cuda}, cuDNN {mod.backends.cudnn.version()})"
        out.append(f"{m} {v}")
    except Exception as e:  # noqa: BLE001
        out.append(f"{m} MISSING ({type(e).__name__})")
print("versions: " + " | ".join(out), flush=True)
if "--freeze" in sys.argv:
    path = sys.argv[sys.argv.index("--freeze") + 1]
    with open(path, "w") as f:
        f.write(subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout)
