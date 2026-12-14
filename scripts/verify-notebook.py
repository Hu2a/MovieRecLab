"""Headless project-kernel verification; no global kernelspec registration.

Run in backend: uv run --locked python ../scripts/verify-notebook.py
"""

import asyncio
import json
import sys
from pathlib import Path

import nbformat
from jupyter_client import AsyncKernelManager
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient

from moviereclab.config import load_config

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

root = Path(__file__).resolve().parents[1]
config = load_config(root / "configs/base.yaml")
output = config.artifacts.root / "day01"
spec_root = output / "kernels"
spec = spec_root / "moviereclab-local"
spec.mkdir(parents=True, exist_ok=True)
(spec / "kernel.json").write_text(
    json.dumps(
        {
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "MovieRecLab local verification",
            "language": "python",
        }
    ),
    encoding="utf-8",
)
notebook = nbformat.v4.new_notebook(
    cells=[
        nbformat.v4.new_code_cell(
            "from moviereclab.smoke import smoke\n"
            "result = smoke()\n"
            "assert result['status'] == 'passed'\n"
            "print(result['executable'])"
        )
    ]
)
manager = AsyncKernelManager(
    kernel_name="moviereclab-local",
    kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(spec_root)]),
)
client = NotebookClient(notebook, timeout=90, km=manager)
try:
    client.execute(cwd=str(root / "backend"))
finally:
    if manager.has_kernel:
        asyncio.run(manager.shutdown_kernel(now=True))
nbformat.write(notebook, output / "notebook-smoke.ipynb")
print("Project Jupyter kernel passed; evidence saved outside repository")
