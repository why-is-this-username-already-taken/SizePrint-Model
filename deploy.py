#!/usr/bin/env python3
"""SizePrint 本地一键部署脚本。

用法（在仓库根目录运行）：
    python3 deploy.py

它会自动：
1. 创建并复用 .venv 虚拟环境；
2. 安装 numpy、pandas、scipy、scikit-learn 和 CPU 版 torch；
3. 编译检查 source/ 下的 Python 文件；
4. 用 examples/answers_subset.json 跑一遍 12 题冒烟测试。

可选环境变量：
    SIZEPRINT_VENV          指定虚拟环境目录（默认：仓库根目录下的 .venv）
    SIZEPRINT_TORCH_INDEX   指定 torch 的 pip 索引地址
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE_PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn"]
TORCH_PACKAGE = "torch"
PYTORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    print(f"\n$ {' '.join(str(part) for part in cmd)}", flush=True)
    return subprocess.run(cmd, cwd=ROOT, check=True, text=True)


def venv_python(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def ensure_python_version() -> None:
    if sys.version_info < (3, 10):
        sys.exit(
            "需要 Python 3.10 或更高版本；当前是 "
            f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}。"
        )


def ensure_venv(venv_dir: Path) -> Path:
    py = venv_python(venv_dir)
    if py.exists():
        print(f"复用已有虚拟环境：{venv_dir}")
        return py
    print(f"创建虚拟环境：{venv_dir}")
    subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], cwd=ROOT, check=True)
    if not py.exists():
        sys.exit(f"虚拟环境创建失败，没有找到：{py}")
    return py


def install_dependencies(py: Path) -> None:
    run([str(py), "-m", "pip", "install", "--upgrade", "pip"])
    run([str(py), "-m", "pip", "install", *BASE_PACKAGES])

    torch_index = os.environ.get("SIZEPRINT_TORCH_INDEX", "").strip()
    if not torch_index and platform.system() in {"Linux", "Windows"}:
        torch_index = PYTORCH_CPU_INDEX

    torch_cmd = [str(py), "-m", "pip", "install"]
    if torch_index:
        torch_cmd += ["--index-url", torch_index]
    torch_cmd.append(TORCH_PACKAGE)

    try:
        run(torch_cmd)
    except subprocess.CalledProcessError:
        if not torch_index:
            raise
        print("\nCPU 版 PyTorch 下载失败，改用默认 PyPI 再试一次……")
        run([str(py), "-m", "pip", "install", TORCH_PACKAGE])


def verify_install(py: Path) -> None:
    run([str(py), "-m", "compileall", "-q", str(ROOT / "source")])
    code = (
        "import numpy, pandas, scipy, sklearn, torch; "
        "print('依赖版本：', 'numpy', numpy.__version__, '| torch', torch.__version__)"
    )
    run([str(py), "-c", code])


def run_smoke_test(py: Path) -> None:
    smoke_json = Path(tempfile.gettempdir()) / f"sizeprint_deploy_smoke_{os.getpid()}.json"
    try:
        run(
            [
                str(py),
                str(ROOT / "source/grader/grader_infer_v17.py"),
                "--model-dir",
                str(ROOT / "model/v17"),
                "--responses",
                str(ROOT / "examples/answers_subset.json"),
                "--allow-partial",
                "--output",
                str(smoke_json),
            ]
        )
        data = json.loads(smoke_json.read_text(encoding="utf-8"))
    finally:
        smoke_json.unlink(missing_ok=True)

    if data.get("answered") != 12 or data.get("total") != 200 or len(data.get("perQuestion", [])) != 12:
        raise SystemExit(
            "冒烟测试结果不对："
            f"answered={data.get('answered')}, total={data.get('total')}, "
            f"perQuestion={len(data.get('perQuestion', []))}"
        )
    print(f"\n冒烟测试通过：{data['answered']} / {data['total']} 题")


def print_next_steps(venv_dir: Path, py: Path) -> None:
    if os.name == "nt":
        activate = f"{venv_dir}\\Scripts\\activate"
    else:
        activate = f"source {venv_dir}/bin/activate"
    print("\n部署完成！")
    print(f"1) 激活虚拟环境：{activate}")
    print("2) 单题判卷示例：")
    print(
        f'   {py} source/grader/grader_infer_v17.py --model-dir model/v17 '
        '--question "What is the capital of Portugal?" --gold "Lisbon" --response "Lisbon"'
    )
    print("3) 12 题子集示例：")
    print(
        f"   {py} source/grader/grader_infer_v17.py --model-dir model/v17 "
        "--responses examples/answers_subset.json --allow-partial"
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="SizePrint 本地一键部署（创建虚拟环境、安装依赖、运行冒烟测试）"
    )
    ap.add_argument(
        "--venv",
        default=os.environ.get("SIZEPRINT_VENV", str(ROOT / ".venv")),
        help="虚拟环境目录（默认：.venv）",
    )
    ap.add_argument("--skip-smoke", action="store_true", help="跳过 12 题冒烟测试")
    args = ap.parse_args()

    ensure_python_version()
    venv_dir = Path(args.venv).expanduser().resolve()
    py = ensure_venv(venv_dir)
    install_dependencies(py)
    verify_install(py)
    if not args.skip_smoke:
        run_smoke_test(py)
    print_next_steps(venv_dir, py)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(f"\n命令执行失败（退出码 {exc.returncode}）：{' '.join(map(str, exc.cmd))}")
