from pathlib import Path
import shutil
import subprocess

import antlerinator


ROOT = Path(__file__).resolve().parent.parent


def main():
    java = shutil.which("java")
    if java is None:
        raise SystemExit("Java is required to generate the ANTLR parser")

    jar = ROOT / ".antlr-cache" / f"antlr-{antlerinator.__antlr_version__}-complete.jar"
    antlerinator.download(path=str(jar), lazy=True)
    subprocess.run(
        [
            java,
            "-jar",
            str(jar),
            "-Dlanguage=Python3",
            "-listener",
            "-Xexact-output-dir",
            "-o",
            str(ROOT / "project" / "generated"),
            str(ROOT / "project" / "grammar" / "GraphQuery.g4"),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
