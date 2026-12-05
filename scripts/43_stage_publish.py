"""Fill in the repository names and lay out the folders to upload. Uploads nothing.

    python scripts/43_stage_publish.py --github USER/REPO --hf-model USER/NAME --hf-space USER/NAME

Writes:
  README.md                 the GitHub README (from release/templates/README.github.md)
  web/site.js               the page reads its models from the Hugging Face model repository
  publish/hf_model/         the Hugging Face model repository (README, onnx/, runtimes, pytorch/)
  publish/hf_space/         the Hugging Face static Space (README, index.html, pixelart.js, site.js)

Large files in publish/ are hard links to the originals where the disk allows it.
"""
import argparse
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TPL = ROOT / "release" / "templates"


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--github", required=True, help="GitHub repository, USER/REPO")
    ap.add_argument("--hf-model", required=True, help="Hugging Face model repository, USER/NAME")
    ap.add_argument("--hf-space", required=True, help="Hugging Face Space, USER/NAME")
    ap.add_argument("--pages-url", default=None, help="default https://USER.github.io/REPO/")
    ap.add_argument("--no-pytorch", action="store_true", help="leave the PyTorch weights out of the model repository")
    a = ap.parse_args()
    user, repo = a.github.split("/")
    pages = a.pages_url or f"https://{user.lower()}.github.io/{repo}/"
    fill = {"{{GITHUB_REPO}}": a.github, "{{HF_MODEL}}": a.hf_model, "{{HF_SPACE}}": a.hf_space,
            "{{PAGES_URL}}": pages}

    def render(name):
        text = (TPL / name).read_text(encoding="utf-8")
        for k, v in fill.items():
            text = text.replace(k, v)
        assert "{{" not in text, f"unfilled placeholder in {name}"
        return text

    (ROOT / "README.md").write_text(render("README.github.md"), encoding="utf-8", newline="\n")
    site = (f'// Written by scripts/43_stage_publish.py. For local model files use ?models=../release/onnx/\n'
            f'export default {{\n'
            f'  models: "https://huggingface.co/{a.hf_model}/resolve/main/onnx/",\n'
            f'  github: "https://github.com/{a.github}",\n'
            f'  hf: "https://huggingface.co/{a.hf_model}",\n'
            f'}};\n')
    (ROOT / "web" / "site.js").write_text(site, encoding="utf-8", newline="\n")

    pub = ROOT / "publish"
    model = pub / "hf_model"
    if pub.exists():
        shutil.rmtree(pub)
    (model / "onnx").mkdir(parents=True)
    (model / "README.md").write_text(render("README.hf_model.md"), encoding="utf-8", newline="\n")
    for f in sorted((ROOT / "release" / "onnx").iterdir()):
        link(f, model / "onnx" / f.name)
    link(ROOT / "release" / "pixelart_onnx.py", model / "pixelart_onnx.py")
    link(ROOT / "release" / "samples.png", model / "samples.png")
    link(ROOT / "web" / "pixelart.js", model / "pixelart.js")
    if not a.no_pytorch:
        for f in sorted((ROOT / "final").glob("*.pt")):
            link(f, model / "pytorch" / f.name)

    space = pub / "hf_space"
    space.mkdir(parents=True)
    (space / "README.md").write_text(render("README.hf_space.md"), encoding="utf-8", newline="\n")
    shutil.copy2(ROOT / "web" / "index.html", space / "index.html")
    shutil.copy2(ROOT / "web" / "pixelart.js", space / "pixelart.js")
    shutil.copy2(ROOT / "web" / "site.js", space / "site.js")

    for d in (model, space):
        files = [p for p in d.rglob("*") if p.is_file()]
        print(f"{d.relative_to(ROOT)}: {len(files)} files, {sum(p.stat().st_size for p in files) / 2**20:.0f} MB")
        for p in sorted(files):
            print(f"   {p.relative_to(d).as_posix():32s} {p.stat().st_size / 2**20:8.1f} MB")
    print(f"README.md and web/site.js updated. GitHub Pages address: {pages}")


if __name__ == "__main__":
    main()
