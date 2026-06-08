import argparse
import os
import shutil


def main():
    parser = argparse.ArgumentParser(description="Publish SmartBook frontend assets for local static serving")
    parser.add_argument("--frontend_dir", required=True, help="Path to the frontend repo root that contains www/")
    parser.add_argument("--tmp_output_dir", required=True, help="Path to the SmartBook tmp output directory")
    parser.add_argument("--output_dir", required=True, help="Path to write the static site bundle")
    args = parser.parse_args()

    frontend_www = os.path.join(args.frontend_dir, "www")
    pages_src = os.path.join(args.tmp_output_dir, "pages")
    vbcfg_src = os.path.join(args.tmp_output_dir, "vbcfg.json")

    if not os.path.isdir(frontend_www):
        raise FileNotFoundError(f"Frontend assets not found: {frontend_www}")
    if not os.path.isfile(vbcfg_src):
        raise FileNotFoundError(f"SmartBook TOC not found: {vbcfg_src}")
    if not os.path.isdir(pages_src):
        raise FileNotFoundError(f"SmartBook pages not found: {pages_src}")

    if os.path.exists(args.output_dir):
        shutil.rmtree(args.output_dir)

    shutil.copytree(frontend_www, args.output_dir)
    shutil.copy2(vbcfg_src, os.path.join(args.output_dir, "vbcfg.json"))

    pages_dest = os.path.join(args.output_dir, "pages")
    if os.path.exists(pages_dest):
        shutil.rmtree(pages_dest)
    shutil.copytree(pages_src, pages_dest)

    print(f"Local frontend published to {args.output_dir}")


if __name__ == "__main__":
    main()
