import argparse
import shutil
import zipfile
from pathlib import Path
from urllib.request import urlretrieve


MIRROR_URLS = [
    "https://qlibpublic.blob.core.windows.net/data/default/stock_data/v2/qlib_data_cn_1d_latest.zip",
    "https://ghproxy.com/https://qlibpublic.blob.core.windows.net/data/default/stock_data/v2/qlib_data_cn_1d_latest.zip",
    "https://ghproxy.com/https://github.com/microsoft/qlib/releases/download/v0.9.6/qlib_data_cn_1d_0.9.6.zip",
]


def _download(url: str, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading: {url}")
    urlretrieve(url, str(dst))
    print(f"downloaded zip: {dst}")


def _extract(zip_path: Path, target_dir: Path):
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)
    print(f"extracted to: {target_dir}")


def _normalize_layout(target_dir: Path):
    # Some archives contain an extra folder layer; move expected folders up if needed.
    expected = {"calendars", "instruments", "features"}
    if expected.intersection({p.name for p in target_dir.iterdir()}):
        return
    subdirs = [p for p in target_dir.iterdir() if p.is_dir()]
    for sd in subdirs:
        names = {p.name for p in sd.iterdir()}
        if expected.intersection(names):
            for child in sd.iterdir():
                dst = target_dir / child.name
                if dst.exists():
                    continue
                shutil.move(str(child), str(dst))
            break


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-dir", default=str(Path.home() / ".qlib" / "qlib_data" / "cn_data"))
    parser.add_argument("--zip-path", default="", help="Manual local zip path")
    parser.add_argument("--skip-mirror", action="store_true")
    parser.add_argument("--http-proxy", default="", help="e.g. http://127.0.0.1:7890")
    parser.add_argument("--https-proxy", default="", help="e.g. http://127.0.0.1:7890")
    args = parser.parse_args()

    target_dir = Path(args.target_dir).expanduser()
    target_dir.mkdir(parents=True, exist_ok=True)

    if args.zip_path:
        zip_path = Path(args.zip_path).expanduser()
        if not zip_path.exists():
            raise FileNotFoundError(f"zip not found: {zip_path}")
        _extract(zip_path, target_dir)
        _normalize_layout(target_dir)
        print("qlib data import completed from local zip.")
        return

    if args.skip_mirror:
        raise RuntimeError("Mirror download skipped and no --zip-path provided.")

    if args.http_proxy:
        import os

        os.environ["HTTP_PROXY"] = args.http_proxy
        os.environ["http_proxy"] = args.http_proxy
    if args.https_proxy:
        import os

        os.environ["HTTPS_PROXY"] = args.https_proxy
        os.environ["https_proxy"] = args.https_proxy

    last_error = None
    tmp_zip = target_dir / "_qlib_cn_data.zip"
    for url in MIRROR_URLS:
        try:
            _download(url, tmp_zip)
            _extract(tmp_zip, target_dir)
            _normalize_layout(target_dir)
            tmp_zip.unlink(missing_ok=True)
            print("qlib data bootstrap completed from mirror.")
            return
        except Exception as exc:
            last_error = exc
            print(f"download failed: {url} | {exc}")

    raise RuntimeError(
        "All mirrors failed. Please download manually and run:\n"
        "python scripts/bootstrap_qlib_data.py --zip-path <local_zip_file>"
    ) from last_error


if __name__ == "__main__":
    main()
