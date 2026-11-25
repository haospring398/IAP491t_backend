# #### download_ephishllm.py
#
# Tải ephishLLM.json (bộ E-PhishLLM: 16.616 email do LLM viết, khoá Subject/Body/Language/type) của
# E-PhishGen (Pajola et al., ACM AISec '25; github.com/pajola/e-phishGen, commit 3ff53fb) vào
# external/ephishllm/ cho external_test.py.
#
# KIỂM TRA TRƯỚC KHI DÙNG:
#   - Tải từ raw.githubusercontent.com tại đúng commit ghim; kích thước và SHA-256 được ghim bên dưới.
#     Sai một trong hai thì không giữ file.
#   - Tải vào file .part, chỉ đổi tên thành file thật khi đã kiểm xong; lỗi mạng thì xoá .part và thoát
#     mã khác 0, không để lại gì dở dang.
#   - File đã có trên đĩa thì kiểm lại (không cần mạng) và không gửi request nào. Hash sai thì từ chối và
#     yêu cầu xoá file.
#   - --source <file> nhập một bản sao có sẵn (ví dụ bản clone repo), qua đúng phép kiểm trên.
#   - Dữ liệu không đáng tin: chỉ được đọc như JSON (external_test.py làm việc đó), không bao giờ chạy
#     thứ gì trong đó. Script này chỉ kiểm byte, không parse.
#
# Cách dùng (từ thư mục gốc):
#   .venv311/Scripts/python.exe download_ephishllm.py
#   .venv311/Scripts/python.exe download_ephishllm.py --source <đường dẫn tới ephishLLM.json>
#
# external/ bị git bỏ qua: dữ liệu tải về không được commit.

import argparse
import datetime
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

COMMIT = '3ff53fb2ddeb09594b383406315d2ca47464c4e6'
FILE_NAME = 'ephishLLM.json'
URL = f'https://raw.githubusercontent.com/pajola/e-phishGen/{COMMIT}/{FILE_NAME}'
SIZE = 12_375_171
SHA256 = '68158c010cc14effc2861ca2789c45acdf7ff3b27b5765e0c1b9a449b5050d20'
DEFAULT_OUT = Path('external') / 'ephishllm'
MANIFEST = 'manifest.json'


class VerificationError(RuntimeError):
    """File không khớp kích thước/SHA-256 đã ghim."""


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_file(path, size=None, sha256=None):
    """Kiểm một file trên đĩa (không cần mạng) với kích thước/SHA-256 ghim; sai thì VerificationError nêu tên file."""
    size = SIZE if size is None else size
    sha256 = SHA256 if sha256 is None else sha256
    path = Path(path)
    if not path.is_file():
        raise VerificationError(f'{path} does not exist')
    actual = path.stat().st_size
    if actual != size:
        raise VerificationError(f'{path} has {actual} bytes, expected {size}')
    digest = file_sha256(path)
    if digest != sha256:
        raise VerificationError(f'{path}: SHA-256 {digest} != pinned {sha256}')
    return digest


def download(dest, url=None, size=None, sha256=None, opener=None):
    """Tải và kiểm vào dest (qua dest.part). Lỗi mạng/kiểm tra: không để lại file nào."""
    import urllib.request
    url = URL if url is None else url
    size = SIZE if size is None else size
    sha256 = SHA256 if sha256 is None else sha256
    opener = opener or urllib.request.urlopen
    part = dest.with_name(dest.name + '.part')
    digest, written = hashlib.sha256(), 0
    try:
        with opener(url, timeout=120) as response, open(part, 'wb') as handle:
            for block in iter(lambda: response.read(1 << 20), b''):
                written += len(block)
                if written > size:
                    raise VerificationError(f'{url} sends more than the pinned {size} bytes')
                digest.update(block)
                handle.write(block)
        if written != size:
            raise VerificationError(f'{url} sent {written} bytes, expected {size}')
        if digest.hexdigest() != sha256:
            raise VerificationError(f'{url}: SHA-256 {digest.hexdigest()} != pinned {sha256}')
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    os.replace(part, dest)
    return digest.hexdigest()


def import_source(source, dest):
    """Chép một bản sao có sẵn vào dest qua .part, kiểm cả nguồn lẫn bản chép."""
    verify_file(source)
    part = dest.with_name(dest.name + '.part')
    shutil.copyfile(source, part)
    try:
        verify_file(part)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    os.replace(part, dest)


def write_manifest(out_dir, method, previous=None):
    """manifest.json: URL, commit, hash, kích thước, ngày lấy file. Chỉ khi file đã có sẵn (method 'present') mới giữ
    ngày và cách lấy của manifest trước; file có sẵn mà không có manifest trước thì ngày lấy là 'unknown'."""
    previous = previous or {}
    today = datetime.date.today().isoformat()
    retrieved, how = today, method
    if method == 'present':
        keep = previous.get('sha256') == SHA256 and previous.get('url') == URL
        retrieved = previous.get('retrieved') if keep and previous.get('retrieved') else 'unknown'
        how = previous.get('method') if keep and previous.get('method') else 'present'
    manifest = {'url': URL, 'upstream': 'https://github.com/pajola/e-phishGen', 'commit': COMMIT,
                'file': FILE_NAME, 'bytes': SIZE, 'sha256': SHA256, 'retrieved': retrieved, 'method': how,
                'last_verified': today}
    tmp = Path(out_dir) / (MANIFEST + '.part')
    tmp.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    os.replace(tmp, Path(out_dir) / MANIFEST)
    return manifest


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'):  # console Windows mặc định cp1252
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description='Tải và kiểm ephishLLM.json (E-PhishLLM) vào external/ephishllm/')
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--source', type=Path, help='Bản sao có sẵn của ephishLLM.json: kiểm rồi chép vào, không tải')
    args = parser.parse_args(argv)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / FILE_NAME
    previous = {}
    if (out_dir / MANIFEST).exists():
        try:
            previous = json.loads((out_dir / MANIFEST).read_text(encoding='utf-8'))
        except (OSError, ValueError):
            previous = {}
    try:
        if dest.exists():
            verify_file(dest)
            method = 'present'
            if args.source:
                print(f'Note: --source {args.source} ignored because {dest} already exists', file=sys.stderr)
            print(f'{dest}: already present and verified (no request sent)', flush=True)
        elif args.source:
            import_source(args.source, dest)
            method = f'source: {args.source}'
            print(f'{dest}: copied from {args.source} and verified', flush=True)
        else:
            print(f'Downloading {URL} ({SIZE:,} bytes) ...', flush=True)
            download(dest)
            method = 'download'
            print(f'{dest}: downloaded, size and SHA-256 verified', flush=True)
    except VerificationError as exc:
        hint = f'; delete {dest} and run again' if dest.exists() else ''
        print(f'Refused: {exc}{hint}', file=sys.stderr)
        return 2
    except Exception as exc:  # lỗi mạng: .part đã bị xoá trong download()
        dest.with_name(dest.name + '.part').unlink(missing_ok=True)
        print(f'Download failed: {exc!r}', file=sys.stderr)
        return 1
    write_manifest(out_dir, method, previous)
    print(f'manifest written to {out_dir / MANIFEST}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
