# #### download_distilbert.py
#
# Tải trọng số tiền huấn luyện distilbert-base-uncased (Sanh et al., 2019) từ huggingface.co tại đúng một commit
# ghim vào external/distilbert/ cho distilbert_baseline.py (pha 4a, spec
# _bmad-output/implementation-artifacts/spec-distilbert-baseline.md).
#
# KIỂM TRA TRƯỚC KHI DÙNG:
#   - Chỉ 5 file: config.json, vocab.txt, tokenizer.json, tokenizer_config.json và model.safetensors (safetensors,
#     không bao giờ tải pytorch_model.bin hay bất kỳ file pickle nào). Kích thước và SHA-256 của từng file được ghim
#     bên dưới; SHA-256 của model.safetensors là oid LFS do API huggingface.co công bố, 4 file còn lại được đối chiếu
#     với git blob SHA-1 của API khi ghim (2026-12-01).
#   - Mỗi file tải vào .part, chỉ đổi tên khi đã kiểm xong; lỗi mạng thì xoá .part và thoát mã 1.
#   - File đã có trên đĩa thì kiểm lại (không cần mạng) và không gửi request nào cho file đó. Sai thì từ chối (mã 2)
#     và yêu cầu xoá file.
#   - Thư mục chỉ được chứa 5 file đó và manifest.json: file lạ (vd. special_tokens_map.json, pytorch_model.bin)
#     có thể được transformers đọc khi nạp, nên bị từ chối.
#
# Cách dùng (từ thư mục gốc):
#   .venv/Scripts/python.exe download_distilbert.py [--out-dir external/distilbert]
#
# external/ bị git bỏ qua: trọng số tải về không được commit.

import argparse
import datetime
import hashlib
import json
import os
import sys
from pathlib import Path

REPO = 'distilbert/distilbert-base-uncased'
REVISION = '12040accade4e8a0f71eabdb258fecc2e7e948be'
URL = 'https://huggingface.co/{repo}/resolve/{revision}/{name}'
FILES = {
    'config.json': {'bytes': 483,
                    'sha256': '69c94b0222d5d1f4b0ad027ca7416cdafb98378cbbb8305d0bf47c9365c60c83'},
    'vocab.txt': {'bytes': 231_508,
                  'sha256': '07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3'},
    'tokenizer.json': {'bytes': 466_062,
                       'sha256': 'ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98'},
    'tokenizer_config.json': {'bytes': 48,
                              'sha256': 'a025160ef0431f1a392f6f050c1310f4c5d9fb6f275932dbccba73c4d214bf10'},
    'model.safetensors': {'bytes': 267_954_768,
                          'sha256': '5e3f1108e3cb34ee048634875d8482665b65ac713291a7e32396fb18f6ff0063'},
}
DEFAULT_OUT = Path('external') / 'distilbert'
MANIFEST = 'manifest.json'


class VerificationError(RuntimeError):
    """File thiếu, thừa hoặc không khớp kích thước/SHA-256 đã ghim (thông báo nêu tên file)."""


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def pins_record(files=None):
    """Bản ghi ghim (để distilbert_baseline.py đưa vào run_config.json)."""
    return {'repo': REPO, 'revision': REVISION, 'files': dict(FILES if files is None else files)}


def verify_file(path, pin):
    path = Path(path)
    if not path.is_file():
        raise VerificationError(f'{path} does not exist')
    actual = path.stat().st_size
    if actual != pin['bytes']:
        raise VerificationError(f'{path} has {actual} bytes, expected {pin["bytes"]}')
    digest = file_sha256(path)
    if digest != pin['sha256']:
        raise VerificationError(f'{path}: SHA-256 {digest} != pinned {pin["sha256"]}')
    return digest


def verify_folder(folder, files=None):
    """Kiểm offline cả thư mục: đủ các file ghim, đúng kích thước/SHA-256, không có file lạ (ngoài manifest.json).
    Trả về {tên: sha256}; sai thì VerificationError nêu tên file."""
    files = FILES if files is None else files
    folder = Path(folder)
    if not folder.is_dir():
        raise VerificationError(f'{folder} does not exist (run download_distilbert.py first)')
    extra = sorted(p.name for p in folder.iterdir() if p.name not in files and p.name != MANIFEST)
    if extra:
        raise VerificationError(f'{folder} holds files that are not pinned: {extra}')
    return {name: verify_file(folder / name, pin) for name, pin in files.items()}


def download(dest, url, pin, opener=None):
    """Tải và kiểm vào dest (qua dest.part). Lỗi mạng/kiểm tra: không để lại file nào."""
    import urllib.request
    opener = opener or urllib.request.urlopen
    part = dest.with_name(dest.name + '.part')
    digest, written = hashlib.sha256(), 0
    try:
        request = urllib.request.Request(url, headers={'User-Agent': 'python-urllib'})
        with opener(request, timeout=120) as response, open(part, 'wb') as handle:
            for block in iter(lambda: response.read(1 << 20), b''):
                written += len(block)
                if written > pin['bytes']:
                    raise VerificationError(f'{url} sends more than the pinned {pin["bytes"]} bytes ({dest.name})')
                digest.update(block)
                handle.write(block)
        if written != pin['bytes']:
            raise VerificationError(f'{url} sent {written} bytes, expected {pin["bytes"]} ({dest.name})')
        if digest.hexdigest() != pin['sha256']:
            raise VerificationError(f'{dest.name}: SHA-256 {digest.hexdigest()} != pinned {pin["sha256"]}')
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    os.replace(part, dest)
    return digest.hexdigest()


def write_manifest(out_dir, methods, previous=None):
    """manifest.json: repo, revision, URL, kích thước, SHA-256 và ngày lấy của từng file. File đã có sẵn giữ ngày và
    cách lấy của manifest trước (nếu cùng hash), không thì ghi 'unknown'."""
    previous = (previous or {}).get('files', {})
    today = datetime.date.today().isoformat()
    files = {}
    for name, pin in FILES.items():
        before = previous.get(name, {})
        keep = before.get('sha256') == pin['sha256']
        if methods[name] == 'present':
            retrieved = before.get('retrieved') if keep and before.get('retrieved') else 'unknown'
            how = before.get('method') if keep and before.get('method') else 'present'
        else:
            retrieved, how = today, methods[name]
        files[name] = {**pin, 'url': URL.format(repo=REPO, revision=REVISION, name=name), 'retrieved': retrieved,
                       'method': how}
    manifest = {'repo': REPO, 'revision': REVISION, 'source': f'https://huggingface.co/{REPO}',
                'license': 'apache-2.0', 'files': files, 'last_verified': today}
    tmp = Path(out_dir) / (MANIFEST + '.part')
    tmp.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    os.replace(tmp, Path(out_dir) / MANIFEST)
    return manifest


def main(argv=None, opener=None):
    if hasattr(sys.stdout, 'reconfigure'):  # console Windows mặc định cp1252
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description='Tải và kiểm distilbert-base-uncased (commit ghim) vào '
                                                 'external/distilbert/')
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    previous = {}
    if (out_dir / MANIFEST).exists():
        try:
            previous = json.loads((out_dir / MANIFEST).read_text(encoding='utf-8'))
        except (OSError, ValueError):
            previous = {}
    methods = {}
    current = None
    try:
        extra = sorted(p.name for p in out_dir.iterdir() if p.name not in FILES and p.name != MANIFEST)
        if extra:
            raise VerificationError(f'{out_dir} holds files that are not pinned: {extra}')
        for name, pin in FILES.items():
            current = dest = out_dir / name
            if dest.exists():
                verify_file(dest, pin)
                methods[name] = 'present'
                print(f'{dest}: already present and verified (no request sent)', flush=True)
                continue
            url = URL.format(repo=REPO, revision=REVISION, name=name)
            print(f'Downloading {url} ({pin["bytes"]:,} bytes) ...', flush=True)
            download(dest, url, pin, opener=opener)
            methods[name] = 'download'
            print(f'{dest}: downloaded, size and SHA-256 verified', flush=True)
    except VerificationError as exc:
        hint = f'; delete {current} and run again' if current is not None and current.exists() else ''
        print(f'Refused: {exc}{hint}', file=sys.stderr)
        return 2
    except Exception as exc:  # lỗi mạng: .part đã bị xoá trong download()
        if current is not None:
            current.with_name(current.name + '.part').unlink(missing_ok=True)
        print(f'Download failed: {exc!r}', file=sys.stderr)
        return 1
    write_manifest(out_dir, methods, previous)
    print(f'manifest written to {out_dir / MANIFEST}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
