# #### download_phishfuzzer.py
#
# Tải hai file JSON ở gốc repo PhishFuzzer (DataPhish/PhishFuzzer, commit 2dd52fd; Toth, Gruschka, Bisztray,
# CYBERSEC 2026; giấy phép CC BY-NC 4.0) vào external/phishfuzzer/ cho phishfuzzer_test.py (pha 3b):
#   - PhishFuzzer_emails_original_seed_v1.json: 3.300 email gốc (seed), khoá No./Subject/Body/Sender/URL/File/Type/
#     Source/Language...;
#   - PhishFuzzer_emails_entity_rephrased_v1.json: 19.800 biến thể do LLM viết lại (6 biến thể mỗi seed, Original_ID).
#
# KIỂM TRA TRƯỚC KHI DÙNG (giống download_ephishllm.py, dùng lại verify_file/download của nó):
#   - Tải từ raw.githubusercontent.com tại đúng commit ghim; kích thước và SHA-256 (byte của git blob) được ghim bên
#     dưới. Sai một trong hai thì không giữ file.
#   - Tải vào file .part, chỉ đổi tên khi đã kiểm xong; lỗi mạng thì xoá .part và thoát mã 1.
#   - File đã có trên đĩa thì kiểm lại offline, không gửi request. Hash sai thì exit 2 nêu tên file.
#   - --source <thư mục> nhập bản sao có sẵn (ví dụ bản clone repo) của cả hai file, qua đúng phép kiểm trên.
#   - Dữ liệu không đáng tin: chỉ được đọc như JSON (phishfuzzer_test.py làm việc đó). Script này chỉ kiểm byte.
#
# Cách dùng (từ thư mục gốc):
#   .venv311/Scripts/python.exe download_phishfuzzer.py
#   .venv311/Scripts/python.exe download_phishfuzzer.py --source <thư mục chứa hai file JSON>
#
# external/ bị git bỏ qua: dữ liệu tải về không được commit. CC BY-NC 4.0: chỉ dùng phi thương mại, phải trích dẫn bài
# báo dưới đây (CITATION).

import argparse
import datetime
import json
import os
import shutil
import sys
from pathlib import Path

import download_ephishllm as dl

COMMIT = '2dd52fdc47589b15d8e2a35a1aa6e9e8bd68aae5'
REPO = 'https://github.com/DataPhish/PhishFuzzer'
SEED_FILE = 'PhishFuzzer_emails_original_seed_v1.json'
SEED_SIZE = 8_218_997
SEED_SHA256 = '394d542e27dcef57321bc69f0f93b03e5965531f616eb3d3c79416cc60a30765'
SEED_GIT_BLOB = '294e84ed06957ab64b3a6fe4dfc05a6afda7f7de'
REPHRASED_FILE = 'PhishFuzzer_emails_entity_rephrased_v1.json'
REPHRASED_SIZE = 48_159_145
REPHRASED_SHA256 = '62f9c1231cf7e9d1b4a9740680aefcf8723e689ac60ae171ea4e0eef70f1275d'
REPHRASED_GIT_BLOB = 'b498a70203160940291156e07f10bcbb1edb9755'
DEFAULT_OUT = Path('external') / 'phishfuzzer'
MANIFEST = 'manifest.json'
LICENSE = 'CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/); non-commercial use only, attribution ' \
          'by citing the paper; emails from third-party sources (Kaggle Phishing Dataset, SpamAssassin) keep their ' \
          'original terms'
CITATION = ('Rebeka Toth, Nils Gruschka and Tamas Bisztray. "The Phish, The Spam, and The Valid: Generating '
            'Feature-Rich Emails for Benchmarking LLMs". In: CYBERSEC 2026: The First International Conference on '
            'Security and Cybersecurity in the AI and Digital Context. Accepted for publication, forthcoming. Porto, '
            'Portugal: Digital Transformation Research Society, 2026. ISBN 978-1-68558-449-8. '
            'https://www.dtrsociety.org/library/contribution/cybersec2026_20040')

VerificationError = dl.VerificationError
file_sha256 = dl.file_sha256


def url_of(name):
    return f'https://raw.githubusercontent.com/DataPhish/PhishFuzzer/{COMMIT}/{name}'


def pins():
    """{vai trò: {file, bytes, sha256, git_blob, url}}; đọc hằng số lúc gọi (test ghim lại được)."""
    return {'seed': {'file': SEED_FILE, 'bytes': SEED_SIZE, 'sha256': SEED_SHA256, 'git_blob': SEED_GIT_BLOB,
                     'url': url_of(SEED_FILE)},
            'rephrased': {'file': REPHRASED_FILE, 'bytes': REPHRASED_SIZE, 'sha256': REPHRASED_SHA256,
                          'git_blob': REPHRASED_GIT_BLOB, 'url': url_of(REPHRASED_FILE)}}


def verify_file(path, pin):
    return dl.verify_file(path, pin['bytes'], pin['sha256'])


def import_source(source, dest, pin):
    """Chép một bản sao có sẵn vào dest qua .part, kiểm cả nguồn lẫn bản chép."""
    verify_file(source, pin)
    part = dest.with_name(dest.name + '.part')
    shutil.copyfile(source, part)
    try:
        verify_file(part, pin)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    os.replace(part, dest)


def write_manifest(out_dir, methods, previous=None):
    """manifest.json: repo, commit, giấy phép, trích dẫn, và mỗi file URL/hash/kích thước/ngày lấy. File có sẵn (method
    'present') giữ ngày và cách lấy của manifest trước nếu hash khớp, không thì ngày lấy là 'unknown'."""
    previous = (previous or {}).get('files', {})
    today = datetime.date.today().isoformat()
    files = {}
    for role, pin in pins().items():
        method, retrieved = methods[role], today
        if method == 'present':
            old = previous.get(role) or {}
            keep = old.get('sha256') == pin['sha256'] and old.get('url') == pin['url']
            retrieved = old.get('retrieved') if keep and old.get('retrieved') else 'unknown'
            method = old.get('method') if keep and old.get('method') else 'present'
        files[role] = {**pin, 'retrieved': retrieved, 'method': method, 'last_verified': today}
    manifest = {'upstream': REPO, 'commit': COMMIT, 'license': LICENSE, 'citation': CITATION, 'files': files}
    tmp = Path(out_dir) / (MANIFEST + '.part')
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, Path(out_dir) / MANIFEST)
    return manifest


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'):  # console Windows mặc định cp1252
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description='Tải và kiểm hai file JSON của PhishFuzzer vào external/phishfuzzer/')
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--source', type=Path, help='Thư mục chứa bản sao có sẵn của hai file: kiểm rồi chép, không tải')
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
    for role, pin in pins().items():
        dest = out_dir / pin['file']
        try:
            if dest.exists():
                verify_file(dest, pin)
                methods[role] = 'present'
                print(f'{dest}: already present and verified (no request sent)', flush=True)
            elif args.source:
                import_source(Path(args.source) / pin['file'], dest, pin)
                methods[role] = f'source: {args.source}'
                print(f'{dest}: copied from {args.source} and verified', flush=True)
            else:
                print(f'Downloading {pin["url"]} ({pin["bytes"]:,} bytes) ...', flush=True)
                dl.download(dest, pin['url'], pin['bytes'], pin['sha256'])
                methods[role] = 'download'
                print(f'{dest}: downloaded, size and SHA-256 verified', flush=True)
        except VerificationError as exc:
            hint = f'; delete {dest} and run again' if dest.exists() else ''
            print(f'Refused: {exc}{hint}', file=sys.stderr)
            return 2
        except Exception as exc:  # lỗi mạng: .part đã bị xoá trong download()
            dest.with_name(dest.name + '.part').unlink(missing_ok=True)
            print(f'Download failed: {exc!r}', file=sys.stderr)
            return 1
    if args.source and any(m == 'present' for m in methods.values()):
        print(f'Note: --source {args.source} ignored for files already present', file=sys.stderr)
    write_manifest(out_dir, methods, previous)
    print(f'manifest written to {out_dir / MANIFEST}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
