# #### download_bountakas_resources.py
#
# Tải các tài nguyên mà bountakas_baseline.py cần (spec _bmad-output/implementation-artifacts/spec-bountakas-baseline.md,
# quyết định 2 và 3 ngày 2026-12-04), mỗi file ghim bằng kích thước và SHA-256:
#   - external/bert-base-cased/: config.json, vocab.txt, tokenizer.json, tokenizer_config.json và model.safetensors của
#     google-bert/bert-base-cased tại một commit huggingface.co cố định (chỉ safetensors, không bao giờ tải
#     pytorch_model.bin hay file pickle). SHA-256 của model.safetensors là oid LFS do API huggingface.co công bố; 4 file
#     nhỏ được đối chiếu với git blob SHA-1 của API khi ghim (2026-12-04).
#   - external/nltk_data/: corpora/wordnet.zip, corpora/omw-1.4.zip và taggers/averaged_perceptron_tagger_eng.zip
#     (bản JSON, không pickle) của nltk/nltk_data tại một commit gh-pages cố định. SHA-256 trùng sha256_checksum
#     trong index.xml của chính commit đó. NLTK đọc thẳng các file zip này (không giải nén), nên thư mục chỉ chứa
#     đúng 3 file đã ghim.
#
# KIỂM TRA TRƯỚC KHI DÙNG:
#   - Mỗi file tải vào .part (download_distilbert.download), chỉ đổi tên khi đã kiểm xong; lỗi mạng thì thoát mã 1.
#   - File đã có trên đĩa thì kiểm lại (không cần mạng) và không gửi request nào cho file đó. Sai thì từ chối (mã 2).
#   - Thư mục chỉ được chứa các file đã ghim và manifest.json: file lạ (vd. pytorch_model.bin, một corpus NLTK khác)
#     có thể được transformers/NLTK đọc, nên bị từ chối.
#
# Cách dùng (từ thư mục gốc):
#   .venv/Scripts/python.exe download_bountakas_resources.py [--resources external]
#
# external/ bị git bỏ qua: tài nguyên tải về không được commit.

import argparse
import datetime
import json
import os
import sys
from pathlib import Path

import download_distilbert as dl

VerificationError = dl.VerificationError
DEFAULT_RESOURCES = Path('external')
MANIFEST = 'manifest.json'
BERT_FOLDER = 'bert-base-cased'
NLTK_FOLDER = 'nltk_data'

BERT = {
    'repo': 'google-bert/bert-base-cased',
    'revision': 'cd5ef92a9fb2f889e972770a36d4ed042daf221e',
    'url': 'https://huggingface.co/{repo}/resolve/{revision}/{name}',
    'source': 'https://huggingface.co/google-bert/bert-base-cased',
    'license': 'apache-2.0',
    'files': {
        'config.json': {'bytes': 570,
                        'sha256': '8b73abed2d67075fd3ec0f840aa53d9cccdc9169c04a7da135c07e721910ed74'},
        'vocab.txt': {'bytes': 213_450,
                      'sha256': 'eeaa9875b23b04b4c54ef759d03db9d1ba1554838f8fb26c5d96fa551df93d02'},
        'tokenizer.json': {'bytes': 435_797,
                           'sha256': '5b3360be30cdf39081153cf9d30bfb0503c011462fc9f77f097127c83ef0f4d9'},
        'tokenizer_config.json': {'bytes': 49,
                                  'sha256': '0f6d13e6f4da6f9e24f22ada6bc3be571123d858d7c0c05a8a7cd55a9c23c2e8'},
        'model.safetensors': {'bytes': 435_755_784,
                              'sha256': '1d8bdcee6021e2c25f0325e84889b61c2eb26b843eef5659c247af138d64f050'},
    },
}
NLTK = {
    'repo': 'nltk/nltk_data',
    'revision': '550b6625bcef1f2abff2ff770a5a0d272c9c6b2a',  # gh-pages, 2026-07-01
    'url': 'https://raw.githubusercontent.com/{repo}/{revision}/packages/{name}',
    'source': 'https://github.com/nltk/nltk_data',
    'license': {'corpora/wordnet.zip': 'WordNet 3.0 license (Princeton University)',
                'corpora/omw-1.4.zip': 'per-wordnet licences included in the archive (all permit redistribution)',
                'taggers/averaged_perceptron_tagger_eng.zip': 'MIT License'},
    'files': {
        'corpora/wordnet.zip': {'bytes': 10_775_600,
                                'sha256': 'cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59'},
        'corpora/omw-1.4.zip': {'bytes': 26_634_772,
                                'sha256': '3b941e664852f3297b6040236626065796a2aaf7d7f9eec8779a3beaa1096c2d'},
        'taggers/averaged_perceptron_tagger_eng.zip': {
            'bytes': 1_539_115, 'sha256': '6025f530624335c67d6547d44757b357b4e79bae030a0383e9887a92c1718f0b'},
    },
}
SOURCES = {BERT_FOLDER: BERT, NLTK_FOLDER: NLTK}


def default_pins():
    """{thư mục: {đường dẫn tương đối: {bytes, sha256}}} của mọi tài nguyên."""
    return {folder: dict(spec['files']) for folder, spec in SOURCES.items()}


def pins_record(pins=None):
    """Bản ghi ghim cho run_config.json của bountakas_baseline.py."""
    pins = default_pins() if pins is None else pins
    return {folder: {'repo': spec['repo'], 'revision': spec['revision'], 'files': dict(pins[folder])}
            for folder, spec in SOURCES.items()}


def _present(folder):
    """Mọi file trong thư mục (đệ quy), đường dẫn tương đối dạng posix."""
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file())


def verify_folder(folder, files):
    """Kiểm offline: đủ file ghim, đúng kích thước/SHA-256, không file lạ ngoài manifest.json. Trả về {tên: sha256}."""
    folder = Path(folder)
    if not folder.is_dir():
        raise VerificationError(f'{folder} does not exist (run download_bountakas_resources.py first)')
    extra = [name for name in _present(folder) if name not in files and name != MANIFEST]
    if extra:
        raise VerificationError(f'{folder} holds files that are not pinned: {extra}')
    return {name: dl.verify_file(folder / name, pin) for name, pin in files.items()}


def verify_resources(resources, pins=None):
    """Kiểm cả hai thư mục tài nguyên; sai thì VerificationError nêu tên file."""
    pins = default_pins() if pins is None else pins
    return {folder: verify_folder(Path(resources) / folder, pins[folder]) for folder in SOURCES}


def write_manifest(folder, spec, methods, previous=None):
    """manifest.json: repo, commit, URL, kích thước, SHA-256, giấy phép, ngày và cách lấy từng file."""
    previous = (previous or {}).get('files', {})
    today = datetime.date.today().isoformat()
    files = {}
    for name, pin in spec['files'].items():
        before = previous.get(name, {})
        keep = before.get('sha256') == pin['sha256']
        if methods[name] == 'present':
            retrieved = before.get('retrieved') if keep and before.get('retrieved') else 'unknown'
            how = before.get('method') if keep and before.get('method') else 'present'
        else:
            retrieved, how = today, methods[name]
        files[name] = {**pin, 'url': spec['url'].format(repo=spec['repo'], revision=spec['revision'], name=name),
                       'retrieved': retrieved, 'method': how}
    manifest = {'repo': spec['repo'], 'revision': spec['revision'], 'source': spec['source'],
                'license': spec['license'], 'files': files, 'last_verified': today}
    tmp = Path(folder) / (MANIFEST + '.part')
    tmp.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    os.replace(tmp, Path(folder) / MANIFEST)
    return manifest


def fetch_folder(folder, spec, opener=None):
    """Kiểm file đã có, tải file còn thiếu. Trả về {tên: 'present' | 'download'}."""
    folder.mkdir(parents=True, exist_ok=True)
    extra = [name for name in _present(folder) if name not in spec['files'] and name != MANIFEST]
    if extra:
        raise VerificationError(f'{folder} holds files that are not pinned: {extra}')
    methods = {}
    for name, pin in spec['files'].items():
        dest = folder / name
        if dest.exists():
            try:
                dl.verify_file(dest, pin)
            except VerificationError as exc:
                raise VerificationError(f'{exc}; delete {dest} and run again') from None
            methods[name] = 'present'
            print(f'{dest}: already present and verified (no request sent)', flush=True)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = spec['url'].format(repo=spec['repo'], revision=spec['revision'], name=name)
        print(f'Downloading {url} ({pin["bytes"]:,} bytes) ...', flush=True)
        dl.download(dest, url, pin, opener=opener)
        methods[name] = 'download'
        print(f'{dest}: downloaded, size and SHA-256 verified', flush=True)
    return methods


def main(argv=None, opener=None):
    if hasattr(sys.stdout, 'reconfigure'):  # console Windows mặc định cp1252
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description='Tải và kiểm bert-base-cased và dữ liệu NLTK (commit ghim) cho '
                                                 'bountakas_baseline.py')
    parser.add_argument('--resources', type=Path, default=DEFAULT_RESOURCES,
                        help='Thư mục chứa bert-base-cased/ và nltk_data/ (mặc định external)')
    args = parser.parse_args(argv)
    for name, spec in SOURCES.items():
        folder = args.resources / name
        previous = {}
        if (folder / MANIFEST).exists():
            try:
                previous = json.loads((folder / MANIFEST).read_text(encoding='utf-8'))
            except (OSError, ValueError):
                previous = {}
        try:
            methods = fetch_folder(folder, spec, opener=opener)
        except VerificationError as exc:
            print(f'Refused: {exc}', file=sys.stderr)
            return 2
        except Exception as exc:  # lỗi mạng: .part đã bị xoá trong dl.download()
            print(f'Download failed: {exc!r}', file=sys.stderr)
            return 1
        write_manifest(folder, spec, methods, previous)
        print(f'manifest written to {folder / MANIFEST}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
