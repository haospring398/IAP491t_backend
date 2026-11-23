# #### download_ephishgen.py
#
# Tải bộ dataset đã tiền xử lý của E-PhishGen (Pajola et al., ACM AISec '25; link mega.nz trong
# Models/readme.md của github.com/pajola/e-phishGen, commit 3ff53fb) và giải nén 8 CSV của
# datasets/datasets_ML/ vào external/ephishgen/datasets_ML/ cho replicate_ephishgen.py.
#
# KIỂM TRA TRƯỚC KHI DÙNG:
#   - mega mã hóa file bằng AES-128-CTR; khoá, nonce và meta-MAC nằm trong phần #... của link.
#     Script giải mã trong lúc tải, tính lại meta-MAC (CBC-MAC theo từng chunk của mega) và so với
#     link, rồi so SHA-256 với giá trị ghim bên dưới. Sai một trong hai thì không giữ file.
#   - Tải vào file .part; chỉ đổi tên thành zip thật khi đã kiểm xong, lỗi mạng/API thì xoá .part
#     và thoát mã khác 0, không để lại gì dở dang.
#   - Zip đã có trên đĩa thì kiểm lại (MAC + SHA-256, không cần mạng) và không gửi request nào.
#     Hash sai thì từ chối và yêu cầu xoá file.
#   - Chỉ giải nén datasets/datasets_ML/<tên>.csv nằm trực tiếp trong thư mục đó; tên được lọc chặt
#     (chống path traversal). Bỏ qua datasets_BERT/ và "Caripoti (not processed)/".
#
# Cách dùng (từ thư mục gốc):
#   .venv/Scripts/python.exe download_ephishgen.py
#   .venv/Scripts/python.exe download_ephishgen.py --from-zip <zip đã tải sẵn>   # chép vào, vẫn kiểm đủ
#
# external/ bị git bỏ qua: dữ liệu tải về không được commit.

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import struct
import sys
import zipfile
from pathlib import Path

LINK = 'https://mega.nz/file/xQlDBJiJ#iOMXeSlvp5vm4kJYPbEPMs4FSKmRLZUh63jHvcfdPVQ'
ZIP_NAME = 'ephishgen_datasets.zip'
ZIP_SIZE = 313_890_079
ZIP_SHA256 = 'e1c1727fbe5740c68230bb7c379bff3dc53dff02e24f3828f773e565d85a85a1'
API_URL = 'https://g.api.mega.co.nz/cs'
MEMBER_DIR = 'datasets/datasets_ML/'
SAFE_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*\.csv')
EXPECTED_CSVS = ('Al-Subaiey_CEAS.csv', 'Al-Subaiey_Enron.csv', 'Al-Subaiey_Ling.csv', 'Al-Subaiey_SpamAssassin.csv',
                 'Champa_Trec.csv', 'Chatuat_Enhancing_Phishing_Detection.csv', 'Giri_EnronSpamSubset.csv',
                 'Giri_LingSpam.csv')
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = Path('external') / 'ephishgen'


class VerificationError(RuntimeError):
    """Dữ liệu không khớp MAC/SHA-256/kích thước đã ghim."""


def _crypto():
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
    return Cipher, algorithms, modes


def b64url(text):
    text = text.replace('-', '+').replace('_', '/').replace(',', '')
    return base64.b64decode(text + '=' * (-len(text) % 4))


def to_words(data):
    return list(struct.unpack('>%dI' % (len(data) // 4), data))


def from_words(words):
    return struct.pack('>%dI' % len(words), *words)


def parse_link(link):
    """(file_id, key AES 16 byte, nonce 2 word, meta-MAC 2 word) từ link /file/<id>#<khoá 32 byte>."""
    match = re.fullmatch(r'https://mega\.nz/file/([A-Za-z0-9_-]+)#([A-Za-z0-9_,-]+)', link)
    if not match:
        raise ValueError('not a mega.nz public file link')
    k = to_words(b64url(match.group(2)))
    if len(k) != 8:
        raise ValueError('mega file key must be 32 bytes')
    key = from_words([k[0] ^ k[4], k[1] ^ k[5], k[2] ^ k[6], k[3] ^ k[7]])
    return match.group(1), key, k[4:6], k[6:8]


def chunk_bounds(size):
    """Ranh giới chunk mega: 128 KiB, 256 KiB, ... tăng 128 KiB mỗi chunk tới 1 MiB rồi giữ 1 MiB."""
    start, step = 0, 0x20000
    while start < size:
        yield start, min(step, size - start)
        start += step
        if step < 0x100000:
            step += 0x20000


class MetaMac:
    """meta-MAC của mega tính dần trên plaintext: CBC-MAC từng chunk (IV = nonce lặp hai lần), rồi
    CBC-MAC (IV 0) trên dãy MAC chunk, cuối cùng gập 4 word thành 2. Dùng AES-CBC của cryptography
    (khối cuối của bản mã CBC chính là CBC-MAC) nên nhanh như giải mã."""

    def __init__(self, key, nonce):
        self.Cipher, self.algorithms, self.modes = _crypto()
        self.key, self.chunk_iv = key, from_words([nonce[0], nonce[1], nonce[0], nonce[1]])
        self.limit, self.step = 0x20000, 0x20000
        self.filled = 0
        self.buffer = bytearray()
        self.chunk_macs = bytearray()

    def _close_chunk(self):
        block = bytes(self.buffer) + b'\0' * (-len(self.buffer) % 16)
        encryptor = self.Cipher(self.algorithms.AES(self.key), self.modes.CBC(self.chunk_iv)).encryptor()
        self.chunk_macs += (encryptor.update(block) + encryptor.finalize())[-16:]
        self.buffer.clear()
        if self.step < 0x100000:
            self.step += 0x20000
        self.limit = self.step

    def update(self, data):
        view = memoryview(data)
        while view:
            take = min(len(view), self.limit - len(self.buffer))
            self.buffer += view[:take]
            view = view[take:]
            if len(self.buffer) == self.limit:
                self._close_chunk()

    def finalize(self):
        if self.buffer or not self.chunk_macs:
            self._close_chunk()
        encryptor = self.Cipher(self.algorithms.AES(self.key), self.modes.CBC(b'\0' * 16)).encryptor()
        m = to_words((encryptor.update(bytes(self.chunk_macs)) + encryptor.finalize())[-16:])
        return [m[0] ^ m[1], m[2] ^ m[3]]


def decrypt_to_file(pieces, key, nonce, meta_mac, size, sha256, part_path):
    """Giải mã AES-CTR các mảnh bản mã vào part_path, kiểm kích thước, meta-MAC và SHA-256.
    Sai thì xoá part_path và ném VerificationError."""
    Cipher, algorithms, modes = _crypto()
    decryptor = Cipher(algorithms.AES(key), modes.CTR(from_words(nonce + [0, 0]))).decryptor()
    mac, digest, written = MetaMac(key, nonce), hashlib.sha256(), 0
    try:
        with open(part_path, 'wb') as handle:
            for piece in pieces:
                plain = decryptor.update(piece)
                handle.write(plain)
                mac.update(plain)
                digest.update(plain)
                written += len(plain)
            tail = decryptor.finalize()
            handle.write(tail)
            mac.update(tail)
            digest.update(tail)
            written += len(tail)
        if written != size:
            raise VerificationError(f'size mismatch: {written} != {size}')
        if mac.finalize() != list(meta_mac):
            raise VerificationError('meta-MAC mismatch: corrupted download or wrong key')
        if sha256 is not None and digest.hexdigest() != sha256:
            raise VerificationError(f'SHA-256 mismatch: {digest.hexdigest()} != {sha256}')
    except BaseException:
        Path(part_path).unlink(missing_ok=True)
        raise
    return digest.hexdigest()


def verify_file(path, key, nonce, meta_mac, size, sha256):
    """Kiểm một zip đã có trên đĩa (không cần mạng)."""
    path = Path(path)
    if path.stat().st_size != size:
        raise VerificationError(f'{path} has {path.stat().st_size} bytes, expected {size}')
    mac, digest = MetaMac(key, nonce), hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            mac.update(block)
            digest.update(block)
    if mac.finalize() != list(meta_mac):
        raise VerificationError(f'{path}: meta-MAC mismatch')
    if digest.hexdigest() != sha256:
        raise VerificationError(f'{path}: SHA-256 {digest.hexdigest()} != pinned {sha256}')
    return digest.hexdigest()


def decrypt_attributes(key, encoded):
    Cipher, algorithms, modes = _crypto()
    decryptor = Cipher(algorithms.AES(key), modes.CBC(b'\0' * 16)).decryptor()
    raw = (decryptor.update(b64url(encoded)) + decryptor.finalize()).rstrip(b'\0').decode('utf-8', 'replace')
    if not raw.startswith('MEGA'):
        raise VerificationError('attribute block does not start with MEGA: wrong key')
    return json.loads(raw[4:])


def download(link, dest, size, sha256, session=None):
    """Tải và kiểm vào dest (qua dest.part). Lỗi mạng/API/kiểm tra: không để lại file nào."""
    import requests
    session = session or requests.Session()
    file_id, key, nonce, meta_mac = parse_link(link)
    info = session.post(API_URL, json=[{'a': 'g', 'g': 1, 'p': file_id}], timeout=60).json()
    info = info[0] if isinstance(info, list) else info
    if isinstance(info, int):
        raise RuntimeError(f'mega API error {info}')
    name = decrypt_attributes(key, info['at']).get('n')
    if name != dest.name or int(info['s']) != size:
        raise VerificationError(f'mega reports {name!r} with {info["s"]} bytes, expected {dest.name!r} with {size}')
    part = dest.with_name(dest.name + '.part')
    with session.get(info['g'], stream=True, timeout=120) as response:
        response.raise_for_status()
        digest = decrypt_to_file(response.iter_content(1 << 20), key, nonce, meta_mac, size, sha256, part)
    os.replace(part, dest)
    return digest


def safe_members(archive):
    """Các member datasets/datasets_ML/<tên>.csv nằm trực tiếp trong thư mục, tên hợp lệ."""
    chosen = {}
    for member in archive.infolist():
        if member.is_dir() or not member.filename.startswith(MEMBER_DIR):
            continue
        name = member.filename[len(MEMBER_DIR):]
        if '/' in name or '\\' in name:
            continue  # thư mục con (Caripoti) và mọi đường dẫn lồng nhau
        if not SAFE_NAME.fullmatch(name) or name in chosen:
            raise VerificationError(f'unexpected member name {member.filename!r}')
        chosen[name] = member
    return chosen


def extract(zip_path, out_dir):
    """Giải nén idempotent: file đã có và cùng SHA-256 thì giữ nguyên. Trả về {tên: sha256}."""
    out_dir.mkdir(parents=True, exist_ok=True)
    hashes = {}
    with zipfile.ZipFile(zip_path) as archive:
        members = safe_members(archive)
        for name, member in sorted(members.items()):
            target = out_dir / name
            digest = hashlib.sha256()
            part = target.with_name(name + '.part')
            with archive.open(member) as source, open(part, 'wb') as handle:
                for block in iter(lambda: source.read(1 << 20), b''):
                    digest.update(block)
                    handle.write(block)
            hashes[name] = digest.hexdigest()
            if target.exists() and file_sha256(target) == hashes[name]:
                part.unlink()
            else:
                os.replace(part, target)
    return hashes


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'):  # console Windows mặc định cp1252
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description='Tải và kiểm dataset E-PhishGen (mega.nz) vào external/ephishgen/')
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--from-zip', type=Path, help='Zip đã tải sẵn: kiểm MAC + SHA-256 rồi chép vào, không tải')
    args = parser.parse_args(argv)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / ZIP_NAME
    _, key, nonce, meta_mac = parse_link(LINK)
    try:
        if dest.exists():
            verify_file(dest, key, nonce, meta_mac, ZIP_SIZE, ZIP_SHA256)
            print(f'{dest}: already present and verified (no request sent)', flush=True)
        elif args.from_zip:
            verify_file(args.from_zip, key, nonce, meta_mac, ZIP_SIZE, ZIP_SHA256)
            part = dest.with_name(dest.name + '.part')
            shutil.copyfile(args.from_zip, part)
            try:
                verify_file(part, key, nonce, meta_mac, ZIP_SIZE, ZIP_SHA256)
            except BaseException:
                part.unlink(missing_ok=True)
                raise
            os.replace(part, dest)
            print(f'{dest}: copied from {args.from_zip} and verified', flush=True)
        else:
            print(f'Downloading {ZIP_NAME} ({ZIP_SIZE:,} bytes) from mega.nz ...', flush=True)
            download(LINK, dest, ZIP_SIZE, ZIP_SHA256)
            print(f'{dest}: downloaded, meta-MAC and SHA-256 verified', flush=True)
    except VerificationError as exc:
        hint = f'; delete {dest} and run again' if dest.exists() else ''
        print(f'Refused: {exc}{hint}', file=sys.stderr)
        return 2
    except Exception as exc:  # lỗi mạng/API: .part đã bị xoá trong decrypt_to_file
        dest.with_name(dest.name + '.part').unlink(missing_ok=True)
        print(f'Download failed: {exc!r}', file=sys.stderr)
        return 1
    hashes = extract(dest, out_dir / 'datasets_ML')
    missing = sorted(set(EXPECTED_CSVS) - set(hashes))
    if missing:
        print(f'Archive lacks expected CSVs: {missing}', file=sys.stderr)
        return 2
    manifest = {'source_link': LINK, 'upstream': 'https://github.com/pajola/e-phishGen (Models/readme.md, '
                'commit 3ff53fb2ddeb09594b383406315d2ca47464c4e6)', 'zip': ZIP_NAME, 'zip_bytes': ZIP_SIZE,
                'zip_sha256': ZIP_SHA256, 'datasets_ML': hashes}
    tmp = out_dir / 'manifest.json.part'
    tmp.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    os.replace(tmp, out_dir / 'manifest.json')
    print(f'{len(hashes)} CSVs in {out_dir / "datasets_ML"}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
