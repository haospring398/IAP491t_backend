# Phishing Email Detection (IAP491)

Phát hiện email phishing từ **raw email** (`.eml`, mbox, CSV): trích 134 feature kỹ thuật cùng một vector
Doc2Vec 100 chiều, train **9 classifier** và chọn **1 model tốt nhất trên tập validation**.
Tập test chỉ được dùng để đánh giá sau cùng, không dùng để chọn model hay ngưỡng. Kèm theo là web demo
chạy model thật (`web/`).

Code pipeline theo repo [buidangduy05/IAP491t_backups](https://github.com/buidangduy05/IAP491t_backups):
bản **19-10** (commit `ae08251`), cập nhật tới **v6** (commit `a202d55`, đã train run `baseline_v6`;
commit mới nhất `3c88826` chỉ đổi manifest của run). Hai lịch sử git không chung gốc nên code được merge
3 chiều theo từng file. Phần riêng của project được giữ lại: loader TREC 2007 bản thô (`Dataset/trec07p`),
`--feature-set no_era_proxies`, `artifact_store.py`, `analyze_shap.py` và web demo. Nhánh BERT đã bỏ như upstream.

## Cấu trúc thư mục

```
PhishingEmailDetection/
├── load_data.py              # đọc Dataset/ (Nazario, CSV, SpamAssassin, Enron, EPVME, Phishing Pot, malspam, TREC 2007 thô)
├── preprocess.py             # làm sạch text + trích feature (BASELINE_FEATURE_NAMES, ATTACHMENT_RULES)
├── pipeline_cache.py         # cache SQLite cho bước tiền xử lý, chạy song song
├── dataset_audit.py          # sổ đối soát ingestion (ingestion.sqlite, load_summary.json)
├── train.py                  # training: --mode baseline|specialists, --output <run-dir>
├── evaluate.py               # đánh giá: --run <run-dir>
├── dataset_ablation.py       # ablation theo dataset: bỏ/chỉ giữ từng nhóm dataset, so trên cùng tập test
├── analyze_feature_importance.py, analyze_shap.py   # feature importance, SHAP của XGBoost
├── specialists.py, predict_specialists.py           # chế độ cũ: 4 nhánh chuyên trách, lọc 2 tầng
├── benchmark_pipeline.py     # đo tốc độ cache tiền xử lý
├── download_nazario.py       # tải corpus Nazario về Dataset/phishing/
├── download_malspam.py       # tải malspam (zip có mật khẩu) về Dataset/malspam/
├── download_ephishgen.py     # tải + kiểm dataset của bài E-PhishGen về external/ephishgen/ (git bỏ qua)
├── ephishgen_baseline.py     # bộ phát hiện TF-IDF × {LR, NB, RF, SVM, MLP} của E-PhishGen (viết lại)
├── replicate_ephishgen.py    # tái lập bảng 2 của E-PhishGen trên dataset của tác giả (8×8×5 model×5 seed)
├── ephishgen_iap.py          # chạy baseline E-PhishGen trên đúng split train/validation/test v6 của IAP
├── ephishgen_ablation.py     # 18 thí nghiệm ablation theo nguồn cho baseline E-PhishGen, so độ sụt với IAP
├── download_ephishllm.py     # tải + kiểm ephishLLM.json (E-PhishLLM) về external/ephishllm/ (git bỏ qua)
├── external_test.py         # chấm detector IAP và E-PhishGen đã đóng băng trên E-PhishLLM (dữ liệu ngoài)
├── download_distilbert.py    # tải + kiểm trọng số distilbert-base-uncased (commit ghim) về external/distilbert/
├── distilbert_baseline.py    # fine-tune DistilBERT trên split v6, so với MLP của IAP và E-PhishGen (pha 4a)
├── deployment_cost.py        # đo độ trễ, bộ nhớ, dung lượng artifact, thời gian train của IAP, E-PhishGen, DistilBERT
├── group_importance.py       # độ quan trọng hoán vị theo nhóm feature của IAP trên test v6, tương phản biến thể 3a/3b
├── augment_training.py       # train IAP trên email bỏ header/bỏ link (export mới) và so với run đóng băng
├── calibration.py            # reliability, Brier, ECE của 5 detector trên test v6 và 3a/3b; Platt/isotonic fit trên validation v6
├── download_bountakas_resources.py  # tải + kiểm bert-base-cased và dữ liệu NLTK (commit ghim) về external/
├── bountakas_baseline.py     # baseline Bountakas et al. (ARES 2021): TF-IDF/Word2Vec/BERT × LR/DT/RF/GBT/NB trên split v6
├── benchmarks/               # số liệu tham chiếu từ bài báo (bảng 2 của E-PhishGen)
├── artifact_store.py         # xác minh/publish run cũ trong dumped_models/classification/runs/
├── requirements.txt
├── tests/                    # test_pipeline.py, test_evaluate.py, test_shap.py, test_dataset_ablation.py, test_ephishgen.py, test_ephishgen_iap.py, test_ephishgen_ablation.py, test_ephishllm_external.py, test_distilbert_baseline.py, test_deployment_cost.py, test_group_importance.py, test_augment_training.py, test_calibration.py, test_bountakas_baseline.py
├── docs/                     # DATA_PIPELINE_REVIEW.md, IAP_Web_Application_Plan.md
├── Dataset/                  # dữ liệu gốc (git bỏ qua, trừ README của từng nguồn)
├── runs/                     # kết quả từng lần train/đánh giá, mỗi lần một thư mục runs/<YYYY-MM-DD_mô-tả>
├── dumped_models/classification/runs/<run-id>/   # run web cũ, không còn phục vụ — không xoá/di chuyển
├── model/                    # model chọn để deploy (copy tay)
├── web/                      # frontend Next.js, backend Python (code tiền xử lý đóng băng), contracts, docs
├── paper/                    # tài liệu tham khảo
└── _bmad/, _bmad-output/, .agents/   # công cụ và tài liệu lập kế hoạch BMad
```

## Cài đặt

Python 3.11. Nên dùng bản có `email.utils.getaddresses(..., strict=...)` (ví dụ 3.11.16; Debian 12 đã vá ngược
cho 3.11.2): upstream trích feature của v6 với bản đó, còn python.org 3.11.2 (`.venv` hiện tại) cho vài feature
header/body hơi khác (xem `web/backend/README.md`). Chữ ký tiền xử lý không ghi phiên bản Python nên không phát
hiện được khác biệt này.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

Không cần dữ liệu NLTK nữa: v6 gỡ `nltk`/`textblob` (CVE chưa có bản vá), chép danh sách stopword vào
`preprocess.NLTK_ENGLISH_STOPWORDS` và tắt lemmatization. `oletools` phân tích macro VBA trong tệp đính kèm;
`magika` nhận diện loại nội dung tệp; `tldextract` tách domain theo Public Suffix List (offline). Đọc QR code
(`inspect_email_qr_codes`, chưa dùng khi train) cần cài thêm `zxing-cpp` và `Pillow`; đọc QR trong PDF cần `PyMuPDF`.

## Dữ liệu

Dataset **không có trong repo**. Đặt dữ liệu vào `Dataset/` theo cấu trúc sau:

| Thư mục / file | Nội dung | Nhãn |
|---|---|---|
| `Dataset/enron/maildir/` | Enron, khoảng 517k email nội bộ | Hợp lệ |
| `Dataset/spamassassin/` | Các thư mục `*_easy_ham`, `*_hard_ham`, `*_spam` | Hợp lệ / spam theo tên thư mục |
| `Dataset/phishing/` | Nazario (`phishing-2015` … `phishing-2025`, `phishing0-3.mbox`, `private-phishing4.mbox`, `20051114.mbox`) | Phishing |
| `Dataset/phishing/*.csv` | CEAS-08, Enron, Ling, SpamAssassin, TREC-05/06/07 (Zenodo 8339691, kiểm tra MD5) | Hợp lệ / `spam_or_phishing` |
| `Dataset/trec07p/` | TREC 2007 bản thô (tuỳ chọn, xem dưới); khi có thì `TREC_07.csv` bị loại | Hợp lệ / `spam_or_phishing` |
| `Dataset/EPVME_extracted/` | 49k email tấn công giả lập (spoofing, XSS, MIME) | `malicious_synthetic` |
| `Dataset/phishing_pot/email/*.eml` | Phishing thật từ honeypot ([phishing_pot](https://github.com/rf-peixoto/phishing_pot), CC BY-NC 4.0) | Phishing |
| `Dataset/malspam/<năm>/*.zip` | Email malspam thật kèm file độc từ [malware-traffic-analysis.net](https://www.malware-traffic-analysis.net/), giữ nguyên zip có mật khẩu (tuỳ chọn) | `malspam` (lớp dương) |
| `Dataset/StealthPhisher2025.csv` | Corpus URL, không phải email | Không dùng để train email |
| `Dataset/df.csv` | Nhãn 0/1/2 không có tài liệu | Bị loại (vẫn được ghi lại) |

Tải Nazario: `python download_nazario.py` (tải lại và ghi đè file nào có dung lượng khác bản trên server;
`--only-recent N` chỉ tải N file cuối danh sách). Tải malspam (tuỳ chọn): `python download_malspam.py`
(`--years 2024 2025` để giới hạn năm; mặc định quét từ 2013, khoảng 1–2 giờ vì chờ 1 giây giữa hai request).
Script lưu zip có mật khẩu nguyên dạng vào `Dataset/malspam/<năm>/`, nhưng chỉ khi danh mục zip có file `.eml`;
zip chỉ chứa malware/attachment/pcap và zip email phishing bị bỏ ngay trong RAM. Kết quả ghi ở
`Dataset/malspam/manifest.csv` (SHA-256 từng zip) và `skipped.csv`; chạy lại không tải trùng. Upstream nhắc tới
`download_malspam.py` nhưng chưa công bố; bản ở đây được thêm và sửa local (2026-11-08), nên tập malspam không trùng
đúng tập upstream đã dùng. Thiếu `Dataset/malspam/` thì loader bỏ qua, không lỗi.

Quy tắc nhãn:
- Nhãn lấy theo nguồn dữ liệu, **không bao giờ suy từ nội dung**.
- Chỉ những file Nazario có tên đã đăng ký mới được gán nhãn phishing.
- File hoặc dòng không rõ nhãn được giữ lại với nhãn `unknown` để xem xét, không đưa vào train.

### TREC 2007 bản thô (`Dataset/trec07p/`, tuỳ chọn)

`TREC_07.csv` trong `Dataset/phishing/` là bản đã bỏ header và HTML (chỉ khoảng 0,04% dòng còn thẻ HTML),
nên mọi email hợp lệ từ CSV đều là văn bản thuần. Bản thô của cùng corpus còn đủ header và HTML: 25.220 ham
(17,1% là HTML) và 50.199 spam, đo ngày 2026-10-27. Bản này bổ sung email hợp lệ dạng HTML thật.

- Tải `trec07p.tgz` (ví dụ từ Kaggle `bayes2003/emails-for-spam-or-ham-classification-trec-2007`, nguồn gốc
  <https://plg.uwaterloo.ca/~gvcormac/treccorpus07/>), rồi giải nén để có `Dataset/trec07p/data/inmail.*` và
  `Dataset/trec07p/full/index`. Corpus chỉ dùng cho nghiên cứu.
- Spam trong corpus có email thật mang mã độc. Thêm `Dataset/` vào exclusion của antivirus (Defender,
  Kaspersky…) **trước khi** giải nén, vì antivirus có thể xoá file khi đọc. File có trong `full/index` nhưng
  thiếu trên đĩa được ghi vào `trec07p_missing_from_extract`.
- Khi có thư mục này, `TREC_07.csv` bị loại (ghi `excluded` trong sổ ingestion) để một email không xuất hiện
  hai lần dưới hai dạng mà dedup không nhận ra. Ham là lớp 0. Spam mang nhãn `spam_or_phishing` giống CSV, nên
  bị loại ở chế độ `phishing` và không vào tầng 2. `train.py` luôn nạp trec07p trước `Dataset/phishing/`.

## Chạy

```powershell
# (Tùy chọn) Đọc và đối soát toàn bộ dataset, không train.
.venv/Scripts/python.exe train.py --audit-only --output runs/2026-11-07_audit

# Train 9 model và chọn 1 model trên validation.
.venv/Scripts/python.exe train.py --workers 4 --output runs/2026-11-07_<mô-tả>

# Tính metrics trên test, vẽ ROC/confusion matrix, phân tích lỗi theo nguồn.
.venv/Scripts/python.exe evaluate.py --run runs/2026-11-07_<mô-tả>

# (Tùy chọn) Feature importance của các model dạng cây; SHAP của XGBoost.
.venv/Scripts/python.exe analyze_feature_importance.py --model-dir runs/2026-11-07_<mô-tả>/dumped_models/classification
.venv/Scripts/python.exe analyze_shap.py --run runs/2026-11-07_<mô-tả>
```

| Tùy chọn | Ý nghĩa |
|---|---|
| `--target-mode phishing` (mặc định) | Phishing + EPVME + malspam / hợp lệ. Spam và `spam_or_phishing` bị loại |
| `--target-mode broad` | Mọi thư độc hại (kể cả spam) / hợp lệ: tầng 1 của lọc hai tầng |
| `--target-mode phishing_vs_spam` | Phishing / spam, chỉ dùng nguồn ghi rõ loại: tầng 2 |
| `--feature-set no_era_proxies` | Bỏ `num_https_urls`, `num_http_urls`, `has_hidden_elements` (nghi phản ánh thời đại của email hợp lệ, đều trước 2008), còn 131 feature. Chỉ chọn cột lúc train |
| `--features-only` / `--from-features <thư mục>` | Tách 2 bước: trích feature (nơi đọc email độc hại) rồi train từ bản xuất, không đọc lại email thô |
| `--workers N` | Số process tiền xử lý (mặc định tối đa 4) |
| `--cache-dir` | Thư mục cache tiền xử lý (mặc định `.pipeline_cache/`) |

Mỗi lần chạy cần một thư mục `--output` mới. Run cũ không bao giờ bị ghi đè. `--mode` mặc định nay là
`baseline` (trước merge v6 là `specialists`). Run train bằng code trước v6 (53 feature) không tái lập hay train
tiếp được bằng code hiện tại, nhưng `evaluate.py` vẫn đánh giá lại được (bỏ qua mục BERT).

> ⚠️ **RAM và thời gian.** Toàn bộ dataset có khoảng 800k email. Máy 16 GB nên đóng bớt ứng dụng khác
> trước khi chạy. SVM (`SVC(probability=True)`) và KNN chậm khi tập train có vài trăm nghìn dòng.

### Tách bước trích feature và train

Malspam, EPVME và Phishing Pot chứa malware thật. Mọi phân tích đều **tĩnh** (email và attachment chỉ được đọc,
không bao giờ được chạy), nhưng chỉ bước trích feature chạm vào nội dung độc hại. Upstream chạy bước đó trong
một container Docker cách ly (không mạng, root chỉ đọc, non-root, RAM 7 GB) bằng `sandbox/sandbox.ps1`; thư mục
`sandbox/` **chưa được công bố** nên không có trong project này. Hai bước vẫn chạy được không cần Docker:

```powershell
.venv/Scripts/python.exe train.py --features-only --workers 4 --output runs/2026-11-07_features
.venv/Scripts/python.exe train.py --from-features runs/2026-11-07_features --output runs/2026-11-07_<mô-tả>
```

Bản xuất ở dạng **không chạy được code**: vector `.npy` (đọc với `allow_pickle=False`), text sạch `.jsonl.gz`,
metadata CSV, cùng SHA-256 của từng file trong `features_manifest.json`. Bước train kiểm tra hash và không bao giờ
đọc email thô. Bản xuất luôn đủ 134 feature; `--feature-set` áp dụng ở bước train.

## Cách hoạt động

```
raw email ─► load_data.py ─► khử trùng + gom nhóm gần trùng ─► chia train/validation/test 60/20/20 theo nhóm
                                     │
                                     ▼
          preprocess.py: text hiển thị đã khử obfuscation ─► Doc2Vec (100 chiều)
                         134 feature kỹ thuật ─► StandardScaler (fit trên train)
                                     │
                                     ▼
          train.py: 9 classifier ─► chọn ngưỡng trên validation ─► chọn 1 model ─► evaluate.py (test)
```

**Chống rò rỉ dữ liệu**
- Email trùng nội dung (SHA-256) chỉ giữ một bản. Cùng nội dung nhưng nhãn mâu thuẫn thì loại cả hai, ghi vào `label_conflicts.csv`.
- Email gần trùng (SimHash, Hamming ≤ 3) luôn nằm chung một tập, không bị chia giữa train và test.
- Vocabulary Doc2Vec và StandardScaler chỉ fit trên tập train.

**Tiền xử lý text**
- Bỏ phần HTML bị ẩn (`display:none`, chữ cùng màu nền, `font-size:0`…).
- Ghép chữ bị tách bằng tag (`Pa<span>ss</span>word`).
- Đổi homoglyph Cyrillic/Greek, chữ "font lạ" (math bold, fullwidth, small caps) về Latin.
- Xóa ký tự vô hình.
- Bỏ các chuỗi chỉ lộ nguồn dữ liệu: subject mẫu của EPVME, địa chỉ `phishing@pot`.

### 134 feature (`preprocess.BASELINE_FEATURE_NAMES`)

| Nhóm | Số | Ví dụ |
|---|---:|---|
| Nội dung | 7 | Độ dài, tỷ lệ chữ hoa, dấu `!`, ký hiệu tiền |
| URL | 11 | Số URL, IP, rút gọn link, TLD đáng ngờ, anchor/href lệch |
| Header | 6 | Freemail, Reply-To khác người gửi, thương hiệu trong display name |
| HTML | 4 | Form, script, phần tử ẩn, email chỉ có ảnh. `is_html` và `html_to_text_ratio` **không** vào model: `is_html` chỉ là điều kiện để chạy các kiểm tra HTML (email không có phần HTML nhận 0); `html_to_text_ratio` > 0 đúng khi có HTML nên cũng chỉ lộ "có HTML hay không" |
| Attachment | 19 | File thực thi ngụy trang, macro, double extension, archive mã hóa, PDF active content, nội dung active (HTML/script/binary) mang tên tài liệu/ảnh theo Magika |
| Social engineering | 5 | Từ khóa khẩn cấp, thông tin nhạy cảm, thương hiệu, lời chào chung chung, trúng thưởng |
| Header security / giả mạo | 21 | Nhiều `From`, From injection, envelope sai cú pháp, Return-Path lệch, domain giả dạng/ghép thương hiệu, domain người gửi giả dạng domain người nhận |
| Link | 14 | URL chứa email người nhận, open redirect, hosting miễn phí, anchor nêu thương hiệu sai domain, link giả dạng domain người gửi, tỷ lệ link ra ngoài domain người gửi, hình dạng host lạ nhất (độ dài, chữ số, gạch nối, entropy, subdomain, punycode) |
| Payload attachment | 11 | olevba (AutoExec, VBA stomping, XLM), HTML smuggling, ISO, LNK, OneNote, PDF `/URI`, `.mobileconfig` |
| HTML/script | 13 | `eval`, `atob`, `document.write`, iframe ẩn, ô nhập mật khẩu, chuỗi mã hóa dài |
| HTML payload | 23 | **URL trong thuộc tính HTML**: scheme nguy hiểm (`javascript:`, `data:text/html`…), URL bị obfuscate (entity/tab trong scheme, `user@host`, IP hex/thập phân, `%` trong host, `\`), form gửi ra ngoài, `<meta refresh>`, `<base href>`. **Phần tử ẩn chứa payload**: link ẩn tới domain không có trong phần hiển thị, chuỗi mã hóa (base64/hex/`%xx`/`\x`), script/markup, chuỗi entropy cao. **JavaScript bị obfuscate**: escape `\x`/`\u`, mảng char-code, cắt nối chuỗi, chữ ký packer/JSFuck/aaencode/jjencode/obfuscator.io, chuỗi mã hóa entropy cao, giải mã rồi thực thi; redirect, ghi DOM. **HTML injection**: payload markup/script trong query của link, markup active trong giá trị thuộc tính, markup bị mã hóa (`&lt;script`, `%3Cscript`), thẻ nguy hiểm (`object`, `embed`, `iframe srcdoc`, `svg onload`), CSS `expression()` |

Mọi phân tích attachment đều **tĩnh**: không thực thi, không giải nén ra đĩa, không mở URL.

**Loại nội dung file (Magika).** Ngoài magic byte, mỗi attachment (kể cả file trong ZIP) được Google Magika
(`magika==1.0.3`, model deep learning chạy offline trên CPU) gán nhãn nội dung (`content_type` trong
`inspect_email_attachments`). Magika mạnh ở định dạng text mà magic byte không phân biệt được: HTML, JavaScript,
VBScript, PowerShell, batch, script UTF-16. Tên/MIME là tài liệu hoặc ảnh (`.pdf`, `.docx`, `.jpg`, `image/*`…)
nhưng nội dung active → `attachment_disguised_active_count`. Magika chỉ cho biết **loại** file, không phán file độc.

**URL bị gateway bọc.** Link do gateway phía người nhận viết lại (Outlook Safe Links, Proofpoint URL Defense v1–v3,
Barracuda LinkProtect, Trend Micro Click-Time) được gỡ về URL gốc (`unwrap_gateway_url`) trước mọi feature URL/link.
Redirect phía người gửi (`google.com/url`, `l.facebook.com`) giữ nguyên, vì đó là dấu hiệu open redirect.

**File gửi qua link cloud** (Drive, OneDrive/SharePoint, Dropbox, iCloud Mail Drop, Proton Drive, WeTransfer, Box,
MEGA, Zoho WorkDrive, Adobe) và email thông báo chia sẻ của nhà cung cấp: `inspect_cloud_file_links`,
`cloud_file_link_count`, `cloud_share_notification` trong `_content_indicators`. Chỉ là **bằng chứng**, không vào
model: dữ liệu legit (Enron, SpamAssassin ham) gần như không có link loại này, nên model sẽ học "email hiện đại = phishing".

### Luật chắc chắn (`preprocess.ATTACHMENT_RULES`)

Gần như không email nào trong tập train mang macro tự chạy, LNK hay HTML smuggling, nên model học được trọng
số gần 0 cho các feature này. Vì vậy 15 dấu hiệu dưới đây **tự gắn cờ email**, chạy song song với model:
file thực thi ngụy trang, exe nhúng trong file khác, double extension, tên file chứa ký tự đảo chiều (RLO),
macro AutoExec, VBA stomping, macro XLM, LNK chứa lệnh, HTML smuggling, ISO/IMG, OneNote nhúng file,
archive có mật khẩu kèm mật khẩu trong body, Apple `.mobileconfig`, nội dung active mang tên tài liệu/ảnh (Magika),
và **JavaScript bị obfuscate trong HTML body** (`obfuscated_script`).

- Mỗi luật đã được đo: **0 lần kích hoạt** trên email hợp lệ có attachment (119 email SpamAssassin ham;
  Enron maildir và các CSV không có attachment).
- Luật Magika (`disguised_active_content`, đo 2026-10-31): 0/556 email SpamAssassin ham có phần đính kèm
  (tính cả phần inline); bắt 10 spam, 6 Phishing Pot (HTML đặt tên `.pdf`), 35 malspam (JS/PE đặt tên `.png`/`.jpg`).
- Luật `obfuscated_script` (`html_js_obfuscated`, đo 2026-11-02): kích hoạt khi có chữ ký obfuscator (packer,
  JSFuck, aaencode, jjencode, obfuscator.io) hoặc ≥ 2 trong 6 dấu hiệu (escape, mảng char-code, cắt nối chuỗi,
  chuỗi mã hóa, giải mã rồi thực thi). 0/1.008 email HTML hợp lệ (SpamAssassin ham + CSV Zenodo), dù 129 email
  trong số đó có JavaScript thật. JSON-LD (`application/ld+json`) không bị tính là script.
- Không dùng làm luật: "có file thực thi" (5/119 email hợp lệ), script/form và PDF active content (phổ biến ở
  file hợp lệ, và model có hơn 200 ví dụ phishing để tự học).
- `evaluate.py` báo thêm dòng `<model> + attachment rules` (model **hoặc** luật, cùng ngưỡng) và file
  `attachment_rule_hits.csv`. Web demo gọi `preprocess.assess_attachment_rules(raw)`.

Domain được tách theo **Public Suffix List** (bản đóng gói trong `tldextract==5.4.0`, không cần mạng):
`a.b.example.co.uk` → `example.co.uk`, `user.github.io` là một site riêng. Phát hiện giả dạng có hai lớp:
so với `BRAND_DOMAINS` (khoảng 28 thương hiệu), và so link/người gửi/người nhận **với nhau**
(`domains_look_alike`: homoglyph, `rn`→`m`, sửa 1–2 ký tự, đổi đuôi tên dài, ghép bằng gạch nối).
Lớp thứ hai dùng được cho mọi domain, không cần danh sách.

Những dấu hiệu được trích nhưng **cố ý không đưa vào model**, vì trong các corpus này chúng phản ánh nguồn
chứ không phải phishing: Authentication-Results/SPF/DKIM, số hop `Received`, Message-ID, X-Mailer, số đếm
obfuscation, dấu hiệu BEC, độ phổ biến domain theo Tranco (`enron.com` không có trong danh sách 2026), host trên
suffix private của PSL (chỉ phổ biến ở phishing sau 2015).

### 9 classifier và cách chọn

- **9 classifier:** XGBoost, Random Forest, MLP, Logistic Regression, SVM, KNN, Decision Tree, AdaBoost, Gradient Boosting.
  Naive Bayes đã bị loại (2026-11-02): GaussianNB bão hòa xác suất về 0/1 trên vector Doc2Vec + feature đã chuẩn hóa (baseline_v5: ngưỡng 1e-45, recall 0,65).
- **Tune:** XGBoost, Random Forest và MLP có nhiều bộ tham số ứng viên, được so trên validation.
- **Ngưỡng mỗi model:** trên validation, lấy recall cao nhất với điều kiện precision ≥ 0,9 (`MIN_VALIDATION_PRECISION`).
- **Model được chọn:** model tốt nhất theo quy tắc trên, ghi vào `run_manifest.json` (`selected_model`).

## Kết quả của một run

| File | Nội dung |
|---|---|
| `dumped_models/classification/*.pkl` | 9 model, `model_dbow.pkl` (Doc2Vec), `feature_scaler.pkl` |
| `dumped_models/classification/run_manifest.json` | Model được chọn, ngưỡng, tên feature, chữ ký tiền xử lý, hash các file |
| `validation_results.csv`, `ablation_validation.csv` | Kết quả mọi ứng viên trên validation; so sánh Doc2Vec / feature / kết hợp |
| `evaluation_results.csv`, `evaluation_by_source.csv`, `error_analysis.csv` | Metrics trên test (sau khi chạy `evaluate.py`), kể cả dòng `+ attachment rules` |
| `attachment_rule_hits.csv` | Số email trong test mà mỗi luật attachment bắt được, và bao nhiêu trong số đó thật sự là phishing |
| `ROCs.png`, `confusion-matrix.png` | Biểu đồ trên test |
| `model-metrics.png` | Biểu đồ cột Precision, Recall, F1, ROC-AUC, AP, FP của từng model trên test |
| `load_summary.json`, `ingestion.sqlite` | Đối soát từng file/bản ghi đã đọc |
| `source_labels.csv`, `label_conflicts.csv`, `label_scope_excluded.csv`, `training_dispositions.csv` | Nhãn theo nguồn, mâu thuẫn, bị loại, và lý do cho từng email |

## Ablation theo dataset (`dataset_ablation.py`)

Đo đóng góp của từng dataset theo yêu cầu "tách từng dataset ra để đo lường, so sánh". Script đọc một bản xuất
`train.py --features-only` (ví dụ `runs/2026-11-08_features_v6`, đã kiểm hash). Mỗi thí nghiệm bỏ hoặc chỉ giữ một
nhóm dataset trong **train và validation**, train lại Doc2Vec cùng 9 classifier đúng như `train.py` (ngưỡng chọn trên
validation, precision ≥ 0,9), rồi chấm trên **cùng một tập test đầy đủ**: mọi thí nghiệm dùng chung dòng test và thứ tự.
Mọi thí nghiệm chạy với `PYTHONHASHSEED=0` (script tự khởi động lại nếu cần), vì vector Doc2Vec phụ thuộc hash seed.

**Nhóm dataset.**
- Nhóm dương:
  - `nazario`: mọi `phishing-20xx`, `phishing*.mbox`, `private-phishing4.mbox`, `20051114.mbox`;
  - `phishing_pot`;
  - `epvme`;
  - `malspam`.
- Nhóm hợp lệ:
  - `enron`: `enron` và `Enron.csv`;
  - `spamassassin`: bản thô và `SpamAssasin.csv`;
  - `trec`: `trec07p`, `TREC_05.csv`, `TREC_06.csv`. Bảng nhóm còn ánh xạ `TREC_07.csv` → `trec` cho bản xuất làm
    khi không có `Dataset/trec07p`; trong `runs/2026-11-08_features_v6` nó có 0 dòng, vì `load_data.py` loại CSV này
    khi có bản thô (cùng corpus TREC 2007);
  - `ceas`;
  - `ling`.

Source lạ làm script dừng thay vì bị gom nhầm.

**18 thí nghiệm, theo thứ tự ưu tiên** (mỗi thí nghiệm khoảng 4 giờ trên máy 16 GB, tổng khoảng 72 giờ):
1. `reference`, `reference_seed43`, `reference_seed44`: đủ dữ liệu. Seed đổi seed của Doc2Vec và classifier, không đổi
   cách chia tập; ba lần chạy này cho mức nhiễu.
2. `without_<nhóm>` × 9: bỏ một nhóm.
3. `without_enron_trec`: bỏ cùng lúc Enron và TREC. Hai nhóm này chồng lấn rất nhiều (xem phần cụm gần trùng), nên bỏ
   riêng từng nhóm thì nhóm kia bù vào. Train chỉ còn 15.511 email hợp lệ so với 42.889 email dương: tỷ lệ lớp đảo
   ngược, nên đọc thí nghiệm này qua `Pair-ROC-AUC`/`Pair-AP` và số đếm theo nhóm, không qua recall/FPR ở ngưỡng.
4. `only_<nhóm dương>` × 4: một nhóm dương cùng toàn bộ email hợp lệ, tức là mỗi dataset một mình làm được gì.
5. `random_like_nazario`: đối chứng ngẫu nhiên phân tầng, riêng cho train và validation (seed cố định).
   - Mục tiêu tổng bằng số dòng mà `without_nazario` bỏ.
   - Mỗi nhóm dương bỏ theo tỷ lệ của nó trên toàn bộ mẫu dương của tập, kể cả cụm bị loại khỏi lần bốc (train:
     khoảng 61% EPVME, 17% Phishing Pot, 14% Nazario, 8% malspam).
   - Chỉ bốc trọn các cụm `_group` thuần dương, thuộc một nhóm và không lớn hơn 5% mục tiêu. Vì vậy cụm template XSS
     6.011 dòng không bao giờ bị bốc; cụm lẫn nhãn và cụm vắt nhiều nhóm cũng không.
   - Dung sai: tổng ±1%, từng nhóm ±2% phần của nhóm đó. `experiment.json` (`random_control`) ghi số dòng và số cụm
     bỏ theo nhóm, các cụm bị loại kèm kích thước, và số cụm mà `without_nazario` bỏ. Trên
     `runs/2026-11-08_features_v6`, train bỏ 6.097/6.096 dòng trong 4.858 cụm, so với 4.343 cụm của `without_nazario`.
   - `undrawable_rows` đếm dòng dương của từng nhóm nằm trong cụm không được bốc (lẫn nhãn, vắt nhóm hoặc quá lớn).
     Train có 1.854 dòng Nazario như vậy, hầu hết chung cụm với EPVME, và 7.334 dòng EPVME (gồm cụm template 6.011
     dòng). `without_nazario` bỏ cả những dòng Nazario này, còn đối chứng thì không bao giờ bỏ được. Vì vậy đối chứng
     bỏ phần Nazario "riêng" nhiều hơn tỷ lệ và phần Nazario chung với EPVME ít hơn.
   - Đối chứng này tách "ít mẫu dương hơn" khỏi "chính các mẫu Nazario". Nó chỉ có một lần bốc.

```powershell
$F = "runs/2026-11-08_features_v6"; $O = "runs/2026-11-09_dataset_ablation"
.venv/Scripts/python.exe dataset_ablation.py --features $F --output $O --list       # 18 thí nghiệm, số dòng, trạng thái
.venv/Scripts/python.exe dataset_ablation.py --features $F --output $O --overlap    # bước 0, vài chục giây
.venv/Scripts/python.exe dataset_ablation.py --features $F --output $O              # chạy hết, bỏ qua thí nghiệm đã xong
.venv/Scripts/python.exe dataset_ablation.py --features $F --output $O --experiments reference without_malspam
.venv/Scripts/python.exe dataset_ablation.py --features $F --output $O --summarize  # chỉ tổng hợp
.venv/Scripts/python.exe dataset_ablation.py --features $F --output $O --unlock without_enron  # lock của lần bị ngắt
```

**Chạy song song, tiếp tục khi bị ngắt.**
- **Song song.** Có thể mở nhiều cửa sổ, mỗi cửa sổ chạy `--experiments` khác nhau; mỗi tiến trình cần thêm vài GB RAM.
  File `lock` trong thư mục thí nghiệm ngăn hai tiến trình chạy cùng một thí nghiệm.
- **Tổng hợp.** Mỗi tiến trình tự tổng hợp khi xong, nên các file `summary_*` có thể bị cửa sổ khác ghi đè. Khi mọi
  cửa sổ đã xong, chạy `--summarize` một lần nữa để lấy bản cuối.
- **Tiếp tục khi bị ngắt.** Thí nghiệm đã `complete` với cùng bản xuất và định nghĩa (gồm cả số epoch và
  `PYTHONHASHSEED`) thì được bỏ qua. Nếu khác, script dừng cả hàng đợi (`DefinitionMismatch`) và yêu cầu dùng
  `--output` mới. Thí nghiệm bị ngắt
  hoặc lỗi sẽ chạy lại từ đầu ở lần sau; nếu lock còn sót thì xoá bằng `--unlock`, nhưng chỉ khi chắc chắn không còn
  tiến trình nào chạy thí nghiệm đó.
- **Khi một thí nghiệm lỗi.** Thí nghiệm đó được ghi `status: failed` kèm traceback, các thí nghiệm sau vẫn chạy, danh
  sách thí nghiệm lỗi được in trước phần tổng hợp, và lệnh trả mã 1 ở cuối.
- **Không sửa code giữa đợt.** Mỗi tiến trình ghi hash code lúc khởi động. Nếu file code trên đĩa khác mốc đó khi một
  thí nghiệm bắt đầu, thí nghiệm bị từ chối; `code_changed_during_run` ghi các file bị sửa trong lúc thí nghiệm chạy.
  Commit trước khi chạy để `git_code_dirty` là `false`.
- **Thư mục output.** Script chỉ ghi vào thư mục mới hoặc thư mục có `ablation.json` của cùng bản xuất. Thư mục không
  rỗng khác, ví dụ một run có sẵn trong `runs/`, sẽ bị từ chối; thư mục con nằm trong bản xuất, trong một run (có
  `manifest.json`/`features_manifest.json`) hoặc trong một thư mục ablation khác cũng vậy.

**Kết quả.**

| File | Nội dung |
|---|---|
| `<thí nghiệm>/experiment.json` | Định nghĩa, hash bản xuất, số dòng giữ/bỏ theo tập và nhóm, ngưỡng và `threshold_constraint_met` từng model, model được chọn, hash dòng test và điểm, môi trường lúc bắt đầu (phiên bản, hash code, commit, `git_code_dirty`), `code_changed_during_run`, thời gian |
| `<thí nghiệm>/test_overall.csv`, `test_by_group.csv`, `test_by_source.csv`, `validation_results.csv` | Chỉ số trên test của 9 model: tổng thể, theo nhóm, theo Source; các ứng viên trên validation |
| `<thí nghiệm>/test_scores.npz` | Điểm của 9 model trên test (không lưu model, để tiết kiệm khoảng 1 GB mỗi thí nghiệm) |
| `overlap_by_group.csv` | Cụm gần trùng vắt qua hai nhóm, theo cặp và theo tập: số cụm, cụm cùng nhãn, cụm lẫn nhãn (hai nhóm của cặp khác lớp), `clusters_with_both_labels` (cụm có cả hai lớp, kể cả do nhóm thứ ba), số dòng |
| `summary_overall.csv` | Tổng thể theo hai phạm vi, `all` và `without_epvme`, kèm `delta_*` so với `reference` cùng họ classifier (dòng của chính `reference` để trống) |
| `summary_by_group.csv` | Theo nhóm: TP/FP/FN/TN, `Rate` (recall với nhóm dương, FPR với nhóm hợp lệ), `Pair-ROC-AUC`/`Pair-AP`, `held_out`, `delta_*` |
| `summary_fixed_classifier.csv` | Cùng họ classifier mà `reference` chọn |
| `summary_cross_source.csv`, `heatmap_cross_source.png` | Ma trận recall: hàng là `reference` và `only_*`, cột là nhóm dương |
| `seed_spread.csv` | Min, max, độ lệch chuẩn qua 3 seed của `reference`, tổng thể và theo nhóm |
| `summary_nazario_by_cluster.csv` | Recall trên Nazario test, tách dòng nằm trong cụm có EPVME và dòng trong cụm thuần Nazario (kèm support). Với `without_nazario` và `only_epvme`, khoảng cách giữa hai số cho thấy bao nhiêu recall đến từ việc EPVME chứa body Nazario |
| `summary_epvme_by_attack.csv` | Recall trên EPVME test theo họ tấn công heuristic, kèm support (XSS chỉ có 102 dòng test) |
| `heatmap_{fixed,selected}_{recall,fpr}.png` | Độ chênh recall (nhóm dương) và FPR (nhóm hợp lệ) so với `reference`. `fixed` dùng họ classifier mà `reference` chọn. `selected` so model mỗi thí nghiệm chọn trên validation với model `reference` chọn (cột `delta_vs_reference_selected_Rate`) |

**Cách đọc kết quả.**
- **Cách gọi đúng.** Gọi kết quả là "đóng góp biên khi bỏ nhóm khỏi train/validation, trên tập test cố định", không phải "hiệu quả" tuyệt đối
  của dataset. Leave-one-out đánh giá thấp các dataset giống nhau (bỏ cái này thì cái kia bù), vì vậy cần đọc cùng
  `only_*` và ma trận chéo nguồn.
- **Lớp dương** là email độc hại: phishing, malspam và EPVME tổng hợp. Ở phishing mode, spam của CEAS, Ling,
  SpamAssassin, TREC và `Enron.csv` bị loại (`outside_label_scope`), nên các nhóm đó chỉ đóng góp email hợp lệ.
- **Mức nhiễu.** Đọc `seed_spread.csv` trước khi diễn giải độ chênh. Ba seed chỉ cho ước lượng thô, và tập test không
  đổi giữa các seed. Kích thước nhóm chênh nhau tới khoảng 100 lần: bỏ `enron` (143 nghìn dòng train) chủ yếu đo việc
  mất dữ liệu. Độ chênh nhỏ của một nhóm nhỏ không chứng minh nhóm đó vô dụng.
- **Ngưỡng.** Bỏ một nhóm làm đổi tỷ lệ lớp, nên ngưỡng chọn trên validation bị dời theo. Ví dụ bỏ `enron` đổi tỷ lệ
  hợp lệ:dương của train từ 4,7:1 thành 1,35:1, và của validation từ 5,1:1 thành 1,46:1. `Pair-ROC-AUC`/`Pair-AP` không phụ thuộc ngưỡng giúp tách hiệu ứng nội dung khỏi hiệu ứng ngưỡng. Mỗi
  nhóm chỉ có một lớp, nên được chấm cùng toàn bộ lớp còn lại của tập test: nhóm dương so với mọi email hợp lệ, nhóm
  hợp lệ so với mọi email dương.
- **Precision phụ thuộc tỷ lệ lớp của test.** Precision trên test là precision *tại tỷ lệ lớp của test*, không phải
  precision trong hộp thư thật. Test đầy đủ có 16,6% email dương; bỏ EPVME còn 8,6% (6.152/71.502), nên precision của
  MLP ở `reference` tụt từ 0,90 xuống 0,81 dù số FP không đổi. Phép tính (không phải kết quả đo) với recall 0,998 và
  FPR 2,24% của MLP:

  | Tỷ lệ email dương | Precision ước tính |
  |---|---|
  | 8,6% (test không tính EPVME) | ≈ 0,81 |
  | 1% | ≈ 0,31 |
  | 0,1% | ≈ 0,04 |

  Vì vậy FPR 2,24% là cao cho một bộ lọc thật, dù ROC-AUC đạt 0,9994. Khi báo cáo, dùng FPR và ROC-AUC/AP làm chỉ số
  chính. Một điểm vận hành khác (ví dụ ngưỡng chọn trên validation sao cho FPR ≤ 0,1%) tính lại được từ
  `test_scores.npz` và điểm validation mà không cần train; đó là phân tích riêng sau ablation, chưa có trong script.
- **FPR theo nhóm cần kèm support.** Ở `reference` (MLP), FPR của SpamAssassin là 6,5% (82/1.252) và của CEAS là 4,8%
  (161/3.359), so với Enron 1,7%. Tách SpamAssassin theo thư mục (chỉ 395 email thô còn giữ tên thư mục; 857 dòng từ
  `SpamAssasin.csv` thì không): `hard_ham` 15,1% (11/73), `easy_ham` 5,1% (16/313), `SpamAssasin.csv` 6,4% (55/857).
  `hard_ham` là thư hợp lệ được chọn vì giống spam, nên FPR cao ở đó phù hợp với giả thuyết này, nhưng 73 email là
  quá ít để kết luận. Với nhóm nhỏ (Ling 468, SpamAssassin 1.252 email test), độ chênh vài điểm phần trăm chỉ là vài
  chục email.
- **`threshold_constraint_met = False`** nghĩa là không có ngưỡng nào đạt precision 0,9 trên validation, nên model dùng
  ngưỡng dự phòng có F2 tốt nhất (`select_threshold`). Recall thấp của các thí nghiệm đó có thể do ngưỡng chứ không phải
  do dữ liệu. Điều này dễ xảy ra nhất với `only_malspam`: tỷ lệ dương:hợp lệ khoảng 1:59 trên train và 1:56 trên
  validation.
- **Họ classifier cố định.** "Cùng họ classifier" là cùng loại model mà `reference` chọn, tune lại grid trên validation
  của từng thí nghiệm, chứ không phải cùng một model.
- **Khử trùng lặp y hệt** (đọc từ `preprocess.py`, trước khi chia tập):
  - Các bản trùng y hệt mang nhãn khác nhau bị loại hết (`conflicting_labels`).
  - Bản trùng cùng nhãn được giữ một bản theo thứ hạng nhãn: hợp lệ/phishing/malspam, rồi `malicious_synthetic`,
    rồi spam. Cùng hạng thì giữ nguồn nạp trước, theo thứ tự `trec07p` → `phishing/` (Nazario và các CSV) →
    SpamAssassin thô → Enron thô → EPVME → Phishing Pot → malspam.
  - Vì vậy bỏ một nhóm không bỏ được các bản trùng y hệt của nó đã được tính cho nguồn khác.
- **Cụm gần trùng** (`group_email_variants`):
  - Cụm được gom không xét nhãn: cùng hash body đã chuẩn hóa, hoặc SimHash lệch không quá 3 bit.
  - Cụm lẫn nhãn được giữ nguyên, mỗi dòng giữ nhãn riêng, và cả cụm nằm trong cùng một tập.
  - Không có bước xử lý xung đột cho cụm gần trùng. Vì vậy mẫu EPVME có thể chung cụm, và chung tập, với email hợp lệ
    mà nó được dựng từ đó. `overlap_by_group.csv` đếm các trường hợp này. Các cặp `epvme × nazario/enron/spamassassin/trec`
    đứng đầu báo cáo. Một cụm vắt qua 3 nhóm được tính lẫn nhãn theo từng cặp.
  - Kết quả trên `runs/2026-11-08_features_v6`, tổng 3 tập:

    | Cặp nhóm | Số cụm | Loại cụm | Số dòng |
    |---|---|---|---|
    | `epvme × nazario` | 1.325 | cùng nhãn | 1.993 EPVME, 3.198 Nazario |
    | `epvme × enron` | 12 | lẫn nhãn | |
    | `epvme × spamassassin` | 16 | lẫn nhãn | |
    | `epvme × trec` | 79 | lẫn nhãn | |
    | **`enron × trec`** | **5.795** | cùng nhãn | 11.242 Enron, 8.777 TREC |

  - Chồng lấn lớn nhất là `enron × trec`, vì TREC 2005 được dựng từ thư Enron. Vì vậy `without_enron` vẫn train trên
    nội dung Enron qua TREC, và ngược lại; hai thí nghiệm này đo đóng góp phần riêng của từng nhóm.
  - `without_enron_trec` đo phần đóng góp chung của khối email hợp lệ dạng Enron.
  - 107 cụm lẫn nhãn, tổng 497 dòng trên cả 3 tập: `epvme × enron` 53, `× spamassassin` 98, `× trec` 346. So với
    khoảng 400 nghìn dòng thì đây là nhiễu nhãn nhỏ.
- **EPVME.** Nguồn: Exploiting Protocol Vulnerability Malicious Email, Zhang et al., *Cybersecurity* 8:14 (2025),
  DOI 10.1186/s42400-024-00309-6, github.com/sunknighteric/EPVME-Dataset, GPL-3.0. EPVME chiếm khoảng 61% mẫu dương
  của train, 57% của validation và 53% của test.
  - Đây là email tổng hợp: From/To/Subject/body được lấy ngẫu nhiên, theo từng loại tấn công, từ mẫu lành tính hoặc độc
    hại của Enron, Nazario, SpamAssassin và TREC07. Không có bảng ánh xạ nguồn cho từng mẫu.
  - Payload gồm giả mạo SPF/DMARC, thao túng chữ ký S/MIME/OpenPGP, và XSS từ Wooyun Email XSS.
  - Mọi mẫu gán nhãn malicious, không phải phishing thuần.
  - Hệ quả:
    - (a) Bỏ một nhóm không bỏ được nội dung của nhóm đó nằm trong EPVME. Ví dụ, `without_nazario` vẫn còn body
      Nazario qua EPVME.
    - (b) Kết quả `only_epvme` trên Nazario phải đọc cùng `overlap_by_group.csv`.
    - (c) EPVME có thể mang body spam với nhãn dương, không nhất quán với việc phishing mode loại spam. Vì vậy dòng
      tổng thể `without_epvme` là con số chính khi nói về phishing thật.
    - Lưu ý về dòng `without_epvme`: ngưỡng của nó vẫn được chọn trên validation có EPVME (57% mẫu dương). Precision
      0,9 trên validation vì thế không đảm bảo precision tương ứng trên phishing thật. Với phạm vi này, nên ưu tiên
      ROC-AUC/AP, vốn không phụ thuộc ngưỡng.
  - **Mẫu XSS** (kiểm tra trên `runs/2026-11-08_features_v6`):
    - 5.871/6.171 dòng XSS heuristic của train (khoảng 95%) nằm trong một cụm gần trùng 6.011 dòng. Cụm còn có 138 dòng
      `unattributed` và 2 dòng `from_injection`. Validation có 100 và test có 102 dòng XSS heuristic, nên khả năng
      phát hiện XSS gần như không được đo trên test.
    - Cụm đó là một template: body luôn là "This is a test mail for XSS." (text sau làm sạch: `test mail xss`).
      Payload XSS nằm trong header `From`/`Subject`, không nằm trong markup của body.
    - Không feature nào trong 36 feature HTML/script (`HTML_SECURITY_FEATURE_NAMES`, `HTML_PAYLOAD_FEATURE_NAMES`) bật
      trên cụm này. Feature header `hdr_markup_in_headers` bật trên 99,9% cụm và 0% email hợp lệ của train. Vì vậy với
      XSS, Doc2Vec chủ yếu thấy câu template, còn feature thủ công thấy payload qua header.
    - Họ tấn công (`attack_family`) là heuristic của `load_data.py`, không phải nhãn gốc của dataset. Tổng khoảng 6.373
      dòng XSS theo heuristic khác với 4.716 mẫu XSS trong Table 2 của bài báo (theo số liệu nhóm đọc từ bài báo).
      Không báo cáo con số heuristic như số mẫu XSS thật.

## Ablation theo khối đầu vào trên test (`block_ablation.py`)

Trả lời RQ2 (Doc2Vec, feature kỹ thuật hay cả hai) trên **tập test** (spec
`_bmad-output/implementation-artifacts/spec-test-block-ablation.md`). `ablation_validation.csv` của
`runs/2026-11-08_baseline_v6_local` chỉ chấm trên validation (chính tập đã chọn siêu tham số và ngưỡng), chỉ cho
XGBoost, và hai nhánh một khối dùng lại siêu tham số của nhánh kết hợp; run đó cũng không lưu mảng train.

```powershell
.venv/Scripts/python.exe block_ablation.py --export runs/2026-11-08_features_v6 --reference runs/2026-11-09_dataset_ablation/reference --output runs/2026-11-28_block_ablation
```

- **Vector hoá một lần**, đúng như thí nghiệm `reference` của ablation theo dataset (E3): `train.vectorize` trên bản
  xuất v6, seed 42, Doc2Vec 40 epoch, `PYTHONHASHSEED=0` (script tự khởi động lại nếu cần). Mảng được lưu vào
  `arrays/X_<split>.npy`, `arrays/y_<split>.npy` kèm SHA-256 trong `run_config.json` (khoảng 1,6 giờ). Chạy bằng
  `.venv` ở gốc (Python 3.11.2, cùng phiên bản thư viện với E3).
- **12 ô** = {XGBoost, Random Forest, MLP, Logistic Regression} × {`combined` (cột 0–233), `doc2vec_only` (cột 0–99),
  `engineered_only` (cột 100–233)}, cắt từ **cùng** các mảng. Mỗi ô tune lưới ứng viên riêng của
  `train.build_candidates` (XGBoost 6, Random Forest 2, MLP 2, Logistic Regression 1) bằng `train.tune_classifiers`
  và chọn ngưỡng riêng trên validation (`evaluate.select_threshold`, recall lớn nhất với precision ≥ 0,9), rồi chấm
  test đúng một lần. Nhãn test không bao giờ chọn ngưỡng hay ứng viên. Không lưu model.
- **Kiểm tái lập E3 trước mọi ô một khối.** Bốn ô `combined` phải cho điểm test lệch `reference/test_scores.npz`
  (float32) không quá 1e-6, không nhãn nào đổi ở ngưỡng của reference (so ở float32), cùng ngưỡng và cùng ứng viên
  được chọn, và đúng TN/FP/FN/TP trong `test_overall.csv` của reference. Sai thì dừng với exit 2,
  `run_config.json` ghi `reproduces_reference: false` và chi tiết từng classifier (khoá `reproduction`). Run gắn với
  E3, **không** phải với E1 (`runs/2026-11-08_baseline_v6_local`), vì E1 không ghi hash seed: không gọi kết quả này
  là số của E1. Chỉ có một seed (42); độ dao động theo seed lấy từ `reference_seed43`/`reference_seed44` của E3
  (`runs/2026-11-09_dataset_ablation/seed_spread.csv`).
- **Chạy tiếp theo từng ô** (`cells/<đầu vào>/<classifier>/cell.json`, `test_scores.npy`, `validation_results.csv`):
  chạy lại đúng lệnh thì bỏ qua bước vector hoá (mảng phải khớp SHA-256, lệch thì exit 2) và các ô đã xong. Thư mục
  output phải mới hoặc có marker `block_ablation.json` của cùng bản xuất; `run_config.json` khoá hash bản xuất, hash và
  đường dẫn reference, seed, số epoch, `PYTHONHASHSEED`, hash code (`block_ablation.py`, `train.py`, `evaluate.py`,
  `dataset_ablation.py`, `preprocess.py`, `pipeline_cache.py`, `load_data.py`) và phiên bản thư viện; khác thì exit 2
  và không ghi gì. File `lock` chặn hai tiến trình cùng thư mục (xoá tay nếu tiến trình trước bị ngắt).

| File | Nội dung |
| --- | --- |
| `results_overall.csv` | Mỗi đầu vào × classifier một dòng: ứng viên, ngưỡng, precision/recall/F2/AP trên validation, rồi trên test Recall, Precision, F1, F2, FPR, ROC-AUC, AP, TN/FP/FN/TP |
| `results_by_group.csv` | Như trên, theo nhóm dataset (`dataset_ablation.test_metrics`): recall nhóm dương, FPR nhóm hợp lệ, Pair-ROC-AUC/Pair-AP |
| `paired_tests.csv` | Mỗi classifier × khối × chỉ số (ROC-AUC, AP, Recall, FPR): `Delta` = combined − khối, khoảng 95% từ 1.000 lần bootstrap cặp theo cụm `_group` của test (seed 0, cùng các lần bốc cho mọi ô), và p McNemar chính xác trên các dòng mà đúng một bên đúng |
| `test_scores.npz` | Điểm test của 12 ô, khoá `<đầu vào>__<classifier>` |
| `run_config.json` | Cấu hình đã khoá, hash mảng, kết quả kiểm tái lập, trạng thái (`running`, `complete`, `reproduction_failed`, `refused`, `failed`), hash output |

Cách đọc:

- Recall và FPR của mỗi ô ở ngưỡng validation của chính ô đó; ROC-AUC và AP không phụ thuộc ngưỡng.
- `Delta` trong `paired_tests.csv` = combined − khối. Với ROC-AUC, AP và Recall, `Delta` dương nghiêng về combined;
  với FPR, `Delta` âm mới nghiêng về combined.
- `McNemar-p` kiểm tính đúng của nhãn, mỗi arm ở ngưỡng validation của chính nó. Vì vậy nó giống hệt nhau trên cả
  bốn dòng chỉ số của cùng một classifier × khối. McNemar coi các dòng là độc lập, nên quá lạc quan (p nhỏ hơn thực)
  khi có cụm gần trùng, khác với khoảng tin cậy bootstrap theo cụm (cụm gần trùng không độc lập).
- 32 khoảng tin cậy và 8 giá trị p **chưa hiệu chỉnh** cho so sánh bội.
- Khoảng tin cậy chỉ phản ánh dao động do lấy mẫu tập test: model và ngưỡng được giữ cố định. Độ dao động theo seed
  của E3 (`reference_seed43`/`reference_seed44`) chỉ có cho đầu vào kết hợp, không có cho hai nhánh một khối.
- Cột feature kỹ thuật gồm cả các feature có thể đại diện cho thời đại/nguồn của email (`train.ERA_PROXY_FEATURES`),
  nên `engineered_only` và `combined` có thể phản ánh một phần việc nhận ra nguồn chứ không chỉ phishing.
- Các cột thêm của `results_overall.csv`:
  - `Columns`: khoảng cột của đầu vào trong mảng (ví dụ `100-233`);
  - `threshold_constraint_met`: `false` nghĩa là không ngưỡng nào đạt precision ≥ 0,9 trên validation và ngưỡng dự
    phòng theo F2 đã được dùng;
  - `Selected-on-validation-within-input`: classifier tốt nhất của đầu vào đó theo `evaluate.validation_rank`;
  - `convergence_warning`: ứng viên thắng có cảnh báo hội tụ khi fit;
  - `Accuracy`, `FNR`: từ `evaluate.classification_metrics`, trên test ở ngưỡng của ô.

**Run tham chiếu `runs/2026-11-28_block_ablation`** (28/11/2026, khoảng 2 giờ 15 phút, trong đó vector hoá 1,64 giờ;
`status: complete`, `reproduces_reference: true`). Cả 4 ô `combined` tái lập reference E3: max |Δ điểm| 0 (XGBoost,
MLP, Logistic Regression) và 3e-8 (Random Forest), 0 nhãn đổi, cùng ngưỡng, cùng ứng viên và cùng TN/FP/FN/TP. Test
78.398 dòng (13.048 dương); mọi ô đạt precision ≥ 0,9 trên validation, không ô nào có cảnh báo hội tụ.

| Classifier | Đầu vào | Recall | FPR | ROC-AUC | AP | FN |
| --- | --- | --- | --- | --- | --- | --- |
| MLP | combined | 0,9972 | 0,0224 | 0,9994 | 0,9972 | 36 |
| MLP | doc2vec_only | 0,9671 | 0,0222 | 0,9968 | 0,9866 | 429 |
| MLP | engineered_only | 0,9749 | 0,0208 | 0,9938 | 0,9835 | 328 |
| XGBoost | combined | 0,9922 | 0,0211 | 0,9992 | 0,9967 | 102 |
| XGBoost | doc2vec_only | 0,8903 | 0,0182 | 0,9906 | 0,9633 | 1.431 |
| XGBoost | engineered_only | 0,9753 | 0,0211 | 0,9970 | 0,9902 | 322 |
| Random Forest | combined | 0,9877 | 0,0218 | 0,9985 | 0,9944 | 161 |
| Random Forest | doc2vec_only | 0,9004 | 0,0190 | 0,9890 | 0,9601 | 1.299 |
| Random Forest | engineered_only | 0,9880 | 0,0214 | 0,9983 | 0,9941 | 157 |
| Logistic Regression | combined | 0,9319 | 0,0214 | 0,9937 | 0,9749 | 889 |
| Logistic Regression | doc2vec_only | 0,6598 | 0,0151 | 0,9763 | 0,8995 | 4.439 |
| Logistic Regression | engineered_only | 0,7649 | 0,0151 | 0,9690 | 0,9104 | 3.068 |

- Kết hợp tốt hơn từng khối, khoảng 95% bootstrap theo cụm của `Delta` ROC-AUC và Recall không chứa 0, với XGBoost,
  MLP và Logistic Regression. Ví dụ MLP: ROC-AUC +0,0026 [0,0020; 0,0032] so với doc2vec_only và +0,0056 [0,0045;
  0,0068] so với engineered_only; recall +0,030 và +0,022.
- Random Forest là ngoại lệ: combined và engineered_only không phân biệt được (ROC-AUC +0,0003 [−0,0001; 0,0008],
  recall −0,0003 [−0,0036; 0,0042], McNemar p = 0,41).
- Khối nào mạnh hơn tùy classifier: với cây (XGBoost, Random Forest) feature kỹ thuật mạnh hơn hẳn Doc2Vec; với MLP
  thì doc2vec_only có ROC-AUC cao hơn engineered_only (0,9968 so với 0,9938), dù recall ở ngưỡng thấp hơn.
- Ở ngưỡng precision ≥ 0,9, khác biệt nằm ở recall; trong cùng một classifier, FPR của combined và của từng khối chênh
  nhau không quá 0,7 điểm phần trăm.
- Đây là kết quả trong cùng phân phối (split ngẫu nhiên, một seed). Nó không cho biết khối nào mang tín hiệu chuyển
  được sang nguồn mới; câu hỏi đó cần ablation khối khi bỏ nguồn.

## Tái lập baseline E-PhishGen (`replicate_ephishgen.py`)

Bước 1a của kế hoạch benchmark (spec `_bmad-output/implementation-artifacts/spec-ephishgen-replication.md`):
trước khi đưa các bộ phát hiện TF-IDF × {LR, NB, RF, SVM, MLP} của E-PhishGen (Pajola et al., ACM AISec '25,
arXiv 2509.01791v2) sang split của IAP (bước 1b, mục
[Baseline E-PhishGen trên split IAP](#baseline-e-phishgen-trên-split-iap-ephishgen_iappy)), chạy lại chúng trên chính
8 dataset của tác giả và so F1 trung bình từng ô với bảng 2 của bài báo. Đây **không** phải so sánh với IAP và không
đọc dữ liệu IAP. Tác giả không công bố trọng số; repo [pajola/e-phishGen](https://github.com/pajola/e-phishGen) (commit
`3ff53fb`) không có LICENSE nên `ephishgen_baseline.py` là bản viết lại theo hành vi của `Models/ML_5seed.ipynb`,
không chép mã nguồn:

- Làm sạch text: chữ thường, bỏ `http\S+|www\S+`, chỉ giữ `[a-z\s]`, bỏ `ENGLISH_STOP_WORDS` của sklearn, Porter stem
  (nltk). 6 feature số tính từ subject/text thô: độ dài subject, độ dài text, số `!`, số từ viết hoa (dài hơn 1 ký
  tự), số `http(s)://`, số ký tự `#$%^&*`.
- Lọc như notebook: nhãn số, subject và text là chuỗi khác rỗng, bỏ trùng theo (subject, text); chỉ nhận dataset có
  đủ hai lớp, ít nhất 100 dòng và ít nhất 20 dòng mỗi lớp (dataset không đạt được ghi là skipped, run vẫn chạy tiếp).
- Split stratified 70/30 bằng `train_test_split` với seed 7, 28, 42, 95, 450. NB dùng TF-IDF subject (2000) + text
  (5000), bigram, `min_df=0.01`, `max_df=0.9`, sublinear, `norm=None`; các model khác dùng TF-IDF `norm="l2"` cộng
  `StandardScaler` trên 6 feature số. Siêu tham số đúng `load_models(seed)`, kể cả `SVC(kernel="linear", C=0.05)`;
  dự đoán bằng `predict()` (ngưỡng 0,5).

```powershell
.venv/Scripts/python.exe download_ephishgen.py          # tải zip (~314 MB) từ mega.nz, kiểm meta-MAC + SHA-256, giải nén 8 CSV
.venv/Scripts/python.exe replicate_ephishgen.py --data external/ephishgen/datasets_ML --output runs/2026-11-23_ephishgen_replication --jobs 2
```

- `download_ephishgen.py` giải mã AES-CTR trong lúc tải, kiểm meta-MAC của mega và SHA-256 ghim
  (`e1c1727f…`, 313.890.079 byte), chỉ giải nén `datasets/datasets_ML/*.csv` (tên được lọc) vào
  `external/ephishgen/datasets_ML/` và ghi hash từng CSV vào `external/ephishgen/manifest.json`. Zip đã có thì chỉ kiểm
  lại, không gửi request; hash sai thì từ chối và yêu cầu xoá file. `--from-zip <zip>` dùng zip tải sẵn (vẫn kiểm đủ).
  `external/` bị git bỏ qua.
- nltk là phụ thuộc **tạm thời**, cố ý không thêm vào `requirements.txt` (file này giữ nguyên byte như upstream).
  Thiếu nltk thì script báo lỗi nêu rõ và thoát mã 3; cài bằng `.venv/Scripts/python.exe -m pip install nltk`.
- `--jobs N` (mặc định 2 trên máy từ 8 nhân) chạy song song các job (dataset train, seed); TREC (86 nghìn dòng train,
  SVC tuyến tính chậm nhất) được xếp trước. Mỗi worker giữ toàn bộ 8 dataset đã làm sạch, cộng TF-IDF bigram và
  Random Forest 300 cây khi train TREC, nên giảm `--jobs` nếu máy thiếu RAM: trên máy 15,7 GB này mỗi worker đã giữ
  khoảng 2,2 GB trước khi train, 4 worker làm cạn RAM, nên mặc định giới hạn ở 2 (run tham chiếu cũng dùng `--jobs 2`). `--datasets` (tên file hoặc tên bài báo)
  và `--seeds` chỉ dùng để thử nhanh.
- Mỗi job ghi `jobs/<dataset>__seed<k>.csv` (+ `.json` thời gian) nguyên tử; chạy lại cùng lệnh thì bỏ qua job đã
  xong. `run_config.json` khoá seed, dataset (kèm SHA-256 từng CSV), hash `replicate_ephishgen.py` và
  `ephishgen_baseline.py`, phiên bản thư viện: khác bất kỳ thứ nào thì từ chối, phải dùng `--output` mới. File `lock`
  chặn hai tiến trình cùng thư mục. Không lưu model, chỉ lưu điểm.

Kết quả trong `runs/<...>/`:

| File | Nội dung |
| --- | --- |
| `results_raw.csv` | Mỗi (trained_on, tested_on, model, seed): accuracy, precision, recall, F1, TN/FP/FN/TP |
| `f1_matrix_<LR\|NB\|RF\|SVM\|MLP>.csv` | F1 trung bình 5 seed, hàng = dataset train, cột = dataset test, cột `average_drop` = đường chéo trừ trung bình ngoài chéo (cùng định nghĩa với bài báo) |
| `comparison_to_paper.csv` | Mọi ô bảng 2 của 5 model ML: F1 bài báo, mean/std (ddof=1) của chúng tôi, `delta` = ours − paper, `flag` khi \|delta\| > 0,02 (bài báo in 2 chữ số) |
| `comparison_avg_drop.csv`, `diagonal_summary.csv` | So cột Average Drop; F1 đường chéo gộp 40 lần chấm, so với 0,977 (MLP) / 0,978 (RF) trong bài và cột Single của bảng 3 |
| `manifest.json` | Cấu hình, phiên bản python/sklearn/numpy/scipy/pandas/nltk, hash code và dữ liệu, số dòng sau từng bước lọc so với bảng 1, số chỗ khác giữa feature tính lại và cột tính sẵn của archive, thời gian từng job |

Số liệu tham chiếu nằm ở `benchmarks/ephishgen_paper_table2.csv` (model, trained_on, tested_on, f1; 5 model ML và
DistilBERT) và `benchmarks/ephishgen_paper_table2_avg_drop.csv`, trích tự động từ mã nguồn LaTeX của arXiv v2
(`Tables/cross_eval_table_v2.tex`); bảng in "Chatuat", ở đây dùng "Chataut" như phần còn lại của bài.

Sai khác cần nói rõ:

- **Chấm chéo là cách hiểu của chúng tôi.** Notebook ML công bố chỉ chấm trên phần test của cùng dataset. Ở đây mỗi
  model còn được chấm trên phần test 30% cùng seed của 7 dataset còn lại (notebook DistilBERT chấm trên tập val của
  dataset khác).
- Phiên bản sklearn/nltk/pandas khác môi trường Colab của tác giả (ghi trong `manifest.json`); không tránh được.
- Text sạch và 6 feature số được tính lại từ subject/text thô, không dùng cột tính sẵn trong archive; số chỗ khác được
  đếm cho từng dataset (`datasets.<tên>.precomputed_disagreements`).
- `n_jobs` của Random Forest đặt theo số worker (notebook: −2); kết quả RF không phụ thuộc số luồng.
- precision/recall/F1 dùng `zero_division=0`, đúng giá trị sklearn trả về mặc định (kèm cảnh báo) khi không có dự đoán dương.

Kết quả run tham chiếu `runs/2026-11-23_ephishgen_replication` (2026-11-23/24, `--jobs 2`, khoảng 2,6 giờ thực tế,
313 phút tổng thời gian job; mỗi job TREC khoảng 44 phút, trong đó SVC chiếm khoảng 35 phút). `code_sha256` ghi trong
`run_config.json` của run này là của code trước bản vá review 2026-11-24, bản vá chỉ đổi mặc định `--jobs` từ 4 xuống 2
(kết quả không phụ thuộc vào nó); chạy tiếp run này bằng code hiện tại sẽ bị từ chối vì hash code khác:

- Dữ liệu: 8 dataset khớp đúng số dòng/nhãn của bảng 1, không dòng trùng, 0 chỗ khác giữa feature tính lại và cột
  tính sẵn của archive; hash từng CSV khớp hash lúc giải nén từ zip đã kiểm.
- 1.600 dòng kết quả (8×8×5 model×5 seed). 320 ô của bảng 2 được so: 294 ô có mean F1 làm tròn 2 chữ số bằng đúng số
  bài báo in, 301 ô lệch ≤ 0,01; \|delta\| trung bình 0,002–0,003 cho LR, NB, SVM, MLP và 0,017 cho RF.
- F1 đường chéo gộp 40 lần chấm: MLP 0,9766 (std 0,0161) so với 0,977 (std 0,016) trong bài, RF 0,9779 (std 0,0107)
  so với 0,978 (std 0,011). LR 0,947 / NB 0,935 / SVM 0,969 so với cột Single của bảng 3 (0,95 / 0,94 / 0,97).
- 13 ô bị cờ (\|delta\| > 0,02, lớn nhất 0,108) đều là **RF train trên dataset nhỏ** (Ling-v1, SpamAssassin, Ling-v2)
  chấm chéo sang dataset khác; std giữa các seed ở các ô này chỉ 0,01–0,05 nên đây là lệch có hệ thống, nhiều khả năng
  do khác phiên bản sklearn (cài đặt Random Forest), chưa được xác minh. Average Drop lệch tối đa 0,034 (trung bình
  0,004).

## Baseline E-PhishGen trên split IAP (`ephishgen_iap.py`)

Bước 1b (spec `_bmad-output/implementation-artifacts/spec-ephishgen-iap-split.md`): chạy 5 bộ phát hiện TF-IDF đã tái
lập ở bước 1a trên **đúng** split train/validation/test v6 mà model IAP (Doc2Vec + 134 feature) dùng
(`runs/2026-11-08_features_v6`, 243.965 / 78.662 / 78.398 dòng), để có baseline so sánh cùng điều kiện với
`runs/2026-11-08_baseline_v6_local`. `ephishgen_baseline.py` được dùng nguyên vẹn (làm sạch text, 6 feature số, hai
biến thể ColumnTransformer, siêu tham số, seed 42 = `train.SEED`).

```powershell
.venv311/Scripts/python.exe ephishgen_iap.py --export runs/2026-11-08_features_v6 --authors-data external/ephishgen/datasets_ML --replication runs/2026-11-23_ephishgen_replication --output runs/2026-11-24_ephishgen_tfidf
```

- **Phải chạy bằng Python có `email.utils.getaddresses(strict=...)`** (`.venv311`, Python 3.11.16, cùng phiên bản
  sklearn/pandas/numpy/scipy/bs4 với `.venv`; đã cài thêm `nltk==3.10.3` như `.venv`). Khoá dedup của export v6 được
  tính bằng bản có `strict`; với python.org 3.11.2 (`.venv`) ít nhất một email Nazario có header `From` lạ
  (`phishing0.mbox:message:11`) cho khoá khác, nên bước đọc lại từ chối và gợi ý dùng bản có `strict`.
- `--iap-run` (mặc định `runs/2026-11-08_baseline_v6_local`) là run IAP để so sánh, chỉ đọc; `--workers N` (mặc định
  `min(4, số CPU)`) là số tiến trình parse email ở bước 2, không đổi kết quả. `--authors-data`/`--replication` mặc
  định là thư mục của bước 1a.

Ba bước, mỗi bước chạy tiếp được khi chạy lại cùng lệnh:

1. **Kiểm LinearSVC.** `SVC(kernel="linear")` trên 244 nghìn email ước tính mất khoảng 2,5 giờ, nên thử
   `LinearSVC(C=0.05, loss="hinge", class_weight="balanced", max_iter=10000)` (cùng hàm mục tiêu hinge; liblinear còn
   regularize cả intercept). Với mỗi dataset × seed của run 1a, train LinearSVC trên 70% như notebook, chấm trên 30%
   cùng dataset và so F1 với dòng SVM đường chéo trong `results_raw.csv`. Đạt khi \|ΔF1\| trung bình trên 40 lần chấm
   ≤ 0,005 và \|ΔF1\| trung bình qua 5 seed của từng dataset ≤ 0,01; không đạt thì dùng lại `SVC(kernel="linear")`.
   Trước đó kiểm run 1a đã hoàn tất, `results_raw.csv` khớp hash trong manifest và từng CSV của tác giả khớp hash
   trong `run_config.json`; sai thì từ chối.
2. **Đọc lại email thô.** Mỗi dòng của `{split}_metadata.csv` được đọc lại theo `Location` bằng chính helper của
   `load_data.py` (mbox thứ i, cả file với thư mục một-email hoặc file không phải mbox, dòng CSV thứ n qua
   `_read_csv_emails`, email trong zip malspam qua `_iter_malspam_rows`), rồi `preprocess.compute_dedup_key` phải bằng
   `_dedup_key` đã ghi. Thiếu file, thiếu message hoặc khoá khác ở bất kỳ dòng nào thì ghi `reread_failures.csv`
   (RecordId, Location, lý do) và từ chối. Subject là header `Subject` đã giải mã (rỗng thành `""`); body là phần
   text/plain cộng phần HTML đã bỏ thẻ (`preprocess._strip_html`), nối không lặp như
   `extract_content_stats_features`; tệp đính kèm bị bỏ qua. Kết quả lưu ở `fields_{split}.jsonl.gz` kèm
   `fields_{split}.json` (số dòng, số subject/body rỗng, hash).
3. **Train, chọn ngưỡng, đánh giá.** Giữ mọi dòng (không lọc như notebook). Mỗi biến thể ColumnTransformer fit một
   lần trên train và dùng chung cho các model của nó (TF-IDF và scaler tất định nên kết quả bằng fit từng pipeline);
   các model chạy tuần tự trong một tiến trình vì TF-IDF bigram trên 244 nghìn email là đỉnh RAM. Ngưỡng từng model =
   `evaluate.select_threshold(y_val, điểm_val, train.MIN_VALIDATION_PRECISION)`; điểm là xác suất lớp dương, riêng SVM
   dùng `decision_function`. Test không dùng cho bất kỳ lựa chọn nào. Điểm validation/test của từng model lưu ở
   `scores/<model>.npz` (+ `.json`) nên dừng giữa chừng thì chạy lại chỉ train các model còn thiếu.

`run_config.json` khoá hash các file metadata của export (đối chiếu `features_manifest.json`), hash CSV của tác giả
và `results_raw.csv` của run 1a, hash các file đọc từ run IAP, hash code (`ephishgen_iap.py`,
`ephishgen_baseline.py`, `replicate_ephishgen.py`, `load_data.py`, `preprocess.py`, `evaluate.py`, `train.py`),
seed, sàn precision và phiên bản thư viện (kể cả `email_getaddresses_strict`); khác bất kỳ thứ nào thì từ chối,
phải dùng `--output` mới. File `lock` chặn hai tiến trình cùng thư mục. Không lưu model, chỉ lưu điểm.

| File | Nội dung |
| --- | --- |
| `linearsvc_check.csv` | Mỗi (dataset, seed) của 1a: F1 của SVC (từ 1a) và LinearSVC, delta, precision/recall, hội tụ |
| `validation_results.csv` | Ngưỡng chọn trên validation, precision/recall/F2 tại ngưỡng, precision target có đạt không, average precision, số liệu `predict()` |
| `evaluation_results.csv` | Test tại ngưỡng validation, cùng cột với `evaluation_results.csv` của IAP (Accuracy … TP, Threshold) cộng `Precision@predict`, `Recall@predict`, `F1@predict`, `FPR@predict` |
| `evaluation_by_source.csv` | Như trên cho từng `Source` của test (cùng cột với file của IAP) |
| `test_scores.csv.gz` | RecordId, Source, Class và điểm test của LR, NB, RF, SVM, MLP |
| `comparison_to_iap.csv` | Precision, recall, F1, FPR của từng model cạnh model IAP được chọn trên validation (MLP), tổng (`Source = ALL`) và theo nguồn, kèm `Delta_*` = E-PhishGen − IAP; không ghi nếu RecordId test của run IAP khác export (manifest nói rõ lý do) |
| `manifest.json` | Cấu hình, môi trường, kết quả bước kiểm LinearSVC, thống kê đọc lại, thông tin từng model, sai khác, hash output |
| `run_config.json` | Bản ghi cấu hình khoá thư mục (xem trên) |
| `linearsvc_check.json` | Dấu hiệu bước 1 xong: quyết định đạt/không, \|ΔF1\| trung bình chung và theo dataset, hash `linearsvc_check.csv` |
| `fields_{split}.jsonl.gz`, `fields_{split}.json` | Cache bước 2 (RecordId, subject, text theo thứ tự metadata) và sidecar của nó (số dòng, subject/body rỗng, hash) |
| `scores/<model>.npz`, `scores/<model>.json` | Điểm và nhãn `predict()` trên validation/test của từng model; sidecar ghi estimator, loại điểm, số feature, cảnh báo hội tụ, thời gian, hash |
| `reread_failures.csv` | Chỉ có khi bước 2 từ chối: Split, RecordId, Location, lý do |
| `lock` | Chỉ tồn tại khi một tiến trình đang chạy trên thư mục |

Sai khác so với notebook cần nói rõ khi báo cáo (đây **không** phải model của bài báo trên dữ liệu IAP):

- Split nhóm-rời của IAP thay cho split stratified 70/30 trên một dataset; nhãn theo chế độ `phishing` của IAP
  (dương = phishing, malspam, EPVME giả lập), còn dataset của E-PhishGen gộp spam với phishing ở lớp dương.
- Không lọc dòng như notebook: subject/body rỗng thành `""`, không bỏ cặp (subject, text) trùng, để tập test đúng
  bằng tập test của IAP.
- Subject/body đọc lại từ email thô (body = text thường + HTML đã bỏ thẻ), không phải cột CSV của tác giả.
- Ngưỡng chọn trên validation (notebook: `predict()`, ngưỡng 0,5); số liệu `predict()` vẫn được báo kèm.
- SVM là LinearSVC nếu bước kiểm đạt.
- `preprocess._strip_html` chỉ giữ chữ hiển thị, bỏ đích `href`, nên `num_urls` của notebook (đếm trong text) đếm thiếu
  URL ở email chỉ có HTML; email chỉ có tệp đính kèm (ví dụ malspam) gần như không có text.
- Một seed model (42); phương sai theo seed đo bằng hai lần chạy seed 43/44 trong ablation bỏ từng nguồn của pha 2; khoảng tin cậy bootstrap làm sau.

Kết quả run tham chiếu `runs/2026-11-24_ephishgen_tfidf` (2026-11-24, `.venv311`, `--workers 4`, khoảng 37 phút thực
tế). `run.log` không do script ghi: đó là bản chép tay output console, đã lọc bỏ các dòng tiến độ. `code_sha256` trong
`run_config.json` của run này là của code trước bản vá review 2026-11-24 (docstring, dòng sai khác về `_strip_html`,
`check_export` bắt buộc có hash); bản vá không đổi kết quả, nhưng chạy tiếp run này bằng code hiện tại sẽ bị từ chối vì
hash code khác.

- Bước 1: LinearSVC **đạt**: \|ΔF1\| trung bình 0,0004 trên 40 lần chấm, lớn nhất theo dataset 0,0010
  (SpamAssassin), lớn nhất một lần chấm 0,0039. 4/40 lần fit báo `ConvergenceWarning` ở `max_iter=10000` nhưng ΔF1 ở
  các lần đó ≤ 0,00003. Trên dữ liệu IAP, LinearSVC cũng báo chưa hội tụ (ghi trong `scores/SVM.json`).
- Bước 2: đọc lại đủ 243.965 / 78.662 / 78.398 dòng, **0** dòng thiếu, **0** khoá dedup khác. Subject rỗng 7.399 /
  2.764 / 2.509, body rỗng 2.802 / 950 / 943, cả hai rỗng 157 / 60 / 59 (train / validation / test).
- Với `min_df=0.01` của notebook trên 244 nghìn email, TF-IDF chỉ giữ 29 term subject và 1.602 term body (giới hạn
  2.000/5.000 không chạm tới), tức 1.637 feature cho LR/RF/SVM/MLP.
- Test (78.398 dòng, ngưỡng chọn trên validation); IAP MLP cùng split: precision 0,8969, recall 0,9977, F1 0,9446,
  FPR 0,0229 (FP 1.496, FN 30):

| Model | Precision | Recall | F1 | FPR | FP | FN | F1 của `predict()` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LR | 0,8993 | 0,8211 | 0,8584 | 0,0184 | 1.200 | 2.334 | 0,8444 |
| NB | 0,6241 | 0,8983 | 0,7365 | 0,1080 | 7.061 | 1.327 | 0,7332 |
| RF | 0,9122 | 0,9391 | 0,9255 | 0,0181 | 1.180 | 794 | 0,9270 |
| SVM (LinearSVC) | 0,8983 | 0,8461 | 0,8714 | 0,0191 | 1.250 | 2.008 | 0,8401 |
| MLP | 0,8949 | 0,9544 | 0,9237 | 0,0224 | 1.463 | 595 | 0,9303 |

- NB không đạt sàn precision 0,90 trên validation (0,62), nên ngưỡng của nó là phương án F2 tốt nhất
  (`precision_target_met = False`); 4 model còn lại đạt.
- Ở FPR gần nhau (E-PhishGen 0,018–0,022, IAP 0,023), model IAP bắt được nhiều phishing hơn hẳn: FN 30 so với 595
  (MLP E-PhishGen) và 794 (RF). Mỗi nguồn trong test chỉ có một lớp, nên một phần khoảng cách có thể đến từ việc
  feature header/tệp đính kèm của model IAP học đặc điểm của nguồn chứ không phải của phishing (xem
  `evaluation_by_source.csv` và ablation theo dataset). Theo nguồn (`comparison_to_iap.csv`), recall của MLP E-PhishGen thấp nhất ở malspam (0,908) và EPVME
  (0,955), nơi IAP đạt 0,998 / 0,997; mỗi nguồn trong test chỉ có một lớp nên recall theo nguồn chỉ có nghĩa với
  nguồn phishing, FPR chỉ có nghĩa với nguồn hợp lệ.

## Ablation bỏ từng nguồn cho baseline E-PhishGen (`ephishgen_ablation.py`)

Pha 2 (spec `_bmad-output/implementation-artifacts/spec-ephishgen-ablation.md`). Điểm test trong phân phối không cho
biết detector học "phishing" hay học "email đến từ nguồn nào" (mỗi nguồn chỉ có một lớp). IAP đã có 18 thí nghiệm
ablation theo dataset (`runs/2026-11-09_dataset_ablation`); script này chạy 5 detector TF-IDF của bước 1b (LR, NB, RF,
SVM = LinearSVC, MLP) trên **đúng** 18 thí nghiệm đó để so độ sụt khi thiếu một nguồn trong train giữa IAP và một
baseline chỉ dùng text.

```powershell
.venv311/Scripts/python.exe ephishgen_ablation.py --export runs/2026-11-08_features_v6 --iap-ablation runs/2026-11-09_dataset_ablation --tfidf-run runs/2026-11-24_ephishgen_tfidf --output runs/2026-11-25_ephishgen_ablation
```

- `--experiments a b` chỉ chạy các thí nghiệm này (tên lạ là lỗi argparse); `--workers N` là số tiến trình parse email
  khi đọc lại (không đổi kết quả); `--summarize` chỉ tổng hợp lại và ghi bảng so sánh, không train.
- Chạy bằng `.venv311` (cần `email.utils.getaddresses(strict=...)` và nltk, như bước 1b). Script tự chạy lại tiến
  trình dưới `PYTHONHASHSEED=0` như `dataset_ablation.py`. Ước tính khoảng 4 giờ cho cả 18 thí nghiệm (đọc lại
  khoảng 16 phút, mỗi thí nghiệm khoảng 10–15 phút).

Trước khi train bất cứ gì, script từ chối (exit 2, nêu tên thí nghiệm) nếu:

- một thí nghiệm IAP nào trong 18 thí nghiệm chưa hoàn tất, có `definition`, `definition_version` hoặc `export_digest`
  khác, có `test_scores.npz` không khớp `test_scores_sha256`, chấm trên tập test khác, hoặc `split_counts` (số dòng giữ,
  bỏ, bỏ theo nhóm, từng split) khác với số chúng tôi tính bằng `dataset_ablation.removal_masks` trên
  `dataset_ablation.load_metadata` của cùng export;
- run 1b không có `status: complete`, bước kiểm LinearSVC không đạt, hoặc `linearsvc_check.csv` khác hash trong
  `outputs_sha256` của manifest 1b (SVM chỉ là LinearSVC khi bước kiểm đạt);
- `--output` nằm trong (hoặc chính là) một thư mục đầu vào, hoặc là thư mục của cấu hình khác.

Cách chạy: subject/body được đọc lại từ email thô vào thư mục mới bằng `ephishgen_iap.run_reread` (kiểm khoá dedup),
rồi feature đã làm sạch được dựng một lần cho mọi dòng. Mỗi thí nghiệm lấy tập con train/validation theo mask, fit lại
TF-IDF (NB: chỉ TF-IDF; model khác: TF-IDF + 6 feature số đã chuẩn hoá) và 5 model trên train của nó, chọn ngưỡng từng
model bằng `evaluate.select_threshold` trên validation còn lại của chính thí nghiệm (SVM dùng `decision_function`),
chọn model bằng `evaluate.validation_rank`, rồi chấm trên tập test đầy đủ của IAP. Seed model là seed của thí nghiệm
(42, riêng `reference_seed43/44` là 43/44). Mỗi thư mục thí nghiệm có cùng tên file và khoá `experiment.json` với
`dataset_ablation.py` (`doc2vec_epochs = None`), nên `dataset_ablation.summarize` chạy được trên thư mục mới; thư mục
IAP chỉ được đọc, không bao giờ bị summarize. Không lưu model, chỉ lưu điểm test (float32).

Chạy tiếp: `run_config.json` khoá hash export, hash `experiment.json`/`test_scores.npz`/CSV của từng thí nghiệm IAP,
hash manifest 1b, hash code (`ephishgen_ablation.py`, `dataset_ablation.py`, `ephishgen_iap.py`,
`ephishgen_baseline.py`, `replicate_ephishgen.py`, `load_data.py`, `preprocess.py`, `evaluate.py`, `train.py`),
`PYTHONHASHSEED` và phiên bản thư viện; chỉ chạy tiếp khi khớp hoàn toàn (`ephishgen_iap.claim_output`). Chạy lại cùng
lệnh thì thí nghiệm đã xong được bỏ qua, thí nghiệm dở hoặc lỗi chạy lại từ đầu. Một thí nghiệm lỗi được ghi
`status: failed` kèm traceback, hàng đợi vẫn chạy tiếp, và lệnh trả về exit 1. File `lock` (toàn thư mục) và
`<thí nghiệm>/lock` còn sót lại sau khi tiến trình bị giết thì bị từ chối với thông báo nêu đường dẫn cần xoá.

| File | Nội dung |
| --- | --- |
| `<thí nghiệm>/` | `experiment.json`, `validation_results.csv`, `test_overall.csv`, `test_by_group.csv`, `test_by_source.csv`, `test_scores.npz` như `dataset_ablation.py` |
| `summary_*.csv`, `seed_spread.csv`, `heatmap_*.png` | Đầu ra của `dataset_ablation.summarize` (cả 5 model E-PhishGen có trong `summary_by_group.csv`; họ cố định = model reference E-PhishGen chọn trên validation) |
| `comparison_by_group.csv` | Mỗi thí nghiệm × nhóm: với mỗi phía (`EPhishGen_*`, `IAP_*`) họ cố định (model reference của phía đó chọn trên validation; IAP là MLP), `Rate` (recall nhóm dương, FPR nhóm hợp lệ), `delta` so với reference của chính phía đó, `seed_min`/`seed_max` qua 3 seed reference và cờ `outside_seed_range`, model chính thí nghiệm chọn và `Rate` của nó; `held_out` đánh dấu nhóm bị bỏ; `Drop_gap` = delta E-PhishGen − delta IAP |
| `comparison_overall.csv` | Cùng bố cục cho `Scope` `all` và `without_epvme`, mỗi chỉ số của `dataset_ablation.COMPARED` (cột `Metric`, giá trị `*_Value`) |
| `comparison_operating_points.csv` | `operating_points` của cả hai phía (góc nhìn chính: nhóm dương ở FPR cố định, nhóm hợp lệ ở recall cố định), họ cố định; **chẩn đoán**: ngưỡng đặt trên điểm test |
| `manifest.json` | Trạng thái (`complete` khi đủ 18 thí nghiệm, `partial` khi mới chạy một phần, `incomplete` khi có thí nghiệm lỗi, `refused`), cấu hình, kết quả kiểm run 1b, thống kê đọc lại, `fields_match_tfidf_run`, trạng thái từng thí nghiệm, sai khác, hash output |
| `fields_{split}.jsonl.gz`, `fields_{split}.json` | Cache đọc lại như bước 1b |

Cách đọc `Drop_gap` (dòng `reference` để trống; dòng `reference_seed43/44` cho thấy mức nhiễu do seed):

- Mỗi delta là chênh lệch so với reference của chính phía đó, cùng họ cố định của phía đó, nên `Drop_gap` so hai độ
  sụt chứ không so hai mức tuyệt đối.
- Với nhóm dương (`Rate` = recall): delta âm là xấu đi; `Drop_gap < 0` nghĩa là E-PhishGen mất recall nhiều hơn IAP
  khi thiếu nguồn đó, `Drop_gap > 0` chỉ có nghĩa là IAP mất nhiều hơn ở nhóm đó; tự nó không chứng minh IAP dựa vào
  đặc trưng của nguồn.
- Với nhóm hợp lệ (`Rate` = FPR) và các chỉ số FPR: delta dương là xấu đi, nên đọc dấu ngược lại.
- Delta thô ở hai mức nền rất khác nhau không phải cùng một mức suy giảm: IAP gần trần (recall ~0,99) nên còn ít chỗ
  để tụt hoặc để tăng, còn E-PhishGen bắt đầu thấp hơn. So `Drop_gap` cùng với `Rate` của reference từng phía.
- `outside_seed_range` chỉ là ước lượng nhiễu yếu: khoảng min/max của 3 seed reference. Với họ không phụ thuộc seed
  (ví dụ NB, có thể cả LR/LinearSVC) khoảng này có độ rộng 0, nên mọi thay đổi nhỏ đều bị đánh dấu "ngoài khoảng".
  Khoảng seed của E-PhishGen chỉ là nhiễu do seed model (TF-IDF tất định), còn seed của IAP train lại cả Doc2Vec,
  nên hai khoảng không cùng bản chất. Khoảng tin cậy bootstrap sẽ làm sau; đến lúc đó coi cờ này là gợi ý, không
  phải kiểm định.
- Delta ở ngưỡng validation gộp cả việc ngưỡng dịch theo tỷ lệ lớp khi bỏ một nhóm; `comparison_operating_points.csv`
  tách riêng chất lượng xếp hạng nhưng là phép so chẩn đoán (ngưỡng đặt trên test), không phải hiệu năng triển khai.
  Báo cáo cả hai.

Sai khác cần nói rõ khi báo cáo: đây là pipeline E-PhishGen của bước 1b trên dữ liệu IAP (các sai khác của 1b vẫn
giữ), không phải model của bài báo; không đặt các số này chung bảng với số chép từ bài báo. Mỗi họ chỉ có một cấu hình
(siêu tham số notebook) trong khi IAP tune một lưới nhỏ trên validation. Header gzip ghi thời điểm ghi file, nên
`fields_match_tfidf_run` so nội dung đã giải nén với run 1b (hash file `.gz` luôn khác).

## Kiểm tra ngoài trên E-PhishLLM (`external_test.py`)

Pha 3a (spec `_bmad-output/implementation-artifacts/spec-ephishllm-external-test.md`). Mọi số liệu trước đó đều trên
split v6 của IAP. Bước này chấm các bộ phát hiện **đã đóng băng** trên E-PhishLLM (`ephishLLM.json` của
pajola/e-phishGen tại commit 3ff53fb: 16.616 email do LLM viết, 8.398 hợp lệ và 8.218 phishing, khoá
`Subject`/`Body`/`Language`/`type`; 11.502 tiếng Anh, 2.701 tiếng Ý, 2.349 tiếng Đức, 64 ngôn ngữ khác) để biết hai
detector xử lý thư do một bộ sinh khác EPVME viết ra sao, và quan trọng nhất là chúng gắn cờ nhầm thư hợp lệ do LLM
viết thường đến mức nào. Dữ liệu ngoài không bao giờ vào train, chọn ngưỡng hay chọn model.

- **IAP:** `runs/2026-11-08_baseline_v6_local` (run mà 1b so sánh). Cả 9 classifier ở ngưỡng trong `run_manifest`;
  MLP (model chọn trên validation) là chính.
- **E-PhishGen:** 5 detector TF-IDF của bước 1b, fit lại đúng như 1b trên `fields_train` của run 1b (không lưu
  pickle) và phải tái lập `runs/2026-11-24_ephishgen_tfidf/test_scores.csv.gz`. Ngưỡng là ngưỡng validation của 1b;
  MLP là chính.

```powershell
.venv311/Scripts/python.exe download_ephishllm.py                      # hoặc --source <bản sao ephishLLM.json>
.venv311/Scripts/python.exe external_test.py --data external/ephishllm/ephishLLM.json --export runs/2026-11-08_features_v6 --iap-run runs/2026-11-08_baseline_v6_local --tfidf-run runs/2026-11-24_ephishgen_tfidf --output runs/<YYYY-MM-DD>_external_test/ephishllm
```

- `download_ephishllm.py` tải `ephishLLM.json` từ raw.githubusercontent.com tại đúng commit
  `3ff53fb2ddeb09594b383406315d2ca47464c4e6`, ghim kích thước 12.375.171 byte và SHA-256 `68158c01…5050d20`, ghi qua
  file `.part` vào `external/ephishllm/` (git bỏ qua, không commit) kèm `manifest.json` (URL, commit, hash, ngày). File
  đã có thì chỉ kiểm lại offline, không gửi request; `--source <file>` nhập bản sao có sẵn qua đúng phép kiểm đó. Sai
  hash hoặc kích thước thì exit 2 nêu tên file. Dữ liệu không đáng tin: `external_test.py` chỉ đọc nó như JSON (kiểm lại
  hash trước khi đọc), không chạy thứ gì trong đó.
- `external_test.py` chạy bằng `.venv311` (cần nltk cho E-PhishGen và `getaddresses(strict=...)` cho khoá dedup như
  1b) và tự chạy lại tiến trình dưới `PYTHONHASHSEED=0`, vì vector Doc2Vec phụ thuộc hash seed. `--workers N` (mặc định
  `min(4, số CPU)`) là số tiến trình parse email, không đổi kết quả.

**Email và biến thể.** Mỗi email JSON thành một `.eml` tối thiểu dựng bằng gói `email` của stdlib (compat32): Subject
(mã hoá RFC 2047 khi không phải ASCII, không gập dòng, xuống dòng trong Subject gộp thành một dấu cách để không phá khối
header), `MIME-Version`, `Content-Type: text/plain; charset="utf-8"` và body UTF-8 8-bit. Hai detector đọc cùng byte
(lưu trong `emails.zip`); E-PhishGen lấy subject/body qua `ephishgen_iap.extract_fields`. Bốn biến thể mỗi email:

| Biến thể | Vai trò | Cách dựng |
| --- | --- | --- |
| `strip` | placeholder, **chính** | Xoá mọi token `<<...>>` dài 1–40 ký tự. Token này chỉ có trong phishing (`<<link>>` xuất hiện 4.226 lần), để lại thì là nhãn lộ. `[...]` giữ nguyên vì có ở cả hai lớp |
| `link_url` | placeholder, chẩn đoán | Token kiểu link (`<<link>>`, `<<Verification Link>>`, `[URL]`, `[Insert URL]`, `[fictional URL]`...) ở **cả hai lớp** thành một URL cố định `https://example.com/`, rồi xoá các `<<...>>` còn lại |
| `bare` | header, **chính** | Chỉ `Subject`, `MIME-Version`, `Content-Type` |
| `envelope` | header, chẩn đoán | Thêm `From`/`To`/`Date` cố định trên example.com/example.org |

Bất lợi của IAP cần nói rõ: `bare` thiếu From/Date nên đẩy các feature header của IAP ra ngoài phân phối train
(email train đều có header thật), còn E-PhishGen chỉ đọc subject/body; `envelope` đo cái giá đó. Field của E-PhishGen
phải giống hệt giữa hai biến thể header (khác thì từ chối), nên điểm E-PhishGen của `bare` và `envelope` trùng nhau.
`link_url` cho thấy IAP được lợi bao nhiêu khi phishing có link trông như thật, nhưng nó đưa lại một tín hiệu tương
quan với nhãn (`<<link>>` gần như chỉ ở phishing), nên chỉ để chẩn đoán. Cũng lưu ý trong dữ liệu gốc 517 thư hợp lệ
nhưng chỉ 17 thư phishing có URL thật.

**Loại trùng với IAP trước khi chấm** (liệt kê từng dòng trong `excluded.csv` với lý do và RecordId/Source/split khớp):
exact (`preprocess.compute_dedup_key` của biến thể bất kỳ trùng cột `_dedup_key` của metadata export), near (shingle 8
token của biến thể `strip`, chuẩn hoá theo `near_tokens` trong `external_test.py` (chuyển từ một phép kiểm scratch
trước đó): URL thành `urltoken`, NFKC, chữ thường, bỏ dấu câu, token
≥ 2 ký tự, bỏ stopword; hash blake2b 64 bit để tất định; bị loại khi ≥ 0,8 số shingle của email nằm trong **một** text
`text_<split>.jsonl.gz` đã export), rồi trùng nội bộ (cả bốn khoá dedup bằng nhau; giữ dòng đầu). Email dưới 8 token
được giữ và đếm là `near_check_skipped`. Chạy thử ngày 2026-11-25 trên dữ liệu thật: không dòng nào bị loại (không
trùng exact, near hay nội bộ; tỉ lệ chứa lớn nhất 0,12), không email nào dưới 8 token; bước này mất khoảng 1 phút.

**Kiểm tái lập trước khi ghi bất kỳ điểm nào của dữ liệu ngoài** (sai thì exit 2, ghi `reproduction_mismatch.csv`):

- IAP: mọi hash artifact trong `run_manifest` khớp, `pipeline_cache.preprocessing_signature()[0]` bằng chữ ký trong
  manifest, `feature_names` bằng `preprocess.BASELINE_FEATURE_NAMES`; trích lại 200 email test (seed 42) từ file thô
  (`ephishgen_iap.iter_split_raw`, kèm khoá dedup khớp): 134 cột feature kỹ thuật đã scale phải khớp `data_X_test`
  trong atol 1e-5, 100 cột Doc2Vec **không** bị chặn bằng dung sai, nhưng nhãn của MLP (model chính) ở ngưỡng
  manifest phải giống hệt giữa vector trích lại và vector đã lưu cho cả 200 email; mỗi email còn ghi sai lệch
  Doc2Vec lớn nhất, |Δ điểm| của từng classifier (`score_abs_diff:<model>`) và nhãn đổi của 8 classifier còn lại
  (`label_flip:<model>`), chỉ ghi lại, không chặn; mỗi
  classifier trên `data_X_test` ở ngưỡng manifest phải cho đúng TN/FP/FN/TP của `evaluation_results.csv`.
- E-PhishGen: manifest 1b `complete`, bước kiểm LinearSVC đạt, file khớp `outputs_sha256`, cùng export, hash các file
  `fields_<split>.jsonl.gz` khớp; điểm test fit lại lệch `test_scores.csv.gz` không quá 1e-6 và nhãn ở ngưỡng 1b giống
  hệt. Model chỉ chấm dữ liệu ngoài sau khi cả 5 model đạt.

**Điểm IAP phụ thuộc hash seed của Python** (quyết định 2026-11-25): `gensim` khởi tạo mỗi vector Doc2Vec suy luận
bằng `hash()` của Python (`pseudorandom_weak_vector`), mà `runs/2026-11-08_baseline_v6_local` được train không ghi
lại `PYTHONHASHSEED`, nên phần Doc2Vec không tái lập chính xác được: trên 200 email, phần feature kỹ thuật khớp tuyệt
đối (sai lệch 0,0) còn phần Doc2Vec lệch tới khoảng 0,018. Vì vậy phép kiểm chỉ chặn feature kỹ thuật và nhãn MLP
(đo trên 2.000 email test, MLP đổi 0 nhãn với seed 0 và seed 1). Điểm IAP trên E-PhishLLM chỉ lấy dưới
`PYTHONHASHSEED=0`; không đo độ dao động theo seed trên E-PhishLLM. Một lần chạy chẩn đoán ngoài script (số liệu
không dùng) cho thấy E-PhishGen fit lại tái lập điểm test 1b (lệch lớn nhất 4,4e-16, không nhãn nào khác) và các
bước `ephishgen` (khoảng 20 phút) và `iap` (khoảng 8 phút) chạy hết.

Năm bước, chạy tiếp ở mức bước khi chạy lại đúng lệnh và `run_config.json` khớp hoàn toàn (`ephishgen_iap.claim_output`;
khác thì từ chối, dùng `--output` mới): `prepare` (biến thể, `.eml`, loại trùng), `checks` (tái lập IAP), `ephishgen`
(fit lại, kiểm tái lập, rồi chấm dữ liệu ngoài), `iap` (chấm dữ liệu ngoài bằng 9 classifier), `metrics`. Mỗi bước xong
ghi `stage_<bước>.json` kèm hash file của nó; file đổi sau đó thì từ chối. `run_config.json` khoá hash dữ liệu, hash
export (metadata, `text_<split>`, `features_manifest.json`), hash `run_manifest.json`/`evaluation_results.csv` của run
IAP, hash manifest/ngưỡng/điểm test/kiểm LinearSVC của run 1b, các tham số biến thể/loại trùng/dung sai, hash code
(`external_test.py`, `ephishgen_iap.py`, `ephishgen_baseline.py`, `evaluate.py`, `preprocess.py`, `pipeline_cache.py`,
`train.py`, `load_data.py`, `replicate_ephishgen.py`, `download_ephishllm.py`), `PYTHONHASHSEED` và phiên bản thư viện (kể cả gensim, xgboost, magika, tldextract). File `lock` chặn hai
tiến trình cùng thư mục.

| File | Nội dung |
| --- | --- |
| `emails.zip` | `.eml` của mọi email × 4 biến thể (`<dòng>_<placeholder>_<header>.eml`), byte mà cả hai detector đọc |
| `rows.csv` | Mỗi email: nhãn, ngôn ngữ, lát (`en`/`it`/`de`/`other`), số shingle, `near_check_skipped`, tỉ lệ chứa lớn nhất, giữ hay bị loại |
| `excluded.csv` | Dòng bị loại: `reason` (`exact_iap`, `near_iap`, `internal_duplicate`), biến thể khớp, tỉ lệ chứa, RecordId/Source/split IAP khớp, hoặc dòng đầu mà nó trùng |
| `reproduction_iap_features.csv`, `reproduction_iap_confusion.csv`, `reproduction_ephishgen.csv` | Kết quả từng phép kiểm tái lập (cột `passed`) |
| `reproduction_mismatch.csv` | Chỉ khi kiểm tái lập sai: các dòng lệch |
| `scores_iap.npz`, `scores_ephishgen.npz` | Điểm dữ liệu ngoài (IAP: xác suất lớp dương; E-PhishGen: xác suất, riêng SVM là `decision_function`) |
| `scores.csv.gz` | Mỗi email giữ lại × biến thể một dòng, cột `IAP:<model>` và `EPhishGen:<model>` |
| `results.csv` | Mỗi Detector × Model × placeholder × header × Slice (`all`, `en`, `non_en`, `it`, `de`, `other`): n, FP, FPR (thư hợp lệ) và khoảng Wilson 95%, TP, recall (phishing) và khoảng Wilson, tỉ lệ bị gắn cờ và khoảng Wilson, precision, F1, ROC-AUC, AP, ngưỡng, cờ `primary` |
| `results_primary.csv` | Các dòng `primary`: IAP MLP và E-PhishGen MLP trên `strip`+`bare`, mọi lát |
| `manifest.json` | Trạng thái (`complete`, `refused`, `error`, `incomplete`), cấu hình, số dòng bị loại theo lý do, `near_check_skipped`, ngưỡng đã dùng, bản ghi từng bước, sai khác, hash output |

Cách đọc: chỉ số chính là FPR trên thư hợp lệ (kèm khoảng Wilson), rồi recall trên phishing và các điểm không phụ thuộc
ngưỡng (ROC-AUC, AP), cho tất cả, chỉ tiếng Anh và các ngôn ngữ khác. Ngưỡng của mọi detector được đọc từ đầu vào và
bằng đúng từng bit giá trị trong manifest IAP hoặc `validation_results.csv` của 1b; không ngưỡng hay model nào được
chọn trên dữ liệu ngoài. Tác giả E-PhishGen báo các detector đã train của họ chỉ đạt F1 0–0,73 trên bộ này trong khi
LLM zero-shot phần lớn vượt 0,8: bộ dữ liệu ưu ái detector kiểu LLM, nên đừng đọc nó như một điểm "bền vững" chung.
IAP được train chủ yếu trên tiếng Anh, nên lát `non_en` là ngoài phân phối ngôn ngữ cho cả hai detector. Không đặt các
số này chung bảng với số chép từ bài báo. PhishFuzzer (pha 3b) không được chấm ở đây.

## Kiểm tra ngoài trên PhishFuzzer (`phishfuzzer_test.py`)

Pha 3b (spec `_bmad-output/implementation-artifacts/spec-phishfuzzer-external-test.md`). Cùng hai detector đã đóng
băng như pha 3a (IAP `runs/2026-11-08_baseline_v6_local`, 9 classifier ở ngưỡng `run_manifest`, MLP chính; E-PhishGen
1b fit lại như 3a, ngưỡng validation 1b, MLP chính), chấm trên PhishFuzzer (DataPhish/PhishFuzzer commit `2dd52fd`,
giấy phép **CC BY-NC 4.0**: chỉ dùng phi thương mại, phải trích dẫn Toth, Gruschka, Bisztray, "The Phish, The Spam,
and The Valid", CYBERSEC 2026). Khác E-PhishLLM, PhishFuzzer có seed do người thu thập kèm Sender và danh sách URL
thật, một lớp Spam riêng và 6 bản LLM viết lại mỗi seed, nên đo được IAP và E-PhishGen trên thư người thật chưa thấy,
trên spam (ngoài phạm vi nhãn của cả hai) và khi bị viết lại. PhishFuzzer không bao giờ vào train, chọn ngưỡng hay
chọn model. `phishfuzzer_test.py` import `external_test.py` và dùng lại các phép kiểm/hàm của nó, không sửa file đó.

```powershell
.venv311/Scripts/python.exe download_phishfuzzer.py                     # hoặc --source <thư mục chứa hai file JSON>
.venv311/Scripts/python.exe phishfuzzer_test.py --list-scope            # số bản ghi theo nguồn/loại/phạm vi, không cần model
.venv311/Scripts/python.exe phishfuzzer_test.py --output runs/<YYYY-MM-DD>_external_test/phishfuzzer [--workers 4]
```

- `download_phishfuzzer.py` tải hai file JSON ở gốc repo từ raw.githubusercontent.com tại commit
  `2dd52fdc47589b15d8e2a35a1aa6e9e8bd68aae5`, ghim byte của git blob: `PhishFuzzer_emails_original_seed_v1.json`
  (8.218.997 byte, SHA-256 `394d542e…0765`) và `PhishFuzzer_emails_entity_rephrased_v1.json` (48.159.145 byte,
  SHA-256 `62f9c123…275d`). Ghi qua `.part` vào `external/phishfuzzer/` (git bỏ qua, không commit) kèm `manifest.json`
  (repo, commit, giấy phép, trích dẫn, URL/hash/kích thước/ngày lấy và SHA-1 git blob của từng file). File đã có thì
  chỉ kiểm lại offline, không gửi request; `--source <thư mục>` nhập bản sao có sẵn qua đúng phép kiểm đó; sai hash
  hoặc kích thước thì exit 2 nêu tên file. `phishfuzzer_test.py` kiểm lại hash rồi mới đọc dữ liệu, chỉ như JSON.
- `phishfuzzer_test.py` chạy bằng `.venv311` (nltk cho E-PhishGen; `getaddresses`/`parseaddr` strict cho khoá dedup và
  cho cách đọc Sender) và tự chạy lại dưới `PYTHONHASHSEED=0`. Mặc định đọc `external/phishfuzzer`, export
  `runs/2026-11-08_features_v6`, run IAP và run 1b như 3a.

**Phạm vi theo Source của seed** (biến thể có Source riêng "Synthetic Entity-Seed Expansion 2026", nên luôn xét theo
seed qua `Original_ID`; Source lạ thì dừng):

| Seed | Số seed | Chấm | Biến thể |
| --- | --- | --- | --- |
| Manual | 103 phishing, 102 hợp lệ, 95 spam | lát `manual_seed` (spam Manual cũng vào lát `spam`) | 1.800 biến thể, lát `rephrased` |
| Warranted* (05-2023, 06-2023, WarrantedSpamDataset) | 842 spam | lát `spam` (`warranted`) | không chấm (`variant_out_of_scope`) |
| Spam Archive 2024-12 / 2025-06 | 121 spam | lát `spam` (`spam_archive`) | không chấm (`variant_out_of_scope`) |
| Nazario, CEAS_08, SpamAssassin.csv, spam_assassin.csv, Kaggle SpamAssasin.csv | 2.037 | loại (`source_out_of_scope`): trùng nguồn train của IAP hoặc nguồn gốc không rõ | loại (`source_out_of_scope`) |

**Email và biến thể.** Mỗi bản ghi thành một `.eml` tối thiểu như 3a (compat32, Subject mã hoá RFC 2047 khi không phải
ASCII, `text/plain; charset="utf-8"`, body UTF-8 8-bit), theo hai trục:

| Biến thể | Vai trò | Cách dựng |
| --- | --- | --- |
| `urls` | URL, **chính** | Các mục trong trường `URL` chưa là chuỗi con của Body được thêm sau một dòng trống, mỗi URL một dòng, không lặp (URL Manual phần lớn chỉ nằm trong `URL`) |
| `body_only` | URL, chẩn đoán | Body nguyên trạng |
| `sender` | header, **chính** | `From` = Sender (tên hiển thị không ASCII mã hoá RFC 2047), cùng `To`/`Date` cố định của 3a. Sender rỗng hoặc mà `email.utils.parseaddr` strict không ra địa chỉ ASCII có `@` (ví dụ có dấu phẩy trong tên, `a@b<c@d>`, chỉ có tên) thì dùng người gửi cố định của 3a; số dòng mỗi loại ghi trong `sender_status` |
| `bare` | header, chẩn đoán | Chỉ `Subject`, `MIME-Version`, `Content-Type` |

`body_only`+`bare` so được với `strip`+`bare` của 3a. Tên file đính kèm (`File`) **không** được dựng thành đính kèm
MIME (sai khác ghi trong manifest), nên feature đính kèm của IAP không thấy đính kèm nào; các header thật khác
(Received, Message-ID, Reply-To, kết quả xác thực) đều thiếu. Field của E-PhishGen phải giống hệt giữa hai biến thể
header (khác thì từ chối).

**Loại trùng trước khi chấm** (theo thứ tự; mỗi dòng bị loại ghi trong `excluded.csv` với lý do): `exact_iap` (khoá
dedup của biến thể bất kỳ trùng `_dedup_key` của export), `near_iap` (shingle 8 token, **cả hai phía token hoá bằng
chính bộ làm sạch của export** `pipeline_cache._process` → `_clean_text`, tách theo khoảng trắng; phía export là
`text_<split>.jsonl.gz` nguyên trạng; lấy tỉ lệ chứa lớn hơn của text `urls` và `body_only`; loại khi ≥ 0,8 trong
**một** text đã export), `seed_excluded` (biến thể của seed đã bị loại), `internal_duplicate` (cả bốn khoá dedup bằng
nhau; giữ dòng đầu, seed trước biến thể). Dòng dưới 8 token được giữ và đếm là `near_check_skipped`.

**Kiểm tái lập trước khi ghi bất kỳ điểm nào của dữ liệu ngoài** đúng như 3a (`external_test.run_checks`,
`refit_and_score`, `compare_reference`): hash tĩnh, 200 email test trích lại có 134 cột kỹ thuật khớp trong 1e-5 và
nhãn MLP giống hệt, 9 ma trận nhầm lẫn; điểm test E-PhishGen fit lại lệch ≤ 1e-6 với nhãn giống hệt. Sai thì exit 2 và
ghi `reproduction_mismatch.csv`. Năm bước `prepare`, `checks`, `ephishgen`, `iap`, `metrics` chạy tiếp khi
`run_config.json` khớp hoàn toàn; `run_config.json` khoá hash hai file dữ liệu, export, run IAP, run 1b, quy tắc phạm
vi, biến thể, tham số loại trùng/dung sai, hash code (`phishfuzzer_test.py`, `download_phishfuzzer.py`,
`external_test.py`, `download_ephishllm.py`, `ephishgen_iap.py`, `ephishgen_baseline.py`, `evaluate.py`,
`preprocess.py`, `pipeline_cache.py`, `train.py`, `load_data.py`, `replicate_ephishgen.py`), `PYTHONHASHSEED` và phiên
bản thư viện.

| File | Nội dung |
| --- | --- |
| `emails.zip` | `.eml` của mọi dòng trong phạm vi × 4 biến thể (`<No.>_<url>_<header>.eml`) |
| `rows.csv` | Mỗi dòng trong phạm vi: kind (`seed`/`rephrased`), `Original_ID`, Type, họ nguồn, ngôn ngữ, `Entity_Type`/`Length_Type`, số URL trong danh sách và đã thêm, `sender_status`, số shingle, tỉ lệ chứa lớn nhất, giữ hay bị loại |
| `excluded.csv` | Mọi bản ghi bị loại (kể cả ngoài phạm vi): `reason`, biến thể khớp, tỉ lệ chứa, RecordId/Source/split IAP khớp, dòng đầu mà nó trùng, lý do của seed |
| `reproduction_*.csv`, `scores_iap.npz`, `scores_ephishgen.npz`, `scores.csv.gz` | Như 3a, khoá theo `No.` và biến thể `url`/`header` |
| `results.csv` | Detector × Model × url × header × Slice/Subslice × Language (`all`, `en`): FPR trên Valid và recall trên Phishing kèm khoảng Wilson 95%, precision, F1, ROC-AUC, AP (chỉ Phishing ∪ Valid, khi có cả hai lớp); `spam_flag_rate` (spam bị gắn cờ phishing) kèm khoảng Wilson, **không bao giờ gộp vào FPR**; với lát `rephrased`: `seed_agreement` (tỉ lệ biến thể có nhãn bằng nhãn của chính seed của nó, cùng detector/model/biến thể email). Lát: `manual_seed`; `spam` (`all`, `manual`, `warranted`, `spam_archive`); `rephrased` (`all`, `entity:well_known`/`fabricated`, `length:short`/`medium`/`long`) |
| `results_primary.csv` | IAP MLP và E-PhishGen MLP trên `urls`+`sender`, mọi lát |
| `manifest.json` | Trạng thái, cấu hình, phạm vi và số loại theo lý do, `sender_status`, ngưỡng, bản ghi từng bước, sai khác, hash output |

**Run tham chiếu `runs/2026-12-01_external_test/phishfuzzer`** (ngày 2026-12-01, khoảng 29 phút với 4 worker:
`prepare` 1 phút, `checks` 9 phút, `ephishgen` 17 phút, `iap` 2,5 phút; `status` `complete`). Kiểm tái lập: IAP 200/200
email đạt (feature kỹ thuật lệch 0,0, Doc2Vec lệch tới 0,018 như 3a, không chặn), 0 nhãn đổi ở cả 9 classifier, 9/9 ma
trận nhầm lẫn khớp; E-PhishGen fit lại lệch lớn nhất 4,4e-16, 0 nhãn khác. Phạm vi: 1.263 seed và 1.800 biến thể được
dựng; giữ 3.001 dòng (seed Manual 101 phishing, 102 hợp lệ, 94 spam; lát spam 1.016 = 94 Manual + 803 Warranted + 119
Spam Archive; 1.782 biến thể = 606 phishing, 612 hợp lệ, 564 spam). Bị loại: 42 `internal_duplicate` (39 seed
Warranted trùng một seed Warranted khác, 1 seed Spam Archive trùng một seed Spam Archive khác, 1 seed spam và 1 seed
phishing Manual trùng một seed Manual khác), 2
`near_iap` (seed phishing Manual 82 chứa 0,89 trong một email `phishing_pot` của validation; seed Spam Archive 2194
chứa 0,97 trong một email `phishing_pot` của train), 18 `seed_excluded`, không dòng nào `exact_iap`. Lưu ý: 51 seed
Warranted còn giữ có tỉ lệ chứa 0,5–0,8 với một email train của IAP (cao nhất 0,797), nên lát `spam:warranted` không
hoàn toàn ngoài phân phối. Sender không parse được: 36 dòng đã dựng (23 seed, 13 biến thể), trong đó 35 dòng còn giữ
(22 seed, 13 biến thể); Sender rỗng: 6 biến thể (đều còn giữ). Các dòng này dùng người gửi cố định; 69 dòng (đã dựng,
đều còn giữ) có tên mã hoá RFC 2047.

Số chính (`urls`+`sender`, model chính, mọi ngôn ngữ; ngưỡng IAP MLP là 0,0167 của validation):

| Lát | IAP MLP | E-PhishGen MLP |
| --- | --- | --- |
| `manual_seed` FPR (Valid, n = 102) | 0,863 [0,783; 0,916] | 0,676 [0,581; 0,759] |
| `manual_seed` recall (Phishing, n = 101) | 0,931 [0,864; 0,966] | 0,733 [0,639; 0,809] |
| `manual_seed` ROC-AUC / AP | 0,716 / 0,770 | 0,531 / 0,547 |
| `spam` spam_flag_rate (n = 1.016) | 0,595 [0,565; 0,625] | 0,459 [0,428; 0,489] |
| … manual / warranted / spam_archive | 0,670 / 0,540 / 0,908 | 0,404 / 0,426 / 0,723 |
| `rephrased` FPR (n = 612) / recall (n = 606) | 0,866 / 0,916 | 0,863 / 0,888 |
| `rephrased` ROC-AUC / seed_agreement | 0,727 / 0,805 | 0,534 / 0,738 |

Cách đọc: trên thư hợp lệ do người thu thập (nhiều thư là thông báo giao dịch, bảo mật, gia hạn dịch vụ; 15 thư tiếng
Na Uy/Hungary), cả hai detector gắn cờ phần lớn thư hợp lệ ở ngưỡng validation của mình; IAP vẫn xếp hạng tốt hơn ngẫu
nhiên (ROC-AUC 0,72), còn E-PhishGen gần như ngẫu nhiên (0,53; không model E-PhishGen nào vượt 0,531 trên seed Manual).
Tiếng Anh không khác nhiều (IAP MLP `en`: FPR 0,851, recall 0,922, ROC-AUC 0,719). Chẩn đoán cho thấy IAP dựa vào URL
và Sender: trên seed Manual, `body_only`+`bare` cho IAP MLP FPR 0,618, recall 0,475, ROC-AUC 0,399 (dưới ngẫu nhiên),
thêm riêng URL (`urls`+`bare`) cho ROC-AUC 0,616, thêm riêng Sender (`body_only`+`sender`) 0,590, cả hai 0,716;
E-PhishGen gần như không đổi theo trục URL (`body_only`+`bare`: FPR 0,686, recall 0,743, ROC-AUC 0,529). So với
`strip`+`bare` của 3a (IAP MLP `en`: FPR 0,048, recall 0,324), `body_only`+`bare` trên seed Manual tiếng Anh cho IAP MLP
FPR 0,598 và recall 0,422. Đây chỉ là quan sát: hai tập khác nhau cả về thành phần thư, cách xử lý placeholder và cỡ
mẫu, nên không quy được chênh lệch FPR cho việc thư do người hay LLM viết. Spam bị gắn cờ phishing nhiều (IAP 0,60, E-PhishGen 0,46; Spam Archive 2024–2025 tới 0,91 với IAP), báo
riêng, không tính vào FPR. Khi bị LLM viết lại, nhãn của IAP MLP giữ như seed ở 80,5% biến thể, E-PhishGen 73,8%.
Khoảng Wilson của lát `rephrased` và các sub-slice của nó coi 6 biến thể của cùng một seed là độc lập nên hẹp hơn thực
tế, còn `seed_agreement` gộp chung biến thể Phishing, Valid và Spam. Các
classifier IAP khác đổi điểm làm việc chứ không cứu được tình hình (ví dụ AdaBoost FPR 0,137 nhưng recall 0,257; KNN
FPR 0,451, recall 0,653). Mẫu nhỏ (khoảng 100 thư mỗi lớp seed, biến thể của cùng seed không độc lập): đọc khoảng
Wilson, đừng đọc chữ số thứ ba. Không đặt các số này chung bảng với số chép từ bài báo PhishFuzzer (họ chấm LLM, ba
lớp, phạm vi khác).

## Baseline DistilBERT trên split IAP (`distilbert_baseline.py`)

Pha 4a (spec `_bmad-output/implementation-artifacts/spec-distilbert-baseline.md`): fine-tune `distilbert-base-uncased`
làm baseline chỉ dùng văn bản, mạnh hơn TF-IDF, trên **đúng** split v6 (cùng dòng train/validation/test với IAP và
1b), để kiểm xem feature kỹ thuật của IAP có thêm giá trị so với một transformer hiện đại hay không.

```powershell
.venv/Scripts/python.exe download_distilbert.py
.venv/Scripts/python.exe distilbert_baseline.py --output runs/2026-12-01_distilbert
```

- **Trọng số**: `download_distilbert.py` tải đúng 5 file (`config.json`, `vocab.txt`, `tokenizer.json`,
  `tokenizer_config.json`, `model.safetensors`) của `distilbert/distilbert-base-uncased` tại commit
  `12040accade4e8a0f71eabdb258fecc2e7e948be` vào `external/distilbert/` (git bỏ qua, không commit), kiểm kích thước
  và SHA-256 ghim trong script (SHA-256 của `model.safetensors` là oid LFS do huggingface.co công bố; 4 file còn lại
  khớp git blob SHA-1 của API lúc ghim). File đã có thì kiểm lại offline, không gửi request; thư mục có file lạ (ví
  dụ `pytorch_model.bin`) bị từ chối. Mỗi lần chạy, `distilbert_baseline.py` kiểm lại thư mục rồi mới nạp bằng
  `local_files_only=True`, `use_safetensors=True` (không pickle). Sai một file thì exit 2, nêu tên file, không train.
- **Văn bản**: `subject + "\n\n" + body` lấy từ `fields_<split>.jsonl.gz` của run 1b
  (`runs/2026-11-24_ephishgen_tfidf`, đã đọc lại từ email thô, hash ghim trong manifest 1b, thẳng hàng RecordId với
  export). Subject và body đều trống thì là chuỗi rỗng (`[CLS] [SEP]`), vẫn giữ và được đếm. Cắt phần đầu còn 512
  token. Surrogate lẻ (byte header 8-bit) được thay bằng U+FFFD (normalizer của BERT xoá ký tự này). Để tokenize
  nhanh, văn bản dài được cắt tại khoảng trắng trước ký tự thứ 16.384; nếu phần đầu không đủ 510 token thì tokenize
  lại cả văn bản, nên kết quả giống hệt `tokenizer(text, truncation=True, max_length=512)` (test kiểm, và 3.300 email
  validation thật cho 0 khác biệt).
- **Train**: PyTorch thuần (không Trainer/accelerate), fp16 autocast, AdamW lr 3e-5, weight decay 0,01 (trừ bias và
  LayerNorm), warmup tuyến tính 6% rồi giảm tuyến tính về 0, clip gradient 1,0, batch 16, 2 epoch, loss cross-entropy
  không trọng số. Seed 42 cho Python, NumPy, torch; thứ tự xáo và RNG torch của epoch k seed bằng 42 + k để chạy tiếp
  được từ đầu epoch. Kernel GPU (cuDNN/cuBLAS, fp16) không tất định: chạy lại cho điểm gần giống chứ không giống từng
  bit, và không có độ dao động theo seed.
- **Chỉ validation chọn**: epoch có AP validation cao nhất (hoà thì epoch sớm hơn), rồi ngưỡng bằng
  `evaluate.select_threshold` trên điểm validation của epoch đó (recall lớn nhất với precision ≥ 0,9, như IAP và 1b).
  Điểm là xác suất lớp 1 (softmax = sigmoid(logit₁ − logit₀)). Test được chấm **một lần** bằng checkpoint đã chọn.
- **Đối tác so sánh trên cùng 78.398 dòng test**: MLP của IAP (`runs/2026-11-08_baseline_v6_local`, chấm lại trên
  `data_X_test.npy` ở ngưỡng `run_manifest`, TN/FP/FN/TP phải khớp `evaluation_results.csv` của run đó) và MLP
  E-PhishGen 1b (`test_scores.csv.gz` ở ngưỡng validation 1b). RecordId hoặc nhãn test của run IAP khác export thì
  điểm DistilBERT vẫn được giữ, nhưng `comparison_to_iap.csv` và `paired_tests.csv` không được ghi, `status:
  comparison_refused` kèm lý do, exit 2.
- **Kiểm đầu vào trước khi ghi bất kỳ file nào** (exit 2): hash metadata của export, manifest 1b hoàn tất với
  LinearSVC đạt, file fields và điểm 1b khớp hash, điểm 1b thẳng hàng RecordId test, mọi artifact IAP khớp
  `run_manifest`, chữ ký tiền xử lý, trọng số khớp ghim, có CUDA (`--allow-cpu` chỉ cho test). Thứ tự RecordId của
  fields được kiểm khi tokenize, trước khi train.
- **Chạy tiếp ở mức bước** qua sidecar có hash: `tokens/<split>.npz` + `.json`, `checkpoints/epoch_<k>.safetensors`
  + `.json`, `checkpoints/resume_state.safetensors` + `.json` (trạng thái AdamW và GradScaler sau epoch chưa cuối,
  safetensors + JSON, không pickle; xoá khi mọi epoch xong), `scores/validation_epoch_<k>.npz`, `scores/test.npz`.
  Sidecar bị sửa thì exit 2. `run_config.json` khoá đường dẫn và hash export, 1b, IAP, ghim trọng số,
  hyper-parameter, thiết bị (tên GPU), hash code (`distilbert_baseline.py`, `download_distilbert.py`,
  `block_ablation.py`, `dataset_ablation.py`, `ephishgen_iap.py`, `external_test.py`, `replicate_ephishgen.py`,
  `evaluate.py`, `train.py`, `preprocess.py`, `pipeline_cache.py`), phiên bản thư viện (torch, CUDA, cuDNN,
  transformers, tokenizers, safetensors…) và `PYTHONHASHSEED` (script tự chạy lại dưới `PYTHONHASHSEED=0`); khác
  thì exit 2. File `lock` còn sót (tiến trình trước bị ngắt) phải xoá tay.

| File | Nội dung |
| --- | --- |
| `epochs.csv` | Mỗi epoch: loss train, AP/ROC-AUC/loss validation, ngưỡng và precision/recall validation, hash checkpoint |
| `validation_results.csv`, `evaluation_results.csv`, `evaluation_by_source.csv` | Layout của 1b: quyết định ngưỡng trên validation; số liệu test tổng (kèm số liệu của argmax, cột `@predict`) và theo nguồn |
| `validation_scores.csv.gz`, `test_scores.csv.gz` | `RecordId`, `Source`, `Class`, `DistilBERT` (xác suất), `DistilBERT_margin` (logit₁ − logit₀) của epoch đã chọn |
| `comparison_to_iap.csv` | Layout của 1b: precision/recall/F1/FPR của DistilBERT cạnh MLP IAP, tổng (`Source = ALL`) và theo nguồn |
| `paired_tests.csv` | DistilBERT − MLP IAP và DistilBERT − MLP E-PhishGen cho ROC-AUC, AP, Recall, FPR: khoảng 95% từ 1.000 lần bootstrap cặp theo cụm `_group` của test (seed 0, helper `cluster_weights`/`WeightedArm`/`mcnemar_exact` của `block_ablation.py`) và p McNemar chính xác |
| `selected_model/` | `model.safetensors` (checkpoint đã chọn) và `config.json` của model 2 lớp |
| `run_config.json` | Cấu hình đã khoá, thống kê token, các epoch, epoch và ngưỡng đã chọn, trạng thái (`running`, `complete`, `comparison_refused`, `refused`, `failed`), hash output |

Cách đọc `paired_tests.csv`: `Delta` = DistilBERT − đối tác, mỗi arm ở ngưỡng validation của chính nó. Với ROC-AUC, AP
và Recall, `Delta` dương nghiêng về DistilBERT; với FPR, `Delta` âm mới nghiêng về DistilBERT. `McNemar-p` giống hệt
nhau trên bốn dòng của cùng một đối tác, coi các dòng là độc lập nên lạc quan hơn khoảng bootstrap theo cụm. Khoảng tin
cậy chỉ phản ánh dao động do lấy mẫu tập test (model và ngưỡng cố định), chưa hiệu chỉnh so sánh bội.

**Run tham chiếu `runs/2026-12-01_distilbert`** (1/12/2026, RTX 3060 Laptop 6 GB, khoảng 2 giờ 45 phút: tokenize
9 phút, mỗi epoch train khoảng 72 phút và chấm validation 3,6 phút; `status: complete`). Bị cắt ở 512 token: 26,4%
email train, 28,2% validation, 27,5% test. Không có surrogate lẻ. Epoch 2 được chọn (AP validation 0,99868 so với
0,99801 của epoch 1, dù loss validation tăng từ 0,0215 lên 0,0242). Ngưỡng 0,000154 (precision validation 0,9026,
recall 0,9976). MLP IAP chấm lại trên `data_X_test` cho đúng TN/FP/FN/TP của run IAP (63.854/1.496/30/13.018).
Thư mục run khoảng 990 MB (git bỏ qua): `checkpoints/` 511 MB (checkpoint của cả hai epoch), `selected_model/`
256 MB (bản sao checkpoint đã chọn), `tokens/` 215 MB.

| Model (78.398 dòng test, 13.048 dương) | Recall | FPR | Precision | ROC-AUC | AP | FN | FP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DistilBERT (văn bản) | 0,9985 | 0,0232 | 0,8956 | 0,99974 | 0,99894 | 20 | 1.519 |
| MLP IAP (Doc2Vec + 134 feature) | 0,9977 | 0,0229 | 0,8969 | 0,99945 | 0,99769 | 30 | 1.496 |
| MLP E-PhishGen 1b (TF-IDF) | 0,9544 | 0,0224 | 0,8949 | 0,99544 | 0,98281 | 595 | 1.463 |

- **So với MLP IAP:** ở ngưỡng làm việc hai model không phân biệt được: Recall +0,0008 [−0,0004; 0,0019], FPR
  +0,0004 [−0,0018; 0,0023], McNemar p = 0,80 (1.079 dòng chỉ DistilBERT đúng, 1.092 dòng chỉ IAP đúng). Về xếp hạng,
  DistilBERT nhỉnh hơn một chút, khoảng tin cậy không chứa 0: ROC-AUC +0,00029 [0,00005; 0,00059], AP +0,0013
  [0,0005; 0,0021]. Như vậy, trong cùng phân phối, một transformer chỉ đọc văn bản đạt tới mức của IAP. Thí nghiệm
  này **không** ủng hộ nhận định rằng feature kỹ thuật của IAP thêm giá trị so với văn bản khi đối thủ là một
  transformer đã fine-tune. IAP train và chấm không cần GPU; thời gian train và suy luận của hai bên chưa được so
  trên cùng một máy.
- **So với MLP E-PhishGen:** DistilBERT tốt hơn rõ ràng ở cùng FPR: Recall +0,044 [0,037; 0,052], ROC-AUC +0,0043
  [0,0036; 0,0051], AP +0,016 [0,013; 0,019], FPR +0,0009 [−0,0006; 0,0024], McNemar p = 2,6e-23.
- **Theo nguồn** (`comparison_to_iap.csv`): FPR của DistilBERT thấp hơn IAP trên CEAS (0,027 so với 0,051; n 3.359),
  SpamAssassin, TREC 2005/2006/2007, nhưng cao hơn trên Enron (`enron` 0,024 so với 0,020; `Enron.csv` 0,009 so với
  0,003) và Ling (`Ling.csv` 0,015 so với 0,004; n 468). FN của DistilBERT nằm ở EPVME (13), malspam (5), Nazario
  `phishing3.mbox` (1) và Phishing Pot (1).
- Ở luật argmax (`@predict`, ngưỡng 0,5, không chọn trên validation) DistilBERT cho precision 0,988, recall 0,983,
  FPR 0,0024. Điểm làm việc khác hẳn; số chính vẫn là ngưỡng chọn trên validation.
- Đây là kết quả trong cùng phân phối, một seed, GPU không tất định. Nó không nói gì về khả năng chuyển sang nguồn
  mới. Không đặt các số này chung bảng với số chép từ bài báo.

## DistilBERT đóng băng trên tập ngoài (`distilbert_external.py`)

Pha 4a-ext (spec `_bmad-output/implementation-artifacts/spec-distilbert-external-test.md`): chấm DistilBERT của 4a
(`runs/2026-12-01_distilbert`, `selected_model/`, ngưỡng validation 0,000154 trong `run_config.json` của run đó) trên
đúng các dòng giữ lại và đúng các file `.eml` trong `emails.zip` của run 3a (E-PhishLLM) và 3b (PhishFuzzer), đặt
cạnh MLP của IAP và MLP E-PhishGen lấy từ output của chính hai run đó. Dữ liệu ngoài không bao giờ dùng để chọn ngưỡng,
epoch hay model; không lọc lại dòng, không đổi lát.

```powershell
.venv/Scripts/python.exe distilbert_external.py --output runs/<YYYY-MM-DD>_distilbert_external [--workers 4]
```

- **Văn bản**: `subject + "\n\n" + body` đọc từ từng `.eml` bằng `ephishgen_iap.extract_fields`, đúng field mà
  E-PhishGen đã đọc ở 3a/3b, rồi `compose`/`encode_texts`/`predict_margins` của `distilbert_baseline.py` (không sửa),
  cắt phần đầu 512 token. DistilBERT không thấy From/To/Date, nên mỗi biến thể placeholder (3a) hoặc URL (3b) được
  chấm một lần rồi chép sang hai biến thể header; field phải giống hệt giữa các biến thể header, khác thì exit 2. Field
  được đọc bằng `.venv` ở gốc (Python 3.11.2), còn 3a/3b chạy bằng `.venv311`; `extract_fields` chỉ đọc Subject và
  body, và phép kiểm giống hệt giữa header (biến thể sender của 3b có địa chỉ From thật) sẽ lộ ra nếu cách parse địa chỉ
  ảnh hưởng. Một SHA-256 trên mọi subject/body đã trích của mọi dòng giữ lại và mọi biến thể trục của cả hai tập giống
  hệt nhau giữa `.venv` (3.11.2) và `.venv311` (3.11.16): `96218862…2cf8`.
- **Kiểm đầu vào trước khi ghi bất kỳ file nào** (exit 2, nêu tên file): run 4a `status: complete`,
  `selected_model/model.safetensors` và `config.json`, `tokens/test.npz`, `scores/test.npz`, `test_scores.csv.gz`
  khớp hash đã ghi, trọng số ghim giống lúc train, `transformers`, `tokenizers` (và `torch` nếu run 4a có ghi) đang
  cài đúng phiên bản trong `libraries` của run 4a (token dữ liệu ngoài được tạo lại bằng thư viện đang cài); manifest 3a/3b `status: complete`, đúng tập, MLP là model chính của
  cả hai detector, `emails.zip`, `rows.csv`, `scores.csv.gz`, `results.csv` khớp `outputs_sha256`; thư mục trọng số
  (`download_distilbert.verify_folder`); có CUDA (`--allow-cpu` chỉ cho test).
- **Kiểm tái lập trước khi chấm dữ liệu ngoài**: chấm lại 78.398 dòng test v6 từ `tokens/test.npz` của 4a bằng cùng
  `predict_margins` trên CUDA; phải 0 nhãn đổi ở ngưỡng so với `scores/test.npz` (ghi |Δmargin| lớn nhất). Sai thì
  ghi `reproduction_mismatch.csv`, không chấm gì, exit 2.
- **Số liệu**: 3a dùng `external_test.rate_metrics` trên `SLICES` × 4 biến thể; 3b dùng
  `phishfuzzer_test.slice_metrics` trên `SLICES` × `LANGUAGES` × 4 biến thể, `seed_agreement` so với điểm seed của
  chính DistilBERT. Kiểm cặp chỉ trên biến thể chính (3a strip+bare, 3b urls+sender): DistilBERT − MLP IAP và
  DistilBERT − MLP E-PhishGen cho ROC-AUC, Recall, FPR, khoảng 95% từ 1.000 lần bootstrap (seed 0, `paired_tests` của
  `distilbert_baseline.py` với helper của `block_ablation.py`, cùng các lần bốc cho mọi arm, mỗi arm ở ngưỡng của nó)
  và p McNemar chính xác. 3a lát `all`, `en`, `non_en`, bốc lại từng email; 3b lát `manual_seed` và `rephrased`
  (Language `all`), chỉ dòng Phishing và Valid, bốc lại theo cụm seed (`Original_ID`, seed là cụm của chính nó).
  Trước khi kiểm cặp, FPR/recall/ROC-AUC của mỗi arm tính lại từ điểm phải bằng ô tương ứng của `results.csv`.
- **Chạy tiếp theo thư mục con của từng tập** qua sidecar có hash (`tokens/<biến thể>.npz` + `.json`,
  `scores/<biến thể>.npz` + `.json`, `dataset.json` liệt kê hash mọi file của tập; `reproduction_test.npz` + `.json` ở
  gốc). Tập đã xong thì bỏ qua; file bị sửa thì exit 2. `run_config.json` khoá đường dẫn và hash của run 4a, 3a, 3b,
  ghim trọng số, tham số suy luận, thiết kế kiểm cặp, thiết bị, hash code (`distilbert_external.py` và mọi module dự án
  nó import: `distilbert_baseline.py`, `download_distilbert.py`, `external_test.py`, `phishfuzzer_test.py`,
  `download_ephishllm.py`, `download_phishfuzzer.py`, `ephishgen_iap.py`, `ephishgen_baseline.py`,
  `replicate_ephishgen.py`, `block_ablation.py`, `dataset_ablation.py`, `evaluate.py`, `train.py`, `preprocess.py`,
  `pipeline_cache.py`, `load_data.py`), phiên bản thư viện/CUDA và `PYTHONHASHSEED` (tự chạy lại dưới
  `PYTHONHASHSEED=0`); khác thì exit 2. File `lock` còn sót phải xoá tay.

| File (trong `ephishllm/` và `phishfuzzer/`) | Nội dung |
| --- | --- |
| `scores.csv.gz` | Mỗi dòng giữ lại × biến thể, cùng thứ tự và cột khoá với `scores.csv.gz` của 3a/3b, thêm `DistilBERT` (xác suất) và `DistilBERT_margin` |
| `results.csv`, `results_primary.csv` | Layout của 3a/3b cho DistilBERT (`Detector = Model = DistilBERT`); bản chính là biến thể chính |
| `comparison.csv` | Mỗi biến thể × lát: mọi cột số liệu của `results.csv` cho DistilBERT, `IAP_MLP` và `EPhishGen_MLP` cạnh nhau (giá trị đối tác chép nguyên từ `results.csv` của 3a/3b, được đọc lại và so từng ô sau khi ghi), cùng `Delta_<đối tác>_<FPR/recall/ROC-AUC>` |
| `paired_tests.csv` | Kiểm cặp như trên, kèm `n`, `n_legitimate`, `n_phishing`, `Unit`, `Clusters`, số dòng chỉ một bên đúng |
| `dataset.json` | Thống kê token, sidecar điểm, số ô đối tác đã so, bản chính, hash mọi file của tập |

**Run tham chiếu `runs/2026-12-01_distilbert_external_r2`** (1/12/2026, RTX 3060 Laptop, khoảng 6 phút, trong đó
kiểm tái lập 228 giây; `status: complete`). Run này thay cho `runs/2026-12-01_distilbert_external` (cùng điểm, nhưng
code đã đổi sau đó nên hash code của nó không còn khớp; giữ nguyên, không sửa). Kiểm tái lập: 0 nhãn đổi, |Δmargin| lớn
nhất 0 (giống hệt từng bit trên cùng GPU). Cả 16.616 dòng 3a và 3.001 dòng 3b đều có điểm ở cả 4 biến thể; 1.056 (3a)
và 4.576 (3b) ô đối tác của `comparison.csv` bằng đúng ô của `results.csv`. Bị cắt ở 512 token: 3 email 3a, 745 (urls)
và 694 (body_only) dòng 3b.

Biến thể chính, ngưỡng validation; mỗi ô là DistilBERT / MLP IAP / MLP E-PhishGen, trong ngoặc là khoảng Wilson 95%
của DistilBERT (của đối tác xem `comparison.csv`):

| Lát | n | FPR | Recall | ROC-AUC |
| --- | --- | --- | --- | --- |
| 3a `en` | 5.506 hợp lệ, 5.996 phishing | 0,523 [0,509; 0,536] / 0,048 [0,042; 0,054] / 0,347 [0,334; 0,359] | 0,894 [0,886; 0,902] / 0,324 [0,312; 0,336] / 0,840 [0,830; 0,849] | 0,855 / 0,781 / 0,860 |
| 3a `non_en` | 2.892 hợp lệ, 2.222 phishing | 1,000 [0,999; 1,000] / 0,621 [0,603; 0,639] / 0,887 [0,875; 0,898] | 1,000 [0,998; 1,000] / 0,801 [0,784; 0,817] / 0,912 [0,900; 0,923] | 0,683 / 0,657 / 0,576 |
| 3a `all` | 8.398 hợp lệ, 8.218 phishing | 0,687 [0,677; 0,697] / 0,245 [0,236; 0,254] / 0,533 [0,522; 0,543] | 0,923 [0,917; 0,929] / 0,453 [0,442; 0,464] / 0,859 [0,852; 0,867] | 0,785 / 0,683 / 0,785 |
| 3b `manual_seed` | 102 hợp lệ, 101 phishing | 0,980 [0,931; 0,995] / 0,863 [0,783; 0,916] / 0,676 [0,581; 0,759] | 0,990 [0,946; 0,998] / 0,931 [0,864; 0,966] / 0,733 [0,639; 0,809] | 0,556 / 0,716 / 0,531 |
| 3b `rephrased` | 612 hợp lệ, 606 phishing (203 seed) | 0,990 [0,979; 0,995] / 0,866 [0,837; 0,891] / 0,863 [0,833; 0,888] | 0,987 [0,974; 0,993] / 0,916 [0,891; 0,935] / 0,888 [0,860; 0,911] | 0,527 / 0,727 / 0,534 |
| 3b `spam` (spam_flag_rate) | 1.016 spam | 0,989 [0,981; 0,994] / 0,595 [0,565; 0,625] / 0,459 [0,428; 0,489] | | |

Khoảng trong ngoặc của kiểm cặp dưới đây là bootstrap 95% của `paired_tests.csv` (Delta = DistilBERT − đối tác).

- **E-PhishLLM (3a): DistilBERT xếp hạng tốt hơn MLP IAP** (ΔROC-AUC `all` +0,103 [0,097; 0,109], `en` +0,075
  [0,067; 0,082], `non_en` +0,026 [0,008; 0,045]) **và ngang MLP E-PhishGen** (`all` +0,001 [−0,005; 0,007], `en`
  −0,004 [−0,011; 0,002]; riêng `non_en` tốt hơn, +0,107 [0,086; 0,128]). Chẩn đoán `link_url` (token kiểu link thành
  URL ở cả hai lớp): ROC-AUC `en` của DistilBERT 0,907, MLP IAP 0,870, MLP E-PhishGen 0,860.
- **PhishFuzzer (3b): DistilBERT xếp hạng kém hơn MLP IAP** (ΔROC-AUC `manual_seed` −0,160 [−0,241; −0,084],
  `rephrased` −0,200 [−0,271; −0,134]) **và ngang MLP E-PhishGen** (`manual_seed` +0,025 [−0,057; 0,105], `rephrased`
  −0,007 [−0,060; 0,049]); ROC-AUC của DistilBERT gần mức ngẫu nhiên. Lợi thế của IAP ở đây đến từ URL và Sender, thứ
  DistilBERT không đọc: ROC-AUC `manual_seed` của DistilBERT là 0,556 (urls) và 0,473 (body_only), còn MLP IAP ở
  body_only+bare (chỉ văn bản, như DistilBERT) là 0,399 (3b). Khi cả hai bên chỉ có văn bản, DistilBERT không kém hơn.
- **Trên cả hai tập, ngưỡng 4a 0,000154 lệch nặng: gắn cờ gần như mọi thứ.** `evaluate.select_threshold` chọn ngưỡng
  cho recall validation lớn nhất với ràng buộc precision validation ≥ 0,9, nên trên validation v6 ngưỡng xuống tới
  0,000154. Trên dữ liệu ngoài: 3a `non_en` FPR 1,000, PhishFuzzer FPR 0,98–0,99, spam bị gắn cờ 0,989,
  `seed_agreement` 0,967 chỉ vì gần như mọi email đều bị gắn cờ (IAP 0,805, E-PhishGen 0,738). Recall cao hơn mọi đối
  tác chỉ vì FPR cao hơn nhiều: 3a `en` Recall +0,570 [0,558; 0,583] và FPR +0,475 [0,461; 0,489] so với MLP IAP;
  Recall +0,055 [0,045; 0,065] và FPR +0,176 [0,159; 0,192] so với MLP E-PhishGen. Chẩn đoán tính từ
  `ephishllm/scores.csv.gz` và `phishfuzzer/scores.csv.gz` của run này (không phải số chính, ngưỡng không chọn trên dữ
  liệu này): trung vị xác suất của email hợp lệ 3a là 0,00018 (`en`) nhưng 0,9997 (`non_en`); ở luật argmax 0,5, 3a
  `en` FPR 0,111, recall 0,683, PhishFuzzer `manual_seed` FPR 0,941, recall 0,931.
- **McNemar** (nhãn ở ngưỡng của mỗi arm): 3a `all` so với IAP p = 0,087 (3.921 dòng chỉ DistilBERT đúng, 3.770 chỉ
  IAP đúng: lỗi đổi chỗ chứ không bớt), các so sánh 3a khác p ≤ 6,5e-9; 3b `manual_seed` p = 0,26 (IAP) và 0,60
  (E-PhishGen); 3b `rephrased` p = 0,0068 so với MLP IAP (54 dòng chỉ DistilBERT đúng, 87 chỉ IAP đúng) và 0,16 so với
  MLP E-PhishGen. McNemar coi các dòng là độc lập, nên lạc quan hơn bootstrap theo cụm `Original_ID` (6 biến thể của
  một seed không độc lập).
- Kết luận cho 4a: lợi thế văn bản của DistilBERT chuyển được sang E-PhishLLM (về xếp hạng) nhưng không sang
  PhishFuzzer, nơi IAP dựa vào URL và Sender; ngưỡng validation của DistilBERT không chuyển được ở cả hai. Một model, một
  seed, hai tập ngoài nhỏ và đặc thù (email do LLM viết). Không đặt các số này chung bảng với số chép từ bài báo.

## Chi phí triển khai (`deployment_cost.py`)

Spec `_bmad-output/implementation-artifacts/spec-deployment-cost.md`. Đo độ trễ, thông lượng, bộ nhớ, dung lượng
artifact của IAP MLP, IAP XGBoost (`runs/2026-11-08_baseline_v6_local`, ngưỡng run_manifest), MLP E-PhishGen (1b) và
DistilBERT (4a, CUDA fp16 autocast và CPU fp32), từ email thô đến điểm, trên cùng một mẫu cố định; thời gian train
chỉ lấy từ bản ghi có sẵn của các run.

```powershell
.venv311/Scripts/python.exe deployment_cost.py --output runs/<YYYY-MM-DD>_cost
```

- **Mẫu**: 1.000 dòng test của `runs/2026-11-08_features_v6` (`numpy.random.default_rng(0)`, không lặp, theo thứ tự
  export; 169 phishing, 831 hợp lệ, 7,3 MB thô, trung vị 2,0 KB), đọc lại từ file thô bằng
  `ephishgen_iap.iter_split_raw`; dòng nào không đọc được hoặc khác `_dedup_key` thì chỉ ghi `reread_failures.csv` và
  exit 2 trước khi đo. `sample.csv` ghi RecordId và SHA-256 của từng email thô; bản thân email thô chỉ nằm trong
  `_work/` lúc chạy rồi bị xoá.
- **Mỗi bộ phát hiện một tiến trình con riêng, chạy tuần tự** (PYTHONHASHSEED=0), nên bộ nhớ đỉnh là của riêng nó:
  IAP và E-PhishGen bằng `.venv311` (`--iap-python`), DistilBERT bằng `.venv` ở gốc (`--torch-python`, có torch).
  IAP đi đúng đường `pipeline_cache._process` + `baseline_feature_vector`, `IapVectorizer`, classifier (như web demo
  và kiểm tái lập 3a); E-PhishGen và DistilBERT đọc subject/body như `ephishgen_iap.extract_fields` (bỏ khoá dedup).
  Transformer + MLP của E-PhishGen được fit lại trên `fields_train` của 1b đúng như `external_test.refit_and_score`
  trong một tiến trình riêng và chuyển sang tiến trình đo qua pipe (không lưu pickle), nên bộ nhớ đo không gồm bước
  fit.
- **Đo**: mỗi email ở batch 1 được bấm giờ (`time.perf_counter`) theo ba bước parse/trích feature, vector hoá (Doc2Vec
  infer + scaler; TF-IDF; tokenize), chấm điểm, sau 50 email khởi động, 3 lần lặp trên cả mẫu (3.000 lần đo mỗi bước);
  thêm thông lượng theo lô (IAP/E-PhishGen cả mẫu một lô, DistilBERT lô 64), 3 lần lặp. Bộ nhớ: peak working set qua
  `GetProcessMemoryInfo` (ctypes, không psutil) và `torch.cuda.max_memory_allocated`, đọc sau pha batch 1 và
  sau pha lô.
- **Kiểm điểm tính lại** (`verification.csv`, phép kiểm có chặn sai thì exit 2 và không ghi bảng kết quả): 134 cột
  feature IAP trong 1e-5 của `data_X_test` và nhãn MLP/XGBoost giống nhãn của chính model trên vector đã lưu (Doc2Vec chỉ
  ghi lại, như 3a); điểm E-PhishGen trong 1e-6 của `scores/MLP.npz` 1b, nhãn giống hệt; nhãn DistilBERT CUDA giống 4a.
  Token DistilBERT so với `tokens/test.npz` của 4a, nhãn CPU, đường lô và tính lặp lại chỉ ghi lại.
- `run_config.json` ghi CPU, số nhân, RAM, GPU/driver/CUDA, nguồn điện và power plan, số luồng và phiên bản thư viện
  của từng tiến trình, hash đầu vào, hash code, `PYTHONHASHSEED`; chỉ ghi vào `--output` mới hoặc rỗng, không chạy
  tiếp. Không đo cùng lúc với việc nặng khác.

| File | Nội dung |
| --- | --- |
| `latency.csv` | Mỗi bộ phát hiện × thiết bị × bước (parse, vectorize, score, end_to_end): trung vị, p95, trung bình, lớn nhất (ms/email, batch 1, gộp 3 lần lặp), trung vị của từng lần lặp |
| `latency_per_email.csv.gz` | Thời gian từng bước của từng email ở từng lần lặp batch 1 (RecordId, Source, kích thước thô, bộ phát hiện/model/thiết bị); có trong `outputs_sha256` |
| `throughput.csv` | Thời gian theo lô (trung vị, min, max của 3 lần), email/giây, ms/email |
| `memory.csv` | Thời gian nạp (cold start), working set sau nạp, đỉnh working set sau nạp, sau pha batch 1 và cuối (gồm cả pha lô), đỉnh private bytes, bộ nhớ CUDA sau nạp, sau pha batch 1 và cuối; thêm dòng tiến trình fit lại E-PhishGen (không phải suy luận) |
| `artifacts.csv` | Byte của đúng các file cần khi suy luận, kích thước pickle trong bộ nhớ của E-PhishGen (không lưu), phân rã mảng của Doc2Vec |
| `training_time.csv` | Thời gian train từ bản ghi có sẵn, mỗi số kèm file nguồn và khoá; thiếu thì `not recorded`, nguồn không ghi hoàn tất (`status: complete`, với block ablation thêm `reproduces_reference: true`) thì `not recorded (source not complete)` |
| `verification.csv`, `sample.csv`, `logs/` | Phép kiểm (cột `Gated`), mẫu, log stderr của từng tiến trình con |

**Run tham chiếu `runs/2026-12-03_cost_r2`** (3/12/2026, khoảng 25 phút, `status: complete`, không chạy việc nặng nào
khác; Intel i7-11800H 8 nhân/16 luồng, 15,7 GB RAM, RTX 3060 Laptop 6 GB, driver 621.14, cắm điện, power plan High
performance). Run này thay cho `runs/2026-12-03_cost` (cùng mẫu và cùng kết quả kiểm, nhưng code trước bản vá review:
không có `latency_per_email.csv.gz`, không có đỉnh CUDA riêng cho pha batch 1; giữ nguyên, không sửa). Mọi phép kiểm có
chặn đạt: cột feature IAP sai lệch 0, 0 nhãn đổi cho MLP và XGBoost, E-PhishGen lệch 4,4e-16, 0 nhãn DistilBERT CUDA
đổi. `runs/2026-12-02_cost` (`status: verification_failed`, giữ nguyên) dừng vì token DistilBERT của một dòng khác 4a,
khi phép kiểm đó còn có chặn (xem lưu ý html.parser bên dưới).

Trình thông dịch và luồng (`run_config.json`, `workers.<tên>.environment`): IAP và E-PhishGen chạy Python 3.11.16
(`.venv311`), OpenBLAS và OpenMP 16 luồng, XGBoost `n_jobs=4`; DistilBERT (cả bước parse) chạy Python 3.11.2 (`.venv`),
torch 8 luồng. Mỗi email, batch 1 (`latency.csv` dòng `end_to_end`, 3.000 lần đo gộp; cột "lần 1" là trung vị của lần
lặp đầu, khi cache còn ấm sau 50 email khởi động); bộ nhớ và thời gian nạp từ `memory.csv`, dung lượng từ
`artifacts.csv`:

| Bộ phát hiện | Trung vị ms (lần 1) | p95 ms | Trung bình ms | Nạp (cold start) s | Đỉnh working set pha batch 1, MB | Đỉnh working set cuối (gồm pha lô), MB | File cần khi suy luận MB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| IAP MLP (CPU, 16 luồng BLAS) | 6,8 (7,0) | 49,1 | 20,0 | 3,0 | 823 | 839 | 506,7 |
| IAP XGBoost (CPU, `n_jobs=4`) | 8,2 (8,4) | 56,7 | 21,9 | 2,0 | 946 | 952 | 507,1 |
| E-PhishGen MLP (CPU, 16 luồng BLAS) | 4,2 (4,5) | 7,8 | 5,0 | 2,6 | 209 | 223 | 3,1 (pickle trong bộ nhớ, không lưu) |
| DistilBERT (CUDA, fp16) | 6,4 (6,6) | 12,5 | 7,7 | 12,2 | 1.375 (+ CUDA 368 cấp phát / 380 giữ chỗ) | 1.473 (+ CUDA 1.090 / 1.798) | 256,1 |
| DistilBERT (CPU fp32, torch 8 luồng) | 75,9 (76,0) | 164,8 | 87,1 | 6,2 | 1.129 | 3.328 | 256,1 |

Thông lượng (`throughput.csv`, trung vị 3 lần, hai chế độ khác nhau): IAP MLP 53 và XGBoost 53 email/giây, E-PhishGen
1.078 email/giây, mỗi lần là một lô cả 1.000 email; DistilBERT CUDA 352 và CPU 14 email/giây, chấm theo lô 64 (parse và
tokenize cả danh sách).

- **IAP tốn thời gian ở parse và Doc2Vec, không ở classifier**: trung vị parse/trích feature 2,4 ms, Doc2Vec + scaler
  3,7 ms, MLP 0,28 ms (XGBoost 0,58 ms). Đuôi dài đi theo kích thước email (`latency_per_email.csv.gz`, trung vị của 3
  lần lặp mỗi email: Spearman giữa byte thô và thời gian end-to-end 0,93 cho IAP MLP). 23 email quá 100 ms; chỉ 5 trong
  số đó có tệp đính kèm theo cột `num_attachments` của `features_test.npy` trong export (41/1.000 email có tệp đính kèm,
  trung vị 19,6 ms so với 6,5 ms). Email chậm nhất (2,7 s, gần hết ở parse) là một email EPVME 28,7 KB không có tệp đính
  kèm theo cột đó; nguyên nhân chưa được phân tích.
- **DistilBERT trên GPU ngang IAP ở batch 1** (6,4 so với 6,8 ms trung vị; forward 5,6 ms) và thông lượng cao hơn khoảng
  6,6 lần (352 email/giây ở lô 64 so với 53 email/giây của IAP MLP ở một lô 1.000). **Trên CPU, DistilBERT chậm khoảng
  11 lần ở trung vị** (75,9 ms với torch 8 luồng so với 6,8 ms của IAP MLP với BLAS 16 luồng) và working set lên 3,3 GB
  ở lô 64. E-PhishGen nhẹ nhất ở mọi chỉ số.
- **Biến động giữa hai lần chạy trên cùng máy**: `runs/2026-12-03_cost` (code trước bản vá, cùng mẫu) cho trung vị cao
  hơn r2 khoảng 20–50% ở mọi bộ phát hiện (IAP MLP 9,4, XGBoost 11,7, E-PhishGen 5,3, DistilBERT CUDA 9,7, CPU 91,8 ms)
  nhưng cùng thứ tự; tỉ lệ giữa các bộ phát hiện ổn định hơn số tuyệt đối.
- **Bộ nhớ IAP chủ yếu là Doc2Vec**: `model_dbow.pkl` 506 MB nạp nguyên (working set sau nạp 740 MB với MLP). Phân rã
  mảng (`artifacts.csv`): suy luận DBOW của gensim đọc `syn1neg` (195 MB), `cum_table` (2 MB) và `sample_int` (2 MB), cộng
  lại 199 MB (39% số byte của file); `dv.vectors` (vector của 243.965 email train, 93 MB), `wv.vectors` (195 MB, chỉ DM
  mới đọc) và `count` (4 MB) không được đọc khi suy luận, cộng lại 292 MB (58%); 15 MB còn lại (từ điển, thiết lập,
  overhead pickle) không phân loại. 58% chỉ là tỉ lệ số học: chưa dựng, nạp hay chạy thử một model đã bỏ các mảng đó.
- **Dung lượng không gồm môi trường chạy**: các cột trên chỉ tính file model/tokenizer. Không đo thư viện cần cài: torch
  và CUDA cho DistilBERT; scikit-learn, gensim, xgboost, magika (gồm model nhận dạng tệp), oletools, tldextract cho IAP;
  scikit-learn, nltk cho E-PhishGen.
- **Phép kiểm chỉ ghi lại** (`verification.csv`, `Gated = False`): IAP: Doc2Vec lệch tới 0,068 so với `data_X_test`, điểm
  lệch tới 0,0063 (MLP) và 0,042 (XGBoost) so với điểm trên vector đã lưu, 0 nhãn đổi; đường lô so với batch 1 lệch
  6,3e-7 (MLP) và 0 (XGBoost). E-PhishGen: đường lô lệch 4,4e-16. DistilBERT: margin batch 1 lệch tới 0,051 (CUDA) và
  0,052 (CPU) so với 4a, 0 nhãn đổi ở cả hai; xác suất đường lô so với batch 1 lệch tới 1,1e-3 (CUDA) và 1,8e-6 (CPU), 0
  nhãn đổi; 1/1.000 dòng token khác 4a (xem lưu ý html.parser). Ở mọi bộ phát hiện, ba lần lặp cho điểm giống hệt nhau.
- **Thời gian train** (`training_time.csv`, mỗi số từ bản ghi có sẵn, file nguồn ở cột `Source`). Các nguồn chạy trong
  điều kiện riêng của chúng (máy có thể đang chạy việc khác, tải máy không được ghi lại), nên không phải phép đo chuẩn và
  không so trực tiếp với nhau được:
  - IAP: train Doc2Vec của run đóng băng 2.649,7 s (`model_dbow.pkl`, `lifecycle_events`, 1 luồng, 40 epoch); Doc2Vec +
    vector hoá 3 split khi chạy lại cho block ablation 5.895 s (`runs/2026-11-28_block_ablation/run_config.json`),
    tìm siêu tham số + fit MLP 186,6 s và XGBoost 108,1 s (`cells/combined/<model>/cell.json`); E3 reference: vector hoá
    5.702,3 s, tổng cả 9 classifier 17.218,5 s (`runs/2026-11-09_dataset_ablation/reference/experiment.json`). **Trích
    134 feature từ email thô (export v6) và tuning của chính run đóng băng không có bản ghi** (`not recorded`), nên tổng
    thời gian train của IAP chưa đầy đủ.
  - E-PhishGen MLP: đọc lại subject/body 397,9 / 271,6 / 274,9 s (train/validation/test, `fields_<split>.json` của 1b),
    transformer 113,5 s, fit MLP 257,7 s (`scores/MLP.json`); lần fit lại trong run này: build_features 81,6 s,
    transformer 86,2 s, fit MLP 265,1 s (đỉnh working set 4,8 GB).
  - DistilBERT (RTX 3060 Laptop): tokenize 332,5 / 104,8 / 100,8 s, fine-tune epoch 1 4.311,5 s và epoch 2 4.352,2 s,
    chấm validation 216 s mỗi epoch, lần chạy cuối của run 9.875,5 s (`runs/2026-12-01_distilbert/run_config.json`,
    `seconds_this_invocation`).
- **Lưu ý triển khai: văn bản của DistilBERT phụ thuộc bản vá Python.** Tiến trình DistilBERT parse email bằng `.venv`
  ở gốc (Python 3.11.2), mà `html.parser` của bản này bóc một số HTML (ví dụ `<noframes>`) khác 3.11.16 (`.venv311`),
  bản đã tạo field 1b mà token 4a dựng từ đó. Đọc lại cả 78.398 dòng test v6 từ email thô: `.venv311` cho đúng mọi
  subject/body của 1b, còn `.venv` khác ở 101 dòng, trong đó 85 dòng (0,11%: spamassassin 32, phishing_pot 28, EPVME
  15, enron 7, phishing3.mbox 2, trec07p 1) cho token khác 4a. Trong mẫu có 1 dòng như vậy (RecordId `017d191f…448a`,
  body 3.414 thay vì 8.513 ký tự), nhãn của nó vẫn giống 4a. Vì vậy (quyết định 3/12/2026) phép so token chỉ được ghi
  lại; khi triển khai DistilBERT cần parse bằng đúng bản Python đã tạo dữ liệu train. Pha 4a-ext không bị ảnh hưởng:
  email 3a/3b là text/plain, và một SHA-256 trên field của mọi dòng giữ lại giống hệt giữa `.venv` và `.venv311`.
- Một máy, một mẫu 1.000 email; số liệu thời gian phụ thuộc phần cứng và tải máy. Không so với số chi phí chép từ bài
  báo.

## Độ quan trọng hoán vị theo nhóm feature và tương phản biến thể (`group_importance.py`)

Spec `_bmad-output/implementation-artifacts/spec-group-importance.md`. Không train hay fit lại model nào; chạy bằng
`.venv` ở gốc, khoảng 4 phút.

```powershell
.venv/Scripts/python.exe group_importance.py --output runs/<YYYY-MM-DD>_group_importance [--seeds 5] [--resamples 1000]
```

- **(a) Hoán vị nhóm trên test v6.** Dùng MLP (chọn trên validation) và XGBoost của `runs/2026-11-08_baseline_v6_local`
  ở ngưỡng trong run_manifest. Có 7 nhóm cột của `data_X_test.npy`: `doc2vec` (0–99), `content` (13 cột), `url` (24),
  `header` (26), `html` (41), `attachment` (30) và `engineered_all` (100–233). Cách gán tên cột vào nhóm nằm trong
  `group_importance.FEATURE_GROUPS`; các nhóm thêm của `preprocess.BASELINE_EXTRA_FEATURES` vào nguyên khối
  (`_message_security`, kể cả các cột `mime_*`, vào header). `groups.csv` liệt kê từng cột. Cột nào chưa gán, bị gán
  hai lần, hoặc kích thước nhóm khác spec thì script từ chối.
  - Với mỗi nhóm và mỗi seed 0–4, các cột của nhóm được xáo cùng nhau bằng một hoán vị dòng
    (`np.random.default_rng(seed).permutation`; mọi nhóm và mọi classifier dùng chung hoán vị này).
    Δ = điểm khi hoán vị − điểm gốc, lấy trung bình qua 5 seed, tính cho ROC-AUC, AP, recall và FPR.
  - Khoảng 95% lấy từ 1.000 lần bootstrap cụm theo `_group` (seed 0). Arm gốc và mọi arm hoán vị dùng cùng trọng số;
    mỗi lần bốc lấy trung bình qua cùng 5 seed.
  - Theo nguồn (`permutation_by_source.csv`, mức `dataset_group` của `dataset_ablation.py` và mức `Source` gốc):
    Δrecall cho nguồn phishing, ΔFPR cho nguồn hợp lệ, dùng cùng trọng số bốc lại nhưng chỉ trên các dòng của nguồn.
    Bảng ghi cả khoảng dao động theo seed (`Delta-seed-min/max/sd`).
- **(b) Tương phản biến thể 3a/3b.** Với MLP của IAP và MLP E-PhishGen, lấy mỗi biến thể không chính trừ biến thể
  chính (3a `strip+bare`, 3b `urls+sender`), tính ΔROC-AUC, Δrecall và ΔFPR ở ngưỡng manifest. Điểm lấy từ
  `scores.csv.gz` đã lưu, không chấm lại.
  - Khoảng 95% lấy từ 1.000 lần bốc (seed 0); mọi detector và biến thể của một lát dùng cùng các lần bốc.
  - 3a có các lát all/en/non_en và bốc theo dòng. 3b có các lát manual_seed/rephrased, chỉ gồm dòng Phishing và Valid,
    và bốc theo cụm `Original_ID`.
- **Kiểm trước khi ghi** (exit 2, không ghi gì):
  - `et.check_iap_static`: hash artifact, chữ ký tiền xử lý, `feature_names` = `BASELINE_FEATURE_NAMES`.
  - Bản đồ nhóm hợp lệ, như mô tả ở trên.
  - TN/FP/FN/TP chưa hoán vị của MLP và XGBoost bằng `evaluation_results.csv`.
  - Manifest 3a/3b có status complete, MLP là model chính, `scores.csv.gz` và `results.csv` khớp `outputs_sha256`.
  - Chỉ số của mỗi arm biến thể bằng ô tương ứng trong `results.csv` (`distilbert_external.check_cell`).

  Script chỉ ghi vào thư mục `--output` mới hoặc rỗng và không chạy tiếp. `run_config.json` khoá hash đầu vào, hash
  code, thư viện, nhóm và thiết lập bootstrap.

| File | Nội dung |
| --- | --- |
| `groups.csv` | Mỗi cột: chỉ số, tên feature, nhóm (`Union` = engineered_all cho cột 100–233) |
| `permutation_overall.csv` | Classifier × nhóm × chỉ số: Original, Permuted, Delta, CI, `CI_excludes_0`, dao động theo seed, `Constant_on_test`/`Note` (nhóm hằng trên test: Δ đúng bằng 0) |
| `permutation_by_source.csv` | Như trên theo nguồn (Level `dataset_group` hoặc `source`), Metric Recall hoặc FPR, `n`, số cụm, `Valid-resamples` |
| `variant_contrasts.csv` | Tập × detector × biến thể × lát × chỉ số: giá trị biến thể chính và biến thể, Delta, CI, `CI_excludes_0`, `Scores_identical` |
| `run_config.json` | Cấu hình đã khoá, trạng thái, hash output, lưu ý |

Cách đọc: hoán vị đo mức **một model cố định** dựa vào thông tin chung của một nhóm trên test. Nó **không** cho biết
nhóm đáng giá bao nhiêu nếu train lại không có nhóm đó (drop-group), và cũng không phải quan hệ nhân quả. Hoán vị
diễn ra trên ma trận đã scale nên mỗi cột giữ phân phối biên của nó. Các nhóm tương quan (ví dụ url và html, hay
doc2vec và content) có thể che nhau: hoán vị một nhóm vẫn để lại bản sao thông tin trong nhóm kia. Hoán vị lấy dòng
cho giá trị từ toàn bộ tập test (65.350 dòng hợp lệ so với 13.048 dòng phishing), nên một dòng phishing phần lớn nhận
giá trị nhóm của một email hợp lệ, còn một dòng hợp lệ phần lớn nhận giá trị của một email hợp lệ khác; sự bất đối
xứng này ảnh hưởng tới Δrecall so với ΔFPR. Ngưỡng không được chọn lại sau khi hoán vị. Không hiệu chỉnh so sánh bội.

**Run tham chiếu `runs/2026-12-03_group_importance_r2`** (3/12/2026, 249 giây, `status: complete`). Run này thay cho `runs/2026-12-03_group_importance`: hai run cho số giống hệt nhau, nhưng run đầu chạy bằng code trước bản vá review nên hash code không còn khớp, và `permutation_by_source.csv` của nó thiếu cột `Seeds`/`Bootstrap-seed`. Không sửa run cũ. Mọi phép kiểm đều
đạt: MLP cho TN/FP/FN/TP 63.854/1.496/30/13.018, XGBoost 63.991/1.359/100/12.948, và mọi arm biến thể 3a/3b bằng ô
`results.csv`. Không nhóm nào hằng trên test.

ΔROC-AUC và Δrecall ở ngưỡng manifest (khoảng 95% bootstrap theo cụm):

| Nhóm (số cột) | MLP ΔROC-AUC | MLP Δrecall | XGBoost ΔROC-AUC | XGBoost Δrecall |
| --- | --- | --- | --- | --- |
| doc2vec (100) | −0,088 [−0,095; −0,080] | −0,141 [−0,154; −0,127] | −0,028 [−0,031; −0,025] | −0,078 [−0,086; −0,070] |
| content (13) | −0,0007 [−0,0009; −0,0005] | −0,002 [−0,003; −0,001] | −0,0015 [−0,0018; −0,0012] | −0,009 [−0,011; −0,007] |
| url (24) | −0,009 [−0,010; −0,008] | −0,010 [−0,012; −0,008] | −0,016 [−0,018; −0,014] | −0,035 [−0,040; −0,031] |
| header (26) | −0,017 [−0,018; −0,016] | −0,011 [−0,013; −0,009] | −0,011 [−0,013; −0,010] | −0,029 [−0,036; −0,023] |
| html (41) | −0,005 [−0,005; −0,005] | −0,002 [−0,003; −0,001] | −0,0007 [−0,0009; −0,0006] | −0,0008 [−0,0015; −0,0001] |
| attachment (30) | −0,006 [−0,007; −0,005] | −0,013 [−0,019; −0,009] | −0,006 [−0,008; −0,005] | −0,019 [−0,026; −0,015] |
| engineered_all (134) | −0,143 [−0,147; −0,140] | −0,158 [−0,171; −0,145] | −0,183 [−0,188; −0,178] | −0,476 [−0,493; −0,457] |

- Với cả hai classifier, hoán vị **bất kỳ** nhóm nào cũng làm giảm ROC-AUC và recall, với khoảng tin cậy không chứa 0.
  Hoán vị cũng làm tăng FPR: MLP doc2vec +0,182 [0,180; 0,184], header +0,094 [0,092; 0,096], url +0,084 [0,082;
  0,086]; XGBoost url +0,079 [0,077; 0,081], doc2vec +0,072 [0,070; 0,073], header +0,060 [0,059; 0,062]. ΔAP kèm
  khoảng tin cậy có trong `permutation_overall.csv`.
  - Xếp theo ΔROC-AUC, MLP dựa nhiều nhất vào doc2vec, rồi header, url, attachment, html; content gần như không đáng
    kể. Xếp theo Δrecall thì khác: attachment (−0,013) đứng trên header (−0,011).
  - Xếp theo ΔROC-AUC, XGBoost dựa nhiều nhất vào doc2vec (−0,028), rồi url (−0,016), header (−0,011), attachment
    (−0,006); html gần như không đáng kể.
  - Các thứ hạng này chỉ so điểm ước lượng: không có phép kiểm cặp giữa các nhóm.
  - Độ dao động theo seed nhỏ hơn nhiều so với khoảng tin cậy (ví dụ MLP doc2vec ROC-AUC từ −0,089 đến −0,087).
- Tổng ΔROC-AUC của 5 nhóm kỹ thuật riêng lẻ (MLP khoảng −0,037, XGBoost khoảng −0,036) nhỏ hơn nhiều so với hoán vị
  cả 134 cột cùng lúc (−0,143 và −0,183). Khoảng cách này phù hợp với việc thông tin trùng lặp giữa các nhóm (hoán vị
  một nhóm thì các nhóm còn lại bù vào), hoặc với tương tác phi tuyến/hiệu ứng ngưỡng giữa các nhóm; run này không
  tách được hai khả năng. Δ nhỏ của một nhóm riêng lẻ không có nghĩa là nhóm đó vô dụng.
- Theo nhóm dataset, mức `dataset_group`:
  - attachment chủ yếu là malspam: recall giảm 0,109 với MLP và 0,158 với XGBoost, so với ≤ 0,006 ở các nguồn
    phishing khác.
  - url cũng ảnh hưởng mạnh nhất tới malspam (MLP −0,042, XGBoost −0,099); với XGBoost còn có nazario −0,045 và
    phishing_pot −0,043.
  - header làm FPR tăng nhiều nhất ở spamassassin (MLP +0,164) và trec (+0,141); với XGBoost, recall của epvme giảm
    0,046.
  - doc2vec làm FPR tăng ở mọi nguồn hợp lệ (MLP spamassassin +0,274, ceas +0,234, trec +0,228) và làm giảm recall
    của epvme (−0,175), nazario (−0,148), malspam (−0,133); phishing_pot giảm ít nhất (−0,057).
  - engineered_all làm recall của XGBoost giảm 0,45–0,58 ở cả bốn nguồn phishing.
  - Chỉ 8 trên 126 ô theo nhóm dataset có khoảng tin cậy chứa 0; tất cả đều có |Δ| ≤ 0,013.
- Ở mức `source` (Source gốc), 165 trên 406 ô có khoảng tin cậy chứa 0 và nguồn nhỏ nhất chỉ có n = 6
  (phishing1.mbox), nên các ô của nguồn nhỏ không đáng tin.

Tương phản biến thể (biến thể − biến thể chính; dấu * nghĩa là khoảng 95% không chứa 0):

- **3a, IAP MLP**: cả 27 khoảng không chứa 0.
  - Thêm envelope (`strip+envelope`) trên lát en: recall +0,199 [0,189; 0,210]*, FPR +0,029 [0,022; 0,036]*,
    ROC-AUC +0,031 [0,028; 0,035]*. Trên non_en, FPR tăng +0,285*.
  - Thay placeholder bằng URL (`link_url+bare`) trên lát en: ROC-AUC +0,089 [0,084; 0,094]*, recall +0,220*, trong khi
    FPR chỉ tăng +0,002 [0,001; 0,003]*.
- **3a, E-PhishGen MLP**: điểm giống hệt nhau giữa các biến thể header (Δ = 0, `Scores_identical`). `link_url` chỉ
  đổi ROC-AUC rất ít (all −0,001*, en +0,001*, non_en −0,009*); khoảng của recall chứa 0. FPR trên lát all tăng
  +0,0005 [0,0001; 0,0011]*, còn khoảng của FPR chạm 0 ở en/non_en.
- **3b, IAP MLP**: 15 trên 18 khoảng không chứa 0.
  - Lát manual_seed:
    - `body_only+bare`: ROC-AUC −0,316 [−0,398; −0,233]*, recall −0,455*, FPR −0,245*.
    - `body_only+sender`: ROC-AUC −0,126*, recall −0,139*, FPR −0,108*.
    - `urls+bare`: ROC-AUC −0,100 [−0,153; −0,046]*, recall −0,069 [−0,129; −0,011]*, còn FPR +0,039
      [−0,028; 0,102] có khoảng chứa 0.
  - Lát rephrased:
    - `urls+bare`: ROC-AUC −0,109*, recall −0,045*, FPR +0,056*.
    - `body_only+sender`: ROC-AUC −0,017 [−0,037; 0,0001] có khoảng chứa 0.
    - `body_only+bare`: FPR −0,015 [−0,060; 0,032] có khoảng chứa 0.
- **3b, E-PhishGen MLP**: điểm giống hệt nhau giữa sender và bare. Bỏ URL không đổi gì có ý nghĩa trên manual_seed
  (mọi khoảng chứa hoặc chạm 0); trên rephrased, ROC-AUC giảm −0,006 [−0,010; −0,003]*.
- Như vậy, kết luận trước đây rằng lợi thế ngoài phân phối của IAP đến từ bằng chứng URL, header và Sender giờ có
  khoảng tin cậy cặp, nhưng tùy lát:
  - PhishFuzzer manual_seed: bỏ Sender hoặc URL làm IAP mất ROC-AUC và recall rõ rệt.
  - PhishFuzzer rephrased: `body_only+sender` có ΔROC-AUC [−0,037; 0,0001], khoảng chứa 0.
  - `body_only` cũng làm FPR giảm (manual_seed −0,108 với sender, −0,245 với bare), nên một phần mức giảm recall là
    do điểm vận hành dịch chuyển; ROC-AUC là phép so không phụ thuộc ngưỡng.
  - Trên E-PhishLLM, thêm header hoặc URL làm IAP được ROC-AUC và recall; thêm envelope cũng làm FPR tăng.
  - E-PhishGen gần như không phản ứng với các biến thể này.
- Phần (a) là bằng chứng trong cùng phân phối, chỉ đo mức một model cố định dựa vào thông tin (không phải giá trị của
  nhóm khi train lại). Phần (b) mang theo các lưu ý của run 3a/3b (email không có header hoặc là email tổng hợp, sự
  phụ thuộc vào hash seed của IAP, E-PhishGen được fit lại). Không đặt các số này cạnh số chép từ bài báo.

## Train IAP trên email bỏ header/bỏ link (`augment_training.py`)

Spec `_bmad-output/implementation-artifacts/spec-augmented-training.md`. Câu hỏi: IAP sụp trên email không có header
hoặc link (3a strip+bare en recall 0,324; 3b body_only+bare manual_seed ROC-AUC 0,399) và `group_importance.py` cho
thấy nó dựa vào cột header và URL; train trên email như vậy có bỏ được điểm yếu này mà không mất hiệu năng trong phân
phối không?

```powershell
# 1. Export mới (.venv311): train đã biến đổi, validation/test chép nguyên byte từ v6, cộng các bản test biến đổi.
.venv311/Scripts/python.exe augment_training.py build-export --output runs/<YYYY-MM-DD>_augment_export [--workers 6]
# 2. Train và đánh giá bằng code không sửa (root .venv, PYTHONHASHSEED=0).
$env:PYTHONHASHSEED = '0'; .venv/Scripts/python.exe train.py --from-features runs/<...>_augment_export --output runs/<...>_augment_train
.venv/Scripts/python.exe evaluate.py --run runs/<...>_augment_train
# 3. Chấm 3a/3b một lần bằng run mới (--export mặc định vẫn là v6).
.venv311/Scripts/python.exe external_test.py --iap-run runs/<...>_augment_train --output runs/<...>_external_test_augment/ephishllm
.venv311/Scripts/python.exe phishfuzzer_test.py --iap-run runs/<...>_augment_train --output runs/<...>_external_test_augment/phishfuzzer
# 4. So sánh (.venv311).
.venv311/Scripts/python.exe augment_training.py compare --augment-run runs/<...>_augment_train `
    --external-augment runs/<...>_external_test_augment --output runs/<YYYY-MM-DD>_augment_compare
```

- **Phép biến đổi** (trên byte email thô, `email` compat32, ghi lại bằng `BytesGenerator`; email không bị phép nào đổi
  giữ nguyên byte gốc):
  - `strip_headers`: chỉ giữ Subject, MIME-Version, Content-Type, Content-Transfer-Encoding ở cấp cao nhất (như biến
    thể `bare` của 3a/3b); bỏ From/Sender, To, Date, Received, Reply-To, Return-Path, Message-ID, header xác thực, X-
    và dòng envelope mbox.
  - `strip_links`: xoá mọi match của `preprocess.URL_REGEX` trong văn bản đã giải mã của mọi phần text/plain và
    text/html không phải đính kèm (kể cả giá trị href/src), rồi mã hoá lại bằng charset và Content-Transfer-Encoding
    của chính phần đó. Nó chỉ xoá các match của `URL_REGEX` (`http(s)://...`, `www....`) trong phần văn bản, nên còn
    lại các thuộc tính href rỗng, các dạng URI khác và URL trong Subject hay header khác (header chỉ mất khi dùng
    `both`).
  - `both`: cả hai. Đính kèm và các phần MIME khác giữ nguyên. Dòng biến đổi lỗi giữ feature gốc và được ghi lỗi.
- **Decision Q1 (thay thế, không thêm dòng).** Mỗi dòng train được biến đổi với xác suất 0,5
  (none/strip_headers/strip_links/both = 0,5/1/6/1/6/1/6), rút từng dòng bằng `np.random.default_rng(0)`; train vẫn
  243.965 dòng, cùng RecordId và nhãn.
- **Decision Q2.** Validation và test chép nguyên byte từ v6; chọn model và ngưỡng vẫn trên validation gốc
  (`train.py` không sửa).
- **build-export** đọc lại train và test bằng `ephishgen_iap.iter_split_raw`; khoá dedup tính như stage identity của
  `pipeline_cache` phải bằng `_dedup_key` đã export, sai thì exit 2 với `reread_failures.csv`. Kiểm môi trường:
  1.000 dòng train (`default_rng(0)`) trích lại từ byte gốc bằng `pipeline_cache._process` phải cho đúng text và 134
  feature của export (atol 1e-5), sai thì exit 2, không ghi gì, và báo dùng `.venv311`. Ghi `features_manifest.json`
  mới (cùng `preprocessing` và `feature_names`, hash file mới), `augmentation.csv` (RecordId, transform, changed,
  error) và `test_transformed/<biến đổi>/features.npy, text.jsonl.gz, rows.csv` cho mọi dòng test.
- **compare** (PYTHONHASHSEED=0 tự chạy lại): run mới − run đóng băng `runs/2026-11-08_baseline_v6_local`, MLP là
  chính, cộng model chọn trên validation của mỗi run, mỗi model ở ngưỡng run_manifest của nó: (1) test v6
  (ΔROC-AUC, ΔAP, Δrecall, ΔFPR; 1.000 lần bootstrap cụm `_group`, seed 0; McNemar chính xác); (2) như vậy trên từng
  bản test biến đổi (cả hai run vector hoá bằng `et.IapVectorizer` của chính nó); (3) mọi biến thể × lát của 3a (đơn
  vị dòng) và 3b (cụm `Original_ID`, chỉ Phishing và Valid): ΔROC-AUC, Δrecall, ΔFPR. Trước khi ghi, script kiểm
  (exit 2, không ghi gì): hash artifact và chữ ký tiền xử lý của hai run, cùng dòng/nhãn/cụm test, TN/FP/FN/TP bằng
  `evaluation_results.csv`, export của build-export đúng là export run mới được train từ (`settings.features_from`),
  hoàn tất và khớp hash, hai run 3a/3b cùng dữ liệu, giữ cùng dòng,
  chấm đúng run IAP của mình (`iap_run_sha256`), ngưỡng bằng run_manifest, và mỗi arm bằng ô `results.csv`.
- Mọi bước chỉ ghi vào thư mục mới hoặc rỗng (không chạy tiếp); `run_config.json` khoá hash đầu vào, hash code, thư
  viện, PYTHONHASHSEED và quy tắc biến đổi.

| File (compare) | Nội dung |
| --- | --- |
| `in_distribution.csv` | Test v6: Comparison (MLP / selected) × chỉ số: New-value, Frozen-value, Delta, CI, McNemar |
| `transformed_test.csv` | Như trên cho từng bản test biến đổi, kèm số dòng đã đổi và số lỗi biến đổi |
| `external_contrasts.csv` | 3a/3b: tập × biến thể × lát × Comparison × chỉ số (ROC-AUC, Recall, FPR) |
| `run_config.json` | Cấu hình đã khoá, hash output, độ lệch vector của dòng không đổi (chỉ ghi lại), lưu ý |

**Run tham chiếu (3/12/2026).** Cấu hình cố định trong spec; 3a/3b được chấm **đúng một lần**, sau khi train, và không
có gì được train lại, chọn lại hay chấm lại sau khi xem kết quả 3a/3b.

- `runs/2026-12-03_augment_export_r2` (build-export, khoảng 30 phút với 6 worker, `status: complete`): kiểm môi
  trường 1.000/1.000 dòng khớp export (sai lệch lớn nhất 0), 0 dòng đọc lại lỗi. Train: 122.149 dòng `none`; 40.451
  `strip_headers` (38.287 đã đổi), 40.958 `strip_links` (13.610 đã đổi, phần còn lại không có URL), 40.407 `both`
  (38.537 đã đổi); 6 dòng lỗi biến đổi (UnicodeEncodeError khi ghi lại header 8-bit) giữ feature gốc. Bản test biến
  đổi: `strip_headers` đổi 74.237/78.398 dòng, `strip_links` 27.601, `both` 74.768 (12 dòng lỗi tổng cộng).
  Theo lớp và nguồn (`augmentation.csv` ghép với `train_metadata.csv` theo thứ tự dòng): `strip_links` đổi 70,9% số dòng
  phishing được gán nhưng chỉ 25,2% số dòng hợp lệ; 2.162 dòng `strip_headers` không đổi là các nguồn không có header
  (Enron.csv 1.608, EPVME 276, Ling.csv 254).
  Thư mục `runs/2026-12-03_augment_export` là lần chạy đầu bị từ chối (chỉ có `reread_failures.csv`, 1.154 dòng
  "dedup key mismatch", chủ yếu email chỉ-header của EPVME): code khi đó gọi `compute_dedup_key` trên byte thô, cho
  khoá khác stage identity ở email không có body; đã sửa (khoá tính trên message đã parse, có test hồi quy). Không
  sửa thư mục đó.
- `runs/2026-12-03_augment_train` (`train.py --from-features`, PYTHONHASHSEED=0, khoảng 5 giờ 40 phút, có lúc chạy
  song song với bộ test gốc) chọn MLP trên validation, ngưỡng 0,019353; `evaluate.py` đã chạy trên run này.
- `runs/2026-12-03_external_test_augment/ephishllm` (khoảng 36 phút) và `.../phishfuzzer` (khoảng 34 phút), cả hai
  `status: complete`: kiểm tái lập IAP 200/200, sai lệch Doc2Vec 0 (train và chấm cùng PYTHONHASHSEED=0), 0 nhãn đổi ở
  cả 9 classifier, 9/9 ma trận nhầm lẫn; giữ đúng các dòng như run 3a/3b đóng băng (16.616 và 3.001).
- `runs/2026-12-03_augment_compare_r2` (khoảng 26 phút, `status: complete`): mọi phép kiểm đạt; nó thay thế `runs/2026-12-03_augment_compare`, có ba file kết quả giống hệt byte nhưng hash code từ trước bản vá review (không sửa thư mục đó). `run_config.json` của `runs/2026-12-03_augment_export_r2` cũng ghi hash code trước bản vá; bản vá không đổi phép biến đổi hay build-export. cả hai run đều chọn
  MLP nên chỉ có so sánh MLP − MLP. Dòng test không đổi của run mới tái tạo `data_X_test` đúng 0 sai lệch; run đóng băng
  lệch Doc2Vec tới 0,41 (hash seed của nó không được ghi lại, như ở 3a).

MLP mới − MLP đóng băng (khoảng 95% bootstrap theo cụm; dấu * nghĩa là khoảng không chứa 0). Mỗi khoảng tính riêng
cho từng ô, không hiệu chỉnh so sánh bội. Hai run khác nhau ở hai điểm: các dòng train (khoảng một nửa được thay bằng
bản biến đổi) và môi trường train (run mới train dưới PYTHONHASHSEED=0; hash seed của run đóng băng không được ghi
lại, mà việc train và suy luận Doc2Vec của gensim phụ thuộc vào nó).

| Đánh giá | ΔROC-AUC | ΔRecall | ΔFPR |
| --- | --- | --- | --- |
| Test v6 (giá trị mới / cũ: recall 0,9968 / 0,9977, FPR 0,0220 / 0,0229) | −0,00024 [−0,00036; −0,00012]* | −0,0009 [−0,0020; 0,0001] | −0,0009 [−0,0027; 0,0008] |
| Test biến đổi `strip_headers` | +0,0044 [0,0037; 0,0052]* | +0,0064 [0,0041; 0,0088]* | −0,068 [−0,072; −0,064]* (0,043 / 0,110) |
| Test biến đổi `strip_links` | +0,0015 [0,0012; 0,0019]* | +0,0146 [0,0114; 0,0181]* | −0,0019 [−0,0038; −0,0002]* |
| Test biến đổi `both` | +0,012 [0,011; 0,014]* | +0,114 [0,099; 0,131]* (0,992 / 0,879) | +0,020 [0,017; 0,022]* (0,048 / 0,029) |
| 3a `strip+bare` (chính), all | +0,108 [0,103; 0,112]* (0,790 / 0,683) | +0,397 [0,386; 0,408]* | +0,225 [0,216; 0,235]* |
| 3a `strip+bare`, en | +0,097 [0,091; 0,103]* (0,878 / 0,781) | +0,472 [0,460; 0,485]* (0,797 / 0,324) | +0,155 [0,144; 0,166]* (0,203 / 0,048) |
| 3a `strip+bare`, non_en | +0,053 [0,039; 0,066]* | +0,192 [0,177; 0,209]* | +0,358 [0,340; 0,376]* (0,979 / 0,621) |
| 3b `urls+sender` (chính), manual_seed | −0,017 [−0,066; 0,026] (0,699 / 0,716) | +0,050 [0,000; 0,100] | +0,029 [−0,040; 0,100] (0,892 / 0,863) |
| 3b `urls+sender`, rephrased | −0,035 [−0,064; −0,004]* | +0,043 [0,017; 0,074]* | +0,075 [0,043; 0,109]* (0,941 / 0,866) |
| 3b `body_only+bare` (chẩn đoán), manual_seed | +0,098 [0,017; 0,178]* (0,497 / 0,399) | +0,406 [0,314; 0,505]* | +0,284 [0,179; 0,387]* (0,902 / 0,618) |

- **Trong phân phối:** recall và FPR trên test v6 không đổi có ý nghĩa (khoảng chứa 0; McNemar p 0,24, FN 42 so với
  30, FP 1.437 so với 1.496). ΔROC-AUC −0,00024 và ΔAP −0,0012 [−0,0020; −0,0005] có khoảng không chứa 0, nhưng
  các khoảng này chỉ phản ánh dao động do mẫu test, không phải do seed train. MLP test của E3 qua ba seed 42/43/44
  (`runs/2026-11-09_dataset_ablation/reference`, `reference_seed43`, `reference_seed44`, `test_overall.csv`) trải
  ROC-AUC 0,99912–0,99937 (rộng 0,00025) và AP 0,99645–0,99743 (rộng 0,00098). ΔROC-AUC nằm trong biên độ đó; ΔAP
  xấp xỉ biên độ đó, và cả ROC-AUC 0,99922 lẫn AP 0,99649 của run mới nằm trong khoảng của ba seed. Vì vậy không thể
  quy mức giảm thứ hạng này cho việc tăng cường dữ liệu.
- **Trên bản test biến đổi** (bằng chứng trong phân phối, không phải tập ngoài): run mới giữ gần nguyên ROC-AUC
  (0,9984 / 0,9990 / 0,9979 so với 0,9992 trên test gốc), còn run đóng băng giảm còn 0,9939 / 0,9975 / 0,9859; với
  `both`, recall của run đóng băng chỉ còn 0,879. Các Δ tính trên cả 78.398 dòng, kể cả dòng không bị phép biến đổi
  đổi (`strip_links` chỉ đổi 27.601 dòng, `strip_headers` 74.237, `both` 74.768), nên chúng đánh giá thấp tác động
  trên các email thực sự bị đổi. FPR của run mới trên `strip_headers` và `both` vẫn gấp đôi test gốc
  (0,043–0,048 so với 0,022): ngưỡng chọn trên validation gốc chưa hiệu chỉnh cho email không header.
- **3a (E-PhishLLM):** run mới xếp hạng tốt hơn rõ trên mọi biến thể all/en (en `strip+bare` ROC-AUC 0,878 so với
  0,781; `link_url+bare` 0,907 so với 0,870) và recall tăng mạnh, nhưng ở ngưỡng validation nó gắn cờ nhiều email hợp
  lệ hơn (en FPR 0,203 so với 0,048; non_en 0,979 so với 0,621). Trên non_en, các biến thể có envelope hoặc link_url
  lại có ROC-AUC thấp hơn run đóng băng (`link_url+envelope` −0,058*).
- **3b (PhishFuzzer):** ở biến thể chính `urls+sender`, run mới không tốt hơn: manual_seed ΔROC-AUC −0,017 (khoảng
  chứa 0), rephrased −0,035*, FPR đã rất cao lại tăng (0,941 trên rephrased). Chỉ ở biến thể chẩn đoán
  `body_only+bare` (thiếu cả URL lẫn Sender) ROC-AUC manual_seed tăng từ 0,399 lên 0,497, tức vẫn ở mức đoán ngẫu
  nhiên; recall tăng nhờ gần như gắn cờ mọi email (FPR 0,902). 18 trên 56 ô ROC-AUC của 3b có khoảng không chứa 0.
- **Kết luận:** train trên email bỏ header/bỏ link làm IAP bền hơn với chính các phép bỏ đó (test biến đổi, và xếp
  hạng trên 3a), không đổi recall/FPR test v6 một cách có ý nghĩa; mức giảm thứ hạng trong phân phối nằm trong dao
  động theo seed. Nó không sửa được điểm yếu trên PhishFuzzer, và ngưỡng chọn trên validation gốc dẫn tới FPR rất cao
  trên cả hai tập ngoài. Muốn hiệu chỉnh ngưỡng cho email không header thì cần bản validation đã biến đổi, thứ mà
  Decision Q2 không dựng; đó là việc tiếp theo, và không bao giờ được dùng 3a/3b hay test để chọn ngưỡng. Một seed
  train, một run; số 3a/3b mang theo các lưu ý của run 3a/3b. Không đặt các số này cạnh số chép từ bài báo.

## Ngưỡng thứ hai cho email không có header From (`headerless_threshold.py`)

Spec `_bmad-output/implementation-artifacts/spec-headerless-threshold.md`. Câu hỏi: MLP của run tăng cường
(`runs/2026-12-03_augment_train`) xếp hạng email không header tốt, nhưng ngưỡng duy nhất 0,019353 (chọn trên validation
gốc, nơi email có header) gắn cờ quá nhiều email hợp lệ không header. Một ngưỡng thứ hai, chọn trên bản validation đã
bỏ header, có sửa được điều đó không? Không train lại.

```powershell
.venv311/Scripts/python.exe headerless_threshold.py --output runs/<YYYY-MM-DD>_headerless_threshold `
    [--augment-run runs/2026-12-03_augment_train] [--augment-export runs/2026-12-03_augment_export_r2] `
    [--external-augment runs/2026-12-03_external_test_augment] [--iap-run runs/2026-11-08_baseline_v6_local] `
    [--ephishllm-run runs/2026-11-25_external_test/ephishllm] `
    [--phishfuzzer-run runs/2026-12-01_external_test/phishfuzzer] [--workers N]
```

- **Quy tắc định tuyến (phương án B, quyết định 2026-12-04, cố định trước khi chấm):** email không có header ⇔
  `hdr_from_header_count == 0` (feature thô, chưa scale). Email có header From giữ ngưỡng 1 (ngưỡng run_manifest của
  MLP tăng cường) nên theo cách dựng nhãn của nó **giống hệt** nhánh một ngưỡng; email không có dùng ngưỡng 2.
  Quy tắc áp cho mọi email, kể cả các dòng v6 vốn đã không có From. Giá trị feature lấy từ `features_<split>.npy` của
  export (hoặc `test_transformed/<biến đổi>/features.npy`) cho dòng v6, và tính bằng `pipeline_cache._process` trên byte
  `.eml` trong `emails.zip` cho 3a/3b.
- **Ngưỡng 2** (chỉ validation): đọc lại email thô của validation v6 bằng `ephishgen_iap.iter_split_raw` (khoá dedup
  phải khớp, sai thì chỉ ghi `reread_failures.csv`, exit 2), kiểm môi trường trên 1.000 dòng chưa biến đổi
  (`default_rng(0)`, như build-export; sai thì không ghi gì và báo dùng `.venv311`), bỏ header bằng
  `augment_training.transform_email(raw, 'strip_headers')`, trích lại feature, vector hoá bằng run tăng cường, rồi
  `evaluate.select_threshold` (recall lớn nhất với precision ≥ 0,9; không đạt thì F2 và `precision_target_met: false`)
  trên các dòng của bản sao mà quy tắc chuyển sang ngưỡng 2. Dòng biến đổi lỗi giữ dòng gốc và được liệt kê.
- **Arm:** tăng cường một ngưỡng, tăng cường hai ngưỡng (so sánh chính: hai − một) và MLP IAP đóng băng ở ngưỡng của
  nó (phụ: hai − đóng băng, chỉ nơi điểm của nó đã có: test v6 qua `data_X_test`, 3a/3b qua `scores.csv.gz`; không có
  trên bản test biến đổi). ΔRecall, ΔFPR, ΔPrecision với 1.000 lần bootstrap cụm seed 0 (v6: `_group`; 3a: dòng; 3b:
  `Original_ID` trên Phishing ∪ Valid), cùng trọng số cho mọi arm của một ô, McNemar chính xác; ROC-AUC/AP không đổi theo
  ngưỡng, không có so sánh và được lặp lại thành cột `New-`/`Baseline-` trên mỗi dòng. Trên v6 và bản test biến đổi có
  thêm tập con `threshold2_rows` (chỉ các dòng đi ngưỡng 2).
- Trước khi ghi, script kiểm như `augment_training.py compare` (hash artifact, TN/FP/FN/TP, export đúng là
  `settings.features_from`, hai run 3a/3b giữ cùng dòng và mỗi arm bằng ô `results.csv`) cộng `emails.zip` của hai run
  3a/3b phải khớp hash và giống nhau. Chỉ thư mục mới hoặc rỗng; tự chạy lại dưới PYTHONHASHSEED=0; `run_config.json`
  khoá hash đầu vào, hash code, thư viện, quy tắc định tuyến và hai ngưỡng.

| File | Nội dung |
| --- | --- |
| `thresholds.json` | Hai ngưỡng, quy tắc, precision/recall validation, `precision_target_met`, số dòng bản sao |
| `validation_copy.csv` | Mỗi dòng validation: changed, lỗi, `hdr_from_header_count`, route, điểm MLP |
| `routes.csv` | Số dòng mỗi ngưỡng phục vụ theo đánh giá × biến thể × lát (v6 và validation thêm theo Source) |
| `in_distribution.csv` | Test v6 (all / threshold2_rows): two − single và two − frozen |
| `transformed_test.csv` | Ba bản test biến đổi: two − single |
| `external_contrasts.csv` | Mọi biến thể × lát của 3a/3b: two − single và two − frozen |

**Run tham chiếu `runs/2026-12-04_headerless_threshold_r2`** (4/12/2026, khoảng 25 phút, `status: complete`, 4 worker; thay thế `runs/2026-12-04_headerless_threshold`, có sáu file kết quả giống hệt byte nhưng hash code từ trước bản vá review; không sửa thư mục đó).
Mọi phép kiểm đạt; kiểm môi trường 1.000/1.000 (sai lệch 0); 0 dòng đọc lại lỗi; bản sao validation đổi 74.364 trên
78.662 dòng, 6 dòng lỗi biến đổi giữ dòng gốc. Chỉ ghi lại: dòng validation không đổi tái tạo `data_X_validation` của
run đúng 0 sai lệch, và `select_threshold` trên `data_X_validation` cho lại đúng ngưỡng 1. **Không có gì được chọn
trên test, bản test biến đổi hay 3a/3b**; ngưỡng 2 cố định trước khi chấm chúng.

- **Ngưỡng 1 = 0,019353** (run_manifest). **Ngưỡng 2 = 0,073751**, chọn trên 78.656 dòng bản sao đi ngưỡng 2 (12.818
  phishing, 65.838 hợp lệ): precision 0,9004, recall 0,9863, `precision_target_met: true`.
- **Số dòng mỗi ngưỡng** (`routes.csv`): test v6 74.231 / 4.167 (ngưỡng 1 / ngưỡng 2; 4.167 = Enron.csv 3.047, Ling.csv
  468, EPVME 593, TREC_06.csv 39, malspam 19, phishing-2019 1); validation gốc 74.360 / 4.302; bản sao validation
  6 / 78.656; bản test `strip_headers` 5 / 78.393, `both` 6 / 78.392, `strip_links` 74.231 / 4.167; 3a: mọi biến thể
  `bare` toàn bộ 16.616 dòng đi ngưỡng 2, mọi biến thể `envelope` toàn bộ ngưỡng 1; 3b: `bare` toàn bộ ngưỡng 2
  (manual_seed 203, rephrased 1.218), `sender` toàn bộ ngưỡng 1 (nên hai − một bằng 0 đúng).

MLP, khoảng 95% bootstrap theo cụm (dấu * nghĩa là khoảng không chứa 0); trong ngoặc là giá trị arm mới / arm gốc.
Bản test biến đổi chỉ có hai arm tăng cường (spec), nên không có cột hai − đóng băng.

| Đánh giá | Hai − một: ΔRecall | Hai − một: ΔFPR | Hai − một: ΔPrecision | Hai − đóng băng: ΔRecall | Hai − đóng băng: ΔFPR | Hai − đóng băng: ΔPrecision |
| --- | --- | --- | --- | --- | --- | --- |
| Test v6, all | 0 [0; 0] | −0,0006 [−0,0008; −0,0004]* (0,0214 / 0,0220) | +0,0024 [0,0017; 0,0032]* (0,9029 / 0,9005) | −0,0009 [−0,0020; 0,0001] (0,9968 / 0,9977) | −0,0015 [−0,0033; 0,0001] (0,0214 / 0,0229) | +0,0060 [−0,0006; 0,0137] (0,9029 / 0,8969) |
| Test v6, 4.167 dòng không From | 0 [0; 0] | −0,0110 [−0,0144; −0,0078]* (0,0084 / 0,0194) | +0,0546 [0,0395; 0,0713]* (0,9533 / 0,8987) | 0 [0; 0] | +0,0020 [−0,0011; 0,0050] (0,0084 / 0,0065) | −0,0105 [−0,0273; 0,0062] (0,9533 / 0,9638) |
| Test biến đổi `strip_headers` | −0,0045 [−0,0060; −0,0033]* (0,9906 / 0,9951) | −0,0212 [−0,0226; −0,0198]* (0,0216 / 0,0428) | +0,0786 [0,0712; 0,0857]* (0,9015 / 0,8229) | — | — | — |
| Test biến đổi `both` | −0,0079 [−0,0100; −0,0061]* (0,9845 / 0,9924) | −0,0249 [−0,0265; −0,0233]* (0,0234 / 0,0482) | +0,0896 [0,0815; 0,0972]* (0,8938 / 0,8042) | — | — | — |
| Test biến đổi `strip_links` | −0,0001 [−0,0003; 0] (0,9946 / 0,9946) | −0,0006 [−0,0008; −0,0004]* (0,0218 / 0,0224) | +0,0024 [0,0016; 0,0032]* (0,9009 / 0,8986) | — | — | — |
| 3a `strip+bare`, all | −0,049 [−0,054; −0,045]* (0,801 / 0,850) | −0,070 [−0,075; −0,064]* (0,401 / 0,470) | +0,023 [0,020; 0,026]* (0,662 / 0,639) | +0,347 [0,337; 0,358]* (0,801 / 0,453) | +0,155 [0,146; 0,165]* (0,401 / 0,245) | +0,018 [0,009; 0,025]* (0,662 / 0,644) |
| 3a `strip+bare`, en | −0,063 [−0,069; −0,057]* (0,734 / 0,797) | −0,088 [−0,095; −0,080]* (0,115 / 0,203) | +0,064 [0,058; 0,070]* (0,874 / 0,810) | +0,410 [0,397; 0,421]* (0,734 / 0,324) | +0,067 [0,058; 0,077]* (0,115 / 0,048) | −0,007 [−0,021; 0,008] (0,874 / 0,881) |
| 3a `strip+bare`, non_en | −0,013 [−0,017; −0,008]* (0,981 / 0,993) | −0,035 [−0,042; −0,029]* (0,944 / 0,979) | +0,006 [0,004; 0,008]* (0,444 / 0,438) | +0,180 [0,164; 0,197]* (0,981 / 0,801) | +0,323 [0,305; 0,341]* (0,944 / 0,621) | −0,054 [−0,062; −0,045]* (0,444 / 0,498) |
| 3b `urls+bare`, manual_seed | −0,010 [−0,032; 0] (0,950 / 0,960) | −0,049 [−0,094; −0,010]* (0,882 / 0,931) | +0,011 [−0,001; 0,025] (0,516 / 0,505) | +0,089 [0,011; 0,160]* (0,950 / 0,861) | −0,020 [−0,107; 0,064] (0,882 / 0,902) | +0,030 [−0,003; 0,063] (0,516 / 0,486) |
| 3b `urls+bare`, rephrased | −0,035 [−0,060; −0,015]* (0,924 / 0,959) | −0,038 [−0,057; −0,020]* (0,935 / 0,972) | +0,001 [−0,008; 0,008] (0,495 / 0,494) | +0,053 [0,013; 0,094]* (0,924 / 0,871) | +0,013 [−0,020; 0,050] (0,935 / 0,922) | +0,011 [−0,004; 0,027] (0,495 / 0,484) |
| 3b `body_only+bare`, manual_seed | −0,050 [−0,101; −0,010]* (0,832 / 0,881) | −0,049 [−0,092; −0,010]* (0,853 / 0,902) | −0,0005 [−0,020; 0,017] (0,491 / 0,492) | +0,356 [0,255; 0,457]* (0,832 / 0,475) | +0,235 [0,128; 0,337]* (0,853 / 0,618) | +0,059 [−0,003; 0,124] (0,491 / 0,432) |
| 3b `body_only+bare`, rephrased | −0,040 [−0,064; −0,019]* (0,911 / 0,950) | −0,034 [−0,051; −0,020]* (0,940 / 0,974) | −0,002 [−0,010; 0,006] (0,490 / 0,491) | +0,089 [0,045; 0,135]* (0,911 / 0,822) | +0,088 [0,044; 0,135]* (0,940 / 0,851) | +0,001 [−0,017; 0,020] (0,490 / 0,489) |

- **Trong phân phối:** trên test v6 hai ngưỡng chỉ đổi 39 nhãn, tất cả là FP thành TN (ΔRecall đúng 0, McNemar p
  3,6e-12); trên 4.167 dòng không From, FPR từ 0,0194 xuống 0,0084, ngang MLP đóng băng (0,0065, khoảng chứa 0). Trên bản
  test `strip_headers`, FPR về 0,0216 (ngang test v6 gốc 0,0220) với recall giảm 0,0045 (0,9906); `both` tương tự (FPR
  0,0482 → 0,0234, recall 0,9924 → 0,9845), `strip_links` gần như không đổi (chỉ 4.167 dòng đi ngưỡng 2). Kết quả này
  phần lớn là **đúng như cách dựng**: ngưỡng 2 được chọn trên cùng phép biến đổi `strip_headers`, áp lên split
  validation cùng phân phối với test, nên việc FPR của bản test `strip_headers` quay về mức test gốc là điều chờ đợi,
  không phải bằng chứng độc lập; bằng chứng ngoài phân phối là 3a en bên dưới. Bản test biến đổi là bằng chứng trong
  phân phối, không phải tập ngoài. MLP đóng băng không được chấm trên bản test biến đổi trong run này; theo
  `runs/2026-12-03_augment_compare_r2/transformed_test.csv`, trên bản `strip_headers` nó có recall 0,9887 và FPR 0,1103
  ở ngưỡng của nó, so với 0,9906 / 0,0216 của hai ngưỡng (hai số không ghép cặp trong run này, không có khoảng tin cậy
  cặp).
- **3a (E-PhishLLM):** trên en, ngưỡng 2 đổi điểm vận hành của run tăng cường từ FPR 0,203 / recall 0,797 sang FPR
  0,115 / recall 0,734 (precision 0,810 → 0,874). So với MLP đóng băng (FPR 0,048 / recall 0,324), nó vẫn gắn cờ nhiều
  email hợp lệ hơn nhưng bắt hơn gấp đôi số phishing; precision en ngang nhau (0,874 so với 0,881, khoảng chứa 0).
  ROC-AUC không đổi theo ngưỡng (en 0,878 so với 0,781 của run đóng băng). Trên non_en FPR vẫn 0,944 (recall 0,981):
  thứ hạng ở đó yếu (ROC-AUC `strip+bare` non_en 0,710 so với 0,657 của run đóng băng; `link_url+bare` 0,795 so với
  0,811), nên không ngưỡng nào tách được email hợp lệ không phải tiếng Anh mà không mất phần lớn phishing.
- **3b (PhishFuzzer):** biến thể chính `urls+sender` có From nên không đổi (Δ = 0). Ở `bare`, FPR giảm ít (manual_seed
  `body_only+bare` 0,902 → 0,853, `urls+bare` 0,931 → 0,882) và vẫn rất cao, precision không đổi (khoảng chứa 0). Thứ
  hạng gần mức đoán ngẫu nhiên: ROC-AUC tăng cường / đóng băng `urls+bare` 0,629 / 0,616 (manual_seed) và 0,609 / 0,619
  (rephrased), `body_only+bare` 0,497 / 0,399 và 0,598 / 0,602; ngay cả `urls+sender` chỉ 0,699 / 0,716 và 0,693 /
  0,727.
- **Kết luận:** ngưỡng thứ hai chọn trên validation bỏ header đưa FPR của run tăng cường trên email không header trong
  phân phối về mức test gốc, nhưng điều này phần lớn đúng như cách dựng (chọn trên cùng phép biến đổi, cùng phân phối).
  Bằng chứng ngoài phân phối là 3a en: FPR 0,203 → 0,115 với recall 0,797 → 0,734 và precision ngang MLP đóng băng.
  Theo cách dựng, ngưỡng thứ hai không đổi nhãn nào của email có From. Nó không sửa được non_en và PhishFuzzer: ở đó
  ROC-AUC chỉ 0,50–0,71, nên vấn đề là thứ hạng chứ không phải ngưỡng. Một seed train, một run; mỗi khoảng tính riêng
  cho từng ô, không hiệu chỉnh so sánh bội; số 3a/3b mang theo các lưu ý của run 3a/3b. Không đặt các số này cạnh số
  chép từ bài báo.

## Hiệu chỉnh xác suất: reliability, Brier, ECE (`calibration.py`)

Spec `_bmad-output/implementation-artifacts/spec-calibration.md`. Câu hỏi: điểm của các detector cách xác suất thật bao
xa, trong phân phối (test v6) và khi đổi nguồn (3a/3b)? Ngưỡng vận hành rất nhỏ (MLP IAP 0,0167, DistilBERT 0,000154)
và mọi detector gắn cờ quá nhiều email ngoài. Không train lại; chạy bằng `.venv` ở gốc, khoảng 1 phút.

```powershell
.venv/Scripts/python.exe calibration.py --output runs/<YYYY-MM-DD>_calibration [--resamples 1000]
```

- **Model và điểm** (xác suất lớp dương như đã lưu hoặc tính lại): MLP và XGBoost của
  `runs/2026-11-08_baseline_v6_local`, MLP của `runs/2026-12-03_augment_train` (`predict_proba` trên
  `data_X_validation`/`data_X_test` của chính run đó); DistilBERT `runs/2026-12-01_distilbert`, epoch 2 được chọn
  (cột `DistilBERT` và `DistilBERT_margin` của `validation_scores.csv.gz`/`test_scores.csv.gz`); MLP E-PhishGen
  `runs/2026-11-24_ephishgen_tfidf/scores/MLP.npz`. Trên 3a/3b: biến thể chính (3a `strip+bare`, 3b `urls+sender`)
  từ `scores.csv.gz` của run 3a/3b đóng băng (`IAP:MLP`, `IAP:XGBoost`, `EPhishGen:MLP`), của
  `runs/2026-12-03_external_test_augment` (`IAP:MLP`) và của `runs/2026-12-01_distilbert_external_r2`.
- **Hiệu chỉnh lại, chỉ fit trên validation v6:** Platt = hồi quy logistic không phạt trên logit(xác suất kẹp vào
  [1e-15, 1 − 1e-15]), riêng DistilBERT trên margin; isotonic = `IsotonicRegression(out_of_bounds='clip')` trên xác
  suất. Mỗi model fit một lần trên toàn bộ điểm và nhãn validation v6 của nó, rồi áp nguyên cho test và 3a/3b. Tham số
  Platt và các điểm gãy isotonic nằm trong `calibrators.json` (không pickle). Script áp chính bản JSON đó (khớp sklearn,
  sai lệch 0) và ghi lại nó trong `run_config.json`.
- **Chỉ số** theo model × đánh giá × lát × hiệu chỉnh (`raw`, `platt`, `isotonic`): Brier, ECE (10 bin độ rộng bằng
  nhau trên [0, 1], trung bình có trọng số của |điểm trung bình − tỷ lệ dương|, bin rỗng ghi count 0 và bị bỏ), log loss
  (điểm kẹp vào [1e-15, 1 − 1e-15]), ROC-AUC (NaN khi lát chỉ có một lớp), n, tỷ lệ dương. Lát: test v6 (all và từng
  nhóm dataset; mỗi nhóm chỉ có một lớp), 3a all/en/non_en, 3b manual_seed/rephrased (Phishing ∪ Valid). Khoảng 95%
  cho Brier, ECE và ΔBrier/ΔECE (hiệu chỉnh − raw) từ 1.000 lần bootstrap cụm seed 0 (v6: `_group`; 3a: dòng; 3b:
  `Original_ID`); mọi model và hiệu chỉnh của một lát dùng chung các lần bốc.
- **Kiểm trước khi ghi** (exit 2, không ghi gì):
  - Hai run IAP qua `et.check_iap_static`, TN/FP/FN/TP test ở ngưỡng run_manifest bằng `evaluation_results.csv`.
  - Run DistilBERT và 1b hoàn tất, file điểm khớp hash đã ghi, TN/FP/FN/TP test bằng `evaluation_results.csv`; chọn lại
    ngưỡng trên điểm validation phải cho đúng ngưỡng đã ghi.
  - Mọi dòng validation/test thẳng hàng với RecordId và nhãn của export v6.
  - Run 3a/3b hoàn tất, `scores.csv.gz` khớp `outputs_sha256`, đúng run IAP (`iap_run_sha256`) và đúng ngưỡng.
  - Dòng giữ lại và nhãn giống hệt giữa ba run của mỗi tập. Mỗi cột điểm tái tạo đúng ô `results.csv` của run đó.
  - Chỉ thư mục `--output` mới hoặc rỗng.

| File | Nội dung |
| --- | --- |
| `calibration.csv` | Brier/ECE kèm khoảng, log loss, ROC-AUC, n, tỷ lệ dương, điểm trung bình, số bin rỗng |
| `deltas.csv` | Platt/isotonic − raw: ΔBrier, ΔECE kèm khoảng; Δlog loss, ΔROC-AUC (chỉ điểm, không khoảng) |
| `reliability_bins.csv` | Mỗi bin: count, điểm trung bình, tỷ lệ dương, \|chênh lệch\| |
| `calibrators.json` | Tham số Platt, điểm gãy isotonic, chẩn đoán in-sample trên validation |
| `plots/reliability_*.png` | Biểu đồ reliability raw/platt/isotonic: test v6 all và từng lát 3a/3b |

**Run tham chiếu `runs/2026-12-04_calibration_r2`** (4/12/2026, 49 giây, `status: complete`, mọi phép kiểm đạt; TN/FP/FN/TP
khớp cho cả năm model). Run này thay cho `runs/2026-12-04_calibration`: `calibration.csv`, `reliability_bins.csv` và mọi
số của hai run giống hệt nhau, nhưng run đầu chạy bằng code trước bản vá review (hash code không còn khớp, `deltas.csv`
chỉ có một cột `Valid-resamples`, `calibrators.json` chưa có `positive_slope`). Không sửa run cũ. **Mọi calibrator chỉ fit trên validation v6; không fit, chọn hay chỉnh gì trên test hay 3a/3b.**

Test v6, lát all (n 78.398, 16,6% phishing, 67.009 cụm), khoảng 95% bootstrap cụm (dấu * nghĩa là khoảng Δ không chứa 0):

| Model | Brier raw | ECE raw | Brier / ECE Platt | ΔBrier / ΔECE Platt | Brier / ECE isotonic | ΔBrier / ΔECE isotonic |
| --- | --- | --- | --- | --- | --- | --- |
| MLP IAP | 0,0038 [0,0032; 0,0046] | 0,0017 [0,0013; 0,0027] | 0,0038 / 0,0015 | −0,00006 [−0,00016; 0,00002] / −0,0002 [−0,0007; 0,0003] | 0,0038 / 0,0014 | −0,00004 [−0,00011; 0,00002] / −0,0003 [−0,0005; 0,0001] |
| XGBoost IAP | 0,0064 [0,0059; 0,0070] | 0,0114 [0,0109; 0,0122] | 0,0059 / 0,0011 | −0,00049 [−0,00064; −0,00030]* / −0,0103 [−0,0113; −0,0092]* | 0,0059 / 0,0012 | −0,00045 [−0,00061; −0,00028]* / −0,0102 [−0,0112; −0,0090]* |
| MLP tăng cường | 0,0043 [0,0037; 0,0053] | 0,0021 [0,0015; 0,0032] | 0,0042 / 0,0021 | −0,00010 [−0,00029; 0,00004] / −0,0001 [−0,0010; 0,0009] | 0,0043 / 0,0013 | −0,00005 [−0,00016; 0,00004] / −0,0008 [−0,0013; −0,0003]* |
| DistilBERT | 0,0044 [0,0036; 0,0054] | 0,0042 [0,0034; 0,0052] | 0,0040 / 0,0019 | −0,00042 [−0,00053; −0,00032]* / −0,0023 [−0,0028; −0,0015]* | 0,0036 / 0,0008 | −0,00083 [−0,00117; −0,00054]* / −0,0034 [−0,0041; −0,0023]* |
| MLP E-PhishGen | 0,0174 [0,0161; 0,0189] | 0,0101 [0,0087; 0,0119] | 0,0168 / 0,0024 | −0,00063 [−0,00088; −0,00039]* / −0,0077 [−0,0087; −0,0058]* | 0,0167 / 0,0017 | −0,00075 [−0,00097; −0,00054]* / −0,0084 [−0,0089; −0,0066]* |

3a/3b, raw, biến thể chính (Brier / ECE kèm khoảng; tỷ lệ phishing 3a all 0,495, en 0,521, non_en 0,434; 3b 0,498):

| Model | 3a all | 3a en | 3a non_en | 3b manual_seed (n 203) | 3b rephrased (n 1.218) |
| --- | --- | --- | --- | --- | --- |
| MLP IAP | 0,376 [0,369; 0,383] / 0,364 [0,356; 0,371] | 0,407 [0,399; 0,416] / 0,411 [0,401; 0,419] | 0,306 [0,295; 0,317] / 0,267 [0,254; 0,281] | 0,319 [0,267; 0,372] / 0,301 [0,251; 0,373] | 0,336 [0,288; 0,384] / 0,321 [0,271; 0,378] |
| XGBoost IAP | 0,280 [0,275; 0,285] / 0,221 [0,214; 0,228] | 0,230 [0,224; 0,235] / 0,171 [0,164; 0,180] | 0,393 [0,382; 0,402] / 0,384 [0,370; 0,398] | 0,283 [0,242; 0,323] / 0,251 [0,198; 0,317] | 0,311 [0,272; 0,353] / 0,300 [0,247; 0,358] |
| MLP tăng cường | 0,253 [0,247; 0,258] / 0,230 [0,224; 0,237] | 0,192 [0,185; 0,199] / 0,188 [0,180; 0,195] | 0,389 [0,377; 0,400] / 0,388 [0,374; 0,401] | 0,348 [0,294; 0,403] / 0,356 [0,298; 0,422] | 0,393 [0,339; 0,450] / 0,384 [0,328; 0,447] |
| DistilBERT | 0,318 [0,312; 0,325] / 0,317 [0,310; 0,324] | 0,210 [0,203; 0,217] / 0,208 [0,201; 0,215] | 0,561 [0,547; 0,574] / 0,562 [0,548; 0,576] | 0,505 [0,435; 0,568] / 0,506 [0,435; 0,569] | 0,514 [0,452; 0,580] / 0,515 [0,452; 0,582] |
| MLP E-PhishGen | 0,264 [0,258; 0,270] / 0,241 [0,234; 0,248] | 0,186 [0,180; 0,193] / 0,160 [0,154; 0,168] | 0,440 [0,428; 0,452] / 0,424 [0,409; 0,438] | 0,410 [0,346; 0,469] / 0,385 [0,331; 0,464] | 0,448 [0,396; 0,504] / 0,432 [0,380; 0,494] |

- **Trong phân phối, điểm đã gần xác suất.** Bằng chứng chính là Brier và log loss, không phải ECE riêng lẻ. Brier raw
  trên test v6 từ 0,0038 (MLP IAP) đến 0,0174 (MLP E-PhishGen) và log loss từ 0,019 đến 0,071, so với 0,139 và 0,450
  khi luôn đoán tỷ lệ dương 0,166. Hiệu chỉnh lại chỉ giảm Brier tối đa 0,0008 và log loss tối đa 0,013; nếu điểm lệch xa
  xác suất thì hai số này phải giảm nhiều hơn. ECE raw từ 0,0017 (MLP IAP) đến 0,0114 (XGBoost IAP), nhưng với 10 bin
  độ rộng bằng nhau, 95,7–99,8% điểm test v6 nằm ở hai bin ngoài cùng ([0; 0,1) và [0,9; 1]), nên ECE chủ yếu đo hai bin
  đó và gần như không nói gì về vùng quanh ngưỡng. ECE còn bị lệch lên (lỗi trong từng bin cộng theo giá trị tuyệt đối),
  nên khoảng percentile của nó lệch một phía (MLP IAP raw 0,0017 [0,0013; 0,0027]). Với MLP IAP và MLP tăng cường, hiệu chỉnh lại gần như không đổi gì: các khoảng ΔBrier chứa 0,
  chỉ ΔECE isotonic của MLP tăng cường (−0,0008) loại trừ 0. XGBoost IAP lệch nhiều nhất: điểm trung bình 0,1716 so với
  tỷ lệ dương 0,1664, còn ở các bin giữa tỷ lệ phishing lại cao hơn điểm (xem `plots/reliability_v6_test_all.png`);
  Platt đưa ECE về 0,0011. DistilBERT (isotonic: ECE 0,0042 → 0,0008) và MLP E-PhishGen (0,0101 →
  0,0017) cũng cải thiện rõ, với khoảng ΔBrier và ΔECE không chứa 0. Platt giữ nguyên ROC-AUC (mọi hệ số góc dương);
  isotonic đổi ROC-AUC trên test v6 dưới 0,0001. Run này không đo hiệu chỉnh ở vùng quanh ngưỡng vận hành (0,0167,
  0,000154 đều nằm trong bin đầu, nơi chứa phần lớn email hợp lệ), nên không kết luận được điểm ở đúng ngưỡng có nghĩa
  là bao nhiêu phần trăm phishing. Các ngưỡng này do quy tắc chọn ngưỡng đặt ra (recall lớn nhất với precision
  validation ≥ 0,9).
- **Hệ số Platt** (`calibrators.json`, fit trên validation, Platt = expit(a·x + b), x = logit hoặc margin): MLP IAP
  a 0,804 / b −0,218, MLP tăng cường 0,703 / −0,409, DistilBERT 0,581 / 0,275 (trên margin), MLP E-PhishGen 0,592 /
  0,211, XGBoost IAP 1,723 / 0,283. Mọi a đều dương, nên Platt giữ nguyên thứ hạng. a < 1 nghĩa là điểm quá tự tin
  (Platt kéo logit về gần 0, tức kéo điểm về phía 0,5); a > 1 nghĩa là XGBoost thiếu tự tin (Platt đẩy điểm ra xa 0,5).
- **Theo nhóm dataset** (mỗi lát một lớp, ROC-AUC NaN): ECE raw cao nhất ở nguồn phishing, nhất là malspam (MLP
  E-PhishGen 0,195, XGBoost 0,083, MLP IAP 0,021) và EPVME (0,097 / 0,054 / 0,017); ở nguồn hợp lệ ECE ≤ 0,048 (cao
  nhất là XGBoost trên SpamAssassin).
- **3a/3b: xa xác suất, và hiệu chỉnh từ v6 không sửa được.** Brier raw từ 0,186 đến 0,561, ECE từ 0,160 đến 0,562.
  - Hướng lệch khác nhau theo model. Trên 3a en, MLP IAP có điểm trung bình 0,113 trong khi 52% là phishing (đoán quá
    thấp). Trên 3a non_en, DistilBERT có điểm trung bình 0,996 trong khi 43% là phishing (đoán quá cao).
  - Hiệu chỉnh từ validation v6 làm XGBoost IAP tệ hơn ở mọi lát 3a/3b (ΔBrier +0,020 đến +0,093, khoảng không chứa
    0). Với bốn model còn lại, mọi ô (lát × Platt/isotonic) đều giảm Brier (từ 0,001 đến 0,057), trừ đúng hai ô của MLP
    tăng cường trên 3a en: Platt +0,0015 [0,0008; 0,0022] (khoảng không chứa 0) và isotonic +0,0004 [−0,0002; 0,0010].
    Về ECE còn thêm MLP IAP trên 3a en (+0,0006 và +0,0002, khoảng chứa 0) và MLP tăng cường trên 3a en (+0,0070 và
    +0,0021, khoảng không chứa 0).
  - Sau hiệu chỉnh, mọi model vẫn có Brier ≥ 0,17 trên mọi lát 3a/3b (thấp nhất: Platt của MLP E-PhishGen trên 3a en, 0,171).
  - Tỷ lệ lớp của 3a/3b (khoảng một nửa là phishing) khác v6 (16,6%), và nguồn cũng khác. Vì vậy số 3a/3b gộp cả lệch
    tỷ lệ lớp lẫn lệch nguồn. Chúng không chứng minh rằng hiệu chỉnh fit trên v6 chuyển được sang dữ liệu khác; chỉ dùng
    để chẩn đoán.
- Isotonic là hàm bậc thang nên gộp nhiều điểm thành bằng nhau, và ROC-AUC có thể giảm trên 3a/3b: MLP IAP 3a en
  0,781 → 0,746, DistilBERT 3b rephrased 0,527 → 0,485 và manual_seed 0,556 → 0,518. Log loss tăng khi isotonic trả
  đúng 0 hoặc 1 cho nhãn sai (DistilBERT 3b manual_seed 4,84 → 7,82, rephrased 5,05 → 9,08), dù Brier và ECE giảm.
  ΔROC-AUC và Δlog loss chỉ là ước lượng điểm, không có khoảng tin cậy.
- Một seed train mỗi model, một run; mỗi khoảng tính riêng cho từng ô, không hiệu chỉnh so sánh bội. Số 3a/3b mang theo
  các lưu ý của run 3a/3b. Không đặt các số này cạnh số chép từ bài báo.

## Baseline Bountakas et al. (ARES 2021) trên split v6 (`bountakas_baseline.py`)

Spec `_bmad-output/implementation-artifacts/spec-bountakas-baseline.md`. Báo cáo có trích baseline NLP × ML kinh điển
chỉ đọc body của P. Bountakas, K. Koutroumpouchos, C. Xenakis, "A Comparison of Natural Language Processing and
Machine Learning Methods for Phishing Email Detection", ARES 2021 (doi 10.1145/3465481.3469205): TF-IDF / Word2Vec /
BERT × LR, DT, RF, GBT, NB. Script này cài lại quy trình đó trên **đúng** split v6, rồi so tổ hợp được chọn với MLP
IAP và DistilBERT trên cùng các dòng test. Mã được viết lại từ mô tả của bài báo (mục 3.2–3.6) bằng sklearn, gensim và
transformers. Không sao chép hay dịch mã của repo tác giả
(`KostasKoutrou/Text_Phishing_Email_ML_Classification`, GPL-3.0). Phạm vi chỉ là baseline trên split v6; tái lập trên
bộ Nazario 2015–2020 + Enron của bài báo (nếu làm) sẽ là spec riêng. Chạy bằng `.venv` ở gốc, cần CUDA cho BERT.

```powershell
.venv/Scripts/python.exe download_bountakas_resources.py
.venv/Scripts/python.exe bountakas_baseline.py --output runs/<YYYY-MM-DD>_bountakas [--workers 8]
```

- **Tài nguyên ghim** (`download_bountakas_resources.py`, vào `external/` mà git bỏ qua): `external/bert-base-cased/`
  gồm 5 file (`config.json`, `vocab.txt`, `tokenizer.json`, `tokenizer_config.json`, `model.safetensors`, không pickle)
  của `google-bert/bert-base-cased` tại commit `cd5ef92a9fb2f889e972770a36d4ed042daf221e`. SHA-256 của
  `model.safetensors` là oid LFS do huggingface.co công bố; 4 file nhỏ khớp git blob SHA-1 của API lúc ghim.
  `external/nltk_data/` gồm `corpora/wordnet.zip`, `corpora/omw-1.4.zip` và
  `taggers/averaged_perceptron_tagger_eng.zip` (bản JSON) của `nltk/nltk_data` tại commit gh-pages
  `550b6625bcef1f2abff2ff770a5a0d272c9c6b2a`; SHA-256 trùng `sha256_checksum` trong `index.xml` của commit đó. NLTK đọc
  thẳng các file zip, không giải nén. File đã có được kiểm lại offline và không gửi request nào. File lạ trong hai thư
  mục (ví dụ `pytorch_model.bin`) bị từ chối. Mỗi lần chạy, `bountakas_baseline.py` kiểm lại cả hai thư mục; sai một
  file thì exit 2 và không ghi gì. `nltk.data.path` chỉ trỏ vào `external/nltk_data`.
- **Văn bản**: trường `text` (chỉ body, như bài báo) của `fields_<split>.jsonl.gz` trong run 1b
  (`runs/2026-11-24_ephishgen_tfidf`, hash ghim trong manifest 1b). RecordId và số dòng của cả 3 file được kiểm so với
  metadata export trước khi ghi gì; nhãn lấy từ export.
- **Tiền xử lý** (bài báo mục 3.3): bỏ khối `script`/`style`, chú thích và thẻ HTML rồi giải mã thực thể (thẻ = tên
  thẻ theo sau là khoảng trắng, `/` hoặc `>`, trên một dòng, nên `<http://...>` hay `<user@host>` trong văn bản thuần
  được giữ lại cho bước thay URL); chuyển chữ thường; thay URL (`http://`, `https://`, `ftp://`, `www.`) bằng token `urltoken`; token = chuỗi a–z liên tiếp; bỏ stop
  word (danh sách tiếng Anh đầy đủ của NLTK 3.10.3, `preprocess.NLTK_ENGLISH_STOPWORDS`); gắn từ loại bằng
  `PerceptronTagger`; lemmatize bằng WordNet theo từ loại (J→a, V→v, N→n, R→r, còn lại là danh từ). Bước này chạy song
  song (`--workers`, mặc định min(8, số CPU − 1)); số worker không đổi kết quả. Body không còn token a–z nào vẫn giữ
  dòng: vector TF-IDF và Word2Vec bằng 0, BERT nhận `[CLS] [SEP]`.
- **Đặc trưng**: TF-IDF = đếm token băm vào 500 cột (MurmurHash3 32-bit seed 42, như Spark ML HashingTF) nhân IDF học
  trên train, log((m + 1)/(df + 1)), bằng 0 khi df < 2. Word2Vec = gensim skip-gram, hierarchical softmax (negative 0),
  100 chiều, cửa sổ 5, min count 5, 1 epoch, seed 42, một worker, `sample=0`, câu train cắt từng đoạn 1.000 token; chỉ
  train trên train. Vector văn bản = trung bình vector của các từ có trong vocab, không có từ nào thì vector 0. BERT =
  `bert-base-cased` đóng băng trên văn bản đã làm sạch, lấy trung bình embedding lớp cuối theo attention mask trên 512
  token đầu (gồm cả `[CLS]`/`[SEP]`), fp16 autocast trên CUDA.
- **Classifier** (siêu tham số của bài báo, mục 3.6; seed 42): LR `C=inf` (không phạt), `max_iter=10`, lbfgs; DT độ
  sâu 5; RF 20 cây, độ sâu 5; GBT 5 vòng, độ sâu 3, learning rate 0,1, log loss; NB multinomial, smoothing 1,0. Trên
  Word2Vec/BERT, NB nhận đặc trưng qua `MinMaxScaler(clip=True)` fit trên train. Mỗi tổ hợp trong 15 tổ hợp được fit một
  lần trên train.
- **Chỉ validation chọn**: ngưỡng của từng tổ hợp bằng `evaluate.select_threshold` (precision validation ≥ 0,9), tổ hợp
  bằng `evaluate.validation_rank`. Test được chấm một lần, ở ngưỡng validation (số chính) và ở 0,5 (ngưỡng của bài
  báo, chỉ để chẩn đoán).
- **Đối tác trên cùng 78.398 dòng test**: MLP của IAP (`runs/2026-11-08_baseline_v6_local`, chấm lại trên
  `data_X_test` ở ngưỡng `run_manifest`; TN/FP/FN/TP phải bằng `evaluation_results.csv` của run đó) và DistilBERT
  (`runs/2026-12-01_distilbert`: `test_scores.csv.gz` cột `DistilBERT` ở ngưỡng trong `run_config.json`; run phải
  `complete`, file khớp `outputs_sha256`, TN/FP/FN/TP phải bằng `evaluation_results.csv` của nó).
  `paired_tests.csv`: tổ hợp được chọn − đối tác cho ROC-AUC, AP, Recall, FPR, khoảng 95% từ 1.000 lần bootstrap cặp
  theo cụm `_group` (seed 0, `block_ablation.cluster_weights`/`WeightedArm`) và p McNemar chính xác
  (`block_ablation.mcnemar_exact`).
- **Kiểm trước khi ghi bất kỳ file nào** (exit 2): `--output` phải mới hoặc rỗng (không chạy tiếp), tài nguyên khớp
  ghim, hash metadata export, manifest 1b hoàn tất và fields khớp hash, fields thẳng hàng RecordId, mọi artifact IAP khớp
  `run_manifest`, ma trận nhầm lẫn của hai đối tác bằng bản đã lưu, RecordId/nhãn của đối tác đúng như export, có CUDA
  (`--allow-cpu` chỉ cho test). Script tự chạy lại dưới `PYTHONHASHSEED=0`, vì gensim khởi tạo vector bằng `hash()`.
  `run_config.json` ghi đường dẫn và hash mọi đầu vào, ghim tài nguyên, siêu tham số, thiết bị, hash code (script, các
  module dự án mà nó import), phiên bản thư viện, thống kê tiền xử lý/đặc trưng, thời gian từng bước và danh sách độ lệch
  so với bài báo (`deviations`).

| File | Nội dung |
| --- | --- |
| `validation_results.csv` | 15 tổ hợp: ngưỡng/precision/recall/F2 từ `select_threshold`, AP và ROC-AUC validation, số liệu ở 0,5, số ConvergenceWarning, thời gian fit, `Selected-on-validation` (cảnh báo khác khi fit nằm trong `run_config.json` → `fits` → `other_warnings`) |
| `evaluation_results.csv` | 15 tổ hợp × `Threshold-rule` (`validation`, `0.5`): số liệu test của `evaluate.classification_metrics` |
| `evaluation_by_source.csv` | Như trên, theo `Source` của test |
| `paired_tests.csv` | Tổ hợp được chọn − MLP IAP và − DistilBERT (ROC-AUC, AP, Recall, FPR; CI bootstrap cụm; McNemar) |
| `validation_scores.csv.gz`, `test_scores.csv.gz` | `RecordId`, `Source`, `Class` và xác suất lớp dương của 15 tổ hợp trên validation (để kiểm lại ngưỡng và lựa chọn) và trên test |
| `run_config.json` | Cấu hình, trạng thái (`running`, `complete`, `refused`, `failed`), thống kê, tổ hợp và ngưỡng được chọn, hash output, `deviations` |

**Run tham chiếu `runs/2026-12-04_bountakas_r2`** (4/12/2026, khoảng 73 phút trên i7-11800H và RTX 3060 Laptop:
tiền xử lý 8 worker 33 phút, TF-IDF 2,2 phút, Word2Vec 10 phút, BERT 18 phút, 15 classifier 7,6 phút; `status:
complete`, `code_changed_during_run` rỗng, log `runs/2026-12-04_bountakas_r2.log`). Run này thay thế
`runs/2026-12-04_bountakas`: output của run cũ khác vì nó chạy trước bản vá thẻ HTML (URL nằm trong ngoặc nhọn như
`<http://...>` bị xoá cùng "thẻ") và không có `validation_scores.csv.gz`. Không bao giờ sửa run cũ đó. Tiền xử lý:
trung vị 80–84 token/email, trung bình 533–557 (đuôi rất dài); 3.155 email train, 1.097 validation, 1.082 test không
còn token nào; email có `urltoken`: 66.251 train, 22.899 validation, 22.423 test. Vocab Word2Vec 672.818 từ. BERT cắt
ở 512 token 11,3–12,2% email. Mỗi LR có đúng một ConvergenceWarning; không có cảnh báo nào khác khi fit
(`other_warnings` rỗng). Hai đối tác cho đúng TN/FP/FN/TP đã lưu (MLP IAP 63.854/1.496/30/13.018, DistilBERT
63.831/1.519/20/13.028).

Validation (78.662 dòng, 12.824 dương) và test (78.398 dòng, 13.048 dương) của cả 15 tổ hợp. Ngưỡng là ngưỡng
validation; cột cuối là recall/FPR test ở 0,5 (chẩn đoán). `*` = không đạt precision 0,9 trên validation (ngưỡng theo
F2):

| Tổ hợp | Ngưỡng | AP val | Precision / Recall val | Precision test | Recall test | FPR test | ROC-AUC test | AP test | FN | FP | Recall/FPR ở 0,5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TF-IDF/LR | 0,489 | 0,642 | 0,900 / 0,358 | 0,912 | 0,369 | 0,0071 | 0,833 | 0,656 | 8.230 | 464 | 0,355 / 0,0055 |
| TF-IDF/DT | 0,917 | 0,496 | 0,971 / 0,085 | 0,957 | 0,075 | 0,0007 | 0,795 | 0,507 | 12.067 | 44 | 0,318 / 0,0166 |
| TF-IDF/RF | 0,274 | 0,705 | 0,900 / 0,362 | 0,897 | 0,383 | 0,0088 | 0,895 | 0,717 | 8.049 | 572 | 0,085 / 0,0003 |
| TF-IDF/GBT | 0,316 | 0,522 | 0,908 / 0,214 | 0,892 | 0,200 | 0,0048 | 0,809 | 0,530 | 10.437 | 316 | 0,046 / 0,0002 |
| TF-IDF/NB * | 2,9e-26 | 0,472 | 0,198 / 0,921 | 0,203 | 0,925 | 0,7248 | 0,734 | 0,489 | 976 | 47.368 | 0,315 / 0,0326 |
| **Word2Vec/LR** (chọn) | 0,654 | 0,879 | 0,900 / 0,677 | 0,900 | 0,666 | 0,0148 | 0,964 | 0,879 | 4.354 | 968 | 0,739 / 0,0258 |
| Word2Vec/DT | 0,780 | 0,782 | 0,916 / 0,557 | 0,915 | 0,532 | 0,0099 | 0,926 | 0,782 | 6.108 | 645 | 0,626 / 0,0156 |
| Word2Vec/RF | 0,381 | 0,850 | 0,901 / 0,670 | 0,906 | 0,658 | 0,0136 | 0,951 | 0,854 | 4.458 | 890 | 0,535 / 0,0060 |
| Word2Vec/GBT | 0,310 | 0,790 | 0,901 / 0,555 | 0,906 | 0,530 | 0,0109 | 0,921 | 0,791 | 6.138 | 714 | 0,165 / 0,0005 |
| Word2Vec/NB * | 0,169 | 0,669 | 0,488 / 0,844 | 0,493 | 0,831 | 0,1704 | 0,917 | 0,684 | 2.209 | 11.134 | 0,000 / 0,0000 |
| BERT/LR | 0,716 | 0,806 | 0,900 / 0,494 | 0,911 | 0,452 | 0,0088 | 0,922 | 0,802 | 7.148 | 573 | 0,629 / 0,0252 |
| BERT/DT | 0,870 | 0,622 | 0,917 / 0,247 | 0,946 | 0,224 | 0,0026 | 0,821 | 0,618 | 10.125 | 167 | 0,415 / 0,0142 |
| BERT/RF | 0,297 | 0,742 | 0,900 / 0,515 | 0,902 | 0,512 | 0,0111 | 0,893 | 0,749 | 6.372 | 728 | 0,321 / 0,0037 |
| BERT/GBT | 0,311 | 0,614 | 0,902 / 0,343 | 0,915 | 0,312 | 0,0058 | 0,793 | 0,610 | 8.978 | 379 | 0,058 / 0,0000 |
| BERT/NB * | 0,088 | 0,381 | 0,285 / 0,843 | 0,288 | 0,835 | 0,4118 | 0,748 | 0,372 | 2.156 | 26.914 | 0,099 / 0,0178 |

So sánh trên cùng các dòng test (mỗi arm ở ngưỡng validation của nó; `Delta` = Word2Vec/LR − đối tác):

| Đối tác | Recall (Δ, CI 95%) | FPR (Δ, CI 95%) | ROC-AUC (Δ, CI 95%) | AP (Δ, CI 95%) | Chỉ W2V/LR đúng / chỉ đối tác đúng |
| --- | --- | --- | --- | --- | --- |
| MLP IAP (0,9977 / 0,0229 / 0,99945 / 0,9977) | −0,331 [−0,364; −0,296] | −0,0081 [−0,0107; −0,0049] | −0,0358 [−0,0395; −0,0319] | −0,119 [−0,137; −0,097] | 1.288 / 5.084 |
| DistilBERT (0,9985 / 0,0232 / 0,99974 / 0,9989) | −0,332 [−0,365; −0,296] | −0,0084 [−0,0109; −0,0055] | −0,0361 [−0,0398; −0,0321] | −0,120 [−0,138; −0,098] | 1.252 / 5.035 |

- Validation chọn **Word2Vec/LR** (recall validation 0,677 ở precision 0,900). Bài báo cũng thấy Word2Vec/LR tốt nhất
  trên bộ mất cân bằng của họ. Trên test, tổ hợp này bỏ sót 4.354 trong 13.048 email phishing (recall 0,666), so với
  30 của MLP IAP và 20 của DistilBERT. FPR thấp hơn (0,0148 so với 0,0229/0,0232) vì ngưỡng chọn trên validation dừng ở
  recall thấp hơn nhiều. Về xếp hạng (ROC-AUC 0,964, AP 0,879) nó kém xa cả hai; mọi khoảng tin cậy không chứa 0.
  McNemar p dưới giới hạn số thực (in ra 0) với cả hai đối tác.
- Theo nhóm nguồn, tỷ lệ gắn cờ của Word2Vec/LR ở ngưỡng validation: nazario 0,772, phishing_pot 0,760, epvme 0,634,
  malspam 0,452 (recall); FPR trec 0,022, spamassassin 0,016, enron 0,013, ceas 0,012, ling 0,011. Email có vector 0
  (không còn token nào trong vocab; 1.098 dòng test) đều nhận cùng điểm 0,764 (chỉ hệ số chặn), cao hơn ngưỡng 0,654,
  nên bị gắn cờ hết: 914 phishing (chủ yếu EPVME 646, malspam 161; 914 trong 8.694 TP) và 184 email hợp lệ (184 trong
  968 FP).
- Ở ngưỡng 0,5 của bài báo, Word2Vec/LR cho recall 0,739, FPR 0,0258; điểm làm việc khác, xếp hạng không đổi.
- NB không đạt precision 0,9 trên validation với cả ba bộ đặc trưng, nên ngưỡng rơi về nhánh F2 của
  `evaluate.select_threshold`. Kết quả là ngưỡng rất thấp và gắn cờ quá nhiều: FPR test TF-IDF/NB 0,725, BERT/NB 0,412,
  Word2Vec/NB 0,170 (recall 0,925 / 0,835 / 0,831). Ở 0,5, Word2Vec/NB không gắn cờ email nào. Điều này là hệ quả của
  cách chọn ngưỡng chung của benchmark trên điểm NB lệch, không phải lỗi dữ liệu.
- Cài lại này yếu hơn nhiều so với kết quả bài báo báo cáo trên bộ dữ liệu nhỏ của họ. Có nhiều lý do có thể: dữ liệu
  v6 lớn và đa nguồn hơn, LR chỉ 10 vòng lbfgs không chuẩn hoá (ConvergenceWarning ở cả 3 bộ đặc trưng), TF-IDF chỉ 500
  cột băm, cây nông, không chọn đặc trưng. Run này không tách được các nguyên nhân đó.
- **Độ lệch so với bài báo** (đầy đủ trong `run_config.json` → `deviations`): dữ liệu là split v6 (có validation) thay
  vì Nazario 2015–2020 + Enron 80:20; body lấy từ lần đọc lại 1b thay vì bộ parse của tác giả; sklearn/gensim/
  transformers thay cho Apache Spark (Spark ML, Spark NLP); không dùng chọn đặc trưng chi-square (bài báo không nêu số
  đặc trưng, run mặc định của tác giả không dùng); danh sách stop word NLTK 3.10.3 đầy đủ và token URL `urltoken` (bài
  báo không nêu); TF-IDF theo công thức Spark HashingTF/IDF (đếm thô, log((m+1)/(df+1))) thay vì TF chuẩn hoá và
  log(n/df) của phương trình 2–3; Word2Vec `sample=0`, câu cắt 1.000 token, vector văn bản chỉ lấy trung bình trên từ có
  trong vocab (Spark chia cho mọi token); BERT: model, độ dài, cách gộp và fp16 do spec chọn (bài báo không nêu), GPU
  không tất định; LR lbfgs không chuẩn hoá nội bộ như Spark; DT/RF/GBT chia theo giá trị chính xác thay vì maxBins
  32/16 của Spark, RF `max_features="sqrt"`; NB trên embedding kẹp validation/test về [0, 1]; ngưỡng validation là số
  chính, 0,5 chỉ để chẩn đoán; một seed (42); `omw-1.4` được ghim theo quyết định nhưng NLTK 3.10.3 không đọc nó khi
  lemmatize tiếng Anh.
- Đây là kết quả trong cùng phân phối, một seed. Không đặt các số này chung bảng với số chép từ bài báo.

## Giới hạn cần biết

- **Mỗi nguồn chỉ chứa một lớp.** Ví dụ Enron toàn email hợp lệ, Nazario toàn phishing. Model có thể học "nguồn" thay vì "phishing", nên hãy xem `evaluation_by_source.csv` chứ đừng chỉ nhìn F1 tổng.
- **Spam** có nhãn rõ chỉ đến từ SpamAssassin (khoảng năm 2002), nên tầng `phishing_vs_spam` dễ học theo thời kỳ.
- `Dataset/phishing_pot/email/sample-3989.csv` là danh sách dữ liệu cá nhân bị rò rỉ, không phải email. Loader không đọc nó. Không commit thư mục này.
- **Antivirus** (Defender, Kaspersky…) có thể cách ly mẫu EPVME/Phishing Pot/TREC chứa malware khi chúng được giải nén hoặc mở. Loader ghi lại các file bị chặn (`files_blocked_by_antivirus`) và mẫu Phishing Pot thiếu so với git (`phishing_pot_missing_from_checkout`) thay vì dừng, nên số email đọc được có thể khác nhau giữa các máy. Thêm `Dataset/` vào exclusion trước khi chuẩn bị dữ liệu.
- **Suy luận** phải dùng `preprocess.extract_baseline_features()` và `preprocess.infer_document_vector()` để vector khớp với lúc train. Hàm đầu luôn trả đủ 134 cột; với run `--feature-set no_era_proxies`, chọn các cột theo `settings.feature_names` trong manifest trước khi scale.

## Web demo

Web demo chạy model thật từ một run schema 2 ghim bằng `RUN_PATH` trong `web/backend/policy.py` hoặc biến môi
trường `IAP_WEB_RUN_PATH` (đường dẫn tương đối tính từ `web/`), không train hay đánh giá lại. Run được đóng gói vào
`web/model/` (git bỏ qua) bằng `python web/scripts/bundle-run.py --run runs/2026-11-02_baseline_v6` (bản sao đã
kiểm hash của `runs/baseline_v6` upstream), nên thư mục `web/` chạy được khi chép riêng. Làm theo
[web/backend/README.md](web/backend/README.md) để chạy backend bằng `web/.venv` (`python -m backend` từ `web/`), và
cấu hình cùng token server-only cho app Next trong [web/](web/README.md) (`cd web/frontend`, `npm.cmd run dev`).
Python service và app Next chỉ bind loopback.

Web demo không dùng `preprocess.py` và `pipeline_cache.py` ở thư mục này mà dùng bản sao đóng băng trong
`web/backend/frozen_pipeline/` (đúng byte code upstream `a202d55` đã train run đang pin), và từ chối run có chữ ký
tiền xử lý khác bản sao đó. Sửa hai file ở thư mục gốc không ảnh hưởng web. Từ khi merge v6, nội dung hai file ở
gốc giống hệt bản đóng băng, nhưng chữ ký băm cả byte xuống dòng: `preprocess.py` đóng băng là CRLF như lúc upstream
train, còn bản ở gốc luôn là LF (`.gitattributes` ở gốc đặt `eol=lf`, như blob upstream), nên run train ở gốc có
chữ ký khác run đang pin. Muốn web dùng run khác thì chép nguyên byte
hai file đã train run đó vào `web/backend/frozen_pipeline/`, đóng gói và pin run mới, tạo lại fixture test
(`web/backend/tests/build_fixture.py`) và chạy test web backend.

## Kiểm tra

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

Ngày 1/12/2026, 248 trên 249 test đạt và 1 bị bỏ qua (test QR cần zxing-cpp), khoảng 340 giây với `.venv` ở gốc
(chạy song song với run DistilBERT). `tests/test_distilbert_baseline.py` (27 test lúc đó, 30 sau bản vá review cùng ngày, khoảng 10 giây) dùng một
DistilBERT tí hon khởi tạo ngẫu nhiên, chạy CPU, không tải gì. Cũng ngày 1/12/2026, sau khi thêm
`tests/test_distilbert_external.py` (18 test lúc đó, 22 sau bản vá review cùng ngày, khoảng 18 giây, DistilBERT tí hon trên CPU và hai run 3a/3b tổng hợp),
269 trên 270 test đạt và 1 bị bỏ qua (QR), khoảng 350 giây với `.venv` ở gốc (chạy song song với run
`distilbert_external.py`).
Ngày 3/12/2026, sau khi thêm `tests/test_deployment_cost.py` (27 test lúc đó, khoảng 7 giây, bộ phát hiện giả chạy trong
tiến trình con, không cần dữ liệu thật hay GPU), 301 test chạy, đạt hết trừ 1 bị bỏ qua (QR), khoảng 445 giây với `.venv` ở gốc (chạy
song song với một lần đọc lại tập test để chẩn đoán); sau bản vá phép kiểm token cùng ngày, `tests.test_deployment_cost`
chạy lại 27/27 đạt; sau bản vá review cùng ngày (test đọc lại thất bại, nối `run()` với phép kiểm, từ chối
đầu vào, phân rã Doc2Vec, `message_fields` với HTML và charset khác UTF-8) `tests.test_deployment_cost` có 37 test,
đạt hết, khoảng 3 giây.
Cũng ngày 3/12/2026, sau khi thêm `tests/test_group_importance.py` (13 test lúc đó, 16 sau bản vá review cùng ngày, khoảng 6 giây, run IAP tổng hợp với MLP
và XGBoost nhỏ cùng hai run 3a/3b tổng hợp), 324 test chạy, đạt hết trừ 1 bị bỏ qua (QR), khoảng 340 giây với `.venv`
ở gốc (chạy song song với run `runs/2026-12-03_group_importance`). Sau bản vá review, 327 test chạy, đạt hết trừ 1 bị bỏ qua (QR).
Cũng ngày 3/12/2026, sau khi thêm `tests/test_augment_training.py` (23 test lúc đó, kể cả test hồi quy khoá dedup; 34 sau bản vá review cùng ngày, khoảng 20 giây, chạy được với cả `.venv311` và `.venv`: ba phép biến đổi trên email multipart/HTML dựng tay,
build-export trên corpus tổng hợp với mọi dòng từ chối, compare trên hai run IAP tổng hợp và các run 3a/3b tổng hợp),
350 test chạy, đạt hết trừ 1 bị bỏ qua (QR), khoảng 390 giây với `.venv` ở gốc (chạy song song với `train.py` của
`runs/2026-12-03_augment_train`).
Ngày 4/12/2026, sau khi thêm `tests/test_headerless_threshold.py` (21 test lúc đó, khoảng 13 giây với `.venv311`: quy
tắc định tuyến, chọn ngưỡng 2 và nhánh F2, mọi dòng từ chối của spec, khoảng tin cậy/McNemar so với tính tay, trên thế
giới tổng hợp của `tests/test_augment_training.py` cộng `emails.zip`), 382 test chạy, đạt hết trừ 1 bị bỏ qua (QR),
khoảng 470 giây với `.venv` ở gốc (chạy song song với `runs/2026-12-04_headerless_threshold`). Sau bản vá review cùng
ngày, 387 test chạy, đạt hết trừ 1 bị bỏ qua (QR), khoảng 457 giây với `.venv` ở gốc; `tests.test_headerless_threshold` có 26 test (khoảng 16 giây, đạt hết với `.venv311`): thêm so dòng có From với
ô `results.csv` và TN/FP/FN/TP tính lại, định tuyến theo byte `.eml` (member envelope không có From đi ngưỡng 2), tính
lại độc lập điểm bản sao validation và ngưỡng 2, tính lại giá trị `transformed_test.csv`, dòng validation biến đổi lỗi,
và baseline đóng băng bằng `evaluation_results.csv`.
Cũng ngày 4/12/2026, sau khi thêm `tests/test_calibration.py` (16 test lúc đó, 19 sau bản vá review cùng ngày, khoảng 15 giây: Brier/ECE/log loss so với tính tay,
bin rỗng, lát một lớp, Platt/isotonic chỉ fit trên validation, mọi dòng từ chối của spec trên thế giới tổng hợp), 403
test chạy, đạt hết trừ 1 bị bỏ qua (QR), khoảng 370 giây với `.venv` ở gốc.
Cũng ngày 4/12/2026, sau khi thêm `tests/test_bountakas_baseline.py` (25 test lúc đó, 28 sau bản vá review cùng ngày, khoảng 16 giây: luật tiền xử lý với bộ
gắn từ loại/lemmatizer giả, một test dùng dữ liệu NLTK thật nếu đã tải, TF-IDF băm và IDF, vector Word2Vec rỗng,
siêu tham số, chọn chỉ trên validation, mọi dòng từ chối của spec trên thế giới tổng hợp với BERT tí hon trên CPU),
431 test chạy, đạt hết trừ 1 bị bỏ qua (QR), khoảng 445 giây với `.venv` ở gốc (chạy song song với
`runs/2026-12-04_bountakas`, run đã bị thay bằng `runs/2026-12-04_bountakas_r2`).

Tài liệu khác: [docs/DATA_PIPELINE_REVIEW.md](docs/DATA_PIPELINE_REVIEW.md). Upstream còn nhắc
`SPECIALIST_PIPELINE.md` và `PIPELINE_VALIDATION.md` nhưng chưa công bố hai file này.
