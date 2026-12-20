# Data notes

Working notes on the Edge-IIoTset data for the IIoT intrusion-detection mini project.

Every statement carries a tag:
- **[observed]**: seen in our own output (notebook cells or terminal).
- **[inferred]**: my reading of the evidence, not verified.
- **[provisional]**: a decision made on the evidence so far; can still change before Step 4.
- **[pending]**: not decided or not checked yet.

Update this file when a finding or decision changes, and add a line to the change log at the bottom. Do not edit old findings silently.

---

## 1. Source and files

- Source: Edge-IIoTset on Kaggle, folder "Selected dataset for ML and DL".
  https://www.kaggle.com/datasets/mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot
- Downloaded: [fill in the date you downloaded the files]
- Hashes recorded: [fill in the date you ran sha256sum]
- The data files are **not** in the repository (`data/raw/` is in `.gitignore`). Each teammate downloads the files and checks them against the hashes below.

| File | Size | Lines | Notes |
|---|---|---|---|
| `ML-EdgeIIoT-dataset.csv` | 79 MB | 157,801 (157,800 rows + header) | Working file |
| `DNN-EdgeIIoT-dataset.csv` | 1.2 GB | 2,219,202 | Not used for now |

SHA-256 (recorded from `sha256sum` output):

```
1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7  data/raw/DNN-EdgeIIoT-dataset.csv
53101fad091af20bee815860962a5016b802ee45d456a141042f6183094c3c1a  data/raw/ML-EdgeIIoT-dataset.csv
```

Check your copy against these lines (run from the repo root; the 1.2 GB file takes a while):

```bash
grep -E '^[0-9a-f]{64}  data/raw/' DATA_NOTES.md | sha256sum -c -
```

Each file should print `OK`. If one prints `FAILED`, either the copy is damaged or a character was mistyped when the hash was copied into this file. Recompute with `sha256sum data/raw/*.csv` and correct the lines above.

Relationship between the two files:
- **[observed, earlier check]** Same 63-column header, different rows (`cmp` reported a difference at byte 927, line 2).
- **[pending]** How the ML file was built from the full data is unknown. The DNN file has not been examined. Check the Edge-IIoTset paper and the Kaggle description.

## 2. Working environment

- **[observed]** VM: antiX Linux on VMware, 8 GB RAM, 60 GB disk. The OS reports Debian GNU/Linux 13.7 ("trixie"); Python 3.13.5; virtual environment `.venv`.
- Analysis so far was run in a JupyterLab notebook, `audit.ipynb`. Notebooks are gitignored, so it is not in the repo.
- `src/scripts/01_audit.py` runs the same checks and saves `results/audit.txt`. [pending] Commit it so the numbers can be reproduced.

## 3. What the ML file contains

All **[observed]** from notebook cells 2 to 5.

- 157,800 rows, 63 columns: 61 features plus `Attack_label` and `Attack_type`.
- `Attack_label` is 1 exactly when `Attack_type` is not "Normal" (checked on every row).
- **Sorted by type:** `Attack_type` forms 15 blocks for 15 types, so each type fills one unbroken stretch of the file. Shuffle before any split. Never use head/tail sampling.
- No missing values.
- Duplicates: 814 rows repeat an earlier row in the original columns, **all in MITM**. No feature pattern appears with both labels.

| Attack_type | Rows |
|---|---|
| Normal | 24,301 |
| DDoS_UDP | 14,498 |
| DDoS_ICMP | 14,090 |
| Ransomware | 10,925 |
| DDoS_HTTP | 10,561 |
| SQL_injection | 10,311 |
| Uploading | 10,269 |
| DDoS_TCP | 10,247 |
| Backdoor | 10,195 |
| Vulnerability_scanner | 10,076 |
| Port_Scanning | 10,071 |
| XSS | 10,052 |
| Password | 9,989 |
| MITM | 1,214 |
| Fingerprinting | 1,001 |
| **Total** | **157,800** |

- Binary labels: 133,499 attack (1), 24,301 normal (0). About 5.5 attack rows per normal row.
- **[inferred]** Most attack types have close to 10,000 rows, which looks like capped sampling. If so, the 84.6% attack share is not a real traffic proportion. Unverified.
- **[inferred]** The column names look like packet-level fields, so each row may be one packet and not one flow. Unverified.

## 4. Baseline and metrics

- **[observed]** Majority-class share: 0.846. A model that always answers "attack" is 84.6% accurate, scores an F1 of about 0.917 on the attack class, and has a false-positive rate of 100% and a balanced accuracy of 0.5.
- **[provisional]** Report false-positive rate, normal-class recall, precision, balanced accuracy, F1 and the confusion matrix. Never report accuracy without the baseline next to it.
- Recompute the baseline after any cleaning step. Removing identical rows changes the class mix. In an earlier split run the attack share rose to 91.4%.
- **[pending]** Target false-positive rate, to be fixed before any model is trained. Choose it with the supervisor.

## 5. Column review

### 5.1 Constant columns (8) **[observed]**
`icmp.unused`, `http.tls_port`, `dns.qry.type`, `dns.retransmit_request_in`, `mqtt.msg_decoded_as`, `mbtcp.len`, `mbtcp.trans_id`, `mbtcp.unit_id`.
They hold one value and carry no information. The split script drops them automatically.

### 5.2 Text (non-numeric) columns (19) **[observed]**
`frame.time`, `ip.src_host`, `ip.dst_host`, `arp.dst.proto_ipv4`, `arp.src.proto_ipv4`, `http.file_data`, `http.request.uri.query`, `http.request.method`, `http.referer`, `http.request.full_uri`, `http.request.version`, `tcp.options`, `tcp.payload`, `tcp.srcport`, `dns.qry.name.len`, `mqtt.conack.flags`, `mqtt.msg`, `mqtt.protoname`, `mqtt.topic`.

Two oddities:
- `dns.qry.name.len` is a length, but is stored as text (8 distinct values), so it probably mixes numbers with stray strings.
- `dns.qry.name` is stored as numbers (1,430 distinct values), which is odd for a name column. **[pending]** meaning unknown.

### 5.3 Format scan (notebook cell 6) **[observed]**
For each column: the share of values that look odd (not a number, or a decimal in a whole-number column), per attack type. "Spread" is the biggest share minus the smallest.

| Column | Spread | Highest type | Lowest type | Reading |
|---|---|---|---|---|
| `frame.time` | 1.000 | Backdoor | MITM | **MITM artifact**: numeric in MITM only, timestamp text elsewhere |
| `ip.dst_host` | 1.000 | DDoS_ICMP | MITM | **MITM-odd**: all MITM values are numbers, not addresses |
| `tcp.options` | 0.995 | Vulnerability_scanner | DDoS_ICMP | Natural: ICMP traffic has no TCP options |
| `tcp.payload` | 0.855 | Vulnerability_scanner | DDoS_ICMP | Natural: protocol content |
| `http.file_data` | 0.783 | Vulnerability_scanner | Backdoor | Natural: HTTP content |
| `ip.src_host` | 0.719 | DDoS_ICMP | MITM | **MITM-odd** |
| `http.request.version` | 0.428 | Vulnerability_scanner | Backdoor | Natural: HTTP |
| `http.request.method` | 0.428 | Vulnerability_scanner | Backdoor | Natural: HTTP |
| `http.request.full_uri` | 0.426 | Vulnerability_scanner | Backdoor | Natural: HTTP |
| `tcp.srcport` | 0.302 | MITM | Backdoor | **MITM artifact**: text values (host names) in MITM only |
| `tcp.seq` | 0.258 | MITM | Backdoor | **MITM artifact**: decimals in a whole-number column, MITM only |
| `http.request.uri.query` | 0.191 | Vulnerability_scanner | Backdoor | Natural: HTTP |
| `arp.dst.proto_ipv4` | 0.097 | DDoS_UDP | DDoS_HTTP | Small; address column |
| `arp.src.proto_ipv4` | 0.082 | Fingerprinting | DDoS_HTTP | Small; address column |
| `mqtt.conack.flags`, `mqtt.msg`, `mqtt.protoname`, `mqtt.topic` | 0.051 to 0.053 | Normal | Backdoor | MQTT text appears only in Normal traffic (see 8.3) |

A protocol column can differ by type for a natural reason: traffic that does not use the protocol has 0 there. The test is whether the attack itself explains the difference.

### 5.4 Single-label shortcuts (notebook cell 7) **[observed]**
"Only-one-class share" is the share of rows whose value in that column never appears with the other label. With nearly one value per row it is trivially high, so read it together with the distinct count (rows per value is about 157,800 divided by the distinct count).

| Column | Distinct values | Only-one-class share | Reading |
|---|---|---|---|
| `mqtt.protoname` | 3 | 100.0% | **Perfectly separates the labels** |
| `mqtt.topic` | 3 | 100.0% | **Perfectly separates the labels** |
| `mqtt.msg` | 117 | 100.0% | **Perfectly separates the labels** |
| `dns.qry.name.len` | 8 | 100.0% | **Perfectly separates the labels** |
| `tcp.srcport` | 32,186 | 74.6% | Mostly rarity; also a MITM artifact |
| `tcp.dstport` | 23,188 | 62.6% | About 7 rows per value; ambiguous |
| `tcp.payload` | 27,369 | 52.5% | About 6 rows per value; ambiguous |
| `ip.src_host` | 19,090 | 42.4% | Identifier-like |
| `http.request.full_uri` | 4,073 | 38.8% | About 39 rows per value |
| `ip.dst_host` | 8,084 | 32.8% | Identifier-like |
| `tcp.seq` | 18,199 | 30.4% | MITM artifact |
| `http.file_data` | 496 | 25.8% | |
| `http.referer` | 4 | 19.4% | Few values, not a shortcut |
| `http.request.uri.query` | 1,665 | 12.9% | |
| `icmp.seq_le` | 13,824 | 9.9% | Sequence counter; see 7.2 |
| `icmp.checksum` | 13,187 | 9.3% | Checksum |
| `udp.stream` | 14,492 | 9.2% | Connection counter |
| `mqtt.msgtype` | 5 | 3.2% | Not a shortcut |
| `dns.qry.name` | 1,430 | 1.0% | Not a shortcut |
| `mqtt.topic_len` | 2 | 0.8% | Not a shortcut |
| `udp.port`, `udp.time_delta` | 32; 39 | 0.3% | Not a shortcut |
| `icmp.transmit_timestamp` | 84 | 0.1% | Not a shortcut |
| `frame.time`, `tcp.ack_raw`, `tcp.checksum` | 155,186; 94,716; 55,513 | not computed (more than 50,000 values) | Identifier-like: nearly one value per row |

The cell 7 screenshot ends at `mbtcp.trans_id`. Any lines below it were not captured.

## 6. How many distinct rows survive? **[observed]**

Notebook cell 8. Distinct rows within each attack type after dropping the provisional columns of section 7, using numeric columns only, or numeric plus text columns as raw strings.

| Attack_type | Raw | Numeric only | Numeric + text |
|---|---|---|---|
| Backdoor | 10,195 | 4,598 | 9,506 |
| DDoS_HTTP | 10,561 | 1,399 | 9,412 |
| DDoS_ICMP | 14,090 | 12,694 | 12,694 |
| DDoS_TCP | 10,247 | 6,010 | 6,010 |
| DDoS_UDP | 14,498 | 1,403 | 1,403 |
| Fingerprinting | 1,001 | 6 | 6 |
| MITM | 1,214 | 116 | 154 |
| Normal | 24,301 | 4,042 | 4,284 |
| Password | 9,989 | 42 | 9,933 |
| Port_Scanning | 10,071 | 4,398 | 4,398 |
| Ransomware | 10,925 | 4,169 | 9,121 |
| SQL_injection | 10,311 | 698 | 10,096 |
| Uploading | 10,269 | 125 | 8,478 |
| Vulnerability_scanner | 10,076 | 7,140 | 10,023 |
| XSS | 10,052 | 132 | 9,144 |
| **Total** | **157,800** | **46,972** | **104,662** |

- With numeric columns only, 110,828 rows (70%) are repeats of another row, and 46,972 distinct rows remain. This matches an earlier split run exactly.
- Normal keeps only 4,042 distinct rows out of 24,301 (17%).
- Classes that collapse with numeric columns only: Fingerprinting (6), Password (42), Uploading (125), XSS (132), MITM (116), SQL_injection (698), DDoS_HTTP (1,399), DDoS_UDP (1,403).
- **[inferred]** The web attacks recover their distinct rows when text columns are added because their content (URIs, payloads, file data) lives in those columns.
- DDoS_ICMP, DDoS_TCP, DDoS_UDP, Port_Scanning and Fingerprinting do not change when text is added. **[inferred]** The text columns hold nothing distinguishing for them. Fingerprinting stays at 6 distinct rows, so its distinguishing information may sit in the dropped columns.
- Caveat: text columns can hold near-unique strings (payloads, URIs), which make every row distinct without adding usable information. A jump in the last column is a question to investigate, not proof of signal.
- The preview counts distinct rows within each type. The split script removes rows that are identical in kept features plus label, which removes slightly more.

## 7. Column decisions (provisional)

### 7.1 Proposed drop list

| Column(s) | Group | Evidence | Strength |
|---|---|---|---|
| `frame.time` | MITM artifact | 5.3; 155,186 distinct | Strong |
| `ip.src_host`, `ip.dst_host` | Address; MITM-odd | 5.3, 5.4 | Moderate |
| `tcp.srcport` | MITM artifact | 5.3, 5.4 | Strong |
| `tcp.seq` | MITM artifact | 5.3; decimals in MITM only | Strong |
| `arp.src.proto_ipv4`, `arp.dst.proto_ipv4` | Address | Spread 0.08 to 0.10; 8 values | Weak: dropped on principle |
| `icmp.transmit_timestamp` | Time | 84 values; 0.1% | Weak: dropped on principle |
| `tcp.ack_raw`, `tcp.checksum` | ID-like | 94,716 and 55,513 distinct | Strong |
| `icmp.checksum`, `udp.stream` | ID-like | 13,187 and 14,492 distinct; about 9% | Moderate: general reasoning (checksums and stream counters identify packets) |
| `tcp.dstport`, `udp.port` | Ports | 62.6% and 0.3% | **A judgment call**: port scans touch many ports, so these may be real signal. Dropped in the main run, added back later as a control |
| The 8 constant columns | No information | 5.1 | Strong |
| The 19 text columns | Numeric-only rule | See 6 and 8.1 | **Under review** (8.1) |
| `Attack_type` | Label leak | Determines the label | Never a feature; used for splitting and per-type reporting |

### 7.2 Numeric columns not on the drop list, still undecided **[pending]**
- `icmp.seq_le`: sequence counter, 13,824 distinct, 9.9%. Flagged by name; likely identifier-like.
- `dns.qry.name`: stored as numbers, 1,430 distinct; meaning unknown.
- `udp.time_delta` (39 distinct), `mqtt.msgtype` (5), `mqtt.topic_len` (2): low single-label shares; keep unless a control shows otherwise.

## 8. Findings that need attention

### 8.1 The numeric-only rule is expensive **[observed]**
It leaves 46,972 of 157,800 rows, and several classes are too small to evaluate individually (section 6). Options in section 9.

### 8.2 MITM is recorded differently from the other types **[observed, cause inferred]**
Five columns behave differently in MITM only: `frame.time`, `ip.dst_host`, `ip.src_host`, `tcp.srcport` and `tcp.seq`. All 814 duplicate rows are also MITM. **[inferred]** MITM rows may have been captured or converted differently. Treat MITM results as less reliable, and report results with and without MITM. Verify against the Edge-IIoTset paper if possible.

### 8.3 MQTT and DNS text columns separate the labels perfectly **[observed]**
`mqtt.protoname`, `mqtt.topic`, `mqtt.msg` and `dns.qry.name.len` each have a 100% only-one-class share. Real MQTT text appears only in Normal rows (spread 0.05, highest type Normal). **[inferred]** The attack traffic carries no MQTT application content, so "MQTT present" would mark a flow as normal. This is a protocol-presence shortcut. The four columns are text, so the numeric-only rule already removes them. The **numeric** MQTT columns that remain may carry the same signal. Check in the Step 5 controls and in SHAP.

### 8.4 Fingerprinting cannot be evaluated per type **[observed]**
Only 6 distinct patterns in the columns we keep, with or without text. Per-type results will be reported only where the test set has enough rows (the split script warns below 100).

### 8.5 Few distinct Normal rows **[observed]**
4,042 distinct Normal rows (numeric only). A 30% test set holds about 1,200 of them, so the false-positive rate moves by roughly 0.08 points per false alarm. Report counts, not only percentages.

## 9. Open decisions

| # | Decision | Options | Status |
|---|---|---|---|
| 1 | Feature set | **A:** numeric only. **B:** A plus numeric features derived from the text columns (lengths, presence flags, method type). Each set needs its own de-duplication and split so identical rows never cross train and test. | **[decided 2026-12-15]** A is finished and evaluated. B (`derived`) runs as a documented extension under the rules in section 14. This overrules the proposal in 13.9 not to do B |
| 2 | Ports | Drop in the main run, add back as a control | [provisional] |
| 3 | Undecided numeric columns (7.2) | Keep or drop | [pending] |
| 4 | Split | 70/30, stratified by `Attack_label` (changed from `Attack_type`, see section 12), seed 42; duplicates removed on kept features plus `Attack_label`, random copy kept | [provisional] |
| 5 | MITM | Report with and without | [provisional] |
| 6 | Target false-positive rate | Value to agree with supervisor | **[decided 2026-12-15, as reported by A]** The supervisor asked the team to proceed with the established baseline (row 8). The supervisor's exact wording is not recorded here. **A: add it** |
| 7 | DNN file | Ignore, or examine later | [pending] |
| 8 | Target operating point | Floor, primary, stretch | **[decided 2026-12-15, per row 6]** Floor: balanced accuracy above 0.950. Primary: FPR at or below 0.05 (60 false alarms among 1,213 normal test rows) with attack recall at least 0.99. Stretch: FPR at or below 0.02. Accuracy, precision and F1 reported with the 0.879 baseline beside them, plus precision at 10%, 1% and 0.1% attack prevalence. Fixed before any model result. On split A the primary target was not met (see `RESULTS_MODELS.md`) |

Rules that stay fixed: decide before looking at model results; every reported number comes from a saved run; the test set is used once per finished model.


## 10. Not verified

- Column meanings have not been checked against the Edge-IIoTset paper's feature descriptions (only the abstract has been read).
- Whether rows are packets or flows.
- Why MITM is recorded differently, and how the ML file was sampled from the full data.
- The DNN file's contents.
- The single-label shares in 5.4 are measured by label. An earlier audit measured them by attack type, which is stricter, so the two sets of numbers differ.
- The data is a laboratory testbed, so results may not carry over to real plants.

## 11. Next steps

1. Decide the open items in section 9, at least 1 to 4.
2. Run `src/scripts/02_split_numeric.py~ (version 2), read its output, and only then push the split files (`results/split_*.npy`, `results/kept_columns.json`).
3. Step 5 controls: shuffled labels should score near the majority baseline, and dropped columns added back should reveal any shortcut.
4. Hand over the split to teammates B and C.

## Change log

- 2026-11-07: Rewritten after audit notebook cells 2 to 8. Added column review, sample-size table, findings and open decisions.

---

## 12. Split results: numeric-only feature set (Option A)

Source: notebook `src/notebooks/02_split_numeric.py` (Cells 3 to 9), rerun by `src/scripts/02_split_numeric.py~ (version 3). Run date: [fill in].
Tags as above: **[observed]**, **[inferred]**, **[decision]**, **[pending]**.

This section supersedes: the baseline in section 4 (0.846 applies to the raw file; the de-duplicated split below is 0.879), the stratification in section 9 row 4 (now by label), and section 8.4 (Fingerprinting now has no rows left).

### 12.1 Settings
- **[decision]** Seed 42, test size 30%, set name `numeric`.
- **[decision]** Duplicates removed on kept features plus `Attack_label` (a random copy stays, chosen with the seed). Reason: the task is binary, so an identical vector with the same label must not appear in both train and test.
- **[decision]** Split is stratified by `Attack_label`, not `Attack_type`. Stratifying by type failed with a `ValueError` because `DDoS_ICMP` had only 1 row left after de-duplication, and `Fingerprinting` had none. `Attack_type` stays in the table for per-type reporting.
- **[decision]** `icmp.seq_le` is dropped as an ID-like counter. It is tested again in the add-back control (Step 5).

### 12.2 Columns
**[observed]** 25 of 61 feature columns kept:
`arp.opcode`, `arp.hw.size`, `http.content_length`, `http.response`, `tcp.ack`, `tcp.connection.fin`, `tcp.connection.rst`, `tcp.connection.syn`, `tcp.connection.synack`, `tcp.flags`, `tcp.flags.ack`, `tcp.len`, `udp.time_delta`, `dns.qry.name`, `dns.qry.qu`, `dns.retransmission`, `dns.retransmit_request`, `mqtt.conflag.cleansess`, `mqtt.conflags`, `mqtt.hdrflags`, `mqtt.len`, `mqtt.msgtype`, `mqtt.proto_len`, `mqtt.topic_len`, `mqtt.ver`.

36 dropped: artifacts 3 (`frame.time`, `tcp.seq`, `tcp.srcport`), addresses and time 5, ID-like 5 (`icmp.checksum`, `icmp.seq_le`, `tcp.ack_raw`, `tcp.checksum`, `udp.stream`), ports 2, constants 8, text 13.

### 12.3 De-duplication and split
- **[observed]** 124,281 rows removed as identical to another row in the kept columns plus label. 33,519 rows remain.
- **[observed]** 18 feature patterns (36 rows) still appear with both labels. They are kept and cap the achievable score.
- **[observed]** Train 23,463 rows, test 10,056 rows.
- **[observed]** Attack share is 0.879 in both train and test. Normal rows in test: 1,213, so one false alarm moves the false-positive rate by about 0.08 points.
- **[observed]** Baseline: always answering "attack" scores 0.879 accuracy on this split.

| Attack_type | Raw | Removed | Kept | Train | Test |
|---|---|---|---|---|---|
| Backdoor | 10,195 | 5,675 | 4,520 | 3,188 | 1,332 |
| DDoS_HTTP | 10,561 | 9,423 | 1,138 | 779 | 359 |
| DDoS_ICMP | 14,090 | 14,089 | 1 | 0 | 1 |
| DDoS_TCP | 10,247 | 4,237 | 6,010 | 4,253 | 1,757 |
| DDoS_UDP | 14,498 | 13,096 | 1,402 | 997 | 405 |
| Fingerprinting | 1,001 | 1,001 | 0 | 0 | 0 |
| MITM | 1,214 | 1,099 | 115 | 78 | 37 |
| Normal | 24,301 | 20,259 | 4,042 | 2,829 | 1,213 |
| Password | 9,989 | 9,953 | 36 | 23 | 13 |
| Port_Scanning | 10,071 | 5,675 | 4,396 | 3,072 | 1,324 |
| Ransomware | 10,925 | 6,849 | 4,076 | 2,829 | 1,247 |
| SQL_injection | 10,311 | 9,726 | 585 | 402 | 183 |
| Uploading | 10,269 | 10,154 | 115 | 80 | 35 |
| Vulnerability_scanner | 10,076 | 3,113 | 6,963 | 4,859 | 2,104 |
| XSS | 10,052 | 9,932 | 120 | 74 | 46 |
| **Total** | **157,800** | **124,281** | **33,519** | **23,463** | **10,056** |

### 12.4 What this means
- **[observed]** Types with fewer than 2 rows left (cannot be reported per type): `DDoS_ICMP`, `Fingerprinting`.
- **[observed]** Types with fewer than 100 test rows (per-type results unreliable): `DDoS_ICMP`, `Fingerprinting`, `MITM` (37), `Password` (13), `Uploading` (35), `XSS` (46). Per-type results are reported only for the other nine types.
- **[observed]** The single `DDoS_ICMP` row is in the test set, so no `DDoS_ICMP` row is in training.
- **[inferred]** `DDoS_ICMP` collapsed because `icmp.seq_le` was the only thing making its rows distinct: it had 12,694 distinct numeric rows in the section 6 preview, before `icmp.seq_le` was dropped. Every ICMP column in the file (`icmp.checksum`, `icmp.seq_le`, `icmp.transmit_timestamp`, `icmp.unused`) is now dropped or constant, so these rows carry no ICMP information.
- **[inferred]** To the model, ICMP-flood rows probably look like zeros in every kept column. A model could learn "no TCP, UDP, HTTP, DNS or MQTT fields means attack", and ordinary ICMP traffic (such as a ping) might be flagged. Unverified; check in the Step 5 controls and in SHAP. State it as a limitation.
- **[inferred]** `Fingerprinting` rows are identical in the kept columns to rows of other attack types, so they were merged away. In these features it cannot be told apart from other attacks.
- **[inferred]** Each remaining pattern appears once, so every test pattern is new to the model. The test measures generalisation to unseen patterns. The scores will not be inflated by repeats.
- Per-type counts are distinct patterns attributed to a type by a random choice, not true class sizes.

### 12.5 Files (all in `results/`)
`train_split_numeric.npy`, `test_split_numeric.npy` (row positions in the original CSV), `kept_columns_numeric.json`, `split_numeric.json`, `split_summary_numeric.txt`.
Load them like this:

```python
tr = np.load("results/train_split_numeric.npy")
te = np.load("results/test_split_numeric.npy")
cols = json.load(open("results/kept_columns_numeric.json"))["kept"]
X_train, y_train = df.iloc[tr][cols], df.iloc[tr]["Attack_label"]
```

A later feature set B gets its own name (for example `derived`) and its own split, so identical rows never cross train and test for either set.

### 12.6 Still open
- Step 5 controls (shuffled labels, add-back of dropped groups, integrity checks), run on the training data with cross-validation.
- Target false-positive rate (section 9 row 6).
- Option B, derived text features: decided 2026-12-15, see section 14.

## Change log (continued)

- 2026-12-15: Added section 14 (split B `derived`: decision, rules, text-column inspection, payload check). Updated section 9 rows 1, 4, 6 and 8, and marked the Option B proposal in 13.9 as overruled. No change to split A, its files or the tag `split-numeric-v1`.
- 2026-12-17: Split B built and frozen (section 14.9). Records that 14.7's prediction of many extra attack rows was wrong (only 90 extra), and that the fresh split of 14.2 was kept after a paired split was offered. Files: `*_derived.*` in `results/`, notebooks `02b_inspect_text.ipynb` and `02_split_derived.ipynb`.
- 2026-12-17: Controls on split B run on the training rows (section 14.11). Files `controls_derived.json`, `controls_summary_derived.txt`, notebook `03_controls_derived.ipynb`. `src/scripts/derived_features.py` written. Open item: whether and how to run the model pipeline on split B (14.10, item 3).

- [fill in date]: Added section 12 (numeric-only split results). Stratification changed from type to label after `DDoS_ICMP` was left with 1 row. Split files are named `train_split_numeric.npy`, `test_split_numeric.npy` and so on.

### 13.9 Follow-up: how "empty" is written differs by label (Cells 13 and 14)

Source: notebook `src/notebooks/03_controls_numeric.ipynb`, Cells 13 and 14, training rows only (23,463; 2,829 normal and 20,634 attack). Run date: [fill in].
Tags as above: **[observed]**, **[inferred]**, **[proposed]**, **[pending]**.

**Corrections.** This subsection replaces three earlier explanations:
- Section 8.3 and the text-group reading in 13.3 said the MQTT and DNS text columns separate the labels because "MQTT traffic is present only in normal flows". That was wrong. Real MQTT text is almost absent from the training rows (1 normal row), and the leak is a difference in how an empty value is written.
- Section 13.3 called `tcp.options` "protocol content, possibly the attack tools' TCP stack". The data below does not support that. See the `tcp.options` row.
- Section 13.6 item 3 left Option B open. See the implications below.

**Cell 13: values by label** (training rows)

| Column | Value | Normal | Attack |
|---|---|---|---|
| `mqtt.protoname` | `0` | 2,828 | 0 |
| | `0.0` | 0 | 20,634 |
| | `MQTT` | 1 | 0 |
| `mqtt.topic` | `0` | 2,829 | 0 |
| | `0.0` | 0 | 20,634 |
| `mqtt.conack.flags` | `0` | 2,829 | 0 |
| | `0.0` | 0 | 20,634 |
| `dns.qry.name.len` | `0` | 2,807 | 0 |
| | `0.0` | 0 | 20,589 |
| | `1.0` | 0 | 45 |
| | hostnames (`0.debian.pool.ntp.org`, `1.debian.pool.ntp.org`, `2.debian.pool.ntp.org`, `3.debian.pool.ntp.org`, `_googlecast._tcp.local`) | 22 | 0 |

**Cell 14: share of each value type, by label** (share of rows whose value is exactly `0`, exactly `0.0`, or anything else)

| Column | `0` normal / attack | `0.0` normal / attack | other normal / attack |
|---|---|---|---|
| `mqtt.conack.flags` | 1.000 / 0.000 | 0.000 / 1.000 | 0.000 / 0.000 |
| `mqtt.msg` | 1.000 / 0.000 | 0.000 / 1.000 | 0.000 / 0.000 |
| `mqtt.protoname` | 1.000 / 0.000 | 0.000 / 1.000 | 0.000 / 0.000 |
| `mqtt.topic` | 1.000 / 0.000 | 0.000 / 1.000 | 0.000 / 0.000 |
| `dns.qry.name.len` | 0.992 / 0.000 | 0.000 / 0.998 | 0.008 / 0.002 |
| `ip.src_host` | 0.984 / 0.004 | 0.000 / 0.000 | 0.016 / 0.996 |
| `ip.dst_host` | 0.984 / 0.000 | 0.000 / 0.004 | 0.016 / 0.996 |
| `tcp.options` | 0.988 / 0.001 | 0.000 / 0.403 | 0.012 / 0.596 |
| `http.file_data` | 0.000 / 0.069 | 1.000 / 0.722 | 0.000 / 0.208 |
| `http.referer` | 0.000 / 0.275 | 1.000 / 0.723 | 0.000 / 0.002 |
| `http.request.full_uri` | 0.000 / 0.185 | 1.000 / 0.699 | 0.000 / 0.117 |
| `http.request.method` | 0.000 / 0.184 | 1.000 / 0.699 | 0.000 / 0.117 |
| `http.request.uri.query` | 0.000 / 0.201 | 1.000 / 0.745 | 0.000 / 0.054 |
| `http.request.version` | 0.000 / 0.188 | 1.000 / 0.695 | 0.000 / 0.117 |
| `arp.dst.proto_ipv4` | 0.999 / 0.948 | 0.000 / 0.004 | 0.001 / 0.048 |
| `arp.src.proto_ipv4` | 0.999 / 0.948 | 0.000 / 0.052 | 0.001 / 0.000 |
| `tcp.payload` | 0.298 / 0.344 | 0.000 / 0.197 | 0.702 / 0.459 |
| `tcp.srcport` | 0.000 / 0.000 | 0.012 / 0.048 | 0.988 / 0.951 |
| `frame.time` | 0.000 / 0.000 | 0.000 / 0.004 | 1.000 / 0.996 |

**What the data shows**
- **[observed]** The four MQTT columns and `dns.qry.name.len` separate the labels through formatting alone: normal rows hold `0`, attack rows hold `0.0`.
- **[observed]** `ip.src_host` and `ip.dst_host` hold `0` (no address) in 98.4% of normal rows, and a real address in 99.6% of attack rows. This explains their near-perfect single-column scores in Cell 12.
- **[observed]** `tcp.options` holds `0` in 98.8% of normal rows. In attack rows it holds `0.0` (40.3%) or a real option string (59.6%). Normal rows almost never carry real TCP options.
- **[observed]** The HTTP columns are the reverse: normal rows hold `0.0` in every row, attack rows hold a mix. They add about nothing for the binary task (Cell 12).
- **[observed]** `arp.*`, `frame.time`, `tcp.srcport` and `tcp.payload` show little or no formatting difference between the labels.

**What it suggests**
- **[inferred]** The normal rows seem to have been recorded differently from the attack rows: empty or missing network fields are written as `0` in some columns and `0.0` in others, and address and TCP-option fields are mostly missing in normal rows. This looks like a dataset-assembly artifact, not a property of the traffic. Unverified; check the Edge-IIoTset paper and Kaggle description for how normal traffic was exported.
- **[inferred]** A text-trained model would learn how a row was written, not what the traffic does. The numeric-only rule avoids this, because numbers parsed as numbers lose the `0` versus `0.0` difference. We have not checked how other studies treated these columns.
- **[inferred]** If the normal rows were exported differently, some numeric columns may also differ for reasons unrelated to behaviour. `tcp.len`, the one numeric column that carries the model (13.4), deserves that suspicion. The "with and without `tcp.len`" rule stays.

**Implications**
- **[observed]** No change to the split, the kept columns or the dropped list. Every dropped text column stays dropped, and the tag `split-numeric-v1` is unaffected.
- **[proposed, overruled 2026-12-15: see 14.1]** Do not do Option B (features derived from text). The HTTP columns add nothing for the binary task, and the remaining text columns that do help (MQTT, DNS, address, TCP options) carry the formatting or missing-field artifact. Any derived feature, such as string length, would pick it up. Record this as a limitation: text content was not used.
- **[proposed]** In the report, state that the binary detection scores come from a dataset in which the normal class appears to be recorded differently from the attack classes, so they are an upper bound and may not transfer.
- **[pending]** Confirm both proposals. Update 2026-12-15: the first (do not do Option B) was overruled by the decision in 14.1. The second (upper-bound framing) is still pending.


## 14. Split B (`derived`): decision, rules and text-column inspection

Written 2026-12-15, before any split B code or result exists. Source of the numbers in 14.4 and 14.5: notebook `src/notebooks/02b_inspect_text.ipynb`, run on the raw file (157,800 rows, duplicates and MITM included, no label-based selection of features). Tags: **[observed]**, **[inferred]**, **[decided]**, **[proposed]**, **[pending]**.

### 14.1 Decision **[decided 2026-12-15]**
- A reported that the supervisor asked the team to proceed with the established baseline (section 9 rows 6 and 8). Option B now runs as a documented extension.
- This overrules the proposal in 13.9 not to do Option B. The artifact concern in 13.9 stays valid. The rules below are written to deal with it.
- Split A, its files and the tag `split-numeric-v1` are not changed.

### 14.2 Approach **[decided]**
- Split B is built from the raw CSV, not from split A. Split A's de-duplication already removed rows that were identical in the 25 numeric columns even when their text differed, and its `.npy` files hold only the surviving row positions.
- Same recipe as split A: de-duplicate on features plus `Attack_label` (a random copy stays), 70/30, stratified by `Attack_label`, seed 42, test size fixed before any result.
- Own files, all ending `_derived` (for example `train_split_derived.npy`, `kept_columns_derived.json`, `split_summary_derived.txt`), so split A cannot be overwritten.
- **[proposed]** One shared function (suggested `src/scripts/derived_features.py`) builds the derived columns from the raw table. The split script, controls and model scripts all call it, so everyone gets identical columns. Teammates cannot load derived columns with `df.iloc[tr][cols]` alone, because they do not exist in the raw file.

### 14.3 Rules **[decided]**
1. **Normalise empties first.** `""`, `0`, `0.0`, `nan`, `NaN`, `None` and missing values all count as empty before any feature is derived. This removes the `0` versus `0.0` writing artifact (13.9) by construction.
2. **Derived features (7), feature set B is the 25 numeric columns of A plus these (32 in all):**
   - `http.request.method`: four 0/1 flags, `GET`, `POST`, `TRACE`, `OPTIONS` (the list is fixed now and not learned from the data).
   - Length in characters, after trimming spaces, 0 if empty: `http.request.full_uri`, `http.request.uri.query`, `http.file_data`.
3. **Not used, with the reason:**
   - the MQTT, DNS, address and `tcp.options` text columns: they carry the artifact (13.9)
   - `tcp.payload` as length or presence flag: it repeats `tcp.len` (14.5)
   - `http.referer`: filled in about 0.2% of attack rows
   - `http.request.version`: not inspected in 02b. It can be added only by a new decision recorded before any split B result
   - content-based payload features (first bytes, entropy, byte counts): future work only. They bring back the artifact risk and need deep packet inspection, which would have to be counted in the resource tests
4. **Controls as for A, plus one:** shuffled labels, integrity checks, add-back of dropped groups, the "with and without `tcp.len`" run, and MITM with and without. The extra control is a **leak control**: add back, for the MQTT and DNS text columns, a flag for how the empty value is written (`0` versus `0.0`). It is expected to score near-perfectly, which would show that the artifact is real and that rule 1 removes it.
5. **Metrics, thresholds and the feature-reduction rule are the same as for A.** Targets are stated as rates, because the test mix changes (14.7).

### 14.4 Text-column inspection **[observed]** (raw rows)

| Column | Distinct values | Normal: empty after normalising | Attack: empty after normalising | Attack with real content | Written `0` normal / attack | Written `0.0` normal / attack |
|---|---|---|---|---|---|---|
| `http.request.method` | 6 | 1.000 | 0.946 | 5.4% | 0.000 / 0.405 | 1.000 / 0.541 |
| `http.request.full_uri` | 4,073 | 1.000 | 0.946 | 5.4% | 0.000 / 0.405 | 1.000 / 0.541 |
| `http.request.uri.query` | 1,665 | 1.000 | 0.979 | 2.1% | 0.000 / 0.132 | 1.000 / 0.847 |
| `http.file_data` | 496 | 1.000 | 0.929 | 7.1% | 0.000 / 0.234 | 1.000 / 0.695 |
| `http.referer` | 4 | 1.000 | 0.998 | 0.2% | 0.000 / 0.228 | 1.000 / 0.770 |
| `tcp.payload` | 27,369 | 0.672 | 0.743 | 25.7% (normal 32.8%) | 0.672 / 0.440 | 0.000 / 0.303 |

- **[observed]** After normalising, all five HTTP columns are empty in every normal row. Each derived HTTP feature can therefore be non-zero only for an attack row.
- **[observed]** `http.request.method` has 6 distinct values: `GET`, `POST`, `TRACE`, `OPTIONS` and the two empty spellings. The four flags cover every non-empty value.
- **[observed]** `http.request.method` and `http.request.full_uri` show identical shares, **[inferred]** so they are probably filled in the same rows.
- **[observed]** In the HTTP columns and `tcp.payload`, the writing of the empty value differs by label (normal rows write only one spelling), which is the artifact. Rule 1 removes it.
- **[observed]** Sample non-empty values come from the testbed's attack tools (DVWA paths on `192.168.0.128`, `cirt.net` file-inclusion strings, a Shellshock header). **[inferred]** URI length is therefore partly testbed-specific.

**Raw rows versus split A training rows.** The shares above are over all raw rows. The training rows of split A (section 13.9) are de-duplicated, and show higher content shares in attack rows: 11.7% for `http.request.method` and `full_uri`, 5.4% for `uri.query`, 20.8% for `file_data`, 0.2% for `referer`; and for `tcp.payload` 70.2% of normal rows and 45.9% of attack rows hold a real payload (raw: 32.8% and 25.7%). **[inferred]** De-duplication removes many identical empty-content flood rows, which raises the shares. Quote the base each time.

### 14.5 `tcp.payload` repeats `tcp.len` **[observed]**
- 42,306 raw rows have a real payload, and exactly 42,306 rows have `tcp.len` above 0. No row has a real payload with `tcp.len` equal to 0, and none has `tcp.len` above 0 with an empty payload.
- In 99.1% of those rows the payload text is exactly twice `tcp.len` characters long (for example 477 to 954, 23 to 46, 32 to 64, 120 to 240, 495 to 990, 319 to 638).
- Pearson correlation of the two lengths: 0.092 on all rows, **1.000** without MITM. Spearman (rank) correlation: 0.948.
- **[inferred]** The low full-data Pearson value comes from the MITM rows (`tcp.len` up to 64,745; every other type tops out at 1,448), because Pearson is very sensitive to extreme values. The 0.9% of rows (roughly 360 to 400, given rounding) where the lengths do not match were not examined. MITM is the likely cause, but this is unchecked.
- **[inferred]** The payload is hex text, two characters per byte.
- **[decided]** No payload length or presence feature in split B (rule 3).

### 14.6 Cost of the derived features **[inferred, not measured]**
- The model barely changes with seven more inputs. The extra cost is extracting them: parsing the HTTP request for the method and three lengths, which a header-only monitor does not see. Split A's 25 columns are mostly header fields.
- **[proposed]** B's feature-reduction step will show whether any derived feature survives. If none does, the lightweight model stays numeric-only and no extraction cost applies. C should time the HTTP parsing separately from the model, or the report must say it is excluded. The report should state that these features need application-layer visibility.

### 14.7 Expectations recorded before any result **[proposed]**
- Every derived feature is zero for every normal row (14.4). **[inferred]** The number of distinct normal rows should therefore stay at split A's 4,042 (2,829 train and 1,213 test there), and the normal rows in the split B test set should be about 1,213. To be verified when the split is built.
- **[inferred]** The distinct rows of B include those of A, so more attack rows survive de-duplication and the always-attack baseline will be higher than 0.879. Read the new value from `split_summary_derived.txt`.
- **[proposed]** Scores should change little. Differences under about 1 to 2 points are noise (one false alarm moves FPR by about 0.08 points). A larger gain is checked against the leak control and the without-`tcp.len` run before it is believed.
- The test sets of A and B contain different rows. Compare A and B by rate with confidence intervals, and say that the comparison is rough.

### 14.8 Not verified
- `http.request.version` was not inspected.
- The 0.9% of rows where payload length is not twice `tcp.len`.
- That `tcp.payload` is hex only (inferred from sample values and the 2x match).
- Whether the HTTP features survive B's feature reduction.
- The cost of extracting the HTTP features.
- Whether the supervisor's wording changes row 8 in any way. A must add the wording to row 6.


### 14.9 Split B built and frozen **[observed]**, 2026-12-17
Source: notebook `src/notebooks/02_split_derived.ipynb` (Cells 1 to 7). The cells are not yet a script. `derived_features.py` and `02_split_derived.py` are to be written when needed (see 14.10). Files in `results/`: `train_split_derived.npy`, `test_split_derived.npy`, `kept_columns_derived.json`, `split_derived.json`, `split_summary_derived.txt`. The split must not be regenerated.

**Feature checks (Cell 4, raw rows).**
- Feature set B has 25 + 7 = 32 columns. No NaN or infinite values. Every normal row has zero in all seven derived columns. No non-empty method outside GET, POST, TRACE and OPTIONS. No row has more than one method flag set.
- Share of attack rows with a non-zero value: any method flag 0.054, `http_uri_len` 0.054, `http_query_len` 0.021, `http_file_data_len` 0.071. These agree with the shares in 14.4 (1 minus the empty share).
- Largest lengths: URI 4,166, query 4,128, file data 1,665.

**De-duplication (Cell 5), same recipe as A (features plus label, seed 42, random copy stays).**
- 124,191 rows removed (A: 124,281), 33,609 rows remain (A: 33,519), which is 90 more.
- Normal rows: 4,042 in both B and A. Attack rows: 29,567 in B, 29,477 in A.
- The 90 extra rows come from four types: Vulnerability_scanner +53, SQL_injection +18, DDoS_HTTP +16, Backdoor +3. Every other type keeps exactly the same number of rows as in A.
- Feature patterns that still appear with both labels: 18 (36 rows), as in A.

**Split (Cell 6): 70/30, stratified by `Attack_label`, seed 42.**
- 23,526 train rows and 10,083 test rows. Normal rows: 2,829 train and 1,213 test (identical counts to A). Attack share 0.880 in train and in test (A: 0.879). Always answering "attack" therefore scores about 0.880 accuracy on B's test rows.
- Test rows per type: Normal 1,213, Backdoor 1,344, DDoS_HTTP 364, DDoS_TCP 1,759, DDoS_UDP 408, Port_Scanning 1,329, Ransomware 1,247, SQL_injection 189, Vulnerability_scanner 2,108, MITM 37, Password 7, Uploading 35, XSS 43, DDoS_ICMP 0, Fingerprinting 0. Per-type results are reliable only for the nine types with at least 100 test rows (the same nine as in A).
- Identical feature vectors in both train and test (conflicting labels only): 9 (A: 6). The check for the same vector with the same label in both sets passed.

**Outcome against the expectations in 14.7.**
- The normal rows stayed at 4,042 and the normal test rows at 1,213, as predicted.
- **The prediction that many more attack rows would survive was wrong.** The attack-row gain is 90 (0.3%), and XSS, Uploading, Password and Fingerprinting gained no rows. The cause was not investigated.
- **Correction to 14.3 rule 5 and to what was said when the split was planned:** the normal test count is 1,213, the same as in A, so the count targets still apply (at most 60 false alarms for FPR 0.05, at most 24 for 0.02). The test rows themselves are a different random sample.
- Consequence **[inferred]**: split B is practically split A with seven extra columns. Normal rows are untouched, so the false-alarm side cannot improve through new normal rows.

**Design decision, 2026-12-17.** A paired split (keep A's train/test assignment and add the 90 new rows to the same set as the A row each was merged with) was offered, because it would make A and B differ only in the seven columns. A decided to keep the fresh split of 14.2 as written. **[inferred]** Consequence: the A versus B comparison mixes the effect of the features with the effect of which rows landed in the test set. On 1,213 normal test rows the FPR interval is about 1.7 points either way, so FPR differences under about 2 points cannot be credited to the features. Compare cross-validated training scores as well, and report the limitation.

**[proposed, A to confirm]** B counts as an improvement over A only if balanced accuracy is higher by more than 0.01 in cross-validation and on the test rows, and the gain still holds after the leak control and the run without `tcp.len`. Anything smaller is reported as no change.

**Dates and the git history.** The dates in these notes are the real dates. Git commit dates come from the clock of the antiX virtual machine and are wrong: commit `72ac84d` (the split B files) shows 2026-12-13 although it was made on or after 2026-12-17, and it is dated before its parent commit (2026-12-15). Do not read the order of work from the commit dates. History is not rewritten (no force push).

### 14.10 Next steps for split B **[pending]**
1. **[done 2026-12-17]** Controls on split B (section 14.11).
2. **[done 2026-12-17]** `src/scripts/derived_features.py` written: `load_derived()` returns the raw table, the 32-column feature table `X`, the train and test positions and the column names (use `X.iloc[tr]`, `X.iloc[te]`). Running `python src/scripts/derived_features.py` checks it against the frozen split files (read-only). Teammate B's `common_numeric.py` has the 25 columns and the 23,463 / 10,056 sizes hard-coded, so B needs a parallel loader built on `load_derived()`, not an edit of the numeric one. Tested only on fake data when written; the first run on the real data is by A.
3. **[pending, B's answer to be recorded here before any model runs on split B]** How far to run the model pipeline on split B. The controls (14.11) already show no effect of the seven features on the depth-6 tree, and the features are zero for Backdoor and Ransomware, the two types behind the misses on split A. Options: (b) LightGBM only, cross-validation on the training rows only (same 36-setting search, no test rows opened; the test rows would be opened only if cross-validation shows a gain above 0.01 balanced accuracy over split A's 0.9505, the condition in 14.9); (c) the full pipeline with one test use. A is considering both and passes the choice to teammate B as a decision. Option (a), no model pipeline on B, was the third option and is not chosen. Whichever is picked is a change of plan made after seeing the controls, and is recorded as such. Teammate B's agreement is needed, because the scripts are theirs.
4. **[done 2026-12-17]** Tag `split-derived-v1`. The tag `split-numeric-v1` for split A still does not exist.

### 14.11 Controls on split B **[observed]**, 2026-12-17
Source: notebook `src/notebooks/03_controls_derived.ipynb` (Cells 1 to 12), training rows only (23,526 rows: 2,829 normal, 20,697 attack; 32 features). Depth-6 decision tree, 5-fold cross-validation, seed 42. The test rows are not loaded by any model. Files: `results/controls_derived.json`, `results/controls_summary_derived.txt`. Run date: 2026-12-17.

**Derived features by attack type (share of training rows with a non-zero value).** Normal, Backdoor (3,179 rows), Ransomware (2,829), DDoS_TCP, DDoS_UDP, DDoS_ICMP, Port_Scanning, MITM and Uploading (80) are 0.000 in all four columns. DDoS_HTTP (790): file data 0.135, the rest 0.000. Password (29): method 0.138, URI 0.138, file data 0.103. SQL_injection (414): method, URI and query 0.268. Vulnerability_scanner (4,908): method 0.486, URI 0.483, query 0.213, file data 0.861. XSS (77): method 0.169, URI 0.169, file data 0.104. The derived features therefore cannot help with Backdoor and Ransomware.

**With and without the derived features, with and without `tcp.len`.**

| Feature set | Features | Balanced accuracy | FPR |
|---|---|---|---|
| A (25) | 25 | 0.951 | 0.098 |
| A + derived | 32 | 0.951 | 0.098 |
| A without `tcp.len` | 24 | 0.762 | 0.475 |
| A + derived without `tcp.len` | 31 | 0.763 | 0.473 |

Reference from split A (section 13): 0.950 and 0.100; 0.763 and 0.474. The seven features change the tree by 0 to 0.001 in balanced accuracy, which is noise (one false alarm moves FPR by 0.0004 on 2,829 normal rows). **[inferred]** This is one shallow tree, so it is strong evidence for this feature set, not proof for every model. The 0.763 is the unweighted tree control and is not the project baseline. Teammate B's class-weighted models without `tcp.len` reach 0.902 to 0.908 in cross-validation on split A (`RESULTS_MODELS.md`, Table 6).

**Control 1, shuffled labels:** balanced accuracy 0.5, 0.501, 0.5, 0.5, 0.5. PASS. A score of exactly 0.5 means the tree predicted the majority class, so the control only catches strong leaks.

**Control 2, add back the dropped groups (baseline 0.951, FPR 0.098):**

| Group | New columns | Balanced accuracy | FPR | Jump |
|---|---|---|---|---|
| artifact (MITM-only quirk) | 5 | 0.981 | 0.038 | yes |
| address / time | 9 | 0.997 | 0.007 | yes |
| ID-like | 5 | 0.953 | 0.093 | **no** |
| ports | 2 | 0.992 | 0.015 | yes |
| text (numeric-only rule) | 26 | 1.000 | 0.000 | yes |
| ALL dropped groups | 47 | 1.000 | 0.000 | yes |

- The ID-like group raised the score by 0.023 on split A (0.973) but by 0.003 on B. Reproduction check (`controls_derived.json`, key `idlike_reproduction`): on A's own training rows the same code gives 0.950 and 0.100 without the group and 0.973 and 0.054 with it, so the code is right. On B's training rows with only A's 25 features it gives 0.951 and 0.098 without the group and 0.953 and 0.093 with it, so the seven derived columns are not the cause. **[inferred]** The difference comes from which rows the tree sees. The cause was not investigated further.
- The ID-like columns stay dropped. They were excluded because of what they are (identifiers and checksums), not because of a score.

**Control 3, single-feature scan (depth-3 tree):** `tcp.len` 0.832 (the only feature above 0.70), `tcp.ack` 0.627, every other column 0.500 to 0.505. All seven derived features score exactly 0.500. **[inferred]** They are zero for every normal row and non-zero for only some attack rows, so a single split calls the whole zero side attack. Their information is on the attack side only, which balanced accuracy cannot show.

**Control 4, integrity:** all eleven checks PASS, including that every derived feature is zero for every normal row and that the 32 columns are exactly A's 25 plus the seven derived. Info: 9 identical feature vectors in both sets (conflicting labels only).

**Leak control (flags for how the empty value is written, `0` versus `0.0`):**

| Feature set | Features | Balanced accuracy | FPR |
|---|---|---|---|
| 32 features | 32 | 0.951 | 0.098 |
| + MQTT and DNS writing flags | 42 | 1.000 | 0.000 |
| + HTTP and payload writing flags | 44 | 0.952 | 0.097 |

- **[observed]** Ten 0/1 flags that only record how the empty value was spelled in the five MQTT and DNS columns give a perfect score. The recording artifact is real, and scores on this dataset are an upper bound.
- **[observed]** The same kind of flags for the six HTTP and payload columns change nothing (+0.001). Rule 1 is therefore not what kept the derived features free of this leak, but it stays, because it makes the features independent of spelling by construction. **[inferred]** The `0` flag is true for 13% to 41% of attack rows in these columns, probably rows the tree already classifies correctly. Not checked.

**MITM with and without (78 MITM training rows):**

| Feature set | Training rows | Balanced accuracy | FPR |
|---|---|---|---|
| 32 features | 23,526 (with) | 0.951 | 0.098 |
| 32 features | 23,448 (without) | 0.950 | 0.100 |
| 32 features without `tcp.len` | 23,526 (with) | 0.763 | 0.473 |
| 32 features without `tcp.len` | 23,448 (without) | 0.764 | 0.472 |

The differences are noise, in line with teammate B's finding on split A.

**Verdict.** Control 1 PASS; Control 2 jumps for every group except ID-like; Control 3 flags only `tcp.len`; Control 4 PASS. The controls give no sign that the derived features leak, and no sign that they help.


Item 3 decision (2026-12-20): option (c). LightGBM on split B: the same 36-setting CV search and rules as PLAN_MODELS.md on the 23,526 training rows, then 05 run once on the test rows for the full 32-feature model. No XGBoost, sensitivity or reduction runs on split B unless added later. Improvement rule 14.9 unchanged (more than 0.01 higher balanced accuracy in CV and on test, surviving the leak control and the run without tcp.len). This is a change of plan made after seeing the controls on split B. Decided by A, recorded 2026-12-20.
