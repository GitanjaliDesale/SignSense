# SignSense upgrade: accounts, number mode, practice, analytics, themes

## What changed
| Area | Change |
|---|---|
| Accounts | Register / login (email **or** username), bcrypt password hashing, SQLite via SQLAlchemy, brute-force lockout (5 failures -> 5 min), optional "Remember me" (random token, only its SHA-256 hash stored, 30 days, revoked on logout / password change) |
| Pages | Login, Register, Home, Recognition (mode select), Live Recognition, Image Upload, Sentence Builder, Practice & Learn, Analytics, Profile & Settings. **Removed:** Model Performance, About, Help. Footer text removed. |
| Modes | Alphabet (existing model, untouched) and Number (separate model tree `models/numbers/`) |
| Practice | Random questions drawn from the classes the model supports; answers are checked against the model's real stable prediction; every attempt is stored |
| Analytics | Charts computed from the signed-in user's stored records only |
| Settings | Language (speech voice), speech on/off + speed, default mode, practice length, reference pose on/off, save history, theme. All persist per user. |
| Themes | Light and dark, from the supplied palette; toggle in the sidebar and in settings |
| Frontend | CSS, JavaScript and HTML are separate files in `assets/css`, `assets/js`, `assets/html` |

## Install the two new libraries
```powershell
pip install -r requirements.txt
```
(adds `sqlalchemy` and `bcrypt`). The database file is created automatically at `data\signsense.db` on first run. It is git-ignored; never commit it.

## Number mode: what you must do
The numeral dataset was **not** available while building this, so number recognition is wired up but **no number model exists yet**. Until you train one, Number Mode shows a setup screen rather than pretending to work.

1. Put the numeral images in `dataset\raw_numbers\<DIGIT>\...` (folders `0` to `9`).
   If your dataset has variant folders (for example `9a`/`9b`, or `E1`/`E2` for letters) merge them into one folder per class first. Any folder name that is not a single expected class is reported as an "extra class".
2. Inspect it first (counts, missing digits, how often a hand is found):
   ```powershell
   python -m training.inspect_dataset --domain number
   ```
3. Train (this writes **only** to `models\numbers\`, `results\numbers\` and `dataset\processed_numbers\`):
   ```powershell
   python -m training.train_all --domain number --dataset-name "YOUR NUMBER DATASET"
   ```
   Add `--ann-backend sklearn` if TensorFlow is not installed. Digits missing from the dataset are simply not offered; the app lists only the classes the trained model contains.
4. Restart the app. Number Mode now shows "N signs available".

## Practice reference poses (alphabet)
Practice shows a landmark drawing taken from a real training sample of the target class. Create it for your **existing** alphabet model without retraining:
```powershell
python -m training.build_reference_poses
```
This only reads `dataset\processed\features.npz` and writes `models\reference_poses.json`. It is labelled in the UI as "what the model learned, not a verified ISL chart". If you no longer have the processed features, practice still works without the drawing.

## Existing alphabet model
No alphabet model file, label encoder, metadata or dataset path was changed. `training.train_all` now **refuses to overwrite** an existing model unless you pass `--overwrite`, and the default domain is still the alphabet.

## Security notes
- Passwords: bcrypt, 12 rounds, per-password salt. Passwords over 72 bytes are rejected (never silently truncated). No plaintext is stored or logged.
- Unknown-user logins still run a bcrypt check so response time does not reveal which accounts exist; the error text is identical for "no such user" and "wrong password".
- Every history/practice query is filtered by the signed-in user's id taken from the server-side session, never from form input; writing into another user's practice session raises `PermissionError`.
- Remember-me cookie: random 256-bit token, `SameSite=Strict`, `Secure` on HTTPS. It is set by JavaScript, so it is **not** `HttpOnly` (Streamlit gives no server-side cookie API). Treat it as convenience-grade; leave it off on shared computers.
- Not implemented on purpose: social login buttons and "forgot password" (no real provider / email service is configured, and a non-working button would be misleading).

## Hosting note
SQLite on Streamlit Community Cloud lives on an ephemeral disk: accounts and history are **lost whenever the app restarts or is redeployed**. For a permanent public deployment set `SIGNSENSE_DATABASE_URL` to a hosted database (for example PostgreSQL; add its driver to requirements). For a college demo on your own machine SQLite is fine.

## Verification status
See the end of `docs/testing.md`.
