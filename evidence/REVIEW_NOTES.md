# Label Studio Human-in-the-Loop Review Evidence

- **Interface Config:** `evidence/label_studio_config.xml`
- **Original Proposals Import:** `artifacts/ls_import_dev.json` (15 dev tasks from `qwen2_5_vl_3b_tesseract_grounded_v1`)
- **Reviewed Export:** `artifacts/ls_reviewed_dev.json`
- **Validated Audit Log:** `artifacts/review_changes.jsonl` — **24 schema-validated records** (`accepted: 16`, `corrected: 4`, `added: 3`, `rejected: 1`).

## Screenshots

### 1. Correcting Bounding Box & Value
[ls_01_correct_value_box.png]
*Relocating a `total_amount` proposal from an inline occurrence to the authoritative total line and verifying the transcribed value in the right-hand Info panel (`action: "corrected"`).*

### 2. Accepting Valid Predictions & Rejecting False Positives
[ls_02_accept_reject.png]
*Keeping accurate header proposals (`invoice_number`, `invoice_date`) untouched (`action: "accepted"`) while deleting a false-positive `total_amount` box anchored on a unit-price column (`action: "rejected"`).*

### 3. Updated Review Queue & Submitted Annotations
[ls_03_updated_data.png]
*Label Studio project view showing submitted human annotations alongside original Qwen2.5-VL-3B predictions prior to JSON export.*

### 4. Adding a Missed Field
[ls_04_add_missed_field.png]
*Drawing a new bounding box and entering the transcription for a missed field (`purchase_order_number`) not proposed by the model (`action: "added"`).*
