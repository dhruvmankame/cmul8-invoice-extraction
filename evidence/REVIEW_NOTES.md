# Label Studio Human-in-the-Loop Review Evidence

- **Interface Config:** [`evidence/label_studio_config.xml`](label_studio_config.xml)
- **Original Proposals Import:** [`artifacts/ls_import_dev.json`](../artifacts/ls_import_dev.json) (15 dev tasks from `qwen2_5_vl_3b_tesseract_grounded_v1`)
- **Reviewed Export:** [`artifacts/ls_reviewed_dev.json`](../artifacts/ls_reviewed_dev.json)
- **Validated Audit Log:** [`artifacts/review_changes.jsonl`](../artifacts/review_changes.jsonl) — **24 schema-validated records** across 6 reviewed tasks (`accepted: 16`, `corrected: 4`, `added: 3`, `rejected: 1`):
  - Task `#1` (`fflb0108`): accepted `invoice_number`, `invoice_date`; rejected `total_amount`; added `purchase_order_number`
  - Task `#3` (`fgwd0023`): accepted `invoice_number`, `invoice_date`, `total_amount`
  - Task `#4` (`fhfy0085`): accepted `invoice_date`; corrected `total_amount`
  - Task `#5` (`fhhh0144`): accepted `purchase_order_number`, `invoice_date`, `due_date`, `total_amount`; corrected `invoice_date`; added `invoice_number`, `total_amount`
  - Task `#7` (`fjmp0115`): accepted `invoice_number`, `purchase_order_number`, `invoice_date`; corrected `total_amount`
  - Task `#13` (`fqxk0189`): accepted `invoice_number`, `invoice_date`, `total_amount`; corrected `total_tax`

## Screenshots

### 1. Correcting Bounding Box & Value — Task `#7` (`fjmp0115`) / Task `#4` (`fhfy0085`)
[ls_01_correct_value_box.png]
*Relocating a `total_amount` proposal from an inline occurrence to the authoritative total line and verifying the transcribed value in the right-hand Info panel (`action: "corrected"`).*

### 2. Accepting Valid Predictions & Rejecting False Positives — Task `#1` (`fflb0108`)
[ls_02_accept_reject.png]
*Keeping accurate header proposals (`invoice_number`, `invoice_date`) untouched (`action: "accepted"`) while deleting a false-positive `total_amount` box anchored on the unit-price column (`action: "rejected"`).*

### 3. Updated Review Queue & Submitted Annotations — Tasks `#1`, `#3`, `#4`, `#5`, `#7`, `#13`
[ls_03_updated_data.png]
*Label Studio project table showing submitted human annotations alongside original Qwen2.5-VL-3B proposals loaded against the rendered invoice scans prior to JSON export.*

### 4. Adding a Missed Field — Task `#1` (`fflb0108`) / Task `#5` (`fhhh0144`)
[ls_04_add_missed_field.png]
*Drawing a new bounding box and entering the transcription for a missed field (`purchase_order_number`) not proposed by the model (`action: "added"`).*
