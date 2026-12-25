# Sample projects

Four small projects that show how to test your own model with ARENA. The data is synthetic or ships with scikit-learn, so nothing
is downloaded. Run them from the repository root. Results go to `outputs/examples/`.

| Sample | Data | How ARENA is used |
|---|---|---|
| `loan_approval.py` | Table with number **and text** columns, two model versions | `arena scan`, `explain`, `compare` |
| `fraud_detection.py` | Table where about 4% of rows are fraud | `arena scan` and `explain` with `--rows` |
| `spam_text.py` | Short messages | Python API: attacks and report |
| `digits_image.py` | 8x8 digit images, PyTorch model | Python API: attacks, defence search, self-play and report |

```powershell
python examples/loan_approval.py
arena scan --model outputs/examples/loan/model_v2.joblib --data outputs/examples/loan/loans.csv --immutable age
arena explain --model outputs/examples/loan/model_v2.joblib --data outputs/examples/loan/loans.csv --immutable age
```

To use your own text or image data, copy `spam_text.py` or `digits_image.py` and replace the data and the model.
