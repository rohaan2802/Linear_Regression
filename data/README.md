# Training and test data

The two Excel files this project needs are not stored in this repository.
Place them in this folder under these exact names:

| File | Rows | Columns |
|---|---|---|
| `traindata1.xlsx` | 3,998 | Rev1–Rev5, Pris, X, Y, Z |
| `testdata1.xlsx` | 1,002 | same nine columns |

I used the copies from Lecture #11 of my
[Machine_Learning](https://github.com/rohaan2802/Machine_Learning/tree/main/Lecture%20%2311)
repository, and a re-run on this machine produced the same shapes, the same
printed statistics, and the same test metrics as the original notebook.

Direct links:

- [traindata1.xlsx](https://github.com/rohaan2802/Machine_Learning/raw/main/Lecture%20%2311/traindata1.xlsx)
- [testdata1.xlsx](https://github.com/rohaan2802/Machine_Learning/raw/main/Lecture%20%2311/testdata1.xlsx)

After the files are here:

```bash
python3 src/fit_mlr.py
```
