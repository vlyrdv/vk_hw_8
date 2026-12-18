from pathlib import Path
from html import unescape
import io, json, re, tarfile, zipfile
import pandas as pd
import pyarrow.parquet as pq

import hashlib
import sys

lake, answers_file, source = map(Path, sys.argv[1:])
answers = pd.read_csv(answers_file)
with tarfile.open(lake) as archive:
    parts = [pq.ParquetFile(io.BytesIO(archive.extractfile(f).read()))
             .read(columns=["vacancy_id"]).to_pandas()
             for f in archive if not Path(f.name).name.startswith(".") and "/silver/analyst/data/" in f.name and f.name.endswith(".parquet")]
silver = pd.concat(parts, ignore_index=True)
assert silver.vacancy_id.is_unique and len(silver) == 30112
assert answers.vacancy_id.is_unique and len(answers) == 150
print(answers.model.value_counts().to_string())
# Та же подготовка текста, что в model.py из ДЗ 7.
def clean_text(html):
    text = re.sub(r"<(?:br\b[^>]*|/(?:p|div|li|h[1-6]))>", "\n", html, flags=re.I)
    text = unescape(re.sub(r"<[^>]*>", "", text))
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


ids = set(silver.vacancy_id)
rows = []
with zipfile.ZipFile(source) as z:
    for path in z.namelist():
        if not re.fullmatch(r"hh/[0-9]+[.]json", path) or int(Path(path).stem) not in ids:
            continue
        item = json.loads(z.read(path))
        raw = item["description"] or ""
        rows.append((int(item["vacancy_id"]), item["name"], raw, clean_text(raw)))

texts = pd.DataFrame(rows, columns=["vacancy_id", "name", "raw", "text"])
full = silver.merge(texts, how="left", on="vacancy_id", validate="1:1")
valid = full[full.name.fillna("").str.strip().ne("") & full.text.fillna("").ne("")]
sample = answers.merge(valid, on="vacancy_id", validate="1:1").set_index("vacancy_id")
assert len(sample) == len(answers)
print(f"Сегмент: {len(full):,}. Есть входные данные: {len(valid):,}. Проверяемых ответов: {len(sample)}.")
out = Path(__file__).parent / "data"
out.mkdir(exist_ok=True)
def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()

keys = valid[["vacancy_id"]].copy()
for col in ["name","raw","text"]:
    keys[col] = valid[col].map(digest)
silver.merge(keys, how="left", on="vacancy_id").sort_values("vacancy_id").to_csv(out/"segment.csv",index=False)
answers[["vacancy_id","grade","work_format","model"]].to_csv(out/"answers.csv",index=False)
cases = []
for key, phrase in [(106757788,"Гибридный формат"),(106780753,"или удаленный формат"),(106984853,"Удаленная работа")]:
    row = sample.loc[key]
    line = next(s for s in row.text.splitlines() if phrase in s)
    cases.append((key,row["name"],line))
pd.DataFrame(cases,columns=["vacancy_id","title","quote"]).to_csv(out/"cases.csv",index=False)
