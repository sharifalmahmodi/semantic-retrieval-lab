"""Arabic retrieval benchmark: real Arabic Wikipedia intros (CC BY-SA 4.0,
fetched live, not bundled) + hand-labelled Arabic paraphrase queries in
data/queries-ar.json. Compares the 1.0.0 tokenizer (labelled reproduction:
NFKD -> ascii/ignore, which deleted Arabic) with the current tokenizer.
Writes docs/arabic-benchmark.json. Usage: python scripts/arabic_benchmark.py
"""
import json, re, sys, unicodedata, urllib.parse, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import retrieval_lab.index as index_mod
from retrieval_lab import Document, HybridIndex, evaluate
from retrieval_lab.tokenize import tokenize as current_tokenize

TITLES = ["الذكاء الاصطناعي","تعلم الآلة","معالجة اللغات الطبيعية","قاعدة البيانات",
"أمن المعلومات","الشبكات العصبية الاصطناعية","الحوسبة السحابية","إنترنت الأشياء",
"سلسلة الكتل","الطاقة الشمسية","تغير المناخ","تحلية المياه","الزراعة","اللقاح",
"الجاذبية","الثقب الأسود","الحمض النووي","الاقتصاد","التضخم","التجارة الإلكترونية",
"كرة القدم","الشطرنج","الشعر العربي","الخط العربي","العمارة الإسلامية","اليمن",
"صنعاء","البحر الأحمر","الروبوت","الفضاء"]
_LEGACY_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#.\-]*")
def legacy_tokenize(text):
    normalized = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return [t.strip(".-") for t in _LEGACY_TOKEN.findall(normalized.lower()) if t.strip(".-")]

def fetch():
    docs = []
    for title in TITLES:
        q = urllib.parse.urlencode({"action":"query","prop":"extracts","exintro":1,
            "explaintext":1,"format":"json","titles":title,"redirects":1})
        req = urllib.request.Request("https://ar.wikipedia.org/w/api.php?" + q,
            headers={"User-Agent": "semantic-retrieval-lab-benchmark/1.1"})
        page = list(json.load(urllib.request.urlopen(req, timeout=30))["query"]["pages"].values())[0]
        extract = (page.get("extract") or "").strip()
        if len(extract) > 200:
            docs.append(Document(id=title, title=page["title"], text=extract[:1500]))
    return docs

def run(tokenize_fn, docs, queries, coverage):
    index_mod.tokenize = tokenize_fn
    try:
        report = evaluate(HybridIndex().add(docs), queries, min_coverage=coverage)
    finally:
        index_mod.tokenize = current_tokenize
    return {"recall_at_1": round(report.recall_at_1, 3), "recall_at_3": round(report.recall_at_3, 3),
            "recall_at_5": round(report.recall_at_5, 3), "mrr": round(report.mrr, 3),
            "abstention_accuracy": report.abstention_accuracy}

def main():
    root = Path(__file__).resolve().parents[1]
    queries = json.loads((root / "data/queries-ar.json").read_text(encoding="utf-8"))
    docs = fetch()
    result = {"corpus": f"{len(docs)} Arabic Wikipedia intros (CC BY-SA 4.0, fetched live)",
              "queries": len(queries), "min_coverage": 0.25,
              "legacy_1_0_0_tokenizer": run(legacy_tokenize, docs, queries, 0.25),
              "current_tokenizer": run(current_tokenize, docs, queries, 0.25)}
    (root / "docs/arabic-benchmark.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
