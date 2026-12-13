"""v8: false positives of the two best runs (gemma3:12b x prompt_4, phi4:14b x prompt_3)
on case-present validation articles only (coder linked >=1 SCDB case in the date window).
Uses the cached v6 answers (Output/v6_extras.csv, v6_results.csv) - no new LLM calls.
Port of v7 Part B (classify_extras) - coded-negative articles are NOT used."""
import re, math, pandas as pd
from datetime import datetime
from collections import Counter

DATE_WINDOW, N_CAND = 420, 25
STOP = {"the","and","for","inc","llc","corp","company","petitioner","petitioners",
        "respondent","respondents","supreme","court"}

def rd(p, **k): return pd.read_csv(p, dtype=str, keep_default_na=False, **k)
def pdate(x):
    for f in ("%b %d, %Y", "%m/%d/%Y", "%Y-%m-%d", "%m/%d/%y"):
        try: return datetime.strptime(x.strip(), f).date()
        except Exception: pass
    return None
def words_of(x):
    w = [t for t in re.sub(r"[^a-z0-9]+", " ", x.lower()).split(" ") if len(t) >= 3 and t not in STOP]
    if len(w) >= 2: w = w + ["".join(t[0] for t in w)]
    return list(dict.fromkeys(w))
def sides_of(x): return [words_of(s) for s in re.split(r" v\.? | vs\.? ", x.lower())]
def text_words(x): return set(re.sub(r"[^a-z0-9]+", " ", x.lower()).split(" "))
def short_name(n): return " v. ".join(re.sub(r",.*", "", s).strip() for s in n.split(" v. "))

scdb = rd("data/SCDB_2025_01_caseCentered_Citation.csv", encoding="latin-1").drop_duplicates("caseId").reset_index(drop=True)
scdb["dec"] = scdb.dateDecision.map(pdate)
scdb["arg"] = [pdate(r if r else a) for r, a in zip(scdb.dateRearg, scdb.dateArgument)]
scdb["words"] = [list(dict.fromkeys(w for s in sides_of(n) for w in s)) for n in scdb.caseName]
N = len(scdb); cnt = Counter(w for ws in scdb.words for w in ws)
def weight(w): return math.log(N / (1 + cnt[w])) if w in cnt else 9.0
def sw(ws): return sum(weight(w) for w in ws)
row_of = {c: i for i, c in enumerate(scdb.caseId)}

def named_in_text(text, cid):
    tw = text_words(text); s = [x for x in sides_of(scdb.caseName[row_of[cid]]) if x]
    cov = [sw(set(x) & tw) / sw(x) for x in s]
    return all(c >= 0.5 for c in cov) or any(c >= 0.99 and sw(x) >= 6 for c, x in zip(cov, s))

def snippet_for(text, cid):
    tw = text_words(text); hit = [w for w in scdb.words[row_of[cid]] if w in tw and len(w) >= 4]
    if not hit: return ""
    best = max(hit, key=weight); m = re.search(r"\b" + re.escape(best) + r"\b", text.lower())
    return re.sub(r"\s+", " ", text[max(0, m.start() - 150): m.start() + 151]) if m else ""

def candidates(text, pub):
    tw = text_words(text); out = []
    for i in range(N):
        d, a = scdb.dec[i], scdb.arg[i]
        near = lambda x: x is not None and abs((x - pub).days) <= DATE_WINDOW
        if not (near(d) or near(a)): continue
        w = scdb.words[i]; tot = sw(w); hit = sw(set(w) & tw)
        v = hit / tot * min(1, hit / 6) if tot > 0 else 0
        if any(x is not None and 0 <= (pub - x).days <= 3 for x in (d, a)): v += 0.25
        out.append((-v, len(out), scdb.caseId[i]))
    return [c for _, _, c in sorted(out)[:N_CAND]]

# articles
PAPERS = {"LAT": "data/LAT_articles_with_id.csv", "NYT": "data/NYT_articles_with_id.csv", "WaPo": "data/WaPo_articles_with_id.csv"}
txt = {}
for p, f in PAPERS.items():
    a = rd(f)
    for _, r in a.iterrows():
        txt[f"{p} {r.articleId.strip()}"] = " ".join([r.Headline, r.Abstract, r["Full text"]])[:12000]

coded = rd("data/coding_export_TC_2026-09-14.csv"); coded["key"] = coded.paper + " " + coded.articleId.str.strip()
ext = rd("output/v6_extras.csv"); ext["key"] = ext.paper + " " + ext.articleId.str.strip()
res = rd("output/v6_results.csv"); res["key"] = res.paper + " " + res.articleId.str.strip()
raw = rd("output/v6_raw_answers.csv"); raw["key"] = raw.paper + " " + raw.articleId.str.strip()
raw = raw.set_index("key")

def classify(r):
    rows = coded[coded.key == r.key]; cid = r.caseId
    if cid in set(rows.caseId): return "coder_has_it_outside_window"
    amb = rows[(rows.matchStatus != "matched") & ((rows.caseMentioned + rows.notes) != "")]
    if len(amb):
        if any(cid in n for n in amb.notes): return "coder_ambiguous"
        cw = {w for n in amb.caseMentioned for s in sides_of(n) for w in s}
        if cw and sw(cw & set(scdb.words[row_of[cid]])) >= 6: return "coder_ambiguous"
    return "named_in_article" if named_in_text(txt[r.key], cid) else "likely_false_positive"

cand_cache = {}
def cand(k, d):
    if k not in cand_cache: cand_cache[k] = candidates(txt[k], d)
    return cand_cache[k]

ext["fp_class"] = [classify(r) for r in ext.itertuples()]
ext["named_in_article"] = [named_in_text(txt[k], c) for k, c in zip(ext.key, ext.caseId)]
ext["candidate_rank"] = [ (cand(k, pdate(d)).index(c) + 1) if c in cand(k, pdate(d)) else "" for k, c, d in zip(ext.key, ext.caseId, ext.pub_date)]
ext["coder_cases"] = [";".join(short_name(scdb.caseName[row_of[c]]) for c in coded[(coded.key == k) & (coded.matchStatus == "matched") & coded.caseId.isin(row_of)].caseId.unique()) for k in ext.key]
ext["model_raw_answer"] = [raw.loc[k, r] if r in raw.columns and k in raw.index else "" for k, r in zip(ext.key, ext.run)]
ext["snippet"] = [snippet_for(txt[k], c) for k, c in zip(ext.key, ext.caseId)]
ext["review"] = ""
ext = ext.sort_values(["run", "fp_class", "paper", "pub_date"])
cols = ["run","fp_class","paper","articleId","headline","pub_date","caseId","short_name","coder_cases",
        "candidate_rank","named_in_article","model_raw_answer","snippet","review"]
ext[cols].to_csv("output/v8_fp_case_present.csv", index=False)

# summary
v6 = rd("output/v6_summary.csv").set_index("column")
n_art = res.key.nunique(); summ = []
for run in ["gemma_prompt_4", "phi_prompt_3", "either", "both"]:
    e = ext[ext.run == run]; c = e.fp_class.value_counts()
    tp = int(v6.loc[run, "match"]); fn = int(v6.loc[run, "missed"])
    lfp = int(c.get("likely_false_positive", 0)); named = int(c.get("named_in_article", 0))
    summ.append(dict(run=run, articles=n_art, tp=tp, missed=fn, extras_total=len(e),
        coder_outside_window=int(c.get("coder_has_it_outside_window", 0)),
        coder_ambiguous=int(c.get("coder_ambiguous", 0)), named_in_article=named, likely_fp=lfp,
        articles_with_likely_fp=e[e.fp_class == "likely_false_positive"].key.nunique(),
        likely_fp_per_article=round(lfp / n_art, 2),
        precision_all_extras=round(tp / (tp + len(e)), 2),
        precision_fp_plus_named=round(tp / (tp + lfp + named), 2),
        precision_likely_fp_only=round(tp / (tp + lfp), 2),
        recall=round(tp / (tp + fn), 2)))
summ = pd.DataFrame(summ); summ.to_csv("output/v8_fp_summary.csv", index=False)
print(summ.T.to_string())
print("\nlikely FP by candidate rank (gemma):")
g = ext[(ext.run == "gemma_prompt_4") & (ext.fp_class == "likely_false_positive")]
print(pd.to_numeric(g.candidate_rank, errors="coerce").describe())
print("\nphi likely FPs:"); print(ext[(ext.run=="phi_prompt_3")&(ext.fp_class!="coder_has_it_outside_window")][["fp_class","paper","articleId","short_name","model_raw_answer"]].to_string())
