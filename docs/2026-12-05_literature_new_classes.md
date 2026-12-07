# Literature-driven case study: genuinely new-class anti-infective small molecules

**Status: draft for review. Not yet committed.**
Compiled 2026-12-05. Companion data file: `config/24_literature_compounds.csv`.

## Why this exists

Steps 22–23 score a 5.3 M-compound MolPort catalogue through Ersilia Model Hub endpoint
models. That demonstrates throughput. This is the complementary question: take the small
molecules that the best journals have *just* declared to be new antibiotic, antimalarial or
antitubercular classes, and ask what the Hub says about them.

Two properties were required, both hard:

1. **True new class** — a new scaffold and/or a previously undrugged target, not an analogue
   of a marketed drug or an established chemotype.
2. **Absent from Hub training actives** — verified, not assumed. The Hub's annotation models
   are largely ChEMBL-derived, so a compound published in 2025–26 *should* postdate them.
   Checking this turned out to matter: see "Rejected".

Scope as agreed: strict small molecules only (MW < 700, no peptides, depsipeptides, macrolides
or polyenes); as broad as possible across pathogens; journal floor of flagship + Nature-family +
Science-family + top med-chem.

## How the search was done

Four independent sweeps, three by pathogen and one by journal, deliberately using different
axes so that gaps in one would show up in another:

- **Pathogen sweeps** — Europe PMC REST queries restricted to the 13 tier journals × 2024–2026,
  varied by organism, target name and novelty phrasing, with every chemistry-relevant title
  assessed.
- **Journal sweep** — because science.org and cell.com refuse automated fetches, this
  enumerated *every* Crossref record for Nature, Science and Cell in 2025–26 (**13,925 items**)
  and title-scanned them locally. This is what makes the negative findings below credible.

Bibliographic facts come from Crossref and Europe PMC (publisher-deposited), structures from
PubChem PUG-REST and RCSB. I independently re-verified the five central DOIs against Crossref
in this session. Publisher HTML pages were largely inaccessible (nature.com auth redirects,
science.org and cell.com HTTP 403, PMC reCAPTCHA) — so **no claim here rests on a rendered
article page**, and several rest on abstracts rather than full text. Those are flagged.

## Headline findings

**1. Science published essentially no new anti-infective chemical matter in 2025–26.**
Across 4,008 Science papers in those two years there is no research paper reporting a new
antibacterial, antifungal or antiparasitic compound. Across 1,110 Cell papers there are two.
**Nature carries almost the entire flagship output.** This is a structural observation about
where this science lands, and it is worth a sentence in the paper.

**2. Class novelty and molecule novelty are different things — and conflating them is a trap.**
**Four** of the most attractive candidates — including CMX410, the single best-looking compound
in the whole sweep — are chemically novel *classes* whose *molecules* were already in ChEMBL
with potent antimicrobial labels. They would be training
actives. The flagship paper in each case is a mechanism-of-action study, not a disclosure of
new chemical matter. This is the single most useful thing the novelty check produced, and it
is a point the Ersilia paper can make directly.

**3. The strict-small-molecule rule excludes most of the loud headlines.** Zosurabalpin
(MW 791, confirmed), lariocidin, manikomycin, clovibactin, darobactin and mandimycin are all
peptides, depsipeptides or polyenes. What remains is less famous but far better suited to
Hub models, whose applicability domain is drug-like space.

**4. Several diseases return a clean zero**, on two independent search methods: human African
trypanosomiasis, and filariasis/onchocerciasis (Wolbachia). The Gram-positive/antifungal sweep
adds a related negative: across the flagship journals in 2024–26 there is **no qualifying
Gram-positive or antifungal new class beyond the two Collins-lab papers**. The genuinely new
chemical matter in those areas sits in *Nature Communications*, *J Med Chem* and *Angewandte*.
Negative results, honestly arrived at, are reportable.

## Rejected candidates, and why

This is the part that earns the shortlist its credibility.

| Compound | Paper | Why rejected |
|---|---|---|
| **CMX410** | *Nature* 645:755–763 (2025) | **The most consequential rejection — it was the headline candidate.** CHEMBL5429332 carries **MIC = 60 nM vs *M. tuberculosis* H37Rv**, curated from a *Bioorg Med Chem Lett* **2024** paper that predates the *Nature* paper. The Hub's models are built on the **chembl_36** snapshot (`scripts/README.md:661`), which that record precedes. |
| **Acidomycin** (mycobacidin) | *Nature* 655:478–486 (2026) | **ChEMBL4862934, exact InChIKey match**, with 9 *M. tuberculosis* MIC records of 96 nM–1.56 µM from *Eur J Med Chem* 2021. Binarises ACTIVE in any ChEMBL-derived Mtb model. Also not new — known since the 1950s. |
| **MMV006833** | *Nat Commun* 15:5219 (2024) | **CHEMBL601970**, 46 bioactivities including *P. falciparum* 3D7 EC50 **95.6 nM** from a Novartis *PNAS* paper in **2008**. The 2024 paper found the target (PfSTART1) of a long-known compound. |
| **MED6-189** | *Science* 385, eadm7966 (2024) | **CHEMBL4094645**, *P. falciparum* IC50 **15–46 nM** from *ACS Med Chem Lett* **2017**. The only flagship new-class antiparasitic of 2024–26 — and its molecule has been in ChEMBL for seven years. |
| **T111** | *Nat Commun* (2026) | Acridone is an established antimalarial chemotype, and the docking was done in the **atovaquone pocket of cytochrome b** — same target protein as atovaquone. Fails on both counts. |
| **EDI048** | *Nat Microbiol* 9:2817 (2024) | Same pyrazolo[1,5-a]pyridine-5-carboxamide core and same CpPI(4)K ATP site as KDU731 (*Nature* 2017). Confirmed three ways: paper framing, PubChem structures, PDB 8VOF. |

## The shortlist

Full detail, with per-compound caveats, is in `config/24_literature_compounds.csv`
(**46 candidates + 6 rejected**; 21 of the 46 have a verified structure, one of them flagged
borderline). Highlights:

**The two best entries are AI-generated, and they are the only compounds novel *by
construction*.** **NG1** and **DN1** (*Cell* 188:5962–5979.e22) were generated *de novo* — DN1
grown from a single atom with no fragment seed — so neither can be in any training set.
Their structures are fully public: SMILES in Data S2 (`mmc3.xlsx`, free from the Elsevier CDN)
and full synthesis, NMR and MS on Zenodo (10.5281/zenodo.15191826). NG1 hits LptA in
*N. gonorrhoeae*; DN1 is membrane-active against MRSA. Both verified absent from ChEMBL.
The 2024 Collins *Nature* paper's **compounds 1 and 2** (CIDs 2942818, 1314498) are likewise
clean, with Tanimoto < 0.5 to any training active.

**Tuberculosis (8).** **JNJ-6640** (*Nature* 644:214–220) now leads this arm, drugging PurF —
a previously untouched pathway — and absent from ChEMBL by both InChIKey and similarity.
CMX410 was the headline candidate until the novelty check removed it (see Rejected). Plus
Ndh-2, BioA, cytochrome *bd*, FabD and host-cholesterol CYP125/142 leads.

**Gram-negative (11).** **LEI-800** (*Nat Chem* 16:1462) binds a genuinely new allosteric
pocket on GyrA, distinct from the fluoroquinolone site, and works against FQ-resistant
isolates. Three independent Lol-pathway chemotypes (lolamicin, enterololin, abaucin) plus
**cerastecins** on MsbA.

**Gram-positive (8).** DN1 and the two Collins 2024 compounds, plus **compound 22**, a WalK
*activator* driving lethal autolysis — kinase activation is unprecedented as an antibacterial
mechanism — and **gromomycin A**, a pentacyclic triterpene from a biosynthetic route with no
precedent (MW 477.7 confirmed) — but see the toxicity flag below.

**Gromomycin A is in the table as a test case, not as a lead.** It passes the new-class test
decisively: the first bacterial triterpene assembled without the squalene pathway, from a gene
cluster no bioinformatics tool would have called. It fails on developability, and the authors
say so themselves. From the open-access full text (PMC12105684), verbatim: *"Considering the
high toxicity correlated with their activity, gromomycins are unlikely to be further developed
as antibiotics."* It is cytotoxic on HepG2 (IC50 2.2–19.4 µg/mL) and CHO-K1 (4.1–23.9 µg/mL),
every derivative was toxic in zebrafish embryos, and the maximum tolerated concentration
*correlates* with antibacterial potency — implying a target conserved across prokaryotes and
eukaryotes. Its verdict is therefore `unseen_but_authors_rule_out_development`. The useful role
for it here is as a positive control for the Hub's cytotoxicity models: a genuinely novel
scaffold that those models *should* flag. It must not be presented as an antibiotic lead.

**One entry is flagged borderline and should probably be cut.** **ACX-801** (*Nat Commun*
16:9784) targets PolC, a polymerase unique to low-GC Gram-positives, and has by far the best
structural dataset in the sweep (PDB 9QPC/9QRL/9QRN with a true inhibitor-bound complex). But
it fails the rubric on both arms: the scaffold is a ring-aza variant of ibezapolstat from the
same company, and ibezapolstat — which the paper itself calls first-in-class — is already
heading into Phase 3, so PolC is unapproved but *not undrugged*. The paper makes no new-class
claim at all. It is in the CSV marked `BORDERLINE` so the decision is yours and visible; my
recommendation is to exclude it. Its MICs are also single replicates, by the authors' own
statement.

**Malaria (6).** No flagship-tier entry in 2025–26; the widened journal floor is what rescues
this arm. **MMV367** (*Sci Transl Med* 18, eaec1863) is the most clinically advanced compound
in the whole set — a pyrrolidinamide hitting PfACS10/11, with Phase I human data.

**Fungal (5).** **Z247611722** (*Nat Commun*, CID 2296273) is the strongest: drug-like,
commercially available, killing azole-resistant *Candida* through serine palmitoyltransferase,
a target no approved antifungal engages — though efficacy is invertebrate-only.
**Butyrolactol A** is a strict small molecule (MW 526.7) on a fungal flippase, but is a
potentiator rather than a standalone drug.

**NTDs (6).** **IID432** achieves sterile cure in a *chronic* Chagas model — the hardest bar
in the field.

## Novelty verification: method and its limits

**What was done.** Each curated structure was canonicalised with RDKit (salts stripped,
species neutralised), converted to an InChIKey, and checked against (a) ChEMBL by exact
structure and 75–90% similarity, including bioactivity records where a match was found, and
(b) an InChIKey connectivity index built over the full 1,355,109-compound Ersilia reference
library (zero parse failures).

**Two things to know about the reference library.** It is the set models are *run over*, not
trained on — bedaquiline, as a control, is *absent* from it. So membership is not a novelty
signal. It is useful the other way round: 5 of the 16 curated compounds are already in it,
meaning precomputed Isaura Hub predictions for them should already exist.

**A tautomer trap worth recording.** NQNO is stored by PubChem as the keto tautomer and by
ChEMBL as the enol — **different InChIKeys for the same compound**. Exact-key matching alone
would have reported it absent. Structure-similarity search caught it. Any future automated
novelty check must not rely on InChIKey identity alone.

**The real limit.** The definitive test is the per-model training sets in
`data/raw/training_data_annotation/` (114 models, `smiles` + `value`). That folder is **not
retrievable here**: `eosvc view` shows the remote `data/` tree holds only two files, and
`scripts/00_download_data.py:389-395` records that the training data was placed manually from
Google Drive and must **never** be uploaded, because 14 of its models carry
NonCommercial/NoDerivatives terms and 24 are `NOASSERTION` while `access.json` marks `data/`
as public. So the verdicts here are **ChEMBL-based proxies**, which is defensible — the Hub's
antimicrobial models are largely ChEMBL-derived — but it is a proxy. Upgrading them needs that
Drive folder and `eosquality`'s `trn_match`/`trn_scaffold`, as used by
`scripts/16_eosquality_training.py`.

## Open items

- **25 of 45 candidates have no curated structure yet.** Most sit in paywalled ACS/Wiley SIs.
  **No structure has been guessed.** Two easy wins: the ECF-transporter paper is CC-BY and ships
  a "Molecular formula strings (CSV)"; SSD2032594's paper is likewise open access.
- **Do not curate a structure from a PDB ligand without checking what it is.** Three traps found
  here: PDB 9C1V's ligand `A1ATW` models the *reacted* hypervalent warhead, not intact CMX410;
  `A1AV1` in 9CD8 is an azide-bearing clickable analogue, not the parent Acs1 inhibitor; and
  9IWD is a GAPDH *surrogate* carrying a post-Michael adduct, not a Mrt4 complex. Separately,
  for DNM0547, compound 22 and the ECF series, every PDB code cited in those papers is an
  apo/docking template rather than a complex.
- **M5493 is the biggest single risk.** Its new-class status rests entirely on a scaffold that
  could not be verified — it is available only under MTA and has no PubChem entry. Do not
  publish a scaffold claim for it without checking the SI.
- **"MP20" and "A1"** appear only in press coverage; the verified abstract does not name them.
- **Iizuchalasin A** (*Angew* 65:e202523303) hits TarG in MRSA with mouse efficacy and a novel
  target, but it is a merocytochalasan the authors describe as deliberately large and
  "cage-like symmetrical" — probably 900–1,100 Da. **One MW measurement decides whether it is
  in or out**; it could not be obtained here.
- **A pyrazolone carbothioamide (A7)** reports MIC 0.00012 µg/mL against *C. glabrata* and
  *C. neoformans*. That is sub-picomolar and implausible for an antifungal; it is deliberately
  **excluded from the CSV** pending someone reading the SI. Its 2026 successor (compound D2,
  10.1021/acs.jmedchem.6c00557) reports the same implausible range for the same scaffold.
- **Four compounds the sweeps disagreed about** — teraryl γ-lactam 8c, JSF-3269, oxadiazole 2
  and carboline D2 — are **not in the CSV**. One sweep rated them qualifying, two rated them
  rejected or borderline. The disagreement is recorded rather than silently resolved; settling
  it needs the primary papers.
- **Two DOIs must not be cited without re-checking**: `10.1002/anie.5919230` (TPL(II)-07) and
  `10.1002/anie.7705008` (marinocyclin A) do not match Wiley's DOI pattern and could not be
  verified. Neither compound is in the CSV, so nothing here depends on them.

## Deliberately not done

No model selection, no scoring, no figures. The MW < 700 line is stated here for sign-off
rather than applied silently, as are the four rejection criteria.
