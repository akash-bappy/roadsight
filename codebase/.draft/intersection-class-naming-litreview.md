# Literature Review — Justifying Intersection Class Naming (T/X vs 3-leg/4-leg)

*Produced in `academic-paper` lit-review mode for the RoadSight dataset. Scope: authoritative references for naming detection classes `roundabout`, `t_intersection`, `x_intersection`. All citations verified against primary sources (AASHTO store, TRB/NCHRP, TxDOT manual, Crossref DOIs) — no unverified references.*

## Bottom line (the naming decision)

**You do not have to choose "T/X" *or* "3-leg/4-leg" — the transportation-engineering standards treat them as the same categories under two names.** AASHTO's *Green Book* classifies intersections by **number of legs** — "three-leg or T, four-leg, and multileg" — and FHWA / state DOTs write this explicitly as **"three-leg (T)"** and **"four-leg ('X' or 'cross')."** So T ≡ three-leg and X ≡ four-leg by definition in the authoritative sources.

**Recommendation:** name the classes by **shape** (`t_intersection`, `x_intersection`) because that matches what is visually annotated in overhead imagery and the convention in the CV/remote-sensing literature (Erramaline et al., 2022), but **define each class by leg count with a standards citation** in the paper, e.g.:

> "A *T-intersection* (three-leg intersection; AASHTO, 2018) has three approach legs; an *X-intersection* (four-leg / cross intersection) has four. *Roundabout* follows the definition in NCHRP Report 672 (Rodegerdts et al., 2010)."

That anchors intuitive class labels to the authoritative geometric-design taxonomy, so the naming is unimpeachable in review. (If you prefer maximum standards-alignment over visual intuition, naming the classes `three_leg` / `four_leg` straight from AASHTO is the single most defensible alternative — just don't mix conventions, e.g. one class "T" and the other "four-leg.")

## Search strategy

- **Databases / sources:** Google Scholar, Crossref, IEEE/ACM DL, plus primary standards bodies (AASHTO store, TRB/NCHRP publications, FHWA, state-DOT design manuals).
- **Search strings:** `("intersection" OR "junction") AND ("three-leg" OR "four-leg" OR "T-intersection" OR "cross" OR "X-intersection" OR "roundabout") AND ("classification" OR "types" OR "geometric design")`; plus `intersection type classification CNN / deep learning` for the CV convention.
- **Inclusion:** authoritative engineering standards (any date — these are canonical) + peer-reviewed CV/remote-sensing papers (last ~5 yr) that classify intersection *type*.
- **No distributional-skew advisory triggered** in the sense of over-concentration; the corpus deliberately spans two families (engineering standards + CV literature) to bridge terminology and application.

## Screening results
- Initial candidates: ~18 (standards + CV papers)
- After relevance screening: 9
- Final included (naming-relevant): **5** (2 canonical standards, 1 authoritative guide, 2 peer-reviewed CV papers)

## Annotated bibliography

### AASHTO (2018). *A Policy on Geometric Design of Highways and Streets* (7th ed.). [Green Book, GDHS-7]
- **Type:** Engineering standard (book). American Association of State Highway and Transportation Officials, Washington, DC. ISBN 978-1-56051-676-7.
- **Naming convention supported:** **Leg-count**, with the T≡three-leg link. States the basic intersection types are "the three-leg or T, the four-leg, and the multileg," with type "determined primarily by the number of intersecting legs."
- **Key point:** The single most authoritative source for the taxonomy. Establishes that leg count is the classifying variable and that "T" is the standard name for the three-leg case.
- **Quality:** Canonical / definitive for U.S. geometric design.
- **Use in paper:** Introduction + dataset/class-definition section — cite to define `t_intersection` (three-leg) and `x_intersection` (four-leg).

### Texas Department of Transportation. *Roadway Design Manual*, §13.3 "Types of Intersections." (retrieved July 2026)
- **Type:** State-DOT engineering standard (online manual, continuously revised). URL: https://www.txdot.gov/manuals/des/rdw/chapter-13--intersections/13-3-types-of-intersections.html
- **Naming convention supported:** **Both.** Lists types as "three-leg (T), four-leg, multileg, reduced left-turn conflict, and roundabouts," and writes "three-leg intersections (i.e., 'T-Intersections')."
- **Key point:** A freely citable primary source that explicitly pairs the shape name ("T-Intersection") with the leg-count name ("three-leg"), plus a dedicated §13.3.2 "Four-Leg Intersection." Cleanest quotable evidence that the two conventions are interchangeable.
- **Quality:** Authoritative state standard; directly quotable.
- **Use in paper:** Class-definition footnote/citation supporting the T=3-leg, X=4-leg equivalence.

### Rodegerdts, L., Bansen, J., Tiesler, C., Knudsen, J., Myers, E., et al. (2010). *Roundabouts: An Informational Guide* (2nd ed.). NCHRP Report 672. Transportation Research Board.
- **Type:** Research guide (National Cooperative Highway Research Program / TRB). Adopted by FHWA and AASHTO into design practice.
- **Naming convention supported:** Defines and standardizes **`roundabout`** as a distinct intersection form (separate from leg-count junctions).
- **Key point:** The authoritative U.S. reference for roundabouts; justifies `roundabout` as its own class rather than a "circular four-leg."
- **Quality:** Definitive national guide.
- **Use in paper:** Class-definition section — cite for the `roundabout` class.

### Erramaline, A., Badard, T., Côté, M.-P., Duchesne, T., & Mercier, O. (2022). Identification of Road Network Intersection Types from Vehicle Telemetry Data Using a Convolutional Neural Network. *ISPRS International Journal of Geo-Information, 11*(9), 475.
- **Type:** Peer-reviewed journal article. https://doi.org/10.3390/ijgi11090475
- **Naming convention supported:** **Shape-based** — reclassifies intersections "into three types: crossroad, T-junction, and Y-junction according to their shape," with a crossroad defined as a junction of more than three ways.
- **Key point:** Precedent that (a) intersection *type* is a valid learnable target for a neural network, and (b) shape-based naming (crossroad/T/Y) is standard in the ML literature — directly supports using shape labels for your classes.
- **Quality:** Q1/Q2 peer-reviewed (ISPRS IJGI); directly on-method.
- **Use in paper:** Related work + justification of a type-classification framing and shape-based class names.

### Eltaher, F., Miralles-Pechuán, L., Courtney, J., & McKeever, S. (2023). Detecting Road Intersections from Satellite Images using Convolutional Neural Networks. *Proc. 38th ACM/SIGAPP Symposium on Applied Computing (SAC '23).*
- **Type:** Peer-reviewed conference paper. https://doi.org/10.1145/3555776.3578728
- **Naming convention supported:** Method/setting context (intersection detection from overhead imagery); frames intersections as detectable road features.
- **Key point:** Supports the aerial/overhead CNN detection setting your dataset targets.
- **Quality:** Peer-reviewed ACM proceedings.
- **Use in paper:** Related work (aerial intersection detection).

## Literature matrix

| Source | Leg-count naming | Shape naming (T/X) | Roundabout defn | CV/aerial detection | Type | Quality |
|--------|------------------|--------------------|-----------------|---------------------|------|---------|
| AASHTO (2018) | **main** | x (T=3-leg) | — | — | Standard | Canonical |
| TxDOT RDM §13.3 | **main** | **main** | x | — | Standard | High |
| Rodegerdts et al. (2010) NCHRP 672 | — | — | **main** | — | Guide | Canonical |
| Erramaline et al. (2022) | — | **main** (crossroad/T/Y) | — | x | Journal | High |
| Eltaher et al. (2023) | — | — | — | **main** | Conference | Medium-High |

## Synthesis — how this answers the T/X vs 3-leg/4-leg question

1. **The engineering standards are unambiguous and mutually consistent.** AASHTO (2018) fixes the taxonomy by leg count and names the three-leg case "T"; TxDOT §13.3 repeats this and adds the explicit "T-Intersection" label and a "Four-Leg Intersection" section. FHWA and other state DOTs use the same "three-leg (T)" / "four-leg (X/cross)" pairing. There is no conflict to resolve — the two naming systems are two labels for one classification.
2. **The CV/remote-sensing literature favors shape names.** Erramaline et al. (2022) classify by crossroad/T-junction/Y-junction "according to their shape," because shape is what is visible in imagery — exactly your annotation situation. This is the convention to follow for the *class labels*.
3. **Therefore:** use shape labels (`t_intersection`, `x_intersection`) for intuitiveness and CV-literature alignment, and define them by leg count citing AASHTO (2018) + TxDOT §13.3 so the labels are grounded in the authoritative standard. Cite NCHRP 672 for `roundabout`.
4. **One caveat worth stating in the paper:** a Y-junction is also a three-leg intersection (Erramaline separate it from T; AASHTO groups both under "three-leg"). Decide explicitly whether Y-shaped junctions fall in `t_intersection` or are out of scope, and state it — otherwise it is an annotation ambiguity a reviewer will flag.

## Identified gaps (contribution framing)
1. **No standard aerial/UAV dataset names intersection classes by the engineering leg-count taxonomy.** CV datasets tend to use ad hoc labels; grounding class names in AASHTO/NCHRP terminology is a small but real methodological contribution.
2. **Y-/multi-leg junctions are under-specified** in shape-based CV work — an explicit scoping rule (fold into T, or exclude) is a gap you can close.
3. **Roundabout vs. four-leg boundary** is rarely defined operationally in detection datasets; citing NCHRP 672 gives you a defensible line.

## Recommended sources by paper section
| Section | Key sources |
|---------|-------------|
| Introduction | AASHTO (2018); Erramaline et al. (2022) |
| Related work | Erramaline et al. (2022); Eltaher et al. (2023) |
| Dataset / class definitions | AASHTO (2018); TxDOT RDM §13.3; Rodegerdts et al. (2010) NCHRP 672 |
| Discussion (taxonomy scoping) | AASHTO (2018); Erramaline et al. (2022) |

## Citation-verification note
All five sources verified against primary records: AASHTO GDHS-7 (7th ed., 2018) via the AASHTO store listing; NCHRP Report 672 (2010) via TRB/NCHRP and Kittelson author record; TxDOT RDM §13.3 by direct fetch of the manual page; the two CV papers via Crossref DOI. Reference styling here is APA-leaning; an IEEE `.bib` can be generated on request (likely your venue's format).
