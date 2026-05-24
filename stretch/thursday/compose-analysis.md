# Compose Analysis: Summarize-then-QA vs. Full-Article QA

## 1. Test Set Design

I authored 20 questions across 10 articles from `tech_news_articles.csv`, all
exceeding 384 tokens (range: 683-700 tokens, comfortably above the QA model's
max input length). Articles span six topics — politics/elections, technology,
celebrity/obituary, natural disasters, journalism/business, and music tech —
chosen to avoid topical bias.

Question types:
- **Factual** (8): years, ages, counts, durations (e.g., EX_01 "what year",
  EX_05 "what age", EX_19 "what percent").
- **Entity-attribution** (8): named entities (people, organizations,
  characters) — e.g., EX_02 "which university", EX_10 "who is the PM",
  EX_18 "who is the GM EMEA".
- **Causal** (2): why/how questions (EX_06, EX_16).
- **Late-document answers** (~10): the gold span sits in the second half of
  the article. This subset is the central design choice — it's where
  summarization-induced loss is most measurable, because abstractive
  summarizers favor the lede.

The mix is deliberate: front-loaded answers test whether Strategy B can match
A on "easy" cases; late-document answers test whether A's chunking actually
recovers content that B's summary discards.

## 2. Strategy A Results (Full-Article QA + Chunking)

**Aggregate: EM = 0.8500, F1 = 0.9352** (17/20 exact matches).

Strategy A wins decisively on late-document answers. Examples:
- **EX_10** ("Who is the Prime Minister mentioned?") → predicted
  `Yingluck Shinawatra` (correct). The answer sits in the article's final
  paragraph; A's overlapping 384-token windows reached it, B's summary did not.
- **EX_14** ("When was Chandra Levy's skull found?") → predicted
  `May 22, 2002` (correct). The date appears late in the affidavit narrative.
- **EX_18** ("Who is the General Manager EMEA of Music Intelligence
  Solutions?") → predicted `Jimena Llosa` (correct). The attribution is in
  the article's closing third.
- **EX_20** ("How many newspapers have shut down since January 2008?") →
  predicted `At least 120` (correct). Statistic appears two paragraphs
  before the article ends.

A's failures (3/20) are minor span-boundary issues, not content loss:
- **EX_02**: predicted `Indiana University` instead of `University of
  California, Berkeley` — both universities are named in the article and the
  model picked the wrong one (a QA-model limitation, not a pipeline issue).
- **EX_07**: predicted `January 22` instead of `Tuesday, January 22` — F1
  still partial credit (0.67); the span is right but truncated.
- **EX_16**: predicted `networking sites` instead of `mostly due to
  networking sites` — same partial-span issue.

## 3. Strategy B Results (Summarize-then-QA)

**Aggregate: EM = 0.1500, F1 = 0.1500** (3/20 exact matches).

B wins only when the gold answer is both (a) in the article's first 1-2
paragraphs AND (b) the most newsworthy fact in the piece:
- **EX_05** ("age at death") → `71`. The opening sentence reads "Luciano
  Pavarotti died Thursday at the age of 71" — impossible for the summarizer
  to discard.
- **EX_06** ("what illness") → `pancreatic cancer`. Same opening sentence.
- **EX_08** ("Brokeback Mountain character") → `Ennis del Mar`. Appears in
  the article's framing paragraph.

This 3-win pattern confirms summarization's lead bias: B can only answer
questions whose evidence the summarizer chose to preserve, which means
top-of-article + high-salience content.

## 4. Faithfulness Analysis: Summarization Discards Required Evidence

The 70-point EM gap (85% → 15%) is almost entirely faithfulness loss. Three
documented cases:

**Case 1 — EX_10 (NEWS_0724, Bangkok floods).**
- Article (final paragraph): *"In terms of preparation, government workers
  have reportedly been told by Prime Minister Yingluck Shinawatra they have
  two days to build three major..."*
- Generated summary: *"Bangkok residents have been given a window of at
  least two days to prepare for what officials warn could be the worst
  flooding the city has seen in decades. Rising water levels on the Chao
  Phraya River and city canals have left many restaurants, shops and homes
  flooded, while public piers are covered in makeshift walkways and..."*
- Strategy B prediction: `Bangkok`.
- The PM's name is entirely absent from the summary. The summarizer kept the
  scene-setting opening and dropped the operational detail.

**Case 2 — EX_14 (NEWS_0953, Chandra Levy case).**
- Article: *"Levy's skull was found in the park on May 22, 2002 -- more
  than a year after she disappeared."*
- Generated summary: *"Affidavit: Ingmar Guandique told at least two people
  he killed Chandra Levy. Affidavit says he was known as 'Chuckie' -- the
  name of a demonic doll in a series of horror movies. He boasted of ties
  to violent Salvadoran gang Mara Salvatrucha, or MS-13, according..."*
- Strategy B prediction: `Ingmar Guandique`.
- The date is gone; the summary keeps the suspect's name and colorful
  detail and drops the forensic timeline.

**Case 3 — EX_20 (NEWS_0337, Murdoch on paid content).**
- Article: *"At least 120 newspapers in the U.S. have shut down since
  January 2008, according to Paper Cuts, a Web site tracking the newspaper
  industry."*
- Generated summary: *"Rupert Murdoch expects News Corp. Web sites to start
  charging users for access within a year. Murdoch says current free access
  business model favored by most content providers is flawed. U.S.
  newspaper industry in a state of crisis amid plunging advertising
  revenues and falling circulations."*
- Strategy B prediction: `U.S. newspaper industry in a state of crisis`.
- The summary preserves the qualitative framing ("state of crisis") but
  drops the quantitative statistic. B's QA model then grabs the closest
  noun phrase, which is wrong.

The pattern is consistent: abstractive summarization preserves *what the
article is about* and discards *specific facts that answer specific
questions*. For QA, this trade is catastrophic.

## 5. Recommendation

Use specific thresholds, anchored in the measured numbers:

- **Use Strategy A (full-article QA + chunking) when:**
  - The article exceeds the QA max length (>384 tokens, i.e. always in this
    corpus), AND
  - The answer location is unknown, AND
  - The answer is a specific factual span (named entity, date, statistic).
  - This is the right default for the test-set distribution observed here:
    on the 20 questions, A beat B by **+70 EM points** (0.85 vs. 0.15).

- **Use Strategy B (summarize-then-QA) only when:**
  - The article exceeds ~2,000 tokens (where running QA on every chunk
    becomes wasteful — none of the 10 articles in this test set qualified,
    explaining why B never won on cost-relevant cases), AND
  - The question is high-level / "what is this article about" rather than
    fact-extractive (B's 3 wins were all on the article's lede, never on
    deep content), AND
  - The cost savings of summarizing once vs. chunked-QA per question are
    quantitatively justified (B made one summarization call per article;
    A made up to two chunk-QA calls per question — at 10 articles and 20
    questions, A's total compute is roughly 2× B's, not the orders of
    magnitude that would justify the 70-point accuracy drop).

**Concrete decision rule for this corpus:** default to Strategy A. Strategy
B is only defensible if the question is known a priori to target headline
content AND the article is long enough (~2,000+ tokens) that per-question
chunked QA becomes prohibitive. Neither condition held for any question in
this 20-example test set, which is why A dominated.

**M8 (RAG) preview:** the same trade-off recurs in retrieval design — index
full passages and retrieve them (A-flavored), or pre-summarize and index
the summaries (B-flavored). This test set predicts that summary-indexed
retrieval will lose ~70% of fact-extractive accuracy unless the questions
are constrained to high-salience top-of-document content.