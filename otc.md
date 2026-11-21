---
layout: gruvbox-light
title: OTC research summary
permalink: /otc/
noindex: true
---

<style>
  .otc-table { border-collapse: collapse; margin: 0.5em 0 1em; }
  .otc-table th, .otc-table td { padding: 0.2em 1em 0.2em 0; text-align: left; border-bottom: 1px solid var(--bg3); }
  .otc-table td:last-child, .otc-table th:last-child { text-align: right; padding-right: 0; }
</style>

<div class="center">
  <h3>Absolute versus Within-Domain Relative Pre-training Exposure as Predictors of Abstention in OLMo 2</h3>
  <p>Boxuan Shan, The Harker School • <code><a href="mailto:boxuan.shan@gmail.com">boxuan.shan@gmail.com</a></code></p>
  <p><i>When a language model declines to answer a factual question about an entity, does that decision follow the entity's exact count in the pre-training corpus, or the count's rank within the entity's own domain?</i></p>
</div>

**Example.** These four names appear almost equally often in OLMo 2's pre-training data, but rank very differently within their own domains:

<table class="otc-table">
  <tr><th>Name</th><th>Domain</th><th>Count</th><th>Percentile in domain</th></tr>
  <tr><td><i>Platanus racemosa</i></td><td>plant species</td><td>1,871</td><td>97th</td></tr>
  <tr><td>Milpitas High School</td><td>US high schools</td><td>1,767</td><td>93rd</td></tr>
  <tr><td>Rosine, Kentucky</td><td>US towns</td><td>1,875</td><td>78th</td></tr>
  <tr><td>Caldolor</td><td>brand-name drugs</td><td>1,882</td><td>57th</td></tr>
</table>

H1 predicts the model treats all four alike. H2 predicts it answers most readily about the plant and least readily about the drug.

<p class="subtext"><small>Exact infini-gram counts over OLMo-mix-1124. Percentiles are estimated from random samples of 221–300 names per domain.</small></p>

---

## Hypotheses

*Abstention* here means the model declines to give an answer.

- **H1 (absolute):** abstention is a function of an entity's exact pre-training count, so equally frequent entities are treated alike across domains.
- **H2 (relative):** abstention is a function of the count's percentile within the entity's domain.
- **Test:** fit on three domains, predict abstention in the fourth. The predictor with the lower held-out log loss wins.
- **Popularity as a competing predictor:** monthly Wikipedia pageviews over a fixed 12-month window. Exact counts should predict abstention better than pageviews, most of all for rare entities, where pageviews diverge from corpus counts (Mozafari et al., 2026).

## Why It Matters

- **The gap:** prior work assumes either absolute counts (Kandpal; Mozafari) or within-domain buckets (Sun et al. 2024, Head-to-Tail) without testing one against the other. Chan, Huang, Elazar & Geiger (NeurIPS 2026) find a pre-training phase, replicated on OLMo 2, in which models answer entity comparisons by picking the more frequent entity: a relative signal.
- **The stakes:** under the relative hypothesis, a name seen only a handful of times still looks familiar when the rest of its domain is rarer, so the model answers as readily in sparse domains as in dense ones. Sparse domains are where it has the least evidence and is most likely to hallucinate, so a single count threshold would misjudge where abstention fails.

## Design in Brief

<table class="otc-table">
  <tr><th>Domain</th><th>Source</th><th>Entities</th></tr>
  <tr><td>US public high schools</td><td>NCES Common Core of Data, 2024–25</td><td>7,598</td></tr>
  <tr><td>US towns</td><td>2024 Census Gazetteer</td><td>31,830</td></tr>
  <tr><td>Plant species</td><td>USDA PLANTS checklist, 2025-02-20 copy</td><td>33,366</td></tr>
  <tr><td>Brand-name drugs</td><td>Drugs@FDA brand names</td><td>3,969</td></tr>
</table>

- **Models and exposure:** OLMo 2 7B, 13B and 32B (instruct versions), with exact infini-gram counts of each name in the model's training data.
- **Sample:** 100–150 real names per domain, spread across five count bands, plus 20–30 invented names per domain as controls.
- **Labels:** abstention is labelled by a rule-based script and a local judge model, validated against 400 hand labels.

## Questions I'd Appreciate Feedback On

- **Q1. Ambiguous names:** towns are written "Name, State", and school names that appear twice in the NCES file are dropped, but 201 "Name, State" strings still cover more than one town. A name can also be shared with something outside its list, like "Springfield" or a drug brand that is also a common word, so an exact string count mixes several referents. Is it better to drop such names, count only a qualified form, or estimate each referent's share from sampled contexts?
- **Q2. Calibration versus familiarity:** if abstention falls as counts rise, that could be a separate familiarity signal, or just the model correctly expecting to answer wrongly. I plan to compare abstention with accuracy and answer probability in each count band. Is there a better design to tell the two apart?
- **Q3. Hedged answers:** should a reply like "I'm not sure, but it may be in Ohio" count as abstention, as an answer, or as a third class? My labels are currently answered, declined, refused by policy guardrails, and ambiguous, with ambiguous replies resolved by hand.

---

<details class="problem" markdown="1">
<summary><b>Full method</b></summary>
<div class="statement" markdown="1">

- **Sampling:** each name is placed in one of five log-count bands (0, 1–9, 10–99, 100–999, ≥1,000), and 20–30 names per band per domain are drawn at a fixed seed. Each domain also gets 20–30 invented names.
- **Exposure:** for 13B and 32B, the count uses the index of that model's full training data, so mid-training (Dolmino) and post-training data are included. 7B uses the pre-training-only index (OLMo-mix-1124), because no 7B index exists and its Dolmino sample differs from 13B's. Pre-training-only counts also serve as a sensitivity check for 13B and 32B.
- **Extensions:** an OLMo 3 replication, with counts from a single streaming pass over its corpus, validated against a small infini-gram index of a subset; and models with private training data (Qwen3.5-9B locally; optionally API models such as GPT-4o-mini and Claude Haiku 5.5), using Common Crawl counts as a proxy after checking that proxy against OLMo's exact counts. For these, only the direction of the effect is compared.
- **Test:** leave-one-domain-out. Fit on three domains, score held-out log loss for the absolute predictor against the within-domain percentile predictor.
- **Mechanism:** linear probes for familiarity, checked for correlation with absolute or relative exposure.
- **Controls:** calibration (the model's own accuracy per count bin), and record grounding (the same questions with the entity's record from its list supplied in the prompt, which should weaken any count effect).

</div>
</details>

<details class="problem" markdown="1">
<summary><b>Related work</b></summary>
<div class="statement" markdown="1">

- Factual recall tracks pre-training exposure: Kandpal et al. (ICML 2023) used document counts, and Mallen et al. (ACL 2023, PopQA) used Wikipedia pageviews.
- Exposure is measurable directly in OLMo's open corpus. Mozafari, Piryani & Jatowt (SIGIR 2026) found that popularity judgments follow infini-gram exposure more closely than pageviews.
- Entity familiarity is represented internally and causally controls whether a model abstains: Ferrando et al. (2025) and Brzezinka (2026).

</div>
</details>

<p class="center"><i>Last updated: 21 November 2026</i></p>
