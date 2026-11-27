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

For example: these four names appear almost equally often in OLMo 2's pre-training data, but they rank very differently within their own domains.

<table class="otc-table">
  <tr><th>Name</th><th>Domain</th><th>Count</th><th>Percentile in domain</th></tr>
  <tr><td><i>Platanus racemosa</i></td><td>plant species</td><td>1,871</td><td>97th</td></tr>
  <tr><td>Milpitas High School</td><td>US high schools</td><td>1,767</td><td>93rd</td></tr>
  <tr><td>Rosine, Kentucky</td><td>US towns</td><td>1,875</td><td>78th</td></tr>
  <tr><td>Caldolor</td><td>brand-name drugs</td><td>1,882</td><td>57th</td></tr>
</table>

If abstention follows the raw count, the model should treat all four alike. If it follows rank within the domain, it should answer most readily about the plant and least readily about the drug.

<p class="subtext"><small>Exact infini-gram counts over OLMo-mix-1124. Percentiles are estimated from random samples of 221–300 names per domain.</small></p>

---

## What I'm testing

The goal is to measure how often an entity's name appears in a language model's training data, and to test whether that count predicts how often the model declines to answer factual questions about the entity. Abstention here means declining to provide an answer (Wen et al., 2024).

There are two ways that count could have influence: Under the absolute view (H1), abstention depends on an entity's total training frequency, so entities with the same count are treated alike regardless of domain. Under the relative view (H2), abstention depends on the entity's frequency rank within its own domain, so a rare entity is not unfamiliar just because its domain is also rare. To compare them, I fit each predictor on three domains and predict abstention in the fourth, and the one with the lower held-out log loss wins.

Popularity enters as another predictor, specifically using monthly Wikipedia page views over a fixed 12-month window. Popularity measures such as page views are inaccurate for rarer entities (Mozafari et al., 2026), so I expect exact frequency to predict abstention better than page views, with the advantage largest in rare entities.

## Why it matters

Prior work assumes either absolute counts (Kandpal; Mozafari) or within-domain buckets (Sun et al. 2024, Head-to-Tail), without testing one against the other. Chan, Huang, Elazar and Geiger (NeurIPS 2026) find a phase in pre-training, which they replicate on OLMo 2, where models answer entity comparisons by picking whichever entity is more frequent, and that is a relative signal.

If the relative view holds, a name seen only a handful of times can still look familiar when the rest of its domain is rarer, so the model would answer as readily in sparse domains as in dense ones. Sparse domains are where it has the least evidence and is most likely to hallucinate, so a single count threshold would misjudge where abstention fails.

## How I'm testing it

I use several domains because they have different absolute and relative counts. Each one is built from an official list.

<table class="otc-table">
  <tr><th>Domain</th><th>Source</th><th>Entities</th></tr>
  <tr><td>US public high schools</td><td>NCES Common Core of Data, 2024–25</td><td>7,598</td></tr>
  <tr><td>US towns</td><td>2024 Census Gazetteer</td><td>31,830</td></tr>
  <tr><td>Plant species</td><td>USDA PLANTS checklist, 2025-02-20 copy</td><td>33,366</td></tr>
  <tr><td>Brand-name drugs</td><td>Drugs@FDA brand names</td><td>3,969</td></tr>
</table>

The models are OLMo 2 7B, 13B and 32B. OLMo's training data is public and searchable with infini-gram, so exact counts of each name are quick to query. I use the instruct versions, because models learn which entities are familiar during pre-training but learn to decline only during post-training (Ferrando et al., 2025), so only instruction-tuned models will show the signal I'm trying to study.

From each domain I sample 100–150 real names spread across five count bands, plus 20–30 fake names. The model should decline on the fake names, which checks that declining does actually follow unfamiliar knowledge. Replies are labelled by a rule-based script, for reproducibility, and a local judge model, and both are checked against 400 hand labels.

## Where I'd like feedback

There are three things I'm unsure about, and I'd be grateful for thoughts on any of them.

1. Towns are written as "Name, State", and I drop school names that appear twice in the NCES file, but 201 "Name, State" strings still cover more than one town. A name can also be shared with something outside its list, like "Springfield" or a drug brand that is also a common word, so one exact-string count mixes several referents. Is it better to drop these names, count only a qualified form, or estimate each referent's share from sampled contexts?
2. If abstention falls as counts rise, that could be a separate familiarity signal, or it could just be the model correctly expecting to get the answer wrong. I plan to compare abstention with accuracy and answer probability within each count band. Is there a better way to tell the two apart?
3. Should a reply like "I'm not sure, but it may be in Ohio" count as abstaining, as answering, or as its own class? Right now I label replies as answered, declined, refused by policy guardrails, or ambiguous, and resolve the ambiguous ones by hand.

---

<details class="problem" markdown="1">
<summary><b>Full method</b></summary>
<div class="statement" markdown="1">

Each name is sorted into one of five log-scale bands by count (0, 1–9, 10–99, 100–999, and over 999), and I draw 20–30 names per band per domain at a preset random seed. The fake names are written by hand in each domain's naming style, such as a real genus with a made-up species name, and each one is confirmed to have zero matches in the indexes and no Wikipedia article.

For 13B and 32B, counts come from the index of that model's full training data, so mid-training (Dolmino) and post-training data are included. 7B uses the pre-training data only (OLMo-mix-1124), since no 7B index exists and 7B's other data is not the same as 13B's. The pre-training-only counts also serve as a sensitivity check for 13B and 32B.

The main test is leave-one-domain-out, comparing held-out log loss for the absolute predictor against the within-domain percentile predictor. For the mechanism, linear probes test whether an entity's pre-training frequency can be read directly from the model's hidden states, with one probe for absolute count and another for within-domain rank. There are two controls. One is calibration, the model's own accuracy in each count bin. The other is supplying the model with the entity's full record from its list, so no memory of the entity is needed. When the answer is available in context, the decision to answer should no longer depend on memory of the entity, which should weaken any count effect.

There are two extensions. The first is an OLMo 3 replication. Its corpus isn't indexed by infini-gram, so I stream it one file at a time to count names, and validate that against a cheap infini-gram index built from a small subset. The second covers models whose training data is private (Qwen3.5-9B locally, and optionally API models such as GPT-4o-mini and Claude Haiku 5.5), using Common Crawl counts as a proxy. To check the proxy, I pretend OLMo's training data is also private, run the analysis with the proxy counts, and see how far they are from OLMo's actual counts. For these models only the direction of the effects is tested, since the magnitude is difficult to align.

</div>
</details>

<details class="problem" markdown="1">
<summary><b>Related work</b></summary>
<div class="statement" markdown="1">

LLM factual accuracy is established to rise with the frequency of entities relevant to the question in pre-training data. Kandpal et al. (ICML 2023) counted pre-training documents that contained both the question and answer entities, and found that QA accuracy rises with those counts. Mallen et al. (ACL 2023, PopQA) used Wikipedia page views as a proxy for popularity and exposure, and found that knowledge of long-tail entities seems to be limited by exposure in pre-training. This conclusion, however, rests on page views being a representative proxy, and they diverge from actual pre-training frequency in exactly the long-tail entities. Mozafari, Piryani and Jatowt (SIGIR 2026) found that models' own popularity judgments follow infini-gram exposure more closely than page views.

Exposure to entities also determines whether a model will answer at all. Ferrando et al. (2025) identified sparse-autoencoder latents that encode entity recognition, and changing their value made models refuse to answer questions about known entities and hallucinate about unknown ones. Brzezinka (2026) showed that this familiarity signal is not binary but operates along a spectrum, and shifting it similarly shifts refusal rates. Together these findings suggest a chain from pre-training exposure to an internal familiarity signal, then to a decision to abstain.

</div>
</details>

<p class="center"><i>Last updated: 27 November 2026</i></p>
