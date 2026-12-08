# Spectrum Store Customer Review Analytics

**Text Analytics Portfolio Project | Kansas City, Missouri**

> This is an independent educational analysis of publicly posted reviews. It is not affiliated with or endorsed by Spectrum. Findings describe the collected review sample, not every customer or every Spectrum location.

## Executive summary

This project applies a series of text analytics methods to Google customer reviews associated with **Spectrum Store, 550 Westport Road, Kansas City, MO 64111**. The goal is to turn unstructured customer feedback into practical insights about customer service, store operations, billing concerns, and positive employee experiences.

The collected dataset contains **100 reviews**, including **74 written reviews** and **26 ratings without written comments**. The mean star rating is **2.91 out of 5** across all 100 reviews. Of the 74 written reviews, VADER classified **34 as positive, 28 as negative, and 12 as neutral**. These text-based classifications do not always agree with the customer's star rating, so both measures were evaluated together.

Across the analysis, customer feedback pointed to concerns about **service delays and store hours**, **billing and cancellation practices**, and **internet-service reliability**. Positive comments highlighted individual employees' helpfulness. An evidence-grounded retrieval-augmented generation (RAG) experiment was helpful for locating examples, but citation checks caught at least one inaccurate interpretation; an experiment also demonstrated that RAG is not a reliable replacement for dataset-wide counting.

**Key operational priorities:** verify and consistently communicate store hours, improve the equipment-return/queue experience, route billing and cancellation complaints to the appropriate team, recognize well-reviewed staff, and routinely check text-analytics findings against original reviews and numerical measures.

## 1. Business description and problem

The selected business is a **Spectrum Store** in Kansas City. Customers use the store for activities such as obtaining or returning equipment and obtaining assistance with Spectrum services. Some online reviews concern the specific store, while others concern the broader Spectrum provider, including billing, internet outages, and telephone support. This distinction matters: store management may be able to directly address queue management and employee interactions but may need to escalate provider-wide billing or network issues.

**Business question:** What can managers learn from customer feedback, and which improvements should they prioritize?

## 2. Dataset and preparation

| Dataset property | Verified value |
|---|---:|
| Collected Google reviews | 100 |
| Reviews containing written text | 74 |
| Ratings without written text | 26 |
| Mean star rating (all reviews) | 2.91/5 |
| Mean star rating (written reviews only) | 2.64/5 |
| Average written-review length | 44.5 words |
| Longest written review | 293 words |
| Date range represented in the saved CSV | Sep 2023–Oct 2026 |

**Preparation:** The Colab analysis loaded the review CSV, standardized text columns, identified missing review text, and retained rating-only records for rating summaries while excluding them from text-based NLP. Review-level identifiers were used to trace findings to their sources. For GitHub, a sanitized notebook copy was produced without account access, private Drive paths or embedded secrets; it still requires a final human privacy review before public publishing.

![Distribution of Google star ratings](figures/rating_distribution.png)

**Interpretation:** The rating distribution is polarized: 45 one-star reviews and 40 five-star reviews. Management should not rely solely on the mean rating because it conceals sharply different experiences.

## 3. Methods, findings and business applications

### 3.1 Descriptive statistics and initial review exploration

**Method:** Review counts, star-rating frequencies, written-text availability, review-length summaries and basic visualizations in Python/pandas.

**Finding:** The sample's average rating is 2.91/5; 74% of reviews have written comments. Review text varies considerably in length, with some very short praise/criticism and some detailed descriptions of multi-step experiences.

**Business use:** Combine rating trends with the full review wording to distinguish isolated events, recurring operational issues and service-provider complaints.

### 3.2 Named entity recognition (NER)

**Method:** spaCy named entity recognition followed by manual cleaning and review of extracted people, organizations, products, dates, and service-related terms. This step required human validation because general-purpose NER sometimes mislabels names, brand terms or equipment.

**Finding:** Employee-name mentions provide concrete examples of positive service. Later source checking in the RAG exercise verified **Zach in REV-007, De Andre Hawkins in REV-060, and Ivar in REV-039**. These IDs refer to the written-review subset (`REV-001` through `REV-074`). The same review may contain both praise and criticism; employee references should not be treated as performance scores by themselves.

**Business use:** Identify instances of praised employee behaviors—such as friendliness, listening and efficiency—to inform coaching and recognition. Validate each named-person mention manually before any personnel decision.

**Final NER summary (from the completed notebook):** 133 retained entity mentions after iterative correction and normalization; the results should be understood as a partially audited dataset rather than a perfect entity classifier.

| Entity type | Mentions | Share of 133 |
|---|---:|---:|
| Organization | 42 | 31.6% |
| Date | 30 | 22.6% |
| Service/product | 17 | 12.8% |
| Time | 16 | 12.0% |
| Person | 14 | 10.5% |
| Other types | 14 | 10.5% |

![NER categories extracted in the final Colab step](figures/final_ner_categories.png)

This is an **actual chart exported from the executed notebook**, rather than a newly fabricated result. The project includes earlier intermediate NER versions; final figures should always be taken from the latest corrected stage.

### 3.3 Sentiment analysis (VADER)

**Method:** VADER compound and component sentiment scores calculated for the **74 written reviews** and compared with numeric Google star ratings.

| VADER category | Written reviews | Share of 74 |
|---|---:|---:|
| Positive | 34 | 45.9% |
| Negative | 28 | 37.8% |
| Neutral | 12 | 16.2% |

![VADER sentiment distribution](figures/sentiment_distribution.png)

**Finding:** There is a **positive correlation between star rating and VADER compound sentiment (Pearson r = 0.657)**. This is a useful association but not perfect agreement: positive wording can occur inside a low-star complaint, and some high-star comments contain concerns.

**Business use:** Triage negative or mixed comments for review while using star ratings as an independent check. Do not equate a sentiment prediction with a verified complaint.

### 3.4 Topic modeling

**Method:** Text cleaning, customized stop words, term-frequency/TF-IDF features and Latent Dirichlet Allocation (LDA), explored on all written reviews and on the more positive/negative subsets.

**Finding:** The earlier analysis explored **four topics across the 74 written reviews**, as well as separate models on 23 strongly negative and 23 strongly positive reviews. Topic interpretation required inspecting representative reviews because common words and overlapping concerns could blur themes.

**Business use:** Use recurring themes to organize customer feedback into actionable areas such as store service, equipment/returns, billing/cancellation and service quality. Review the final top-terms and representative documents before assigning any formal topic labels.

**Topic distribution and representative words from the executed notebook:**

| Review group | Topics selected | Reviews assigned by topic |
|---|---:|---|
| All 74 written reviews | 4 | 27, 11, 24, 12 |
| Most negative 30% (23 reviews) | 2 | 12, 11 |
| Most positive 30% (23 reviews) | 3 | 6, 11, 6 |

The notebook's all-review model includes terms such as *service, friendly, equipment, internet, modem, pay* and *help*. These are **statistical word clusters, not automatically verified complaint categories**; inspecting the representative reviews is necessary for interpretation.

![LDA topic assignment: all reviews](figures/lda_all_reviews.png)

<details><summary>View the negative and positive subset topic charts</summary>

![LDA: negative reviews](figures/lda_negative_reviews.png)

![LDA: positive reviews](figures/lda_positive_reviews.png)

</details>

### 3.5 Extractive and abstractive summarization

**Method:** Selected **20 longer reviews** (10 high-rated and 10 low-rated) and compared **TextRank** extractive summaries with **Pegasus** abstractive summaries.

| Measure from the summarization experiment | Average length |
|---|---:|
| Original selected reviews | 103.8 words |
| TextRank summaries | 50.8 words |
| Pegasus summaries | 36.1 words |

**Finding:** TextRank typically selected wording directly from a review, while Pegasus produced shorter rewritten summaries. Both could omit context. Summaries therefore require checking against the original feedback before using them for service decisions.

**Business use:** Reduce reading time for managers handling many lengthy reviews, while retaining a link to the unabridged text for verification.

**Additional notebook evidence:** A review selected for summarization praised employee De Andre Hawkins. In the extractive pass, TextRank retained the sentence beginning *“De Andre is Fast Efficient Friendly”*, directly preserving a source phrase. Pegasus rewrote review content in a shorter form. Because the two methods do not preserve the same degree of wording, the full **20-review side-by-side output is available in the notebook** rather than reproducing long customer reviews in this public README. Managers should consult the source text before acting on generated summaries.

### 3.6 Standalone language-model exploration

**Method:** An earlier experiment prompted a small Qwen instruction model to identify the main issue, experience and possible business action from selected reviews.

**Finding:** The model could identify some issues but sometimes characterized negative reviews inaccurately or introduced unsupported details. A six-review manual check found **4 accurate and 2 partially accurate main-issue identifications**, but only **2 accurate sentiment interpretations**. These are exploratory checks on six examples, not general model accuracy estimates.

**Business use:** Treat generated text as analyst assistance, not verified truth. Restrict recommendations to evidence actually present in a review.

### 3.7 Retrieval-augmented generation (RAG) — Unit 7

**Method:** Used `all-MiniLM-L6-v2` sentence embeddings and cosine similarity to retrieve review excerpts, then supplied the retrieved text to `Qwen/Qwen2.5-3B-Instruct`. The output included numeric review citations, which were checked against the original text. This replaced the earlier experimental TF-IDF retrieval method for the lecturer-aligned Unit 7 lab.

**With and without review evidence:** Without retrieved reviews, Qwen stated it could not access the specific store's reviews and suggested visiting review websites. With five retrieved reviews, it generated store-related findings about hours, billing, service and an employee, with source references.

**Citation audit:** Four of the five claims in the initial RAG answer were supported by their cited reviews. One claim was only partially supported: **review [9] (`REV-010`) described the store being closed during its posted hours, not a prolonged customer wait**. Other examples included **review [19] (`REV-020`) describing an unexpected $40 TV-service charge**, **review [54] (`REV-055`) describing a dispute about reimbursement after an outage**, and **review [59] (`REV-060`) praising De Andre Hawkins**. The `$40` complaint explicitly stated it was **not criticism of the specific store**; it concerned Spectrum's wider service.

**Business use:** Managers can use evidence-linked questions to rapidly locate examples, but they must distinguish store-controlled operations from provider-wide concerns and verify any cited conclusion.

**Additional instructor-aligned question tests (actual executed outcomes):**

| Business question | Retrieved source IDs | Generated result | Interpretation |
|---|---|---|---|
| Waiting times and treatment at the Westport store | [54], [9], [14], [3], [19] | “The reviews don't say.” | The retrieved set did not lead the model to an answer, despite other store-operation concerns in the full dataset; this is a retrieval/answer-coverage limitation |
| Billing, cancellations and outages | [14], [18], [19], [54], [3] | Cited multiple complaints | Useful directionally, but some examples are about Spectrum as a provider rather than this specific storefront |
| Which named employees were praised? | [22], [42], [1], [0], [61], [32], [71], [49] | “The reviews don't say.” | Retrieval missed the strongest employee-name reviews; not evidence that no employees were praised |

The separate **earlier TF-IDF RAG experiment** did retrieve praise of Zach, De Andre and Ivar, confirmed using review identifiers. The two systems should not be described as having identical test outcomes.

### 3.8 RAG counting limitation: five vs. thirty retrieved reviews

**Method:** Asked Qwen how many reviews complained about billing/prices/charges, using first five and then thirty semantically retrieved reviews. Compared these outputs with a regex-based Python search across all 74 written reviews.

| Method | Observed result | Important limitation |
|---|---|---|
| Qwen using 5 retrieved reviews | Identified four potentially relevant review IDs | Included a generic customer-service review and repeated one ID |
| Qwen using 30 retrieved reviews | Listed several examples, **did not give a clear count** | Included off-topic reviews among the retrieved set |
| Python billing-related keyword search across all 74 written reviews | **10 keyword matches** | Matching a term does not prove a billing complaint |
| Of those 10 keyword matches, 1–2-star reviews | **8** | Star rating does not determine the complaint category |
| Fully verified count of billing complaints | **Not established** | Requires manually reviewing actual matched comments |

**Finding:** More retrieved context did not guarantee a correct numerical result. In fact, the Python regex included a review saying **“billion dollar company,”** which was not necessarily a billing complaint. This shows that even dataset-wide keyword counts must be inspected.

**Business use:** Use RAG to *find and explain* individual experiences. Use validated full-dataset coding and statistics to answer *how many*, *what percentage* and *whether frequency is changing*.

## 4. Combining text analytics and numerical analysis

The clearest example is **VADER sentiment analysis joined with numeric star ratings**. The review text was classified into positive, negative and neutral categories, and those classifications were compared against the independently provided **1–5 star scores**.

![Cross-tabulation of star ratings and VADER text sentiment](figures/rating_vs_sentiment.png)

| Star rating | Negative text | Neutral text | Positive text | Total written reviews |
|---|---:|---:|---:|---:|
| 1 star | 25 | 4 | 11 | 40 |
| 2 stars | 1 | 1 | 0 | 2 |
| 3 stars | 1 | 1 | 0 | 2 |
| 4 stars | 0 | 1 | 4 | 5 |
| 5 stars | 1 | 5 | 19 | 25 |
| **Total** | **28** | **12** | **34** | **74** |

**Why combining the methods helps this business:** Stars summarize a customer's overall evaluation, while written feedback explains *why* a customer rated the service that way. The combination can flag mismatches for manual investigation. For instance, there are **11 one-star reviews with positive VADER classifications**; these are useful cases to inspect for mixed language, sarcasm, quoted praise or sentiment-model errors. Conversely, one five-star review was categorized as negative. The **r = 0.657** correlation indicates meaningful but incomplete alignment. A manager examining only one data type would miss this nuance.

## 5. Conclusions and operational action plan

| Priority | Action for the business | Evidence or rationale | Suggested tracking measure |
|---|---|---|---|
| 1 | Confirm actual store opening hours and keep posted/online hours consistent | Review [9] described a closed store during stated hours | Verified-hours incidents and related complaints |
| 2 | Review waiting times and the equipment return process | Store-service comments describe delays or poor treatment; not all negative reviews concern the store itself | Wait duration, equipment-return completion time, service complaints |
| 3 | Escalate billing, cancellation and refund problems to the appropriate Spectrum team | Review [19] described an unexpected $40 TV charge; review [54] disputed outage reimbursement | Billing dispute categories, resolution time, repeat contacts |
| 4 | Recognize and learn from positive staff experiences | Review [59] praised De Andre Hawkins; other validated comments named Zach and Ivar | Specific, checked staff commendations and coaching examples |
| 5 | Establish a monthly review-analytics process | Ratings and text sentiment do not always agree; RAG can misread a citation | Number of reviewed comments, verified themes, correction rate |
| 6 | Use RAG for evidence search, not automated counting or personnel decisions | The 5-vs-30 retrieval experiment did not yield a reliable complaint count | Citation verification rate and human review of high-stakes findings |

**Overall conclusion:** NLP techniques make customer-review data faster to explore and more useful for operational decisions, particularly when qualitative text is combined with numerical ratings. But each automated output—entities, themes, sentiment scores, summaries and RAG answers—needs verification. The strongest workflow is **review evidence → explain the issue → check it against ratings and the original text → assign an operational action → measure the outcome**.

## 6. Reproducibility and responsible publishing

### Notebook

The sanitized combined notebook is now included in this portfolio:

**[Open the full analysis notebook](notebooks/Spectrum_Store_Combined_Analysis_PUBLIC.ipynb)**

The notebook preserves the analytical methods, key aggregate results and chart outputs, but removes SerpAPI account access and specific Google Drive paths. It is a **portfolio record**: the original authorized source data and intermediate CSVs are not published, and a full restart-and-run requires those inputs to be supplied separately.

### Run requirements

- Python / Google Colab
- `pandas`, `numpy`, `matplotlib`, `scikit-learn`, `nltk`, `spacy`, `pytextrank`
- `sentence-transformers`, `transformers`, `torch`
- Pegasus and Qwen model downloads may require a GPU and network access

The complete notebook may require the original dataset or access to an authorized data source to regenerate all findings. The public repository does **not** need to publish customer-level raw text or API credentials.

### Privacy and credential checklist — review again before making the repository public

- [x] Removed SerpAPI key retrieval and business lookup ID from the portfolio notebook; no tokens are intentionally included. Independently inspect again before publishing.
- [x] Replaced the earlier Drive paths with the generic Colab directory `/content/spectrum_project/`.
- [ ] Remove personal identifiers, account IDs, local usernames and private links; review generated outputs as well as source cells.
- [ ] Review the notebook for unnecessary copied customer identifiers or personal contact details; use aggregate displays or redacted excerpts where possible.
- [ ] Delete obsolete cells that demonstrate earlier non-working code or accidentally reveal sensitive paths, but preserve the steps needed to reproduce the final analysis.
- [ ] Re-run the cleaned notebook where possible; re-check output cells and use a clean copy as the published artifact.
- [ ] Do not commit a `.env` file, secrets JSON, `.ipynb_checkpoints`, or service-account credentials.
- [ ] Check the Git commit history if any sensitive information was ever committed; removing it only from the latest version is insufficient.

**How to rerun notebook inputs in Colab:**

```python
from pathlib import Path
from google.colab import files
PROJECT_DIR = Path('/content/spectrum_project')
PROJECT_DIR.mkdir(parents=True, exist_ok=True)
for name, content in files.upload().items():
    (PROJECT_DIR / Path(name).name).write_bytes(content)
```

At minimum, the first section expects `spectrum_reviews_cleaned.csv`; later sections also reference `spectrum_reviews_with_sentiment.csv` and intermediate entity/summarization outputs generated by earlier cells. **Do not commit raw customer review files, any credentials, or unreviewed personal data** just to make a public notebook runnable.

## 7. Visuals from the executed notebook

The following graphics were exported **directly from saved Colab output cells**, alongside the three sentiment figures reconstructed from the verified sentiment CSV:

| Analysis stage | Portfolio chart |
|---|---|
| Rating distribution | [Notebook chart](figures/rating_distribution_notebook.png) |
| Review lengths | [Review-length chart](figures/review_length_distribution.png) |
| Frequently used review words | [Word-frequency chart](figures/top_review_words.png) |
| Initial complaint themes | [Complaint-category chart](figures/negative_complaint_categories.png) |
| Final NER category totals | [NER chart](figures/final_ner_categories.png) |
| Topic modeling: all reviews | [All-review LDA chart](figures/lda_all_reviews.png) |
| Topic modeling: negative subset | [Negative-subset chart](figures/lda_negative_reviews.png) |
| Topic modeling: positive subset | [Positive-subset chart](figures/lda_positive_reviews.png) |
| Sentiment classification | [Notebook chart](figures/sentiment_breakdown_notebook.png) |
| Star-rating versus text sentiment | [Notebook heatmap](figures/rating_sentiment_heatmap_notebook.png) |

**Evidence quality:** Results come from a sample of 100 posted reviews; not every review necessarily describes the specific storefront. Automated sentiment, categories, entities and RAG citations are exploratory analyses, not audited operational truth.

## Repository structure

```text
spectrum-store-review-analytics/
├── README.md
├── .gitignore
├── figures/
│   ├── rating_distribution.png
│   ├── sentiment_distribution.png
│   ├── rating_vs_sentiment.png
│   ├── final_ner_categories.png
│   ├── lda_all_reviews.png
│   ├── lda_negative_reviews.png
│   ├── lda_positive_reviews.png
│   └── ...additional executed Colab figures
└── notebooks/
    └── Spectrum_Store_Combined_Analysis_PUBLIC.ipynb
```

## Attribution

Student coursework / independent educational analysis. Publicly accessible reviews are used to discuss aggregate customer-experience patterns. **Not affiliated with Spectrum.**
