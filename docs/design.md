# Design notes

## Choices

**Lung cancer subtypes, not tumour against normal.** Tumour and normal tissue differ so much that
almost any model scores near 1.0. Subtype is harder, matters for treatment, and has a public
second cohort to test on.

**Two cohorts from recount3.** Both studies were processed by the same software. A drop in score
would therefore point to the patients or the laboratory, not to a different gene counter.

**One sample per patient.** Some TCGA patients were sequenced more than once. If two samples of one
person landed in training and validation, the model could recognise the person.

**Everything inside a scikit-learn pipeline.** Gene selection and scaling are refitted in every
fold. Doing them once on all the data is the most common way to get scores that are too good.

**Gene selection ignores labels.** The pipeline keeps the 2,000 most variable expressed genes.

**Nested cross-validation.** An inner loop tunes, an outer loop scores. Tuning and scoring on the
same folds would report the luckiest setting.

**The one-standard-error rule.** The simplest model within one standard error of the best is chosen,
using TCGA only. Gradient boosting scored 0.992 and L1 logistic regression 0.991, so the linear
model won. Several other models later did slightly better on Uppsala. Switching to one of them
after seeing that would turn the test cohort into a second training cohort.

**log2(CPM + 1).** Each sample is normalised by itself, so one new sample can be scored without the
training data. Methods such as quantile normalisation need the whole batch.

**Welch's t-test with Benjamini-Hochberg correction.** It is simple and does not assume equal
variances. DESeq2 or limma have more power for small groups and would be the next step.

**A long table for scores.** One row per model, metric and evaluation means that a new metric
needs no schema change.

**PyTorch is optional.** The network did not beat logistic regression, so the API image does not
carry it.

**Streamlit, not React.** The dashboard is a thin layer over the same `analyse` function that the
API and the command line call.

## Cost of the main steps

For n samples and g genes: log-CPM and the t-tests take O(n·g) time. Quantile normalisation sorts
each sample, O(n·g log g). The QC correlation matrix takes O(n²·g). Training dominates in practice:
each tuned model is fitted (settings × 3 inner folds + 1) × 5 outer folds times.

## Limits

- Six Uppsala tumours are misclassified by the chosen model. Two of them, labelled LUSC, are called
  LUAD by every model, and one labelled LUAD is called LUSC by every model. They could be
  mislabelled or biologically mixed; expression data alone cannot tell.
- 24 Uppsala tumours classed as large cell or not otherwise specified were left out. The model
  has no "neither" answer and would force such a sample into one of the two classes.
- Probabilities have not been calibrated.
- Differential expression does not adjust for age, sex, batch or time. In the mouse example,
  clustering finds the six week-24 samples and not the diet, so time is a strong confounder there.
- Mouse samples come in groups of three replicates, which can fall into different folds. That
  makes the model scores for that example optimistic.
- The API has no login or rate limit, so Docker publishes it on the local machine only.
- Tables are created on start-up. A deployed service would use migrations such as Alembic.
