# Knee injuries in MRI (RSNA)

Work on the RSNA knee abnormality detection competition on Kaggle: inference code that survives the hidden rerun, ensemble experiments and the full record of what was submitted.

## Result

Public score **0.957** in two submitted versions, [V46](https://www.kaggle.com/code/prvsiyan/the-bee-s-knees-final-rsna-push?scriptVersionId=358794056) and [V47](https://www.kaggle.com/code/prvsiyan/the-bee-s-knees-final-rsna-push?scriptVersionId=358804172), verified 16 October 2026. Both are changes on top of a public blend by other authors. The two changes tie at three decimals, so neither is shown to help. No private score had been returned. [Details](experiments/2026-10-16-v46-v47-official-results/README.md).

## What is here

| Folder | Contents |
|---|---|
| [tools/public0957-reproduction/](tools/public0957-reproduction/2026-10-15/README.md) | How to reproduce the public 0.957 blend, with pinned inputs |
| [src/](src), [tests/](tests) | Prediction blending and its tests |
| [experiments/](experiments), [examples/](examples) | Experiment reports and small runnable examples |
| [official-results-2026-10-08/](official-results-2026-10-08/README.md) | A hidden-rerun failure, its cause and the fault-tolerant fix |
| [datasets/](datasets) | Dataset cards and build records |
| [journal/](journal) | Strategy notes and engineering lessons |

Working log: the other dated folders, and [docs/LOG.md](docs/LOG.md).

## How to run

```bash
python -m unittest discover -s tests -v
```

Full inference runs on Kaggle with the competition data and the model datasets listed in the reproduction guide.

## Credits

The starting blend is [Heliosli's public notebook](https://www.kaggle.com/code/heliosli/this-is-new-version-0-9576-in-one-click?scriptVersionId=358332966), with weights published by [nartaa](https://www.kaggle.com/datasets/nartaa/rsna-knee-publication-swa-weights-20261007/versions/1). An earlier 0.949 line builds on [nartaa's notebook](https://www.kaggle.com/code/nartaa/rsna-knee-0949-anatomical-mirror?scriptVersionId=356175397). Competition data is not included.

## Licence

Our own code is under the [MIT licence](LICENSE). Folders with their own licence or notice file keep those terms, and so do data, models and code by others.
