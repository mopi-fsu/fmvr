# Familiarity-Masked Visual Reranking for Weekly Fashion Recommendation

Md Mehrab Hossain Opi, CIS 5930, Florida State University.

This source package supports the ACM report. It includes LaTeX, bibliography, generated vector figures and tables, experiment code, and aggregate results. The code and archived results are available at [mopi-fsu/fmvr](https://github.com/mopi-fsu/fmvr).

## Build the paper with the archived results

Use Python 3.11 and the dependencies in `requirements.txt` to regenerate figures and result tables. Use TeX Live with `acmart` (ACM `sigconf`), Linux Libertine, NewTX, PGF/TikZ, and `latexmk`, or upload the contents of `report/` into an Overleaf project and select `final_report.tex` as the main document. The ACM class and bibliography style are included in `report/`. The TeX build uses the checked-in figures and tables directly.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python report/build_assets.py
(cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error final_report.tex)
```

`report/build_assets.py` regenerates the history distribution, RQ1 age-evidence figure, ranking ablation, age-weight sensitivity, six-arm ranking table, familiarity and discovery table, age factorial table, external baseline table, retrieval tables, RCC resource table, and final-week reranker comparison. The data table combines the input counts printed by `report/prepare_data.py`, the cached embedding row counts, and the buyer-week counts in the pooled results. Notation and algorithm tables are in the LaTeX source.

Figures 1 and 2 compile directly in TikZ from `report/figures/pipeline_tikz.tex` and `report/figures/mode_audit_tikz.tex`. Figure 2 uses the paired mode contrasts in `results/familiarity_routing/paired.csv`, the mean photo split shares in `diagnostic/splits_by_fold.csv`, and the pooled new-family photo margins in `diagnostic/tree_shap.csv`. The plotted ranking differences are additive changes in MAP@12 multiplied by 1,000. The plot shows the 95% customer-bootstrap intervals from the same comparison.

## Prepare the data and caches

1. Accept the [H&M competition rules](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/rules) to obtain the transactions, customers, articles, and images. Place the three CSVs under `data/raw/`, leave their published names intact, and run `python report/prepare_data.py`. The script writes 105,542 articles, 1,371,980 customers, and 28,813,419 event rows from 31,788,324 raw transaction rows.
2. Use the archived FashionCLIP arrays for exact replication. Under `data/embeddings/`, the image files are `fashionclip.npy` and `fashionclip_ids.txt`, and the description files are `fashionclip_text.npy` and `fashionclip_text_ids.txt`. Each array is float32 with 512 columns and line-aligned article IDs. The archived image cache covers 105,100 IDs and the text cache covers all 105,542. The text input combines product names and descriptions. The original extraction script and pinned checkpoint revision are unavailable in this workspace. A newly encoded cache should be treated as a reproduction with a newly specified encoder.
3. Build the weekly candidate caches. The controlled ranker reads cached expanded tables, removes image-only candidates and visual source columns, and recomputes source counts. The expanded tables also support the separate fixed-budget retrieval test.

```bash
export HMREC_NO_GPU=1
python scripts/build_backbone.py --avp --weeks \
  2020-06-24 2020-07-01 2020-07-08 2020-07-15 2020-07-22 2020-07-29 \
  2020-08-05 2020-08-12 2020-08-19 2020-08-26 2020-09-02 2020-09-09 2020-09-16
```

The bundle excludes competition records, catalog media, cached embeddings, candidate pairs, trained models, recommendation archives, and customer-level predictions. The aggregate tables and PDF figures are included.

## Reproduce the main experiments

Run the following commands from the project root. The inner fits can be distributed over Slurm by week and seed. The complete factorial jobs used 12 allocated CPU cores and the history specialist used 8. Select trees and the age weight on the validation week immediately preceding each test week.

```bash
for seed in 0 1 2; do
  python scripts/test_age_visual_prior.py \
    --weeks 2020-08-12 2020-08-26 2020-09-09 2020-09-16 \
    --train-weeks 4 --trees 100 200 400 --threads 12 --seed "$seed" \
    --output results/rq2_age_visual/rcc_full

  for week in 2020-07-29 2020-08-12 2020-08-19 2020-08-26 2020-09-02 2020-09-09 2020-09-16; do
    python scripts/test_history_gated_prior.py --week "$week" \
      --train-weeks 4 --trees 50 100 200 --threads 8 --seed "$seed" \
      --output results/rq2_age_visual/gated_rcc
  done
done

python scripts/summarize_three_seed_results.py \
  --factorial results/rq2_age_visual/rcc_full \
  --gated results/rq2_age_visual/gated_rcc \
  --output results/rq2_age_visual/three_seeds
```

Four factorial weeks produce 292,350 buyer-weeks per seed. Seven specialist weeks produce 33,581 buyer-weeks with 1–4 earlier events per seed. The fold JSONs record splits, validation choices, and test means. The summary script checks identical held-out buyer IDs across seeds, then writes the main means and standard deviations and paired intervals.

## Reproduce familiarity-masked reranking

Start with the complete four-week factorial fits above. The per-fold JSON and Parquet files from that run are both required. The final reranker shares each fold's candidate lists, features, training weeks, and seeds. In the primary method (M1), only the photo feature block is set to missing on exact repeats. The other arms add the frozen VisGate score, the ungated combination of both visual blocks, or the familiarity-routed hybrid (M2).

The VisGate stage requires PyTorch with CUDA for the recorded GPU runs. The RCC jobs used PyTorch 2.13.0 with CUDA 12.6. The sequence model validates on July 1, July 15, July 29, and August 5, 2020, respectively, before the first LightGBM training week of each fold. It then exports scores for that fold's four training weeks, one validation week, and one test week. The script validates up to 16,000 buyers with a 20-epoch cap and patience of five. Export uses all candidate pairs.

Set the paths below for RCC, where the launcher plans three GPU exports and three CPU fits per fold. The GPU export is reused when the stored settings and all six scoring files match the fold. The Slurm partition, account, GPU type, and resource requests at the bottom of the launcher reflect the RCC jobs. Adapt those scheduler settings to another cluster.

```bash
export PYTHONPATH="$PWD/src"
export HM_ROUTING_PYTHON="$PWD/.venv/bin/python"
export HM_ROUTING_REFERENCE="$PWD/results/rq2_age_visual/rcc_full"
export HM_ROUTING_ORIGINAL="$PWD/results/rq2_age_visual/visual_discovery"
export HM_ROUTING_OUTPUT="$PWD/results/familiarity_routing"
# Optionally set HM_ROUTING_FINAL_FEATURES to the matching final-week score cache.

for week in 2020-08-12 2020-08-26 2020-09-09 2020-09-16; do
  for seed in 0 1 2; do
    python scripts/diagnose_visual_discovery.py --week "$week" --seed "$seed" \
      --reference "$HM_ROUTING_REFERENCE" --output "$HM_ROUTING_ORIGINAL" --pair-ranks
  done
done
python scripts/summarize_visual_discovery.py "$HM_ROUTING_ORIGINAL"

bash scripts/launch_familiarity_routing_rcc.sh
# Submit to RCC after reviewing the fold plan.
bash scripts/launch_familiarity_routing_rcc.sh --submit

# Run after all 12 ranking tasks complete.
python scripts/summarize_familiarity_routing.py \
  "$HM_ROUTING_OUTPUT/folds" "$HM_ROUTING_ORIGINAL"
```

For a manual run use `scripts/run_visgate_baseline.py --validation DATE --export-weeks WEEK ... --seed SEED --output DIRECTORY`. Read the six ordered export weeks from each factorial fold JSON (`train_weeks`, `val_week`, and `test_week`). Pass that export directory to `scripts/test_familiarity_routing.py --frozen DIRECTORY`, along with `--week`, `--seed`, `--reference`, `--original`, and `--output`. The M1 arm does not use the VisGate score. The shared runner loads it for the other arms.

Recreate the scoring-only counterfactual, discovery outcomes, and LightGBM block TreeSHAP summaries after the routing fits. The diagnostic independently refits the three relevant arms and checks their buyer-level ranking metrics against the archived results before reporting attributions.

```bash
for week in 2020-08-12 2020-08-26 2020-09-09 2020-09-16; do
  for seed in 0 1 2; do
    python scripts/diagnose_familiarity_mask.py --week "$week" --seed "$seed" \
      --reference "$HM_ROUTING_REFERENCE" --routing "$HM_ROUTING_OUTPUT/folds" \
      --output "$HM_ROUTING_OUTPUT/diagnostic/folds"
  done
done
python scripts/summarize_familiarity_mask_diagnostic.py "$HM_ROUTING_OUTPUT/diagnostic/folds"
```

The archived routing tables are under `results/familiarity_routing/`. The file `jobs.tsv` lists the recorded GPU and CPU job IDs by week. `report/routing_resources.csv` gives elapsed seconds, CPU allocation, and peak RSS in KiB from the twelve completed LightGBM batch steps.

## Reproduce the final-week TabM comparison

The TabM comparison reuses the September 16, 2020 rolling fold and the same archived candidate protocol and negative-sampling seeds as LightGBM. The six TabM fits use the same three-layer architecture with width 128, 16 ensemble members, learning rate 0.002, and batches of 8,192 pairs. The model trains on binary cross-entropy averaged over ensemble members and ranks by their mean predicted probability. Select the checkpoint by validation MAP@12 over at most eight epochs, with patience of two. Masked fits encode the seven photo fields as missing for exact repeats at training, validation, and test.

The recorded runs used RCC RTX 4500 Ada GPUs, PyTorch 2.13.0 with CUDA 12.6, TabM 0.0.3, and `rtdl-num-embeddings` 0.0.12. Install the two TabM packages in the CUDA-enabled project environment. Prepare each seed's array cache on compute-node storage. The script checks test candidate and purchase totals against the paired LightGBM fold. The fold generation also requires the per-buyer LightGBM outputs from the familiarity routing commands above.

```bash
pip install tabm==0.0.3 rtdl-num-embeddings==0.0.12
export PYTHONPATH="$PWD/src"
cache_root=$(mktemp -d)
for seed in 0 1 2; do
  output=results/tabm_reranking_pilot
  if [ "$seed" -ne 0 ]; then
    output="$output/seed-$seed"
  fi
  HMREC_NO_GPU=1 python scripts/prepare_tabm_fold.py \
    --week 2020-09-16 --seed "$seed" --output "$cache_root/s$seed"
  python scripts/test_tabm_reranker.py --fold "$cache_root/s$seed" --output "$output" \
    --ensemble 16 --width 128 --batch 8192 --epochs 8 --patience 2
done
python scripts/summarize_tabm_seeds.py
```

The per-seed and aggregate CSVs in `results/tabm_reranking_pilot/` rebuild the paper's comparison table. The reported standard deviations describe variation across training seeds on the same test week. Any intervals in `paired_by_seed.csv` come from resampling buyers within each seed and week. `rcc_jobs.csv` records the three completed Slurm tasks.

## Reproduce visual discovery and retrieval diagnostics

Run these checks after the familiarity targets and positive-pair ranks are exported with `--pair-ranks`. The image concept encoder additionally needs PyTorch, Pillow, and Transformers. Use the FashionCLIP model snapshot `patrickjohncyh/fashion-clip` at revision `7e3ba62ce16b379a1ab479346b66f192e76f51b7` for prompt directions. For the optional archive sanity check, extracted competition images go under `data/rq1_images/`. This revision is documented for the concept probes. The original backbone cache's complete extraction provenance is unavailable. The discovery quota test additionally needs Numba.

```bash
export PYTHONPATH="$PWD/src"
original=results/rq2_age_visual/visual_discovery
probes=results/rq2_age_visual/concept_probes
retrieval=results/rq2_age_visual/discovery_retrieval
# Set FASHIONCLIP_MODEL_DIR to the image and text encoder snapshot directory.
python scripts/encode_discovery_probes.py --model "$FASHIONCLIP_MODEL_DIR" \
  --output "$probes/concept_axes.npz"
cp "$original/"*_pair_ranks.parquet "$probes/"
python scripts/analyze_discovery_probes.py "$probes"
python scripts/summarize_discovery_rank_metrics.py "$probes" "$original"
python scripts/summarize_discovery_robustness.py "$probes" "$original" results/rq2_age_visual/robustness

for week in 2020-09-09 2020-09-16; do
  for seed in 0 1 2; do
    python scripts/ablate_discovery_probe.py --week "$week" --seed "$seed" \
      --reference results/rq2_age_visual/rcc_full --original "$original" \
      --axes "$probes/concept_axes.npz" --axis "$(cat "$probes/selected_axis.txt")" \
      --output "$probes/ablation"
  done
done
python scripts/summarize_discovery_ablation.py "$probes/ablation"

for week in 2020-08-12 2020-08-26 2020-09-09 2020-09-16; do
  python scripts/test_discovery_retrieval.py --week "$week" --output "$retrieval"
done
python scripts/summarize_discovery_retrieval.py "$retrieval"
```

## Reproduce the two-week retrieval expansion study

Use the weekly proposal caches listed above, the two September factorial references, and the per-buyer familiarity-routing outputs from the main experiments. The archived aggregate CSVs in `results/weighted_retrieval/`, `results/unfamiliar_slots/`, `results/expanded_exploration/`, and `results/hybrid_exploration/` are sufficient to build the paper's Stage 1 table. The prepared features, selection masks, and purchased-item ranks are generated during the complete rerun. Keep the fold Parquet files inside the working environment.

Select reciprocal-rank weights by retrieval recall on the three earlier weeks. Use the selected compact pools as the reference for the fixed-familiar and protected-core comparisons. The compact and fixed-familiar ranking runs used 12 RCC CPU cores. Expanded and protected-core ranking used 16, with shared feature tables prepared on 8 cores. The expanded preparation used NumPy for similarities. The protected-core preparation used PyTorch with CUDA on RTX 4500 Ada GPUs for the shared feature block. The preparer can also compute the similarities with NumPy.

```bash
export PYTHONPATH="$PWD/src"
pool_work=$(mktemp -d)
weeks=(2020-08-05 2020-08-12 2020-08-19 2020-08-26 2020-09-02 2020-09-09 2020-09-16)
development=(2020-08-19 2020-08-26 2020-09-02)
reference=results/rq2_age_visual/rcc_full
tuned="$pool_work/tuned"
slots="$pool_work/slots"
expanded="$pool_work/expanded"
hybrid="$pool_work/hybrid"

python scripts/tune_retrieval_budget.py --weeks "${development[@]}" --output "$tuned"
python scripts/tune_retrieval_budget.py --weeks "${weeks[@]}" --policy "$tuned/policy.json" --output "$tuned"
python scripts/select_unfamiliar_slots.py build --weeks "${weeks[@]}" \
  --anchor "$tuned" --scratch "$pool_work/proposals"
python scripts/select_unfamiliar_slots.py tune --weeks "${development[@]}" \
  --scratch "$pool_work/proposals" --output "$slots"
python scripts/select_unfamiliar_slots.py apply --weeks "${weeks[@]}" \
  --scratch "$pool_work/proposals" --output "$slots"

mkdir -p "$expanded" "$hybrid"
cp results/expanded_exploration/pools/policy.json "$expanded/"
cp results/hybrid_exploration/pools/policy.json "$hybrid/"
for week in "${weeks[@]}"; do
  HMREC_NO_GPU=1 python scripts/prepare_expanded_exploration.py \
    --week "$week" --anchor "$tuned" --output "$expanded"
  python scripts/prepare_expanded_exploration.py \
    --week "$week" --anchor "$tuned" --hybrid-policy "$tuned/policy.json" --output "$hybrid"
done
python scripts/audit_expanded_exploration.py --weeks 2020-09-09 2020-09-16 --directory "$expanded"

for week in 2020-09-09 2020-09-16; do
  for seed in 0 1 2; do
    common=(--week "$week" --seed "$seed" --reference "$reference")
    python scripts/test_weighted_retrieval.py "${common[@]}" --threads 12 \
      --pools "$tuned" --output results/weighted_retrieval/folds
    python scripts/test_weighted_retrieval.py "${common[@]}" --threads 12 \
      --fixed-unfamiliar --pools "$slots" --output results/unfamiliar_slots/folds
    python scripts/test_weighted_retrieval.py "${common[@]}" --threads 16 \
      --expanded-exploration --pools "$expanded" --output results/expanded_exploration/folds
    python scripts/test_weighted_retrieval.py "${common[@]}" --threads 16 \
      --hybrid-exploration --pools "$hybrid" --output results/hybrid_exploration/folds
  done
done
cp "$tuned/"*.csv "$tuned/policy.json" results/weighted_retrieval/retrieval/
cp "$slots/"*.csv "$slots/policy.json" results/unfamiliar_slots/pools/
cp "$expanded/"*.csv "$expanded/policy.json" results/expanded_exploration/pools/
cp "$hybrid/"*.csv "$hybrid/policy.json" results/hybrid_exploration/pools/
python scripts/summarize_weighted_retrieval.py
python scripts/summarize_unfamiliar_slots.py
python scripts/summarize_unfamiliar_slots.py --expanded-exploration --output results/expanded_exploration
python scripts/summarize_unfamiliar_slots.py --hybrid-exploration --output results/hybrid_exploration
```

`purchase_funnel.csv` counts retrieved purchases added or displaced by each policy and tracks changes at the top twelve. `paired.csv` gives customer-bootstrap ranking intervals. The per-fold metadata records held-out scoring time for the expanded and protected-core runs. The matched 400-tree timing comparison can be reconstructed from `results/expanded_exploration/scoring_times.csv`.

## Reproduce the other evidence

| Evidence | Command or archive |
|---|---|
| Within-period age prediction and centroid variance | `python scripts/rq1_age_visual.py` |
| Temporal age test and image shuffle | `python scripts/rq1_temporal_placebo.py` |
| Retrieval at equal candidate budgets | `python scripts/compare_candidate_budgets.py --weeks 2020-09-02 2020-09-09 2020-09-16` |
| Year-apart visual changes | `python scripts/season_visual_analysis.py` |
| Seasonal ranker check | `results/season/season_weeks.csv` contains the archived comparison. The companion scorer is `scripts/season_week_compare.py`. |
| Final-week external reference systems | `results/backbone/bl_*.json` contains the archived aggregate scores. Model wrappers and the shared evaluation code are under `scripts/baselines/`. Their upstream frameworks and versions are below. |
| RCC runtime and memory | `report/rcc_resources.csv` contains records for completed batch steps of jobs 13385343, 13386164, 13386072, 13386165. Columns record elapsed seconds, allocated cores, and peak RSS in KiB. |

The core protocol uses the full retrieved list at evaluation time. A negative sample is used for training only. The report describes the one-week external comparisons as system references because their model sizes, fit windows, tuning, and availability rules differ.

| Baseline framework | Checkout used |
|---|---|
| [RecBole](https://github.com/RUCAIBox/RecBole) | `7b02be5ec80a88310f2d04a27a82adfcbb5dc211` |
| [MMRec](https://github.com/enoche/MMRec) | `c68ee7c9b0de1ca7c5150258322edb4994be29d9` |
| [Generative Recommenders](https://github.com/meta-recsys/generative-recommenders) | `acc36be02236750cd98d99246f7d7ef1412edd0e` |
| [MISSRec](https://github.com/gimpong/MM23-MISSRec) | `c3167c5d054c17c85be88d11a8c6e29d2a7bb037` |

Require the separate upstream environments for baseline training. Match the recorded configuration and run each wrapper against the appropriate checkout under `external/`. The archived aggregate scores are sufficient to recompile the external comparison table.
