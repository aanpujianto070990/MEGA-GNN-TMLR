r"""Run plan of thesis study 2 (MEGA-PNA + preprocessing), read by Eksperimen_Studi2_Kaggle.ipynb.

Kept in the repository so the plan can change without re-importing the notebook
on Kaggle (each session clones the latest commit). Decisions are recorded here
and committed BEFORE the runs they affect.

Study 2 (supervisor agreed with the preprocessing direction, 2026-11-28; LI-Small
first, HI-Small only if time allows; proposal seminar December 2026):

  orig     MEGA-PNA, Multi-GNN preprocessing (cfg.dataset.preproc orig)
  prep     MEGA-PNA, preprocessing v2 (MegaGNN/datasets/aml_dataset.py:edge_features_v2)
  prept2v  prep + Time2Vec (dropped 2026-11-30; one exploratory run, LI seed 1)

Phases (only the phases in ACTIVE_PHASES are queued):

  pilot    LI seed 1, orig, with batch 8192 (MEGA paper) and 2048, in parallel (one
           session). The thesis protocol trains for at most 40 full passes; with batch
           8192 that is ~5,400 optimizer steps (the paper uses ~25,600), with 2048
           ~21,600 at about the same cost per epoch. RULE (fixed before the pilot):
           choose the batch size with the higher validation AP; set BATCH.
  screen   LI seeds 1-3: orig and prep with BATCH (seed-1 orig comes from the pilot).
  confirm  LI seeds 4-7: orig and prep (7 paired seeds; the smallest possible
           two-sided Wilcoxon p is 0.016). Confirmatory test: test F1 on the active
           period of LI-Small, prep vs orig. Also reported on the whole test set.
  extra    optional, if time: HI-Small seeds 1-7 of orig and prep.
  extend   LI seeds 8-10: orig and prep (added 2026-12-15, see the decision below).

Decision 2026-11-30 (user, before any seed-2 run): study 2 is about preprocessing only,
so prept2v (Time2Vec) is dropped from the plan and BEST is fixed to prep (no selection
step). The one prept2v run already made (LI seed 1, session 2) is kept on record and
reported as exploratory only; the temporal module is reported from study 1.

Decision 2026-12-10 (user, before any HI run; supervisor not yet asked whether HI goes
into the thesis): run the extra phase now. Fixed before the first HI run:
  - Protocol: the same as the LI runs of study 2, so the dataset is the only change:
    batch 2048, at most 25 epochs, early-stopping patience 8 on validation F1, test
    evaluated once with the best checkpoint. The HI yaml (configs/thesis, made for
    study 1) has max_epoch 20 and patience 5; overrides() sets 25 and 8 for every
    study-2 run (for LI this changes nothing: its yaml already has patience 8).
  - Pairs run in seed order (orig s1, prep s1, orig s2, ...), seeds 1-7, no more.
  - Analysis: the same tests as LI, computed on HI on its own (no pooling with LI):
    F1 on the active test period (two-sided exact Wilcoxon, alpha 0.05, no correction)
    and the H2 family (AP, Recall@0.1%, Recall@0.5% on the active period, Holm within
    HI). Reported as a REPLICATION on a second dataset, secondary to the LI result;
    H1 of the thesis stays the LI test and is not changed by the HI result.
  - Known limit, to report: HI is not a fully independent replication. The audit that
    motivated preprocessing v2 used statistics of the whole HI-Small file (e.g. the
    illicit rate per payment format), test period included, and the HI test set was
    already used in study 1 with other backbones (Multi-GIN+EU, MEGA-GIN).

Note 2026-12-12: HI session 3 re-ran seed 2 (it started before seed 2 was recorded). The
first completed run of a seed counts; reruns are excluded from the tests and reported only
as run-to-run nondeterminism (same seed and same sampled test edges, different training
results: active F1 orig 64.19 vs 62.90, prep 63.80 vs 68.14). See done_runs_s2.txt.
Before the HI analysis: pack_results_s2.ps1 and the bundle also need meta_Small-HI.csv.gz.

Decision 2026-12-15 (user, before any seed-8 run; the supervisor has not yet been asked):
extend LI-Small from 7 to 10 paired seeds (phase extend: seeds 8, 9, 10, orig and prep).
  - Why: the confirmatory H1 test on seeds 1-7 gave p = 0.078 (6 of 7 seeds positive, mean
    +4.40 points of active F1, r = 0.79). With 7 pairs a single loss already keeps the exact
    two-sided p above 0.05, so the test has very little power.
  - Fixed before the first seed-8 run:
      * The final number of LI seeds is 10. All three pairs are run and reported, whatever
        their results. No further seeds are added after the seed 8-10 results are known, and
        the extension is not stopped early when p drops below 0.05.
      * Same protocol as seeds 2-7: batch 2048, at most 25 epochs, patience 8 on validation
        F1, test evaluated once with the best checkpoint. Pairs run in seed order, one pair
        per Kaggle session. The first completed run of a seed counts (rule of 2026-12-12).
  - Analysis:
      * The pre-specified tests on seeds 1-7 are unchanged and stay the primary result:
        `analysis.py --study 2` (default --max-seed 7) reproduces them, and H1 there
        (p = 0.078, not supported) remains the confirmatory test.
      * The same tests on seeds 1-10 (`analysis.py --study 2 --max-seed 10`) are reported as
        an EXTENSION, decided after the 7-seed result was known: same metrics, two-sided
        exact Wilcoxon, alpha 0.05, H2 Holm-corrected within its family. They are reported
        next to the 7-seed result, not instead of it, and the extension is disclosed as
        decided after seeing the data.
  - HI-Small stays at 7 seeds (secondary replication; not extended).
"""

BACKBONE = "MEGA-PNA"

PREPROC = {
    "orig": ["dataset.preproc", "orig"],
    "prep": ["dataset.preproc", "v2"],
    "prept2v": ["dataset.preproc", "v2", "temporal.encoding", "time2vec"],
}
PILOT_BATCHES = [8192, 2048]

# Decisions (None until the phase that sets them has been analysed and committed).
#
# 2026-11-29, pilot (Kaggle session 1, hasil Hasil_kaggle_new/results_s2): validation AP
# (logger pr-auc) 28.06 with batch 2048 vs 26.73 with batch 8192 -> BATCH = 2048.
# Batch 2048 also produced positive validation F1 two epochs earlier (epoch 2 vs 4).
# Cost: batch 2048 took ~1,065 s per epoch with two runs in parallel (8.0 h, early stop
# at epoch 27, best 18); at 40 epochs a run would need ~12 h, more than one Kaggle
# session. LI_MAX_EPOCH = 30 for every study-2 LI run after the pilot keeps a run under
# ~9.5 h; the pilot run (stopped at 27) is unaffected, so it stays seed 1 of orig.
#
# 2026-11-30, before any seed-2 run: the remaining Kaggle quota allows ~9 h sessions, so
# LI_MAX_EPOCH = 25 (worst case 25 x ~1,165 s ~= 8.1 h + loading). The seed-1 pair is
# unchanged by this cap: orig (pilot) had its best epoch at 18 and prep stopped after 25
# epochs with its best at 16, so both runs are exactly what a 25-epoch cap would give.
BATCH = 2048        # 8192 or 2048, from the pilot
BEST = "prep"       # fixed 2026-11-30 (prept2v dropped, see the docstring)
LI_MAX_EPOCH = 25
PATIENCE = 8        # = the LI yaml; set explicitly so HI (yaml patience 5) gets the same (2026-12-10)

# Pairs complete in seed order: orig/prep s2, s3 (screen), then s4-s7 (confirm).
# 2026-12-10: LI is complete (all its runs are in done_runs_s2.txt); extra = HI seeds 1-7.
# 2026-12-14: HI complete. 2026-12-15: extend = LI seeds 8-10 (decision in the docstring).
ACTIVE_PHASES = ["pilot", "screen", "confirm", "extra", "extend"]


def pilot_name(cfg, batch):
    return f"{cfg}-b{batch}"


def overrides():
    """Command-line overrides per configuration name (the run's name_tag)."""
    out = {pilot_name("orig", b): PREPROC["orig"] + ["train.batch_size", str(b)] for b in PILOT_BATCHES}
    if BATCH is not None:
        # The notebook passes only these per-name overrides, so the epoch cap and the
        # patience live here. The same names serve LI and HI (the run directory carries
        # the dataset), so HI runs get exactly the LI protocol (decision 2026-12-10).
        for cfg, ov in PREPROC.items():
            out[cfg] = ov + ["train.batch_size", str(BATCH), "optim.max_epoch", str(LI_MAX_EPOCH),
                             "train.early_stop_patience", str(PATIENCE)]
    return out


def aliases():
    """Runs of a later phase that are the same as a finished pilot run."""
    if BATCH is None:
        return {}
    return {("Small-LI", BACKBONE, "orig", 1): ("Small-LI", BACKBONE, pilot_name("orig", BATCH), 1)}


def phase_runs(phase):
    ds = "Small-LI"
    if phase == "pilot":
        return [(ds, BACKBONE, pilot_name("orig", b), 1) for b in PILOT_BATCHES]
    if BATCH is None:
        return []
    if phase == "screen":
        return [(ds, BACKBONE, cfg, s) for s in (1, 2, 3) for cfg in ("orig", BEST)]
    if phase == "confirm":
        return [(ds, BACKBONE, cfg, s) for s in (4, 5, 6, 7) for cfg in ("orig", BEST)]
    if phase == "extra":
        return [("Small-HI", BACKBONE, cfg, s) for s in range(1, 8) for cfg in ("orig", BEST)]
    if phase == "extend":
        return [(ds, BACKBONE, cfg, s) for s in (8, 9, 10) for cfg in ("orig", BEST)]
    raise ValueError(phase)


def build_plan():
    plan = []
    for phase in ACTIVE_PHASES:
        plan += [k for k in phase_runs(phase) if k not in plan]
    return plan


# Conservative duration of one run (hours) with two runs in parallel on Kaggle T4 x2,
# at the maximum number of epochs. LI: ~1,065 s per epoch (orig) to ~1,165 s (prep),
# 25 epochs + loading ~= 8.3 h (two LI runs per session, one per GPU; fits a 9 h
# session with SESSION_BUDGET_H = 9).
# HI (2026-12-10, estimated before timing): ~0.73x the transactions of LI -> ~6.2 h.
# Measured in HI session 1 (seed 1, two runs in parallel): orig 661 s train + 91 s val per
# epoch, 24 epochs (early stop), 5.04 h; prep 700 s + 110 s, 25 epochs (cap), 5.65 h;
# plus ~5 min loading. 6.2 h stays: still one pair per session either way.
EST_H = {"Small-HI": 6.2, "Small-LI": 8.3}


def estimate_hours(key):
    return EST_H[key[0]]


N_RUNS = len(build_plan())
assert len(set(build_plan())) == N_RUNS
