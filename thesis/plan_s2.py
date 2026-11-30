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

Decision 2026-11-30 (user, before any seed-2 run): study 2 is about preprocessing only,
so prept2v (Time2Vec) is dropped from the plan and BEST is fixed to prep (no selection
step). The one prept2v run already made (LI seed 1, session 2) is kept on record and
reported as exploratory only; the temporal module is reported from study 1.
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

# Pairs complete in seed order: orig/prep s2, s3 (screen), then s4-s7 (confirm).
ACTIVE_PHASES = ["pilot", "screen", "confirm"]


def pilot_name(cfg, batch):
    return f"{cfg}-b{batch}"


def overrides():
    """Command-line overrides per configuration name (the run's name_tag)."""
    out = {pilot_name("orig", b): PREPROC["orig"] + ["train.batch_size", str(b)] for b in PILOT_BATCHES}
    if BATCH is not None:
        # The notebook passes only these per-name overrides, so the LI epoch cap lives
        # here. These names are LI-only until the extra phase; HI runs (max 20 epochs)
        # will need their own names before that phase is activated.
        for cfg, ov in PREPROC.items():
            out[cfg] = ov + ["train.batch_size", str(BATCH), "optim.max_epoch", str(LI_MAX_EPOCH)]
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
    raise ValueError(phase)


def build_plan():
    assert "extra" not in ACTIVE_PHASES, "give the HI runs their own names / epoch cap first (see overrides)"
    plan = []
    for phase in ACTIVE_PHASES:
        plan += [k for k in phase_runs(phase) if k not in plan]
    return plan


# Conservative duration of one run (hours) with two runs in parallel on Kaggle T4 x2,
# at the maximum number of epochs. LI: ~1,065 s per epoch (orig) to ~1,165 s (prep),
# 25 epochs + loading ~= 8.3 h (two LI runs per session, one per GPU; fits a 9 h
# session with SESSION_BUDGET_H = 9). HI not timed yet (revisit before the extra phase).
EST_H = {"Small-HI": 3.5, "Small-LI": 8.3}


def estimate_hours(key):
    return EST_H[key[0]]


N_RUNS = len(build_plan())
assert len(set(build_plan())) == N_RUNS
