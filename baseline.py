# baseline.py
# Big Data Bowl 2026 — Simple, explainable baseline
# - Constant-velocity (CV) extrapolation from last two pre-pass frames
# - Targeted Receiver drifts toward ball landing location
# - Two nearest defenders drift toward the Targeted Receiver's predicted path
# - 10 FPS assumed; dt = 0.1s
#
# Outputs: submission_baseline.csv (id,x,y) matching sample_submission format
#
# Usage:
#   python baseline.py --test-input test_input.csv --test-targets test.csv --out submission_baseline.csv
# Optional (local sanity check on train, if present):
#   python baseline.py --eval-train --train-dir train

import argparse
import glob
import math
import os
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd

FPS = 10.0
DT = 1.0 / FPS
FIELD_X_MIN, FIELD_X_MAX = 0.0, 120.0
FIELD_Y_MIN, FIELD_Y_MAX = 0.0, 53.3

# Drift hyperparameters (tuned for "reasonable" motion, not leaderboard)
RECEIVER_DRIFT_STRENGTH = 0.25   # pull toward ball landing
DEFENDER_DRIFT_STRENGTH = 0.15   # pull toward receiver path
NUM_DEFENDERS_TO_PULL = 2
CLIP_BOUNDS = True


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-input", default="test_input.csv", type=str)
    ap.add_argument("--test-targets", default="test.csv", type=str)
    ap.add_argument("--sample-submission", default="sample_submission.csv", type=str)
    ap.add_argument("--out", default="submission_baseline.csv", type=str)

    # Optional local eval using train inputs/outputs if available
    ap.add_argument("--eval-train", action="store_true")
    ap.add_argument("--train-dir", default="train", type=str)
    return ap.parse_args()


def deg2rad(d: float) -> float:
    return d * math.pi / 180.0


def infer_velocity_from_two_frames(df_sorted: pd.DataFrame) -> Tuple[float, float]:
    """
    Compute velocity (vx, vy) using the last two pre-pass frames.
    If only one frame exists, fall back to speed 's' and direction 'dir' (deg).
    Assumption for 'dir': 0 deg = +x (right), 90 deg = +y (up). This is standard for NGS.
    """
    if len(df_sorted) >= 2:
        p1 = df_sorted.iloc[-2]
        p2 = df_sorted.iloc[-1]
        dt_frames = (p2["frame_id"] - p1["frame_id"])
        if dt_frames <= 0:
            return 0.0, 0.0
        dt = dt_frames / FPS
        vx = (p2["x"] - p1["x"]) / dt
        vy = (p2["y"] - p1["y"]) / dt
        return vx, vy
    else:
        p = df_sorted.iloc[-1]
        s = float(p.get("s", 0.0) if not pd.isna(p.get("s", np.nan)) else 0.0)
        ddeg = float(p.get("dir", 0.0) if not pd.isna(p.get("dir", np.nan)) else 0.0)
        r = deg2rad(ddeg)
        # NFL NGS convention: dir in degrees, 0 to the right (+x), 90 upward (+y)
        return s * math.cos(r), s * math.sin(r)


def clip_to_field(x: float, y: float) -> Tuple[float, float]:
    if not CLIP_BOUNDS:
        return x, y
    return (
        max(FIELD_X_MIN, min(FIELD_X_MAX, x)),
        max(FIELD_Y_MIN, min(FIELD_Y_MAX, y)),
    )


def pick_nearest_defenders_to_receiver(init_df_play: pd.DataFrame, receiver_row: pd.Series) -> List[int]:
    """
    Return nfl_id(s) of the N nearest defenders to the receiver at the last pre-pass frame.
    """
    # defenders at last frame per player
    last_frames = init_df_play.sort_values(["nfl_id", "frame_id"]).groupby("nfl_id").tail(1)
    defenders = last_frames[last_frames["player_side"] == "Defense"]
    if defenders.empty:
        return []
    rx, ry = receiver_row["x"], receiver_row["y"]
    defenders = defenders.assign(
        dist=lambda d: np.sqrt((d["x"] - rx) ** 2 + (d["y"] - ry) ** 2)
    ).sort_values("dist")
    return defenders["nfl_id"].head(NUM_DEFENDERS_TO_PULL).tolist()


def simulate_play(
    play_df: pd.DataFrame,
    F: int,
    ball_land: Tuple[float, float],
) -> pd.DataFrame:
    """
    Simulate F frames for all players in this play using CV + small drifts.

    play_df: ONLY pre-pass frames for this (game_id, play_id), any number of frames per player
    F: number of output frames to predict for each player (num_frames_output)
    ball_land: (ball_land_x, ball_land_y)

    Returns rows with (game_id, play_id, nfl_id, frame_id, x, y)
    """
    # Use the last pre-pass frame as t0 per player
    last_by_player = (
        play_df.sort_values(["nfl_id", "frame_id"]).groupby("nfl_id").tail(1).copy()
    )

    # Identify targeted receiver
    recv_mask = last_by_player["player_role"].astype(str).str.lower().eq("targeted receiver")
    if recv_mask.any():
        recv_row = last_by_player[recv_mask].iloc[0]
        targeted_id = int(recv_row["nfl_id"])
    else:
        # Fallback: no explicit targeted receiver; pick offensive player closest to ball
        off = last_by_player[last_by_player["player_side"] == "Offense"].copy()
        if off.empty:
            targeted_id = int(last_by_player.iloc[0]["nfl_id"])
        else:
            off["dist_ball"] = (off["x"] - ball_land[0]) ** 2 + (off["y"] - ball_land[1]) ** 2
            targeted_id = int(off.sort_values("dist_ball").iloc[0]["nfl_id"])

    # Get receiver row again (ensures it's present)
    recv_row = last_by_player[last_by_player["nfl_id"] == targeted_id].iloc[0]

    # Choose defenders to pull
    defender_ids = pick_nearest_defenders_to_receiver(play_df, recv_row)

    # Pre-compute CV velocities per player from last two frames
    vels: Dict[int, Tuple[float, float]] = {}
    starts: Dict[int, Tuple[float, float]] = {}
    meta_rows: Dict[int, pd.Series] = {}

    for pid, g in play_df.sort_values(["nfl_id", "frame_id"]).groupby("nfl_id"):
        vx, vy = infer_velocity_from_two_frames(g)
        vels[int(pid)] = (vx, vy)
        last = g.iloc[-1]
        starts[int(pid)] = (float(last["x"]), float(last["y"]))
        meta_rows[int(pid)] = last  # has sides/roles for later

    # Prepare predictions container
    rows = []

    # Simulate frames 1..F (competition defines output frames starting at 1)
    # For each dt step, apply:
    #   pos_cv = p0 + v0 * t
    #   if receiver: + lambda_r * (ball - pos_cv) * (t/T)
    #   if defender in nearest: + lambda_d * (receiver_pos_t - pos_cv) * (t/T)
    # We do this closed-form per frame without sub-steps for simplicity.
    for f in range(1, F + 1):
        tau = f / float(F)  # 0..1
        tsec = f * DT

        # First compute receiver predicted position (so defenders can reference it)
        rec_vx, rec_vy = vels.get(targeted_id, (0.0, 0.0))
        rec_x0, rec_y0 = starts[targeted_id]
        rec_cv_x = rec_x0 + rec_vx * tsec
        rec_cv_y = rec_y0 + rec_vy * tsec

        drift_rx = RECEIVER_DRIFT_STRENGTH * tau * (ball_land[0] - rec_cv_x)
        drift_ry = RECEIVER_DRIFT_STRENGTH * tau * (ball_land[1] - rec_cv_y)
        rec_x = rec_cv_x + drift_rx
        rec_y = rec_cv_y + drift_ry
        if CLIP_BOUNDS:
            rec_x, rec_y = clip_to_field(rec_x, rec_y)

        # Store receiver row
        rows.append(
            {
                "game_id": int(recv_row["game_id"]),
                "play_id": int(recv_row["play_id"]),
                "nfl_id": targeted_id,
                "frame_id": f,
                "x": rec_x,
                "y": rec_y,
            }
        )

        # Now other players
        for pid, (x0, y0) in starts.items():
            if pid == targeted_id:
                continue
            vx, vy = vels.get(pid, (0.0, 0.0))
            cv_x = x0 + vx * tsec
            cv_y = y0 + vy * tsec

            # Defender pursuit drift
            if pid in defender_ids:
                drift_dx = DEFENDER_DRIFT_STRENGTH * tau * (rec_x - cv_x)
                drift_dy = DEFENDER_DRIFT_STRENGTH * tau * (rec_y - cv_y)
                px = cv_x + drift_dx
                py = cv_y + drift_dy
            else:
                px, py = cv_x, cv_y

            if CLIP_BOUNDS:
                px, py = clip_to_field(px, py)

            any_row = meta_rows[pid]
            rows.append(
                {
                    "game_id": int(any_row["game_id"]),
                    "play_id": int(any_row["play_id"]),
                    "nfl_id": int(pid),
                    "frame_id": f,
                    "x": px,
                    "y": py,
                }
            )

    pred_df = pd.DataFrame(rows)
    return pred_df


def build_predictions_for_inputs(input_df: pd.DataFrame) -> pd.DataFrame:
    """
    For a given input_df (test_input.csv or train/input_*.csv), predict all frames for all players.

    Returns a dataframe with columns:
    (game_id, play_id, nfl_id, frame_id, x, y)
    """
    # We assume num_frames_output is the same for a (game_id, play_id, nfl_id),
    # and the maximum across rows for that player equals the required output length.
    # We'll use the max per (game, play, nfl) to be safe.
    # Ball land is per play (constant across rows), so take last.
    preds = []

    # Group by play
    for (gid, pid), g_play in input_df.groupby(["game_id", "play_id"], sort=False):
        # One play's pre-pass frames
        g_play = g_play.sort_values(["nfl_id", "frame_id"])
        # num_frames_output per player; take max for the play
        F = int(g_play["num_frames_output"].max())
        # Ball landing:
        blx = float(g_play["ball_land_x"].iloc[-1])
        bly = float(g_play["ball_land_y"].iloc[-1])

        pred_play = simulate_play(g_play, F, (blx, bly))
        preds.append(pred_play)

    if not preds:
        return pd.DataFrame(columns=["game_id", "play_id", "nfl_id", "frame_id", "x", "y"])
    return pd.concat(preds, ignore_index=True)


def make_submission(pred_df: pd.DataFrame, targets_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge predictions with targets and format as (id, x, y),
    where id = {game_id}_{play_id}_{nfl_id}_{frame_id}
    """
    # Ensure integer types for merge keys
    for col in ["game_id", "play_id", "nfl_id", "frame_id"]:
        pred_df[col] = pred_df[col].astype(int)
        targets_df[col] = targets_df[col].astype(int)

    merged = targets_df.merge(
        pred_df, on=["game_id", "play_id", "nfl_id", "frame_id"], how="left"
    )

    # If any missing (shouldn't, but guard), fill with last known start positions from input? default to NaN
    missing = merged["x"].isna().sum()
    if missing > 0:
        # Fallback to zeros if truly missing; better than crashing
        merged["x"] = merged["x"].fillna(0.0)
        merged["y"] = merged["y"].fillna(0.0)

    merged["id"] = (
        merged["game_id"].astype(str)
        + "_"
        + merged["play_id"].astype(str)
        + "_"
        + merged["nfl_id"].astype(str)
        + "_"
        + merged["frame_id"].astype(str)
    )
    return merged[["id", "x", "y"]]


def local_eval_on_train(train_dir: str) -> None:
    """
    Optional: if train outputs exist, compute a quick Average Displacement Error (ADE)
    to sanity-check the baseline on historical plays.

    Expects:
      train/input_2023_w*.csv and train/output_2023_w*.csv
    """
    input_paths = sorted(glob.glob(os.path.join(train_dir, "input_2023_w*.csv")))
    output_paths = sorted(glob.glob(os.path.join(train_dir, "output_2023_w*.csv")))
    if not input_paths or not output_paths:
        print("[eval] No train files found, skipping.")
        return

    print(f"[eval] Found {len(input_paths)} input and {len(output_paths)} output files.")
    ade_list = []

    for in_p in input_paths:
        week_tag = os.path.basename(in_p).replace("input_", "")
        out_p = os.path.join(train_dir, week_tag.replace("input", "output"))
        if not os.path.exists(out_p):
            print(f"[eval] Missing output for {week_tag}, skipping.")
            continue

        df_in = pd.read_csv(in_p)
        df_out = pd.read_csv(out_p)

        pred = build_predictions_for_inputs(df_in)
        # Merge on keys
        for col in ["game_id", "play_id", "nfl_id", "frame_id"]:
            pred[col] = pred[col].astype(int)
            df_out[col] = df_out[col].astype(int)

        m = df_out.merge(pred, on=["game_id", "play_id", "nfl_id", "frame_id"], suffixes=("_true", "_pred"))
        if m.empty:
            print(f"[eval] Empty merge for {week_tag}, skipping.")
            continue

        # ADE (L2 distance per frame averaged)
        dist = np.sqrt((m["x_true"] - m["x_pred"]) ** 2 + (m["y_true"] - m["y_pred"]) ** 2)
        ade = dist.mean()
        ade_list.append(ade)
        print(f"[eval] {week_tag}: ADE = {ade:.3f} yards")

    if ade_list:
        print(f"[eval] Mean ADE across evaluated files: {np.mean(ade_list):.3f} yards")
    else:
        print("[eval] No ADE computed.")


def main():
    args = parse_args()

    # Load test inputs and targets
    print("[info] Loading test inputs/targets...")
    test_input = pd.read_csv(args.test_input)
    test_targets = pd.read_csv(args.test_targets)

    # Build predictions for all input plays
    print("[info] Building predictions...")
    preds = build_predictions_for_inputs(test_input)

    # Format submission
    print("[info] Formatting submission...")
    submission = make_submission(preds, test_targets)

    # If sample_submission exists, align column order (id,x,y)
    if os.path.exists(args.sample_submission):
        sample_cols = list(pd.read_csv(args.sample_submission, nrows=1).columns)
        if set(["id", "x", "y"]).issubset(set(sample_cols)):
            submission = submission[["id", "x", "y"]]

    # Write out
    submission.to_csv(args.out, index=False)
    print(f"[done] Wrote {args.out} with {len(submission):,} rows.")

    # Optional quick sanity check on train (if requested and files present)
    if args.eval_train:
        print("[info] Running local eval on train...")
        local_eval_on_train(args.train_dir)


if __name__ == "__main__":
    main()
