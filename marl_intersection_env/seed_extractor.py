import argparse
import csv
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

for candidate in [Path(__file__).resolve().parents[1] / "INTERACTION" / "INTERACTION", Path.cwd()]:
    if (candidate / "python" / "utils" / "dataset_reader.py").exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
        break

from python.utils import dataset_reader

from .risk_metrics import VehicleState, euclidean_distance, relative_heading_cosine


@dataclass(frozen=True)
class DangerSeed:
    scenario: str
    track_file: str
    start_time_ms: int
    ego_id: int
    agent_ids: List[int]
    distance: float
    relative_speed: float
    heading_cosine: float
    conflict_x: Optional[float] = None
    conflict_y: Optional[float] = None
    arrival_time_gap: Optional[float] = None
    same_frame_min_distance: Optional[float] = None
    intersection_conflict_score: Optional[float] = None


_FIELDNAMES = [
    "scenario",
    "track_file",
    "start_time_ms",
    "ego_id",
    "agent_ids",
    "distance",
    "relative_speed",
    "heading_cosine",
    "conflict_x",
    "conflict_y",
    "arrival_time_gap",
    "same_frame_min_distance",
    "intersection_conflict_score",
]


def _motion_to_state(track, timestamp_ms: int) -> VehicleState:
    motion = track.motion_states[timestamp_ms]
    return VehicleState(
        track_id=track.track_id,
        timestamp_ms=timestamp_ms,
        x=motion.x,
        y=motion.y,
        vx=motion.vx,
        vy=motion.vy,
        psi_rad=motion.psi_rad,
        length=track.length,
        width=track.width,
        agent_type=track.agent_type,
    )


def _parse_optional_float(value) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def _parse_agent_ids(value: str) -> List[int]:
    return [int(part) for part in str(value).replace(",", " ").split() if part]


def _resolve_seed_track_file(track_file: str, scenario: str = "") -> str:
    """Make seed CSVs portable across machines after the dataset is moved."""
    path = Path(track_file)
    if path.exists():
        return str(path)

    filename = path.name
    if not filename:
        return track_file

    roots = [
        Path.cwd() / "INTERACTION" / "INTERACTION" / "recorded_trackfiles",
        Path(__file__).resolve().parents[1] / "INTERACTION" / "INTERACTION" / "recorded_trackfiles",
        Path.cwd() / "recorded_trackfiles",
    ]
    scenarios = [scenario] if scenario else []
    parent_name = path.parent.name
    if parent_name and parent_name not in scenarios:
        scenarios.append(parent_name)

    for root in roots:
        for scenario_name in scenarios:
            candidate = root / scenario_name / filename
            if candidate.exists():
                return str(candidate)
        matches = list(root.glob(f"*/{filename}")) if root.exists() else []
        if len(matches) == 1:
            return str(matches[0])
    return track_file


def _nearest_available_time(track, target_time_ms: int) -> int:
    available = sorted(track.motion_states)
    return min(available, key=lambda time: abs(time - target_time_ms))


def _state_pair_features(track_file: str, ego_id: int, agent_id: int, timestamp_ms: int):
    tracks = dataset_reader.read_tracks(track_file)
    if ego_id not in tracks or agent_id not in tracks:
        return math.inf, 0.0, 1.0, timestamp_ms
    ego_time = _nearest_available_time(tracks[ego_id], timestamp_ms)
    agent_time = _nearest_available_time(tracks[agent_id], timestamp_ms)
    timestamp_ms = ego_time if abs(ego_time - timestamp_ms) <= abs(agent_time - timestamp_ms) else agent_time
    ego_time = _nearest_available_time(tracks[ego_id], timestamp_ms)
    agent_time = _nearest_available_time(tracks[agent_id], timestamp_ms)
    ego = _motion_to_state(tracks[ego_id], ego_time)
    agent = _motion_to_state(tracks[agent_id], agent_time)
    relative_speed = math.hypot(agent.vx - ego.vx, agent.vy - ego.vy)
    distance = euclidean_distance(ego, agent)
    heading_cosine = relative_heading_cosine(ego, agent)
    return distance, relative_speed, heading_cosine, timestamp_ms


def extract_danger_seeds(
    root_dir: str = "recorded_trackfiles",
    scenario_glob: str = "*Intersection*",
    max_seeds: Optional[int] = None,
    distance_threshold: float = 15.0,
    relative_speed_threshold: float = 2.0,
    heading_cosine_threshold: float = -0.85,
) -> List[DangerSeed]:
    root = Path(root_dir)
    seeds: List[DangerSeed] = []

    for scenario_dir in sorted(path for path in root.glob(scenario_glob) if path.is_dir()):
        for track_path in sorted(scenario_dir.glob("vehicle_tracks_*.csv")):
            tracks = dataset_reader.read_tracks(str(track_path))
            timestamps = sorted({time for track in tracks.values() for time in track.motion_states})
            emitted_pairs = set()

            for timestamp_ms in timestamps:
                online_tracks = [
                    track for track in tracks.values()
                    if timestamp_ms in track.motion_states
                ]
                for i, first_track in enumerate(online_tracks):
                    first = _motion_to_state(first_track, timestamp_ms)
                    for second_track in online_tracks[i + 1:]:
                        second = _motion_to_state(second_track, timestamp_ms)
                        relative_speed = math.hypot(second.vx - first.vx, second.vy - first.vy)
                        distance = euclidean_distance(first, second)
                        heading_cosine = relative_heading_cosine(first, second)
                        pair_key = (track_path.name, first.track_id, second.track_id)
                        if pair_key in emitted_pairs:
                            continue
                        if (
                            distance < distance_threshold
                            and relative_speed > relative_speed_threshold
                            and heading_cosine < heading_cosine_threshold
                        ):
                            seeds.append(DangerSeed(
                                scenario=scenario_dir.name,
                                track_file=str(track_path),
                                start_time_ms=timestamp_ms,
                                ego_id=first.track_id,
                                agent_ids=[second.track_id],
                                distance=distance,
                                relative_speed=relative_speed,
                                heading_cosine=heading_cosine,
                            ))
                            emitted_pairs.add(pair_key)
                            if max_seeds is not None and len(seeds) >= max_seeds:
                                return seeds
    return seeds


def build_seeds_from_intersection_metric(
    metric_csv: str,
    output_path: str,
    data_root: str,
    max_seeds: int = 100,
    min_score: float = 5.0,
    max_arrival_gap: Optional[float] = 8.0,
    max_distance: Optional[float] = 8.0,
    start_margin_s: float = 1.0,
) -> List[DangerSeed]:
    data_root_path = Path(data_root)
    seeds: List[DangerSeed] = []
    with open(metric_csv, newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    def sort_key(row):
        score = _parse_optional_float(row.get("intersection_conflict_score")) or -math.inf
        distance = _parse_optional_float(row.get("same_frame_min_distance")) or math.inf
        gap = _parse_optional_float(row.get("arrival_time_gap")) or math.inf
        return (-score, distance, gap)

    for row in sorted(rows, key=sort_key):
        score = _parse_optional_float(row.get("intersection_conflict_score"))
        arrival_gap = _parse_optional_float(row.get("arrival_time_gap"))
        same_frame_distance = _parse_optional_float(row.get("same_frame_min_distance"))
        if score is None or score < min_score:
            continue
        if str(row.get("path_crossing", "")).lower() != "true":
            continue
        if max_arrival_gap is not None and (arrival_gap is None or arrival_gap > max_arrival_gap):
            continue
        if max_distance is not None and (same_frame_distance is None or same_frame_distance > max_distance):
            continue

        scenario = row["scenario_name"]
        track_file = data_root_path / "recorded_trackfiles" / scenario / row["source_file"]
        if not track_file.exists():
            continue
        ego_id = int(float(row["track_id_b"]))
        agent_id = int(float(row["track_id_a"]))
        arrival_a = _parse_optional_float(row.get("arrival_time_a"))
        arrival_b = _parse_optional_float(row.get("arrival_time_b"))
        event_time_s = min(t for t in [arrival_a, arrival_b] if t is not None) if (arrival_a is not None or arrival_b is not None) else 0.0
        start_time_ms = max(0, int(round((event_time_s - start_margin_s) * 1000.0)))
        distance, relative_speed, heading_cosine, start_time_ms = _state_pair_features(str(track_file), ego_id, agent_id, start_time_ms)
        seeds.append(DangerSeed(
            scenario=scenario,
            track_file=str(track_file),
            start_time_ms=start_time_ms,
            ego_id=ego_id,
            agent_ids=[agent_id],
            distance=distance,
            relative_speed=relative_speed,
            heading_cosine=heading_cosine,
            conflict_x=_parse_optional_float(row.get("conflict_x")),
            conflict_y=_parse_optional_float(row.get("conflict_y")),
            arrival_time_gap=arrival_gap,
            same_frame_min_distance=same_frame_distance,
            intersection_conflict_score=score,
        ))
        if len(seeds) >= max_seeds:
            break

    write_seeds_csv(seeds, output_path)
    return seeds


def load_seeds_csv(path: str, max_seeds: Optional[int] = None) -> List[DangerSeed]:
    seeds: List[DangerSeed] = []
    with open(path, newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            scenario = row.get("scenario", "")
            seeds.append(DangerSeed(
                scenario=scenario,
                track_file=_resolve_seed_track_file(row["track_file"], scenario),
                start_time_ms=int(float(row["start_time_ms"])),
                ego_id=int(float(row["ego_id"])),
                agent_ids=_parse_agent_ids(row.get("agent_ids", "")),
                distance=float(row.get("distance") or math.inf),
                relative_speed=float(row.get("relative_speed") or 0.0),
                heading_cosine=float(row.get("heading_cosine") or 1.0),
                conflict_x=_parse_optional_float(row.get("conflict_x")),
                conflict_y=_parse_optional_float(row.get("conflict_y")),
                arrival_time_gap=_parse_optional_float(row.get("arrival_time_gap")),
                same_frame_min_distance=_parse_optional_float(row.get("same_frame_min_distance")),
                intersection_conflict_score=_parse_optional_float(row.get("intersection_conflict_score")),
            ))
            if max_seeds is not None and len(seeds) >= max_seeds:
                break
    return seeds


def write_seeds_csv(seeds: Iterable[DangerSeed], output_path: str) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True) if Path(output_path).parent != Path(".") else None
    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(_FIELDNAMES)
        for seed in seeds:
            writer.writerow([
                seed.scenario,
                seed.track_file,
                seed.start_time_ms,
                seed.ego_id,
                " ".join(str(agent_id) for agent_id in seed.agent_ids),
                f"{seed.distance:.3f}",
                f"{seed.relative_speed:.3f}",
                f"{seed.heading_cosine:.3f}",
                "" if seed.conflict_x is None else f"{seed.conflict_x:.6f}",
                "" if seed.conflict_y is None else f"{seed.conflict_y:.6f}",
                "" if seed.arrival_time_gap is None else f"{seed.arrival_time_gap:.6f}",
                "" if seed.same_frame_min_distance is None else f"{seed.same_frame_min_distance:.6f}",
                "" if seed.intersection_conflict_score is None else f"{seed.intersection_conflict_score:.6f}",
            ])


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract high-risk INTERACTION intersection seeds.")
    parser.add_argument("--root-dir", default="recorded_trackfiles")
    parser.add_argument("--scenario-glob", default="*Intersection*")
    parser.add_argument("--max-seeds", type=int, default=100)
    parser.add_argument("--output", default="danger_seeds.csv")
    parser.add_argument("--metric-csv", default=None, help="Build seeds from intersection_conflict_pairs.csv instead of raw proximity rules.")
    parser.add_argument("--data-root", default=".")
    parser.add_argument("--min-score", type=float, default=5.0)
    parser.add_argument("--max-arrival-gap", type=float, default=8.0)
    parser.add_argument("--max-distance", type=float, default=8.0)
    args = parser.parse_args()

    if args.metric_csv:
        seeds = build_seeds_from_intersection_metric(
            metric_csv=args.metric_csv,
            output_path=args.output,
            data_root=args.data_root,
            max_seeds=args.max_seeds,
            min_score=args.min_score,
            max_arrival_gap=args.max_arrival_gap,
            max_distance=args.max_distance,
        )
    else:
        seeds = extract_danger_seeds(
            root_dir=args.root_dir,
            scenario_glob=args.scenario_glob,
            max_seeds=args.max_seeds,
        )
        write_seeds_csv(seeds, args.output)
    print(f"wrote {len(seeds)} seeds to {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
