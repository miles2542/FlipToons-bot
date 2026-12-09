#!/usr/bin/env python3
"""Validate FlipToons Season 1 and Season 2 card catalogs against schema invariants and BGA fixtures."""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

ALLOWED_TAGS = frozenset(
    {"cannotBeFlipped", "cannotBeDismissed", "cannotBeReturned", "fish"}
)
ALLOWED_PHASES = frozenset(
    {
        "on_flip",
        "check_fame",
        "after_check_fame",
        "on_hire",
        "on_dismiss",
        "after_market",
        "market_cost",
    }
)
ALLOWED_STATUSES = frozenset({"verified", "partial"})
HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
REQUIRED_TOP_KEYS = (
    "schemaVersion",
    "season",
    "name",
    "expectedStarterSpecies",
    "expectedStarterDeckSize",
    "expectedToonSpecies",
    "expectedToonDeckSize",
    "priceSlots",
    "verifiedCompleteCount",
    "partialCount",
    "cards",
)
REQUIRED_CARD_KEYS = (
    "typeArg",
    "type",
    "name",
    "season",
    "isStarter",
    "rank",
    "cardCount",
    "baseFame",
    "cardColor",
    "tags",
    "triggers",
    "raw",
    "verification",
)


def validate_catalog(data: dict[str, Any], expected_season: int, label: str) -> list[str]:
    errors: list[str] = []

    if not isinstance(data, dict):
        return [f"{label}: top-level JSON must be an object"]

    for key in REQUIRED_TOP_KEYS:
        if key not in data:
            errors.append(f"{label}: missing top-level key '{key}'")
    if errors:
        return errors

    if data["schemaVersion"] != 1:
        errors.append(f"{label}: schemaVersion must be 1, got {data['schemaVersion']!r}")
    if data["season"] != expected_season:
        errors.append(f"{label}: season must be {expected_season}, got {data['season']!r}")
    if data["expectedStarterSpecies"] != 5:
        errors.append(f"{label}: expectedStarterSpecies must be 5")
    if data["expectedStarterDeckSize"] != 6:
        errors.append(f"{label}: expectedStarterDeckSize must be 6")
    if data["expectedToonSpecies"] != 25:
        errors.append(f"{label}: expectedToonSpecies must be 25")
    if data["expectedToonDeckSize"] != 53:
        errors.append(f"{label}: expectedToonDeckSize must be 53")
    if data["priceSlots"] != [3, 4, 7, 10, 15]:
        errors.append(f"{label}: priceSlots must be [3, 4, 7, 10, 15], got {data['priceSlots']!r}")

    cards = data["cards"]
    if not isinstance(cards, list) or len(cards) != 30:
        errors.append(f"{label}: cards must be a list of length 30, got {len(cards) if isinstance(cards, list) else type(cards).__name__}")
        return errors

    seen_type_args: set[int] = set()
    seen_types: set[str] = set()
    seen_names: set[str] = set()
    starter_type_args: set[int] = set()
    toon_ranks: set[int] = set()
    starter_count_sum = 0
    toon_count_sum = 0
    toon_count_nulls = 0
    verified_count = 0
    partial_count = 0

    id_offset = 5 if expected_season == 1 else 105
    expected_starters = set(range(1, 6)) if expected_season == 1 else set(range(101, 106))

    for idx, card in enumerate(cards):
        ctx = f"{label}.cards[{idx}]"
        if not isinstance(card, dict):
            errors.append(f"{ctx}: card entry must be an object")
            continue

        missing_keys = [k for k in REQUIRED_CARD_KEYS if k not in card]
        if missing_keys:
            errors.append(f"{ctx}: missing required keys {missing_keys}")
            continue

        ta = card["typeArg"]
        ctype = card["type"]
        cname = card["name"]
        ctx = f"{label}[typeArg={ta} {ctype}]"

        if not isinstance(ta, int) or isinstance(ta, bool):
            errors.append(f"{ctx}: typeArg must be int")
        elif ta in seen_type_args:
            errors.append(f"{ctx}: duplicate typeArg {ta}")
        else:
            seen_type_args.add(ta)

        if not isinstance(ctype, str) or not ctype.strip():
            errors.append(f"{ctx}: type must be non-empty string")
        elif ctype in seen_types:
            errors.append(f"{ctx}: duplicate type '{ctype}'")
        else:
            seen_types.add(ctype)

        if not isinstance(cname, str) or not cname.strip() or cname != cname.upper():
            errors.append(f"{ctx}: name must be non-empty uppercase string, got {cname!r}")
        elif cname in seen_names:
            errors.append(f"{ctx}: duplicate name '{cname}'")
        else:
            seen_names.add(cname)

        if card["season"] != expected_season:
            errors.append(f"{ctx}: card.season={card['season']!r} != {expected_season}")

        is_starter = card["isStarter"]
        rank = card["rank"]
        if not isinstance(is_starter, bool):
            errors.append(f"{ctx}: isStarter must be bool")
        if not isinstance(rank, int) or isinstance(rank, bool):
            errors.append(f"{ctx}: rank must be int")
        elif is_starter:
            if rank != 0:
                errors.append(f"{ctx}: starter rank must be 0, got {rank}")
            starter_type_args.add(ta)
        else:
            if not (1 <= rank <= 25):
                errors.append(f"{ctx}: toon rank must be in 1..25, got {rank}")
            elif ta != rank + id_offset:
                errors.append(f"{ctx}: toon typeArg {ta} != rank({rank}) + {id_offset}")
            toon_ranks.add(rank)

        cc = card["cardCount"]
        if cc is not None:
            if not isinstance(cc, int) or isinstance(cc, bool) or cc < 1:
                errors.append(f"{ctx}: cardCount must be positive int or null, got {cc!r}")
            elif is_starter:
                starter_count_sum += cc
            else:
                toon_count_sum += cc
        else:
            if is_starter:
                errors.append(f"{ctx}: starter cardCount cannot be null")
            else:
                toon_count_nulls += 1

        bf = card["baseFame"]
        if bf is not None and (not isinstance(bf, int) or isinstance(bf, bool) or bf < 0):
            errors.append(f"{ctx}: baseFame must be non-negative int or null, got {bf!r}")

        color = card["cardColor"]
        if color is not None and (not isinstance(color, str) or not HEX_COLOR_RE.match(color)):
            errors.append(f"{ctx}: cardColor must be #RRGGBB or null, got {color!r}")

        tags = card["tags"]
        if not isinstance(tags, list):
            errors.append(f"{ctx}: tags must be a list")
        else:
            if len(tags) != len(set(tags)):
                errors.append(f"{ctx}: duplicate tags {tags}")
            bad_tags = [t for t in tags if t not in ALLOWED_TAGS]
            if bad_tags:
                errors.append(f"{ctx}: unknown tags {bad_tags}")

        triggers = card["triggers"]
        null_param_paths: list[str] = []
        if not isinstance(triggers, list):
            errors.append(f"{ctx}: triggers must be a list")
        else:
            for ti, tr in enumerate(triggers):
                if not isinstance(tr, dict):
                    errors.append(f"{ctx}.triggers[{ti}]: trigger must be an object")
                    continue
                for tk in ("phase", "kind", "params"):
                    if tk not in tr:
                        errors.append(f"{ctx}.triggers[{ti}]: missing '{tk}'")
                if tr.get("phase") not in ALLOWED_PHASES:
                    errors.append(f"{ctx}.triggers[{ti}]: invalid phase {tr.get('phase')!r}")
                if not isinstance(tr.get("kind"), str) or not tr["kind"].strip():
                    errors.append(f"{ctx}.triggers[{ti}]: kind must be non-empty string")
                params = tr.get("params")
                if not isinstance(params, dict):
                    errors.append(f"{ctx}.triggers[{ti}]: params must be an object")
                else:
                    for pk, pv in params.items():
                        if pv is None:
                            null_param_paths.append(f"triggers[{ti}].params.{pk}")

        raw = card["raw"]
        if not isinstance(raw, dict):
            errors.append(f"{ctx}: raw must be an object")
        else:
            for rk in ("specialAbilityText", "abilityText", "fullDescription"):
                if rk not in raw:
                    errors.append(f"{ctx}: raw missing '{rk}'")
                elif raw[rk] is not None and not isinstance(raw[rk], str):
                    errors.append(f"{ctx}: raw.{rk} must be string or null")

        ver = card["verification"]
        if not isinstance(ver, dict):
            errors.append(f"{ctx}: verification must be an object")
            continue
        status = ver.get("status")
        sources = ver.get("sources")
        missing_fields = ver.get("missingFields")

        if status not in ALLOWED_STATUSES:
            errors.append(f"{ctx}: invalid verification.status {status!r}")
        if not isinstance(sources, list) or not sources or not all(isinstance(s, str) and s.strip() for s in sources):
            errors.append(f"{ctx}: verification.sources must be a non-empty list of strings")
        if not isinstance(missing_fields, list) or not all(isinstance(m, str) for m in missing_fields):
            errors.append(f"{ctx}: verification.missingFields must be a list of strings")
            continue
        if len(missing_fields) != len(set(missing_fields)):
            errors.append(f"{ctx}: duplicate entries in verification.missingFields")

        actual_null_gameplay: set[str] = set(null_param_paths)
        if cc is None:
            actual_null_gameplay.add("cardCount")
        if bf is None:
            actual_null_gameplay.add("baseFame")

        declared_gameplay = {m for m in missing_fields if m not in ("tags", "cardColor")}

        if status == "verified":
            verified_count += 1
            if missing_fields:
                errors.append(f"{ctx}: verified card must have empty missingFields, got {missing_fields}")
            if actual_null_gameplay:
                errors.append(f"{ctx}: verified card has null gameplay fields {sorted(actual_null_gameplay)}")
        elif status == "partial":
            partial_count += 1
            if not missing_fields:
                errors.append(f"{ctx}: partial card must declare non-empty missingFields")
            if actual_null_gameplay != declared_gameplay:
                errors.append(
                    f"{ctx}: null gameplay fields {sorted(actual_null_gameplay)} != declared {sorted(declared_gameplay)}"
                )
            if "cardColor" in missing_fields and color is not None:
                errors.append(f"{ctx}: missingFields includes 'cardColor' but cardColor is non-null")

    if starter_type_args != expected_starters:
        errors.append(f"{label}: starter typeArgs {sorted(starter_type_args)} != {sorted(expected_starters)}")
    if starter_count_sum != 6:
        errors.append(f"{label}: starter cardCount sum is {starter_count_sum}, expected 6")
    if toon_ranks != set(range(1, 26)):
        errors.append(f"{label}: toon ranks missing {sorted(set(range(1, 26)) - toon_ranks)}")

    if toon_count_nulls == 0:
        if toon_count_sum != 53:
            errors.append(f"{label}: toon cardCount sum is {toon_count_sum}, expected 53")
    else:
        if toon_count_sum + toon_count_nulls > 53:
            errors.append(
                f"{label}: partial toon cardCount sum ({toon_count_sum}) + nulls ({toon_count_nulls}) exceeds 53"
            )

    if data["verifiedCompleteCount"] != verified_count:
        errors.append(
            f"{label}: verifiedCompleteCount={data['verifiedCompleteCount']} != actual {verified_count}"
        )
    if data["partialCount"] != partial_count:
        errors.append(f"{label}: partialCount={data['partialCount']} != actual {partial_count}")

    if expected_season == 2:
        by_ta = {c["typeArg"]: c for c in cards if isinstance(c, dict) and "typeArg" in c}
        fish_tas = sorted(ta for ta, c in by_ta.items() if "fish" in c.get("tags", []))
        if fish_tas != [109, 112, 120, 123]:
            errors.append(f"{label}: expected S2 fish typeArgs [109, 112, 120, 123], got {fish_tas}")
        if 127 in by_ta and "fish" in by_ta[127].get("tags", []):
            errors.append(f"{label}: Shark (127) must NOT have 'fish' tag")

    return errors


def _extract_observed_cards(obj: Any, out: dict[int, dict[str, Any]]) -> None:
    if isinstance(obj, dict):
        ta = obj.get("typeArg")
        if (
            isinstance(ta, int)
            and not isinstance(ta, bool)
            and isinstance(obj.get("name"), str)
            and isinstance(obj.get("rank"), int)
            and isinstance(obj.get("type"), str)
        ):
            rec = out.setdefault(
                ta,
                {
                    "typeArg": ta,
                    "type": obj["type"],
                    "name": obj["name"],
                    "rank": obj["rank"],
                    "cardCount": None,
                    "cardColor": None,
                    "fish": None,
                },
            )
            if isinstance(obj.get("cardCount"), int):
                rec["cardCount"] = obj["cardCount"]
            if isinstance(obj.get("cardColor"), str) and HEX_COLOR_RE.match(obj["cardColor"]):
                rec["cardColor"] = obj["cardColor"]
            if isinstance(obj.get("fish"), bool):
                rec["fish"] = obj["fish"]
        for v in obj.values():
            _extract_observed_cards(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _extract_observed_cards(item, out)


def cross_check_fixtures(
    s1: dict[str, Any], s2: dict[str, Any], fixtures_root: Path
) -> tuple[list[str], dict[str, int]]:
    errors: list[str] = []
    probe_files = sorted(glob.glob(str(fixtures_root / "probes" / "*.json")))
    game_files = sorted(glob.glob(str(fixtures_root / "games" / "*.json")))
    all_files = probe_files + game_files
    if not all_files:
        return [f"No fixture JSON files found under {fixtures_root}"], {}

    observed: dict[int, dict[str, Any]] = {}
    for fp in all_files:
        with open(fp, "r", encoding="utf-8") as fh:
            _extract_observed_cards(json.load(fh), observed)

    if len(observed) < 35:
        errors.append(
            f"Fixture cross-check extracted only {len(observed)} distinct typeArgs (expected >= 35)"
        )

    catalog_by_ta: dict[int, dict[str, Any]] = {}
    for c in s1["cards"]:
        catalog_by_ta[c["typeArg"]] = c
    for c in s2["cards"]:
        if c["typeArg"] in catalog_by_ta:
            errors.append(f"Overlapping typeArg {c['typeArg']} between S1 and S2")
        catalog_by_ta[c["typeArg"]] = c

    s1_obs = 0
    s2_obs = 0
    for ta, obs in sorted(observed.items()):
        if ta < 100:
            s1_obs += 1
        else:
            s2_obs += 1
        if ta not in catalog_by_ta:
            errors.append(f"Observed fixture card typeArg={ta} ({obs['type']}) missing from catalogs")
            continue
        cat = catalog_by_ta[ta]
        if cat["verification"]["status"] != "verified":
            errors.append(
                f"Observed fixture card typeArg={ta} ({obs['type']}) must have status='verified', got {cat['verification']['status']!r}"
            )
        for field in ("type", "name", "rank"):
            if cat[field] != obs[field]:
                errors.append(
                    f"Fixture mismatch for typeArg={ta} {field}: catalog={cat[field]!r} vs fixture={obs[field]!r}"
                )
        if obs["cardCount"] is not None and cat["cardCount"] != obs["cardCount"]:
            errors.append(
                f"Fixture mismatch for typeArg={ta} cardCount: catalog={cat['cardCount']!r} vs fixture={obs['cardCount']!r}"
            )
        if obs["cardColor"] is not None and cat["cardColor"] != obs["cardColor"]:
            errors.append(
                f"Fixture mismatch for typeArg={ta} cardColor: catalog={cat['cardColor']!r} vs fixture={obs['cardColor']!r}"
            )
        if obs["fish"] is not None:
            cat_fish = "fish" in cat["tags"]
            if cat_fish != obs["fish"]:
                errors.append(
                    f"Fixture mismatch for typeArg={ta} fish: catalog={cat_fish} vs fixture={obs['fish']}"
                )

    stats = {
        "fixtureFiles": len(all_files),
        "observedTotal": len(observed),
        "observedS1": s1_obs,
        "observedS2": s2_obs,
    }
    return errors, stats


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Validate FlipToons S1 and S2 card catalogs.")
    parser.add_argument(
        "--s1",
        type=Path,
        default=repo_root / "fixtures" / "catalog" / "cards_s1.json",
        help="Path to Season 1 catalog JSON",
    )
    parser.add_argument(
        "--s2",
        type=Path,
        default=repo_root / "fixtures" / "catalog" / "cards_s2.json",
        help="Path to Season 2 catalog JSON",
    )
    parser.add_argument(
        "--fixtures-root",
        type=Path,
        default=repo_root / "fixtures",
        help="Root directory containing probes/ and games/ fixtures",
    )
    parser.add_argument(
        "--skip-fixtures",
        action="store_true",
        help="Skip cross-checking catalogs against BGA fixture captures",
    )
    args = parser.parse_args()

    errors: list[str] = []
    try:
        s1 = json.loads(args.s1.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"ERROR: failed to load S1 catalog {args.s1}: {exc}", file=sys.stderr)
        return 1
    try:
        s2 = json.loads(args.s2.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"ERROR: failed to load S2 catalog {args.s2}: {exc}", file=sys.stderr)
        return 1

    errors.extend(validate_catalog(s1, expected_season=1, label="cards_s1"))
    errors.extend(validate_catalog(s2, expected_season=2, label="cards_s2"))

    stats: dict[str, int] = {}
    if not args.skip_fixtures and not errors:
        fx_errors, stats = cross_check_fixtures(s1, s2, args.fixtures_root)
        errors.extend(fx_errors)

    if errors:
        print(f"VALIDATION FAILED ({len(errors)} error(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    s1_toon_sum = sum(c["cardCount"] for c in s1["cards"] if not c["isStarter"] and c["cardCount"] is not None)
    s2_toon_sum = sum(c["cardCount"] for c in s2["cards"] if not c["isStarter"] and c["cardCount"] is not None)
    print("VALIDATION PASSED")
    print(
        f"  Season 1: {len(s1['cards'])} cards "
        f"({s1['verifiedCompleteCount']} verified, {s1['partialCount']} partial; "
        f"known toon copies={s1_toon_sum}/53)"
    )
    print(
        f"  Season 2: {len(s2['cards'])} cards "
        f"({s2['verifiedCompleteCount']} verified, {s2['partialCount']} partial; "
        f"toon deck copies={s2_toon_sum}/53)"
    )
    if stats:
        print(
            f"  Fixtures: {stats['fixtureFiles']} files checked, "
            f"{stats['observedTotal']} observed typeArgs verified "
            f"(S1={stats['observedS1']}, S2={stats['observedS2']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
