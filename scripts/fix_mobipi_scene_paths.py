import argparse
import os
from pathlib import Path


OLD_PARTS = [
    "/",
    "juno",
    "group",
    "jingyuny",
    "projects",
    "p_mobilization",
    "updated_scene_data",
    "close_single_door",
]


def path_parts_block(parts):
    return "\n".join(f"- {part}" for part in parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scene-root",
        default=str(
            Path(__file__).resolve().parents[1]
            / "vendor"
            / "mobipi"
            / "scene_data"
            / "close_single_door"
        ),
    )
    args = parser.parse_args()

    scene_root = Path(args.scene_root).resolve()
    old_root = "/juno/group/jingyuny/projects/p_mobilization/updated_scene_data/close_single_door"
    new_root = str(scene_root)
    new_parts = list(scene_root.parts)
    changed = []

    for path in scene_root.rglob("*"):
        if path.suffix not in {".json", ".yml", ".yaml"}:
            continue
        text = path.read_text()
        original = text
        text = text.replace(old_root, new_root)
        for layout_dir in scene_root.glob("layout*_style*"):
            layout = layout_dir.name
            text = text.replace(
                path_parts_block(OLD_PARTS + [layout]),
                path_parts_block(new_parts + [layout]),
            )
        if text != original:
            path.write_text(text)
            changed.append(path)

    print(f"updated {len(changed)} files under {scene_root}")
    for path in changed:
        print(path)


if __name__ == "__main__":
    main()
