"""Present a deck, or export it, using the SLIDES list from the scene file.
Nothing is rendered ahead: the deck is drawn live, animations included.

    llandau play slides.py                  # present (F: full screen, arrows: steps, Shift: slides)
    llandau play slides.py --only Masses QM # a few slides
    llandau play slides.py --start 12       # from step 12
    llandau play slides.py --watch          # rebuild when anything in its folder is saved (Shift+R: now)
    llandau pdf slides.py                   # one page per step: slides.pdf
    llandau png slides.py OUT_DIR           # one PNG per step
"""
import argparse
import ast
import collections
import runpy
import sys
import time
from pathlib import Path


class DeckError(Exception):
    """A scene file that does not make a deck (no SLIDES, unknown --only, duplicate classes)."""


def duplicate_classes(path: Path) -> list[str]:
    """Top-level classes defined more than once: the later definition silently wins."""
    tree = ast.parse(path.read_text())
    names = [n.name for n in tree.body if isinstance(n, ast.ClassDef)]
    return [name for name, count in collections.Counter(names).items() if count > 1]


def load_slides(path: Path, only=None) -> list:
    folder = str(path.parent.resolve())
    if folder not in sys.path:
        sys.path.insert(0, folder)
    module = runpy.run_path(str(path))
    if "SLIDES" not in module:
        raise DeckError(f"{path} defines no SLIDES list (use SLIDES = order(...))")
    slides = [module[s] if isinstance(s, str) else s for s in module["SLIDES"]]
    if only:
        slides = [s for s in slides if s.__name__ in only]
        missing = set(only) - {s.__name__ for s in slides}
        if missing:
            raise DeckError(f"not in SLIDES: {', '.join(sorted(missing))}")
    return slides


def build_deck(path: Path, only=None):
    """The deck of the scene file, and its slides' names (one per slide index of its marks)."""
    dups = duplicate_classes(path)
    if dups:
        raise DeckError(f"classes defined more than once in {path}: {', '.join(dups)}")
    from .scene import build
    slides = load_slides(path, only)
    return build(slides), [s.__name__ if isinstance(s, type) else type(s).__name__ for s in slides]


def where(marks, names, step: int):
    """Step `step` of a deck (its marks) as (slide name, step within that slide)."""
    if not marks:
        return None
    step = min(step, len(marks) - 1)
    slide = marks[step][1]
    return names[slide], sum(1 for m in marks[:step] if m[1] == slide)


def find(deck, names, place) -> int:
    """The step of the deck at `place` (slide name, step within it): the same slide by name, the
    same step in it (its last if it has fewer now); a slide no longer there: the first step."""
    if place is None:
        return 0
    name, within = place
    steps = [k for k, m in enumerate(deck.marks) if names[m[1]] == name]
    return steps[min(within, len(steps) - 1)] if steps else 0


def latest_change(folder: Path, ignore=()) -> float:
    """When anything in `folder` (it included) last changed, in seconds since the epoch: hidden entries
    (caches, .git) and __pycache__ skipped, and the names in `ignore` at its top. As the player's
    watch (src/slides/player.rs, modified)."""
    def walk(path: Path, top: bool) -> float:
        latest = path.stat().st_mtime
        if path.is_dir():
            for entry in path.iterdir():
                if entry.name.startswith(".") or entry.name == "__pycache__" or (top and entry.name in ignore):
                    continue
                try:
                    latest = max(latest, walk(entry, False))
                except OSError:  # gone meanwhile, or unreadable
                    pass
        return latest
    return walk(folder, True)


def present(args):
    """Play the deck. Shift+R (or, with --watch, saving anything in the file's folder: its data and
    figures too) rebuilds it from the file, and the player shows the rebuilt deck in the same window,
    at the same slide and step. The deck's own exports (FILE.pdf, the FILE/ folder of PNGs) are not
    watched. A file that fails
    to build: the error printed, the deck shown kept."""
    import traceback
    path = args.file
    folder = path.resolve().parent
    exports = [path.with_suffix(".pdf").name, path.stem]  # llandau pdf / png's default outputs
    mtime = latest_change(folder, exports)
    try:
        deck, names = build_deck(path, args.only)
    except DeckError as error:
        sys.exit(str(error))
    # the deck shown, its marks (steps to slides) read here: the player holds the deck while playing
    current = {"marks": deck.marks, "names": names}

    def reload(step):
        place = where(current["marks"], current["names"], step)
        started = time.perf_counter()
        try:
            rebuilt, names = build_deck(path, args.only)
        except Exception:  # the deck shown is kept
            traceback.print_exc()
            print(f"{path}: not reloaded (the error above); still the previous version", file=sys.stderr)
            return None
        start = find(rebuilt, names, place)
        print(f"{path}: reloaded in {time.perf_counter() - started:.1f} s", file=sys.stderr)
        # the player swaps the decks' contents: the played object now holds the rebuilt deck
        current.update(marks=rebuilt.marks, names=names)
        return rebuilt, start

    deck.play(start=args.start, fullscreen=args.fullscreen, title=path.stem, reload=reload,
              watch=(str(folder), mtime, exports) if args.watch else None)


def stills(deck, size=(1920, 1080)):
    """The end of every step, as RGBA images."""
    for time, _, _ in deck.marks:
        yield deck.render(time - 1e-6, *size)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(prog="llandau", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["play", "pdf", "png"])
    parser.add_argument("file", type=Path)
    parser.add_argument("out", type=Path, nargs="?", help="pdf: output file; png: output folder")
    parser.add_argument("--only", nargs="+", metavar="SLIDE", help="only these slides")
    parser.add_argument("--start", type=int, default=0, help="play: the step to start at")
    parser.add_argument("--fullscreen", "-f", action="store_true", help="play: start in full screen")
    parser.add_argument("--watch", "-w", action="store_true",
                        help="play: rebuild the deck when anything in the file's folder is saved, in the "
                             "same window")
    parser.add_argument("--size", type=int, nargs=2, default=(1920, 1080), metavar=("W", "H"),
                        help="pdf, png: pixels per page")
    args = parser.parse_args(argv)

    if args.command == "play":
        present(args)
        return
    try:
        deck, _ = build_deck(args.file, args.only)
    except DeckError as error:
        sys.exit(str(error))
    if args.command == "pdf":
        from PIL import Image
        out = args.out or args.file.with_suffix(".pdf")
        pages = [Image.fromarray(image).convert("RGB") for image in stills(deck, tuple(args.size))]
        pages[0].save(out, save_all=True, append_images=pages[1:], resolution=args.size[1] / 7.5)
        print(f"{out}: {len(pages)} pages")
    elif args.command == "png":
        from PIL import Image
        out = args.out or args.file.with_suffix("")
        out.mkdir(parents=True, exist_ok=True)
        for k, image in enumerate(stills(deck, tuple(args.size))):
            Image.fromarray(image).save(out / f"{k:03d}.png")
        print(f"{out}/: {len(deck.marks)} images")


if __name__ == "__main__":
    main()
