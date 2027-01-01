"""Download free A-League Women historical Betfair Exchange CSV datasets."""

from pathlib import Path
import urllib.request

SEASONS = [
    "2020-2021",
    "2021-2022",
    "2022-2023",
    "2023-2024",
    "2024-2025",
    "2025-2026",
    "2026-2027",
]

URL_TEMPLATE = (
    "https://betfair-datascientists.github.io/data/assets/"
    "A-League_Womens_{season}_All_Markets.csv"
)


def main(out_dir: str = "data/raw") -> None:
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    for season in SEASONS:
        url = URL_TEMPLATE.format(season=season)
        dest = target / f"A-League_Womens_{season}_All_Markets.csv"
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[skip] {dest.name} ({dest.stat().st_size:,} bytes)")
            continue
        print(f"[fetch] {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
        print(f"[done] {dest.name} ({dest.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
