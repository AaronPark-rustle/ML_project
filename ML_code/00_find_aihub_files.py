from pathlib import Path

ROOT = Path.cwd()

print("현재 실행 위치:")
print(ROOT)

print("\n현재 폴더 안 항목:")
for p in ROOT.iterdir():
    print("[DIR]" if p.is_dir() else "[FILE]", p.name)

print("\n'낚시성' 포함 폴더 검색:")
for p in ROOT.rglob("*"):
    if p.is_dir() and "낚시성" in p.name:
        print(p)

print("\n전체 파일 확장자 분포:")
suffix_count = {}

for p in ROOT.rglob("*"):
    if p.is_file():
        suffix = p.suffix.lower() if p.suffix else "(no suffix)"
        suffix_count[suffix] = suffix_count.get(suffix, 0) + 1

print(suffix_count)

print("\nzip 파일 검색:")
zip_files = list(ROOT.rglob("*.zip"))
print("zip count:", len(zip_files))

for z in zip_files[:30]:
    print(z)

print("\njson 파일 검색:")
json_files = list(ROOT.rglob("*.json"))
print("json count:", len(json_files))

for j in json_files[:30]:
    print(j)